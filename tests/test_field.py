"""Exact checks of Build 2's slow field on a tiny random Qwen3 in float64 (CPU). Each is an identity that must hold if
the field does what the build assumes.
    python tests/test_field.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gate0  # noqa: E402
from is2 import field as FF  # noqa: E402
from is2 import memory as MM  # noqa: E402

torch.manual_seed(0)
model, tok, sl, relay, _ = gate0.smoke_setup()
model = model.double()
L = model.config.num_hidden_layers
d, T, W, SINK = model.config.hidden_size, 40, 8, 2
R, S = FF.layers_at((0.3, 0.6), L), FF.layers_at((0.2, 0.5, 0.8), L)
f = FF.SlowField(d, R, S, dz=6, chunk=4).double()
ids = torch.randint(0, 640, (T,)).tolist()
ts = [5, 12, 30, 39]
print(f"tiny model: {L} layers, read {R}, write {S}")

with torch.no_grad():
    # 1. the untrained field (B = 0) is exactly the window-only model
    a = FF.student_logits(model, f, ids, ts, W, SINK)
    b = MM.run_windows(model, ids, ts, W, SINK)["logits"]
    assert torch.allclose(a, b, atol=0)
    print("1. untrained field = window-only model: ok")

    for p in f.B:
        torch.nn.init.normal_(p, std=0.5)
    f.U.weight.mul_(3)

    # 2. the loop is live: with feedback the field depends on its own writes; without, it does not
    _, z_fb = FF.field_reads(model, f, ids, 8, W, SINK, feedback=True)
    _, z_cut = FF.field_reads(model, f, ids, 8, W, SINK, feedback=False)
    assert not torch.allclose(z_fb, z_cut)
    saved = [p.detach().clone() for p in f.B]
    for p in f.B:
        p.mul_(2)
    _, z_cut2 = FF.field_reads(model, f, ids, 8, W, SINK, feedback=False)
    assert torch.allclose(z_cut, z_cut2, atol=0)
    for p, q in zip(f.B, saved):
        p.copy_(q)
    print("2. with feedback the field depends on its own writes; with feedback cut it does not: ok")

    # 3. an old token comes back only through the field, from the tick that reads it on
    u = 9
    jds = list(ids)
    jds[u] = (jds[u] + 1) % 640
    for t in (30, 39):                                            # t - u >= W: outside every window
        a = FF.student_logits(model, f, ids, [t], W, SINK)
        b = FF.student_logits(model, f, jds, [t], W, SINK)
        assert not torch.allclose(a, b), t
        assert torch.allclose(MM.run_windows(model, ids, [t], W, SINK)["logits"],
                              MM.run_windows(model, jds, [t], W, SINK)["logits"], atol=0)
    _, za = FF.field_reads(model, f, ids, 9, W, SINK)
    _, zb = FF.field_reads(model, f, jds, 9, W, SINK)
    for k in range(9):                                            # tick k reads positions of the window ending 4k+3
        sees = (4 * k + 3) >= u
        assert torch.allclose(za[k], zb[k], atol=0) == (not sees), k
    print("3. an old token reaches t only through the field, and enters it at the first tick that reads it: ok")

    # 4. causality: nothing reaches earlier positions
    kds = list(ids)
    kds[35] = (kds[35] + 1) % 640
    a = FF.student_logits(model, f, ids, list(range(20, 35)), W, SINK)
    b = FF.student_logits(model, f, kds, list(range(20, 35)), W, SINK)
    assert torch.allclose(a, b, atol=0)
    print("4. causal: a token at s changes nothing before s: ok")

    # 5. recomputing the field with gradient from the stored reads gives the same states
    means, zs = FF.field_reads(model, f, ids, 9, W, SINK)
    assert torch.allclose(f.run(means), zs, atol=1e-12)
    print("5. the gradient path recomputes exactly the same field: ok")

    # 6. step-by-step generation = the batch forward
    g = FF.generate(model, f, ids[:25], 7, W, SINK)
    seq = ids[:25] + g
    lg = FF.student_logits(model, f, seq, list(range(24, 31)), W, SINK)
    assert lg.argmax(-1).tolist() == g
    print("6. step-by-step generation = the batch forward: ok")

# 7. gradients reach every field parameter and nothing in the frozen model
f.zero_grad()
loss = FF.student_logits(model, f, ids, ts, W, SINK, grad=True).logsumexp(-1).sum()
loss.backward()
named = dict(f.named_parameters())
assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in named.values()), \
    [n for n, p in named.items() if p.grad is None or p.grad.abs().sum() == 0]
assert all(p.grad is None for p in model.parameters())
print("7. gradients reach every field parameter (read, timescales, recurrence, writes) and nothing in the model: ok")
print("all field checks passed")
