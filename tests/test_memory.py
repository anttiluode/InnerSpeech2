"""Exact checks of Build 1's machinery on a tiny random Qwen3 in float64 (CPU, seconds). Each is an identity that must
hold if the window and the memory do what the build assumes.
    python tests/test_memory.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gate0  # noqa: E402
from is2 import memory as MM  # noqa: E402

torch.manual_seed(0)
model, tok, sl, relay, _ = gate0.smoke_setup()
model = model.double()
d, T, W, SINK, LAYER = 32, 40, 8, 2, 3
ids = torch.randint(0, 640, (T,)).tolist()
full = lambda z: model(input_ids=torch.tensor([z]), use_cache=False).logits[0]  # noqa: E731
mem = MM.DeltaMemory(d, heads=2, dk=8, dv=8).double()
ts = [5, 12, 30, 39]

with torch.no_grad():
    l0 = full(ids)

    # 1. a window wider than the text is the ordinary model
    lw = MM.run_windows(model, ids, ts, T + 5, SINK)["logits"]
    assert torch.allclose(lw, l0[ts], atol=1e-10)
    print("1. a window wider than the text = the ordinary model: ok")

    # 2. the window really cuts (at every depth): a token older than W (not in the sink) cannot reach t
    t, u = 30, 15
    jds = list(ids)
    jds[u] = (jds[u] + 1) % 640
    a = MM.run_windows(model, ids, [t, u + 1], W, SINK)["logits"]
    b = MM.run_windows(model, jds, [t, u + 1], W, SINK)["logits"]
    assert torch.allclose(a[0], b[0], atol=0) and not torch.allclose(a[1], b[1])
    kds = list(ids)
    kds[0] = (kds[0] + 1) % 640
    assert not torch.allclose(MM.run_windows(model, kds, [t], W, SINK)["logits"][0], a[0])
    print("2. a token older than the window cannot reach t at any depth; inside the window and the sink still can: ok")

    # 3. the untrained memory (W_o = 0) is exactly the window-only model
    lm = MM.student_logits(model, ids, ts, W, SINK, mem, LAYER)
    assert torch.allclose(lm, MM.student_logits(model, ids, ts, W, SINK), atol=0)
    print("3. untrained memory = window-only model: ok")

    # 4. with a trained-looking memory, the old token reaches t again, only through the memory
    torch.nn.init.normal_(mem.o.weight, std=0.5)
    mem.beta.bias.fill_(1.0)
    a = MM.student_logits(model, ids, [t], W, SINK, mem, LAYER)
    b = MM.student_logits(model, jds, [t], W, SINK, mem, LAYER)
    assert not torch.allclose(a, b)
    print("4. with the memory on, the old token reaches t again: ok")

    # 5. the state for t holds exactly the writes of sink .. t-W: a token at u enters only from t = u + W on
    Ms_i, _ = MM.memory_states(mem, model, ids, list(range(T)), LAYER, W, SINK)
    Ms_j, _ = MM.memory_states(mem, model, jds, list(range(T)), LAYER, W, SINK)
    for tt in range(T):
        same = torch.allclose(Ms_i[tt], Ms_j[tt], atol=0)
        assert same == (tt < u + W), tt
    print("5. a token at u enters the memory exactly when it leaves the window (t = u + W): ok")

    # 6. the scan equals a naive delta rule rebuilt from scratch for every t
    hw = torch.randn(20, d, dtype=torch.float64)
    k, v, beta = mem.project_write(hw)
    S = mem.states(k, v, beta, list(range(20)), 5, 1)
    for tt in range(20):
        M = torch.zeros(2, 8, 8, dtype=torch.float64)
        for s in range(1, tt - 5 + 1):
            for hh in range(2):
                M[hh] += beta[hh, s] * torch.outer(v[hh, s] - M[hh] @ k[hh, s], k[hh, s])
        assert torch.allclose(S[tt], M, atol=1e-12)
    print("6. the scan = the delta rule written out naively: ok")

    # 7. write sources = the window's own layer-l state; replaying the same add / gates changes nothing
    src = MM.write_sources(model, ids, ts, LAYER, W, SINK)
    Ms, _ = MM.memory_states(mem, model, ids, ts, LAYER, W, SINK)
    r = MM.run_windows(model, ids, ts, W, SINK, mem, LAYER, Ms, capture=(LAYER,))
    assert torch.allclose(r["h"][LAYER], src, atol=1e-12)
    r2 = MM.run_windows(model, ids, ts, W, SINK, mem, LAYER, Ms, add_override={})
    assert torch.allclose(r2["logits"], r["logits"], atol=0)
    Ms2, _ = MM.memory_states(mem, model, ids, ts, LAYER, W, SINK, beta_fn=lambda bb: bb)
    assert all(torch.allclose(Ms2[tt], Ms[tt], atol=0) for tt in ts)
    print("7. write sources = the window's own state at layer l; no-op overrides change nothing: ok")

    # 8. generation with the memory = the batch forward, step by step
    g = MM.generate(model, ids[:25], 6, W, SINK, mem, LAYER)
    seq = ids[:25] + g
    lg = MM.student_logits(model, seq, list(range(24, 30)), W, SINK, mem, LAYER)
    assert lg.argmax(-1).tolist() == g
    print("8. step-by-step generation = the batch forward: ok")

# 9. gradients reach only the memory
mem.zero_grad()
loss = MM.student_logits(model, ids, ts, W, SINK, mem, LAYER).logsumexp(-1).sum()
loss.backward()
assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in mem.parameters())
assert all(p.grad is None for p in model.parameters())
print("9. gradients reach every memory parameter and nothing in the frozen model: ok")
print("all memory checks passed")
