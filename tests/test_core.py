"""Exact checks of the machinery on a tiny random Qwen3 in float64 (CPU, seconds). Each check is an identity that
must hold if the hooks do what the tests assume.
    python tests/test_core.py
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gate0  # noqa: E402
from is2 import hooks as H  # noqa: E402
from is2 import lens as LZ  # noqa: E402

model, tok, sl, relay, passages = gate0.smoke_setup()
model = model.double()
L, Hn, d = 8, 4, 32
X = torch.randint(0, 640, (2, 40))
Y = X.clone()
Y[:, :10] = torch.randint(0, 640, (2, 10))            # differs only before position 10
logits = lambda Z: model(input_ids=Z, use_cache=False).logits  # noqa: E731
with torch.no_grad():
    l0 = logits(X)
    lY = logits(Y)

    # 1. no-op interventions change nothing
    with H.push(model, 3, 12, torch.zeros(2, d, dtype=torch.float64)):
        assert torch.equal(logits(X), l0)
    with H.head_gain(model, relay, [20], 1.0):
        assert torch.allclose(logits(X), l0, atol=1e-12)
    with H.capture_resid(model, [4]) as c:
        logits(X)
    with H.edit_resid(model, 4, 15, lambda h, k: c[4][:, 15].double()):
        assert torch.allclose(logits(X), l0, atol=1e-10)
    with H.push(model, 0, 5, torch.zeros(d, dtype=torch.float64)):
        assert torch.equal(logits(X), l0)
    print("1. zero push, gain 1, writing back the same state, embedding push: no change: ok")

    # 2. attention is the only road between positions: patching every head's output at positions >= 10 with the
    #    other prompt's makes every later logit equal to the other prompt's
    allh = [(m, h) for m in range(L) for h in range(Hn)]
    with H.capture(model, list(range(L))) as cY:
        logits(Y)
    with H.patch(model, allh, cY, 10):
        lp = logits(X)
    assert torch.allclose(lp[:, 10:], lY[:, 10:], atol=1e-10) and not torch.allclose(l0[:, 10:], lY[:, 10:])
    with H.patch(model, allh, cY, list(range(10, 40))):
        assert torch.allclose(logits(X)[:, 10:], lY[:, 10:], atol=1e-10)
    print("2. all heads' outputs patched from position 10 on -> later logits = the other prompt's: ok")

    # 3. same through the whole attention blocks, and through q / k / v of every head (grouped k/v heads)
    with H.capture_comp(model, "attn", list(range(L))) as cA:
        logits(Y)
    import contextlib
    with contextlib.ExitStack() as es:
        for m in range(L):
            es.enter_context(H.patch_comp(model, "attn", m, cA[m], 10))
        assert torch.allclose(logits(X)[:, 10:], lY[:, 10:], atol=1e-10)
    caps = {}
    for w in "qkv":
        with H.capture_proj(model, w, list(range(L))) as cp:
            logits(Y)
        caps[w] = cp
    with contextlib.ExitStack() as es:
        for w in "qkv":
            es.enter_context(H.patch_proj(model, w, allh, caps[w], list(range(40))))
        lqkv = logits(X)
    # with every q, k, v replaced the attention outputs are the other prompt's at every position; the residual still
    # differs before position 10 (different tokens) but from 10 on only attention carried the difference
    assert torch.allclose(lqkv[:, 10:], lY[:, 10:], atol=1e-10)
    with H.patch_proj(model, "q", allh, caps["q"], list(range(10, 40))):
        lq = logits(X)
    assert not torch.allclose(lq[:, 10:], lY[:, 10:])        # queries alone are not the whole story
    print("3. attention blocks patched / q+k+v of every head patched -> later logits = the other prompt's: ok")

    # 4. restoring every head at and after the pushed layer, from the position after the push on, removes the
    #    delayed effect exactly
    vec = torch.randn(2, d, dtype=torch.float64) * 3
    with H.capture(model, list(range(L))) as c0:
        logits(X)
    with H.push(model, 3, 12, vec):
        lpush = logits(X)
    with H.push(model, 3, 12, vec), H.patch(model, [(m, h) for m in range(3, L) for h in range(Hn)], c0, 13):
        lres = logits(X)
    assert not torch.allclose(lpush[:, 13:], l0[:, 13:])
    assert torch.allclose(lres[:, 13:], l0[:, 13:], atol=1e-10)
    assert torch.allclose(lres[:, 12], lpush[:, 12], atol=1e-10)
    kl = H.kl(torch.log_softmax(l0[:, 13:20], -1), torch.log_softmax(lpush[:, 13:20], -1))
    assert (kl > 0).all()
    print("4. restoring all heads after the push removes the delayed effect exactly; the hold KL is > 0: ok")

# 5. the preparatory subspace solves its eigenproblem and beats random directions on R
lens = LZ.Lens(model, {k: (v.double() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                       for k, v in sl.items()}, "cpu")
G = LZ.readout_gram(model)
sp = LZ.prep_space(lens, 3, G, 4)
J0 = lens.J(3, "now").double()
Mn = J0.T @ G @ J0
Ml = sum(lens.J(3, ("bin", b)).double().T @ G @ lens.J(3, ("bin", b)).double() for b in range(1, 6))
R = lambda x: float(x @ Ml @ x / (x @ (Mn + sp["eps"] * torch.eye(d, dtype=torch.float64)) @ x))  # noqa: E731
Q = sp["Q"].double()
rS = np.mean([R(Q[:, i]) for i in range(4)])
g = torch.Generator().manual_seed(0)
rR = np.mean([R(torch.randn(d, generator=g, dtype=torch.float64)) for _ in range(200)])
assert rS > 2 * rR, (rS, rR)
assert abs(sp["ratio"][0] - max(R(Q[:, i]) for i in range(4))) / sp["ratio"][0] < 0.5
print(f"5. directions in S have R = {rS:.3g} on average vs {rR:.3g} for random directions: ok")

# 6. the G4 patch branch (forced on: the random model has no real behaviour gap): patching every head's output at
#    the assistant positions removes the whole Always-Never gap
import is2.g4_control as G4  # noqa: E402
G4.GAP_MIN = -1e9
a = SimpleNamespace(g4_words=3, batch=4)
C = SimpleNamespace(model=model, tok=tok, dev="cpu", a=a, say=lambda s: None, relay=relay)
r = G4.run(C)
assert r["n_kept"] == 3, r["n_kept"]
assert abs(r["patch_all_heads_out"][0] - 1) < 1e-6, r["patch_all_heads_out"]
assert all(np.isfinite(r[f"patch_{k}"][0]) for k in ("out", "q", "k", "v", "kv"))
print(f"6. G4 patches run; all heads' outputs at the assistant positions remove {r['patch_all_heads_out'][0]:.6f} "
      f"of the gap (must be 1): ok")
print("all core checks passed")
