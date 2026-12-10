"""Did the learned memory rediscover SelfSteeringAI's rotation? (No training: runs on a trained memory.)

SelfSteeringAI v2 found that the best way to put something back into layer 9 is to read it at the read layer (~0.56,
layer 15 in Qwen3-1.7B) and carry it down with the orthogonal Procrustes rotation R from layer-15 J-lens vectors to
layer-9 later-perp vectors (Murphy & Brostow 2026, Eq. 8): it beat pushing the plain layer-9 state difference
(+11.2 topic score) and same-angle rotations in random planes. Build 1's memory was never told about R; its output
matrix W_o learned on its own how to write into layer 9. So at positions where the window has lost something:

    a      the memory's add at layer 9 (what it writes)
    g9     h9(full context) - h9(window alone)        the missing state at layer 9 itself ("copy what is missing")
    g15R   (h15(full) - h15(window alone)) R         the missing state read at 15 and rotated down (the steerer's route)
    g15Q   the same with Q = O R O^T                 the same rotation angles in random planes (MQC2's control)
    g15    h15(full) - h15(window alone), unrotated  ("direct")
    rnd    a random direction                          (chance, ~0 in 2048 dimensions)

Reported: mean cos(a, X) for each X, and the paired differences cos(a, g15R) - cos(a, g9) and
cos(a, g15R) - cos(a, g15Q). Read (written before any run): the memory "found the rotation" if cos(a, g15R) beats
g15Q and g9 (intervals above 0); it "copies the layer-9 gap" if g9 beats g15R; neither if all are near chance.

Positions: the question position of every held-out story, and timing prompts (G1 words, "later") where the word is
outside the window. R comes from ../SelfSteeringAI/runs/<model>/v2/rotations.pt when it exists ('later_perp');
otherwise it is refitted here the same way (rotate.py there: centred unit lens vectors, 6000 fit words).
"""
import os

import numpy as np
import torch

from . import hooks as H
from . import memory as MM
from . import m_tasks as T
from .lens import unit, readout_words
from .stats import mean_ci, fmt, above
from .words import CONCRETE, single_token_words


def nearest_depth(layers, frac, n_layers):
    return min(range(len(layers)), key=lambda k: abs(layers[k] - frac * n_layers))


def later_perp(lens, k, ids):
    D = lens.dirs(k, ids)
    nu = unit(D["now"])
    return D["later"] - (D["later"] * nu).sum(-1, keepdim=True) * nu, D["full"]


def get_rotation(C, k_read, k_mem):
    p = os.path.join(C.a.ssai, "runs", C.tag, "v2", "rotations.pt")
    d = C.model.config.hidden_size
    if os.path.exists(p):
        r = torch.load(p, map_location="cpu")["later_perp"]
        if r["R"].shape == (d, d):
            return r["R"].float().to(C.dev), r["Q"].float().to(C.dev), f"SelfSteeringAI's own ({p})"
    ids, words = readout_words(C.tok)
    avoid = set(w for w, _ in single_token_words(C.tok, CONCRETE))
    fit = [i for i, w in zip(ids, words) if w.lower() not in avoid][:C.a.rot_fit_words]
    _, src = later_perp(C.lens, k_read, fit)
    dst, _ = later_perp(C.lens, k_mem, fit)
    A, B = unit(src.float()), unit(dst.float())
    A, B = A - A.mean(0), B - B.mean(0)
    U, _, Vt = torch.linalg.svd((A.T @ B).double())
    R = (U @ Vt).float()
    g = torch.Generator().manual_seed(0)
    O, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    Q = (O.to(R.device) @ R.double() @ O.T.to(R.device)).float()
    return R, Q, f"refitted here on {len(fit)} words (no {p})"


@torch.no_grad()
def rot_check(C):
    model, tok, mem, layer, W, sink, a, say = C.model, C.tok, C.mem, C.layer, C.W, C.sink, C.a, C.say
    lens = C.lens
    nl = model.config.num_hidden_layers
    k_mem = lens.depth_of_layer(layer)
    k_read = nearest_depth(lens.layers, a.read_frac, nl)
    l_read = lens.layers[k_read]
    R, Q, src = get_rotation(C, k_read, k_mem)
    say(f"    rotation layer {l_read} -> layer {layer} (later_perp): {src}")
    gen = torch.Generator().manual_seed(1)
    prompts = []
    for it in T.story_items(tok, "test", a.test_pairs, seed=101):
        t = it["loss_pos"][0]
        if it["story_end"] - 1 < t - W + 1:
            prompts.append((it["kind"], it["ids"], [t]))
    for w, _ in single_token_words(tok, CONCRETE)[:a.rot_words]:
        ids, wpos, a0 = T.timing_prompt(tok, w, "later", T.G1_FORCED_LONG)
        ps = [t for t in range(a0, len(ids)) if t - wpos >= W]
        if ps:
            prompts.append(("timing", ids, ps))
    rows = []
    for i, (kind, ids, ps) in enumerate(prompts):
        Ms, _ = MM.memory_states(mem, model, ids, ps, layer, W, sink)
        r = MM.run_windows(model, ids, ps, W, sink, mem, layer, Ms, capture=(layer, l_read))
        rw = MM.run_windows(model, ids, ps, W, sink, capture=(layer, l_read))
        with H.capture_resid(model, [layer, l_read]) as cap:
            model(input_ids=torch.tensor([ids], device=C.dev), use_cache=False)
        add = r["add"].float()
        g9 = cap[layer][0, ps].float() - r["h"][layer].float()          # pre-add h9 = the window's own h9
        g15 = cap[l_read][0, ps].float() - rw["h"][l_read].float()
        rnd = torch.randn(add.shape, generator=gen).to(C.dev)             # a fresh random direction per position
        cand = {"g9": g9, "g15R": g15 @ R, "g15Q": g15 @ Q, "g15": g15, "rnd": rnd}
        cos = lambda X, Y: (unit(X) * unit(Y)).sum(-1)  # noqa: E731
        row = {"kind": kind, "n_pos": len(ps)}                               # one row per prompt (mean over its positions)
        for name, X in cand.items():
            row[name] = float(cos(add, X).mean())
        row["g9_vs_g15R"] = float(cos(g9, g15 @ R).mean())
        rows.append(row)
        if (i + 1) % 24 == 0 or i + 1 == len(prompts):
            say(f"    rot prompt {i + 1}/{len(prompts)}")
    res = {"source": src, "read_layer": l_read, "memory_layer": layer, "n_prompts": len(rows),
           "n_positions": int(sum(r["n_pos"] for r in rows))}
    for fam in ("all", "bind", "arith", "timing"):
        Rw = [r for r in rows if fam == "all" or r["kind"] == fam]
        if not Rw:
            continue
        o = {"n": len(Rw)}                                                   # prompts; bootstrap over prompts
        for k in ("g9", "g15R", "g15Q", "g15", "rnd", "g9_vs_g15R"):
            o[k] = mean_ci([r[k] for r in Rw])
        o["g15R_minus_g9"] = mean_ci([r["g15R"] - r["g9"] for r in Rw])
        o["g15R_minus_g15Q"] = mean_ci([r["g15R"] - r["g15Q"] for r in Rw])
        res[fam] = o
    A = res.get("all", {})
    # Correction made Dec 10 AFTER the first real run: the original rule asked only for intervals above 0, and with
    # 542 positions a cosine of +0.008 (89.5 degrees) passed it. A direction only counts as "found" if the memory's add
    # also lines up with it by at least MIN_COS (about 84 degrees), on all prompts and on every family.
    MIN_COS = 0.1
    big = lambda k: bool(A and A[k][0] >= MIN_COS and all(res[f][k][0] >= MIN_COS for f in res  # noqa: E731
                                                          if f in ("bind", "arith", "timing")))
    found = bool(A and above(A["g15R_minus_g9"]) and above(A["g15R_minus_g15Q"]) and big("g15R"))
    copies = bool(A and A["g15R_minus_g9"][2] < 0 and big("g9"))
    res["verdict"] = ("found the rotation" if found else "copies the layer-9 gap" if copies else
                      f"neither: the memory's add lines up with no candidate by cos >= {MIN_COS}")
    res["holds"] = {}
    res["rows"] = rows
    return res


def r_rot(r, say):
    say(f"Rotation check: does the memory write along SelfSteeringAI's {r['read_layer']} -> {r['memory_layer']} rotation? "
        f"({r['n_prompts']} prompts, {r['n_positions']} positions; R {r['source']})")
    say("    mean cos(memory's add, X):   g9 = layer-9 gap   g15R = layer-15 gap rotated   g15Q = wrong planes   "
        "g15 = unrotated   rnd = chance")
    for fam in ("all", "bind", "arith", "timing"):
        o = r.get(fam)
        if not o:
            continue
        say(f"    {fam} ({o['n']}; angle to g15R {np.degrees(np.arccos(np.clip(o['g15R'][0], -1, 1))):.1f} deg): "
            f"g9 {fmt(o['g9'], 3)}  g15R {fmt(o['g15R'], 3)}  g15Q {fmt(o['g15Q'], 3)}  "
            f"g15 {fmt(o['g15'], 3)}  rnd {fmt(o['rnd'], 3)}")
        say(f"        g15R - g9 {fmt(o['g15R_minus_g9'], 3)};  g15R - g15Q {fmt(o['g15R_minus_g15Q'], 3)};  "
            f"cos(g9, g15R) itself {fmt(o['g9_vs_g15R'], 3)}")
    say(f"    -> {r['verdict']}")
