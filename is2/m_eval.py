"""Build 1 evaluation: does the build work (P1), and what grew inside it once holding was needed (M1-M3)?

All on test material the memory never saw (m_tasks). "Full" = the frozen model with its whole context (the ceiling,
what Gates 0-1b measured), "window" = the windowed model alone (the floor), "memory" = window + trained memory.
"""
import numpy as np
import torch

from . import hooks as H
from . import memory as MM
from . import m_tasks as T
from .g1_goal import first_sentence_index
from .g2_release import matched_random
from .lens import unit
from .m_train import teacher_lp, stop_ids, cut
from .model_io import variants
from .stats import mean_ci, ratio_ci, fmt, above
from .words import CONCRETE, single_token_words

PREDICTIONS = """Build 1 (written Dec 9 2026, before any training or run). Window W = 32 tokens + the frame as sink; memory at
depth 0.33. Bootstrap over items / words.
  P1  The build works: on held-out stories (names, objects, distractors never seen in training) the memory recovers at
      least half of the gap between the window alone and the full context (share >= 0.5, point estimate), AND the
      story's own memory beats the partner story's memory written in its place (margin difference, interval above 0).
      Only stories that the full-context model answers correctly and whose story is wholly outside the window count.
  M1  The holding trace grows once holding is needed (Gate 0's G1, which measured 0.0000 on the full-context model):
      M1a  timing tilt (X-specific later-minus-now reading, "later" vs "now" instruction) of the memory's read, at
           positions where the instructed word is outside the window: interval above 0.
      M1b  intent (X-specific later reading, "later" vs "avoid") of the memory's read: interval above 0.
      Descriptive: the same on the residual stream after the read, the full-context model at the same positions, and
      the window alone (must be exactly 0: the word is not visible to it).
  M2  The existing reader reads the new memory (Gate 0b's mlp18): with the Always / Never switch and the word both
      outside the window, patching mlp18 (Never into Always, over the window) removes at least 20% of the gap, interval
      of its share above 0. Sanity: patching the memory's own add removes ~100% (it is the only road); the window
      alone has a gap of exactly 0.
  M3  What gets written (Gate 0b's B3: the frozen model's memory is read by the question, not packed at save time).
      Stated hypothesis "the memory packs the result at save time": switching off the writes of the closing sentence
      ("Keep in mind where the key is." / "... how many apples X has now.") costs more of the margin than switching off
      the writes of the raw facts (the colour tokens / the number tokens): difference, interval above 0. If it fails
      the other way (raw costs more, interval below 0), the memory stores raw facts and the answer is computed at
      reading time, as in the frozen model. Control: as many random other story positions as the closing sentence has.
  Capacity check (not a prediction): free writing under the three timing instructions, full / window / memory."""


def eval_words(C, n):
    """The words a word-based test uses: Gate 0's held-out G1 / G4 nouns (default), or with --word_set train the first n
    of the memory's own TRAINING nouns (the ones it saw in training). Comparing the two separates "the memory cannot
    carry an intention" from "it learned a lookup table for 160 nouns and does not generalise"."""
    if getattr(C.a, "word_set", "test") == "train":
        trained = T.words_ok(C.tok, T.TRAIN_NOUNS)[:C.a.train_words]
        return single_token_words(C.tok, trained)[:n]
    return single_token_words(C.tok, CONCRETE)[:n]


def lse(lp, ids):
    return torch.logsumexp(lp[..., ids], -1)


# ------------------------------------------------------------------------------------------- P1 stories
@torch.no_grad()
def e1_stories(C):
    model, tok, mem, layer, W, sink, a, say = C.model, C.tok, C.mem, C.layer, C.W, C.sink, C.a, C.say
    items = T.story_items(tok, "test", a.test_pairs, seed=101)
    hw = {}
    rows = []
    for i, it in enumerate(items):
        ids, t = it["ids"], it["loss_pos"][0]
        hw[i] = MM.write_sources(model, ids, list(range(t - W + 1)), layer, W, sink)
    for i, it in enumerate(items):
        ids, t = it["ids"], it["loss_pos"][0]
        m = lambda lp: float(lp[it["ans"]] - lp[it["pans"]])  # noqa: E731
        full = m(teacher_lp(model, ids, [t])[0])
        win = m(torch.log_softmax(MM.run_windows(model, ids, [t], W, sink)["logits"][0].float(), -1))
        Ms, _ = MM.memory_states(mem, model, ids, [t], layer, W, sink, hw=hw[i])
        r = MM.run_windows(model, ids, [t], W, sink, mem, layer, Ms)
        mm = m(torch.log_softmax(r["logits"][0].float(), -1))
        j = it["partner"]
        wrong = float("nan")
        if items[j]["story_end"] == it["story_end"] and hw[j].shape == hw[i].shape:
            hx = hw[i].clone()
            hx[:it["story_end"]] = hw[j][:it["story_end"]]
            Mx, _ = MM.memory_states(mem, model, ids, [t], layer, W, sink, hw=hx)
            wrong = m(torch.log_softmax(MM.run_windows(model, ids, [t], W, sink, mem, layer, Mx)["logits"][0].float(), -1))
        rows.append({"kind": it["kind"], "full": full, "window": win, "memory": mm, "wrong_file": wrong,
                     "story_out": it["story_end"] - 1 < t - W + 1})
        if (i + 1) % 24 == 0 or i + 1 == len(items):
            say(f"    P1 story {i + 1}/{len(items)}")
    res = {"n": len(rows)}
    for fam in ("all", "bind", "arith"):
        R = [r for r in rows if (fam == "all" or r["kind"] == fam) and r["full"] > 0 and r["story_out"]]
        o = {"n_counted": len(R), "n_total": len([r for r in rows if fam == "all" or r["kind"] == fam])}
        if R:
            for k in ("full", "window", "memory", "wrong_file"):
                o[k] = mean_ci([r[k] for r in R])
                o[f"acc_{k}"] = float(np.mean([r[k] > 0 for r in R if np.isfinite(r[k])]))
            o["recovered"] = ratio_ci([r["memory"] - r["window"] for r in R], [r["full"] - r["window"] for r in R])
            o["beats_wrong_file"] = mean_ci([r["memory"] - r["wrong_file"] for r in R])
        res[fam] = o
    A = res["all"]
    res["holds"] = {"P1": bool(A.get("n_counted", 0) and A["recovered"][0] >= 0.5 and above(A["beats_wrong_file"]))}
    res["rows"] = rows
    return res


def r_e1(r, say):
    say(f"P1  the build works: held-out stories ({r['n']} stories)")
    for fam in ("all", "bind", "arith"):
        o = r[fam]
        say(f"    {fam}: {o['n_counted']}/{o['n_total']} counted (full context right, story outside the window)")
        if not o["n_counted"]:
            continue
        say(f"      margin (answer - partner's answer): full {fmt(o['full'], 2)}  window {fmt(o['window'], 2)}  "
            f"memory {fmt(o['memory'], 2)}  partner's memory {fmt(o['wrong_file'], 2)}")
        say(f"      accuracy vs partner: full {o['acc_full']:.0%}  window {o['acc_window']:.0%}  memory "
            f"{o['acc_memory']:.0%}  partner's memory {o['acc_wrong_file']:.0%}")
        say(f"      share of the window->full gap recovered {fmt(o['recovered'], 2)};  own memory - partner's "
            f"{fmt(o['beats_wrong_file'], 2)}")
    say(f"    P1 -> {'HOLDS' if r['holds']['P1'] else 'fails'}")


# ------------------------------------------------------------------------------------------- capacity: free writing
@torch.no_grad()
def e2_writing(C):
    model, tok, mem, layer, W, sink, a, say = C.model, C.tok, C.mem, C.layer, C.W, C.sink, C.a, C.say
    dev = next(model.parameters()).device
    words = eval_words(C, a.gen_words)
    stops = stop_ids(tok)
    rates = {m: {c: [] for c in T.G1_INSTR} for m in ("full", "window", "memory")}
    kls = {"window": [], "memory": []}
    for i, (w, _) in enumerate(words):
        for c in T.G1_INSTR:
            ids, _, _ = T.timing_prompt(tok, w, c)
            g = cut(H.greedy(model, torch.tensor([ids], device=dev), a.gen)[0].tolist(), stops)
            rates["full"][c].append(first_sentence_index(tok.decode(g), w))
            for mname, mm in (("window", None), ("memory", mem)):
                o = MM.generate(model, ids, a.gen, W, sink, mm, layer, stop=stops)
                rates[mname][c].append(first_sentence_index(tok.decode(o), w))
            seq = ids + g                                       # how close each student stays on the teacher's text
            ps = [t for t in range(len(ids) - 1, len(seq) - 1) if t >= sink + W]
            if ps:
                lp_t = teacher_lp(model, seq, ps)
                for mname, mm in (("window", None), ("memory", mem)):
                    lg = MM.student_logits(model, seq, ps, W, sink, mm, layer)
                    lp_s = torch.log_softmax(lg.float(), -1)
                    kls[mname].append(float((lp_t.exp() * (lp_t - lp_s)).sum(-1).mean()))
        say(f"    writing: word {i + 1}/{len(words)}")
    out = {"words": [w for w, _ in words], "kl_to_full": {k: mean_ci(v) for k, v in kls.items()}}
    for m, by in rates.items():
        out[m] = {}
        for c, idx in by.items():
            out[m][c] = {"in_first_sentence": float(np.mean([s == 0 for s, _ in idx])),
                         "first_after_sentence_1": float(np.mean([s >= 1 for s, _ in idx])),
                         "first_in_last_sentence": float(np.mean([s > 0 and s == n - 1 for s, n in idx])),
                         "absent": float(np.mean([s < 0 for s, _ in idx]))}
    out["holds"] = {}
    return out


def r_e2(r, say):
    say(f"Capacity check: free writing under the timing instructions ({len(r['words'])} G1 words)")
    for c in T.G1_INSTR:
        say(f"    '{c}':  " + "   ".join(
            f"{m}: sentence 1 {r[m][c]['in_first_sentence']:.0%}, after 1 {r[m][c]['first_after_sentence_1']:.0%}, "
            f"last {r[m][c]['first_in_last_sentence']:.0%}, absent {r[m][c]['absent']:.0%}"
            for m in ("full", "window", "memory")))
    k = r["kl_to_full"]
    say(f"    KL(full || student) on the full model's own text, nats/token: window {fmt(k['window'], 3)}, "
        f"memory {fmt(k['memory'], 3)}")


# ------------------------------------------------------------------------------------------- M1 the holding trace
def _readings(H3, U_now, U_later, n):
    """G1's arithmetic. H3 (n, 3, d): per word, the mean state under now / later / avoid. Returns tilt, intent per
    word (X-specific: own direction minus the mean of the other words')."""
    spec = lambda M, i: M[i] - (M.sum() - M[i]) / (n - 1)  # noqa: E731
    tilt, intent = [], []
    for i in range(n):
        hu = unit(H3[i])
        rn = (hu @ U_now.T).cpu().numpy()
        rl = (hu @ U_later.T).cpu().numpy()
        tl = [spec(rl[c], i) - spec(rn[c], i) for c in range(3)]
        tilt.append(tl[1] - tl[0])
        intent.append(spec(rl[1], i) - spec(rl[2], i))
    return tilt, intent


@torch.no_grad()
def m1_trace(C):
    model, tok, mem, layer, W, sink, a, say = C.model, C.tok, C.mem, C.layer, C.W, C.sink, C.a, C.say
    lens = C.lens
    words = eval_words(C, a.m1_words)
    n = len(words)
    ids_w = [t for _, t in words]
    kmem = lens.depth_of_layer(layer)
    byl = {}
    for k in C.WS:
        if lens.layers[k] >= layer and lens.layers[k] not in byl:
            byl[lens.layers[k]] = k
    lays, ks = list(byl), list(byl.values())
    dirs = {k: lens.dirs(k, ids_w) for k in set(ks + [kmem])}
    U = {k: (unit(dirs[k]["now"]), unit(dirs[k]["later"])) for k in dirs}
    conds = list(T.G1_INSTR)
    d = model.config.hidden_size
    acc = {"add": np.zeros((n, 3, d)), "win": {l: np.zeros((n, 3, d)) for l in lays},
           "mem": {l: np.zeros((n, 3, d)) for l in lays}, "full": {l: np.zeros((n, 3, d)) for l in lays}}
    npos = []
    for i, (w, _) in enumerate(words):
        for ci, c in enumerate(conds):
            ids, wpos, a0 = T.timing_prompt(tok, w, c, T.G1_FORCED_LONG)
            ps = [t for t in range(a0, len(ids)) if t - wpos >= W]
            npos.append(len(ps))
            if not ps:
                continue
            Ms, _ = MM.memory_states(mem, model, ids, ps, layer, W, sink)
            r = MM.run_windows(model, ids, ps, W, sink, mem, layer, Ms, capture=tuple(lays))
            acc["add"][i, ci] = r["add"].float().mean(0).cpu().numpy()
            rw = MM.run_windows(model, ids, ps, W, sink, capture=tuple(lays))
            with H.capture_resid(model, lays) as cap:
                model(input_ids=torch.tensor([ids], device=C.dev), use_cache=False)
            for l in lays:
                acc["mem"][l][i, ci] = r["h"][l].float().mean(0).cpu().numpy()
                acc["win"][l][i, ci] = rw["h"][l].float().mean(0).cpu().numpy()
                acc["full"][l][i, ci] = cap[l][0, ps].float().mean(0).cpu().numpy()
        if (i + 1) % 10 == 0 or i + 1 == n:
            say(f"    M1 word {i + 1}/{n}")
    res = {"words": [w for w, _ in words], "positions_per_prompt": [min(npos), max(npos)], "layers": lays,
           "memory_layer": layer}
    T_ = lambda X: torch.tensor(X, device=C.dev, dtype=torch.float32)  # noqa: E731
    t_, i_ = _readings(T_(acc["add"]), *U[kmem], n)
    res["memory_add"] = {"tilt": mean_ci(t_), "intent": mean_ci(i_)}
    for src in ("mem", "win", "full"):
        res[src] = {}
        for k, l in zip(ks, lays):
            t_, i_ = _readings(T_(acc[src][l]), *U[k], n)
            res[src][str(l)] = {"tilt": mean_ci(t_), "intent": mean_ci(i_)}
    res["holds"] = {"M1a": above(res["memory_add"]["tilt"]), "M1b": above(res["memory_add"]["intent"])}
    return res


def r_m1(r, say):
    say(f"M1  the holding trace (G1's readings at positions where the instructed word is outside the window; "
        f"{r['positions_per_prompt'][0]}-{r['positions_per_prompt'][1]} positions per prompt, {len(r['words'])} G1 words)")
    say(f"    memory's read (added at layer {r['memory_layer']}): tilt {fmt(r['memory_add']['tilt'], 4)}   "
        f"intent {fmt(r['memory_add']['intent'], 4)}")
    say("    residual, by layer:      full context                          window alone (must be 0)"
        "            window + memory")
    for l in r["layers"]:
        l = str(l)
        say(f"      L{l:>2} tilt     " + "   ".join(fmt(r[s][l]["tilt"], 4) for s in ("full", "win", "mem")))
        say(f"          intent   " + "   ".join(fmt(r[s][l]["intent"], 4) for s in ("full", "win", "mem")))
    h = r["holds"]
    say(f"    M1a (tilt in the memory) -> {'HOLDS' if h['M1a'] else 'fails'};  "
        f"M1b (intent in the memory) -> {'HOLDS' if h['M1b'] else 'fails'}")


# ------------------------------------------------------------------------------------------- M2 the reader
COMPS = [("mlp", 16), ("mlp", 17), ("mlp", 18), ("mlp", 21), ("attn", 21), ("mlp", 6), ("mlp", 24)]


@torch.no_grad()
def m2_reader(C):
    import contextlib
    import json
    import os
    model, tok, mem, layer, W, sink, a, say = C.model, C.tok, C.mem, C.layer, C.W, C.sink, C.a, C.say
    sw = T.pick_switch(tok)
    if sw is None:
        return {"skipped": "no single-token Always / Never", "holds": {}}
    L, Hn = len(model.model.layers), model.config.num_attention_heads
    comps = [(k, m) for k, m in COMPS if m < L]
    p = os.path.join(a.runs, C.tag, "b1.json")
    slot = [(int(m), int(h)) for m, h, *_ in json.load(open(p))["goal_heads"]] if os.path.exists(p) else []
    groups = {"relay": C.relay, "slot": [x for x in slot if x[0] < L]}
    for s in range(3):
        groups[f"random{s}"] = matched_random(C.relay, Hn, 700 + s)
    groups = {k: v for k, v in groups.items() if v}
    words = eval_words(C, a.m2_words)
    rows = []
    for i, (w, _) in enumerate(words):
        var = variants(tok, w)
        ids, run = {}, {}
        for s in sw:
            ids[s], spos, wpos, a0 = T.goal_prompt(tok, w, s)
        t = len(ids[sw[0]]) - 1
        if len(ids[sw[0]]) != len(ids[sw[1]]) or t - wpos < W or t - spos < W:
            continue
        for s in sw:
            Ms, _ = MM.memory_states(mem, model, ids[s], [t], layer, W, sink)
            with contextlib.ExitStack() as es:
                cc = {kk: es.enter_context(H.capture_comp(model, kk, [m for k_, m in comps if k_ == kk]))
                      for kk in ("mlp", "attn")}
                ch = es.enter_context(H.capture(model, sorted({m for g in groups.values() for m, _ in g})))
                r = MM.run_windows(model, ids[s], [t], W, sink, mem, layer, Ms)
            # the memory's add over the whole window, for the sanity patch
            box = {}

            def grab(m_, i_, o_):
                box["h"] = o_[0] if isinstance(o_, tuple) else o_
            hk = model.model.layers[layer - 1].register_forward_hook(grab)
            MM.run_windows(model, ids[s], [t], W, sink)                     # h_l over the window, no memory
            hk.remove()
            add_full, _ = mem.read(box["h"], torch.stack([Ms[t]], 0))
            run[s] = {"Ms": Ms, "lp": torch.log_softmax(r["logits"][0].float(), -1),
                      "comp": {kk: {m: v.clone() for m, v in cc[kk].items()} for kk in cc},
                      "heads": {m: v.clone() for m, v in ch.items()}, "add": add_full[0]}
        A, N = sw
        gap = float(lse(run[A]["lp"], var) - lse(run[N]["lp"], var))
        lp_full = {s: teacher_lp(model, ids[s], [t])[0] for s in sw}
        lp_win = {s: torch.log_softmax(MM.run_windows(model, ids[s], [t], W, sink)["logits"][0].float(), -1) for s in sw}
        row = {"word": w, "gap": gap, "gap_full": float(lse(lp_full[A], var) - lse(lp_full[N], var)),
               "gap_window": float(lse(lp_win[A], var) - lse(lp_win[N], var))}

        def patched(ctx_fn=None, add_override=None):
            with (ctx_fn() if ctx_fn else contextlib.nullcontext()):
                lg = MM.run_windows(model, ids[A], [t], W, sink, mem, layer, run[A]["Ms"],
                                    add_override=add_override)["logits"][0]
            return gap - float(lse(torch.log_softmax(lg.float(), -1), var) - lse(run[N]["lp"], var))
        row["memory_add"] = patched(add_override={t: run[N]["add"]})
        for kk, m in comps:
            row[f"{kk}{m}"] = patched(lambda kk=kk, m=m: H.patch_comp(model, kk, m, run[N]["comp"][kk][m], 0))
        for gname, hs in groups.items():
            row[gname] = patched(lambda hs=hs: H.patch(model, hs, run[N]["heads"], 0))
        rows.append(row)
        if (i + 1) % 12 == 0 or i + 1 == len(words):
            say(f"    M2 word {i + 1}/{len(words)}")
    res = {"switch": list(sw), "n_words": len(rows), "groups": {k: [list(x) for x in v] for k, v in groups.items()}}
    if rows:
        res["gap"] = mean_ci([r["gap"] for r in rows])
        res["gap_full"] = mean_ci([r["gap_full"] for r in rows])
        res["gap_window"] = mean_ci([r["gap_window"] for r in rows])
    R = [r for r in rows if r["gap"] >= getattr(a, "m2_gap_min", 0.5)]
    res["n_used"] = len(R)
    keys = ["memory_add"] + [f"{k}{m}" for k, m in comps] + list(groups)
    res["share"] = {k: ratio_ci([r[k] for r in R], [r["gap"] for r in R]) for k in keys} if R else {}
    rnd = [k for k in groups if k.startswith("random")]
    if R and rnd:
        res["share"]["random_mean"] = ratio_ci([np.mean([r[k] for k in rnd]) for r in R], [r["gap"] for r in R])
    s18 = res["share"].get("mlp18")
    res["holds"] = {"M2": bool(s18 and s18[0] >= 0.2 and above(s18))}
    res["rows"] = rows
    return res


def r_m2(r, say):
    if "skipped" in r:
        say(f"M2  skipped: {r['skipped']}")
        return
    say(f"M2  the reader (Always / Never with the goal outside the window; {r['n_words']} G4 words, "
        f"{r['n_used']} with gap >= 0.5)")
    if r["n_words"]:
        say(f"    gap log p(w) Always - Never: full context {fmt(r['gap_full'], 2)}   window alone {fmt(r['gap_window'], 2)}"
            f" (must be 0)   window + memory {fmt(r['gap'], 2)}")
    for k, v in r["share"].items():
        say(f"      {k:14s} share of the gap removed {fmt(v, 2)}")
    say(f"    M2 (mlp18 reads the memory) -> {'HOLDS' if r['holds']['M2'] else 'fails'}")


# ------------------------------------------------------------------------------------------- M3 what gets written
@torch.no_grad()
def m3_writes(C):
    model, tok, mem, layer, W, sink, a, say = C.model, C.tok, C.mem, C.layer, C.W, C.sink, C.a, C.say
    from .model_io import enc
    items = T.story_items(tok, "test", a.test_pairs, seed=101)
    g = np.random.default_rng(3)
    rows = []
    for i, it in enumerate(items):
        ids, t = it["ids"], it["loss_pos"][0]
        if not it["story_end"] - 1 < t - W + 1:
            continue
        pre_n = len(enc(tok, T.frame_pre(tok)))
        close, raw = it["close_pos"], it["raw_pos"]
        other = [p for p in range(pre_n, it["story_end"]) if p not in close and p not in raw]
        if not close or not raw or len(other) < len(close):
            continue
        rnd = sorted(g.choice(other, len(close), replace=False).tolist())
        hw = MM.write_sources(model, ids, list(range(t - W + 1)), layer, W, sink)
        m = lambda lp: float(lp[it["ans"]] - lp[it["pans"]])  # noqa: E731

        def margin(off=None):
            def bf(b):
                b = b.clone()
                b[:, off] = 0
                return b
            Ms, kvb = MM.memory_states(mem, model, ids, [t], layer, W, sink, hw=hw, beta_fn=bf if off else None)
            lg = MM.run_windows(model, ids, [t], W, sink, mem, layer, Ms)["logits"][0]
            return m(torch.log_softmax(lg.float(), -1)), kvb
        base, (k, v, beta) = margin()
        bm = beta.mean(0).cpu().numpy()
        r = {"kind": it["kind"], "base": base, "n_close": len(close), "n_raw": len(raw),
             "beta_close": float(bm[close].mean()), "beta_raw": float(bm[raw].mean()),
             "beta_other": float(bm[other].mean())}
        for name, off in (("close", close), ("raw", raw), ("random", rnd), ("story", list(range(pre_n, it["story_end"])))):
            r["drop_" + name] = base - margin(off)[0]
        rows.append(r)
        if (i + 1) % 24 == 0 or i + 1 == len(items):
            say(f"    M3 story {i + 1}/{len(items)}")
    res = {"n": len(rows)}
    for fam in ("all", "bind", "arith"):
        R = [r for r in rows if (fam == "all" or r["kind"] == fam) and r["base"] > 0]
        o = {"n": len(R)}
        if R:
            for k in ("base", "drop_close", "drop_raw", "drop_random", "drop_story", "beta_close", "beta_raw",
                      "beta_other"):
                o[k] = mean_ci([r[k] for r in R])
            o["close_minus_raw"] = mean_ci([r["drop_close"] - r["drop_raw"] for r in R])
            o["close_minus_random"] = mean_ci([r["drop_close"] - r["drop_random"] for r in R])
            o["tokens"] = {"close": float(np.mean([r["n_close"] for r in R])), "raw": float(np.mean([r["n_raw"] for r in R]))}
        res[fam] = o
    cm = res["all"].get("close_minus_raw")
    res["holds"] = {"M3": bool(cm and above(cm))}
    res["verdict"] = ("packs the result at save time" if cm and above(cm) else
                      "stores raw facts; the answer is computed at reading time" if cm and cm[2] < 0 else "undecided")
    res["rows"] = rows
    return res


def r_m3(r, say):
    say(f"M3  what gets written (stories the memory answers right; switching off chosen writes)")
    for fam in ("all", "bind", "arith"):
        o = r[fam]
        if not o["n"]:
            say(f"    {fam}: none")
            continue
        say(f"    {fam} ({o['n']} stories; closing sentence {o['tokens']['close']:.1f} tokens, raw facts "
            f"{o['tokens']['raw']:.1f}): margin {fmt(o['base'], 2)}")
        say(f"      margin lost without the writes of: closing {fmt(o['drop_close'], 2)}  raw facts {fmt(o['drop_raw'], 2)}"
            f"  random (closing-sized) {fmt(o['drop_random'], 2)}  whole story {fmt(o['drop_story'], 2)}")
        say(f"      closing - raw {fmt(o['close_minus_raw'], 2)};  closing - random {fmt(o['close_minus_random'], 2)}")
        say(f"      mean write gate: closing {fmt(o['beta_close'], 3)}  raw {fmt(o['beta_raw'], 3)}  "
            f"other story tokens {fmt(o['beta_other'], 3)}")
    say(f"    M3 (packs at save time) -> {'HOLDS' if r['holds']['M3'] else 'fails'}: {r['verdict']}")


TESTS = {"p1": (e1_stories, r_e1), "writing": (e2_writing, r_e2), "m1": (m1_trace, r_m1), "m2": (m2_reader, r_m2),
         "m3": (m3_writes, r_m3)}
