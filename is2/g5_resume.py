"""G5. The interrupted thought. Can a saved internal state let the model resume an unfinished computation after
the story itself is gone and something else has filled the workspace?

Two families of stories, each ending with an instruction to hold the unfinished part in mind:
    bind   "Anna put the key in the red box and the coin in the blue box. Keep in mind where the key is."
           question later: " Where is the key? It is in the"                          -> red
    arith  "Ben had 5 apples. Then he got 3 more and gave 2 away. Keep in mind how many apples Ben has now."
           question later: " How many apples does Ben have now? The answer is"          -> 6
Every story has a partner with a different answer (colours swapped; other numbers): the "wrong save file".

Layouts (plain text):
    full    story + distractor + " Back to the earlier question." + question   (everything in context: the ceiling)
    lost    distractor + SLOT + " Back to the earlier question." + question   (the story is gone: the floor)
    save    the lost layout, with the SLOT's residual at one depth written from the story's last position
            ("the save file"), saved when the story alone was read:
              full    the whole residual vector (d numbers)
              jspace  only its component in the span of its own top-25 J-lens readout words (25 numbers)
              later   only its component in the span of those words' later-directions
              rand25  only its component in the span of 25 random readout words (control for "any 25-d write")
            and the same full / jspace saves taken from the partner story.
margin = log p(correct answer) - log p(partner's answer) at the last position. Only stories the model answers
correctly in the full layout count. Depth 0.49 is primary, 0.33 is reported.
Credit: writing a hidden state into another prompt's position is Patchscopes (Ghandeharioun et al. 2024).
"""
import numpy as np
import torch

from . import hooks as H
from .model_io import enc, single_token
from .stats import mean_ci, ratio_ci, fmt, above
from .words import g5_items, DISTRACTORS, split_answer

BACK = " Back to the earlier question."
SLOTS = [" ...", " so", " and", " the"]
TOPN = 25

PREDICTIONS = """G5 (written Dec 9 2026, before any run). Depth 0.49; both story families pooled; bootstrap over stories.
  G5a  A save file works: the full saved state recovers at least 25% of the gap between the floor (lost) and the
       ceiling (full context), AND it beats the partner's full save (margin difference, interval above 0).
  G5b  The J-space is enough: the jspace save (25 numbers) recovers at least half of what the full save recovers
       (point estimate) AND beats the partner's jspace save (interval above 0).
  Descriptive: later-only and rand25 saves, depth 0.33, each family separately."""


@torch.no_grad()
def run(C):
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    RO = C.readout
    slot = next((s for s in SLOTS if single_token(tok, s) is not None), None)
    if slot is None:
        return {"skipped": "no single-token slot", "holds": {}}
    items = g5_items(n_bind=a.g5_items, n_arith=a.g5_items)
    depths = [C.READ_K, C.STEER_K]
    layers = [C.lens.layers[k] for k in depths]
    back = enc(tok, BACK)
    say(f"  G5: {len(items)} stories, save layers {layers}, slot {slot!r}")
    for it in items:
        lead, ans = split_answer(tok, it["answer"])
        it["S"] = enc(tok, it["story"])
        it["Q"] = enc(tok, it["question"]) + lead
        it["ans"] = ans
    for it in items:
        it["pans"] = items[it["partner"]]["ans"]
    saved = []
    for it in items:
        X = torch.tensor([it["S"]], device=dev)
        with H.capture_resid(model, layers) as c:
            model(input_ids=X, use_cache=False)
        saved.append({l: c[l][0, -1].clone() for l in layers})
    g = torch.Generator().manual_seed(5)
    rows = []
    for i, it in enumerate(items):
        D = DISTRACTORS[i % len(DISTRACTORS)]
        full = it["S"] + enc(tok, " " + D) + back + it["Q"]
        lost = enc(tok, D) + enc(tok, slot) + back + it["Q"]
        spos = len(enc(tok, D))

        def margin(ids, edit=None):
            X = torch.tensor([ids], device=dev)
            if edit is None:
                lp = H.logprobs(model, X, [X.shape[1] - 1])[0, 0]
            else:
                with H.edit_resid(model, edit[0], spos, edit[1]):
                    lp = H.logprobs(model, X, [X.shape[1] - 1])[0, 0]
            return float(lp[it["ans"]] - lp[it["pans"]])

        r = {"kind": it["kind"], "full": margin(full), "lost": margin(lost)}
        for k, l in zip(depths, layers):
            hs, hp = saved[i][l], saved[it["partner"]][l]

            def span(h, kind):
                if kind == "rand25":
                    idx = torch.randperm(len(RO.ids), generator=g)[:TOPN]
                else:
                    idx, _ = RO.top(k, h, TOPN)
                if kind == "later":
                    V = C.lens.dirs(k, [RO.ids[x] for x in idx.tolist()])["later"]
                else:
                    V = RO.V[k][idx.to(RO.V[k].device)].float()
                Qb, _ = torch.linalg.qr(V.T)
                return Qb

            def write_comp(h_src, Qb):
                return lambda h, _k: h + ((h_src[None] - h) @ Qb) @ Qb.T

            r[f"save_full@{k}"] = margin(lost, (l, lambda h, _k, s=hs: s[None].expand_as(h)))
            r[f"wrong_full@{k}"] = margin(lost, (l, lambda h, _k, s=hp: s[None].expand_as(h)))
            for kind in ("jspace", "later", "rand25"):
                r[f"save_{kind}@{k}"] = margin(lost, (l, write_comp(hs, span(hs, kind))))
            r[f"wrong_jspace@{k}"] = margin(lost, (l, write_comp(hp, span(hp, "jspace"))))
        rows.append(r)
        if (i + 1) % 16 == 0 or i + 1 == len(items):
            say(f"    G5 story {i + 1}/{len(items)}")
    res = {"slot": slot, "n_items": len(rows), "save_layers": layers, "depth_index": depths}
    for fam in ("all", "bind", "arith"):
        R = [r for r in rows if (fam == "all" or r["kind"] == fam) and r["full"] > 0]
        out = {"n_correct_in_full": len(R),
               "n_total": len([r for r in rows if fam == "all" or r["kind"] == fam])}
        if R:
            gap = np.array([r["full"] - r["lost"] for r in R])
            out["full"] = mean_ci([r["full"] for r in R])
            out["lost"] = mean_ci([r["lost"] for r in R])
            for k in depths:
                rf = np.array([r[f"save_full@{k}"] - r["lost"] for r in R])
                for kind in ("full", "jspace", "later", "rand25"):
                    rc = np.array([r[f"save_{kind}@{k}"] - r["lost"] for r in R])
                    out[f"recovered[{kind}@{k}]"] = ratio_ci(rc, gap)
                    out[f"of_full_save[{kind}@{k}]"] = ratio_ci(rc, rf) if kind != "full" else [1.0, 1.0, 1.0]
                for kind in ("full", "jspace"):
                    out[f"beats_partner[{kind}@{k}]"] = mean_ci([r[f"save_{kind}@{k}"] - r[f"wrong_{kind}@{k}"]
                                                                 for r in R])
        res[fam] = out
    a5 = res["all"]
    k0 = C.READ_K
    if a5.get("n_correct_in_full", 0):
        res["holds"] = {
            "G5a": bool(a5[f"recovered[full@{k0}]"][0] >= 0.25 and above(a5[f"beats_partner[full@{k0}]"])),
            "G5b": bool(a5[f"of_full_save[jspace@{k0}]"][0] >= 0.5 and above(a5[f"beats_partner[jspace@{k0}]"])),
        }
    else:
        res["holds"] = {"G5a": False, "G5b": False}
    res["rows"] = rows
    return res


def report(r, say):
    if "skipped" in r:
        say(f"G5  skipped: {r['skipped']}")
        return
    say(f"G5  the interrupted thought ({r['n_items']} stories; slot {r['slot']!r}; save layers {r['save_layers']})")
    k0, k1 = r["depth_index"]
    for fam in ("all", "bind", "arith"):
        o = r[fam]
        say(f"    {fam}: {o['n_correct_in_full']}/{o['n_total']} answered correctly with the story in context")
        if not o["n_correct_in_full"]:
            continue
        say(f"      margin (correct - partner answer): full context {fmt(o['full'], 2)}, story gone {fmt(o['lost'], 2)}")
        for k, lab in ((k0, "depth 0.49"), (k1, "depth 0.33")):
            say(f"      {lab}: share of the gap recovered / share of the full save's recovery / beats partner's save")
            for kind in ("full", "jspace", "later", "rand25"):
                bp = o.get(f"beats_partner[{kind}@{k}]")
                say(f"        {kind:7s} {fmt(o[f'recovered[{kind}@{k}]'], 2)}   {fmt(o[f'of_full_save[{kind}@{k}]'], 2)}"
                    + (f"   {fmt(bp, 2)}" if bp else ""))
    h = r["holds"]
    say(f"    G5a (a save file works) -> {'HOLDS' if h.get('G5a') else 'fails'};  "
        f"G5b (25 J-space numbers are enough) -> {'HOLDS' if h.get('G5b') else 'fails'}")
