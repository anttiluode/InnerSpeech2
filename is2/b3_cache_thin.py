"""B3. The save file is the cache: how much of it is needed? G5 showed that one saved vector restores nothing,
while the story in context answers 88 of 96. B3 starts from the working case and removes story positions from the
cache until the squirrel wins.

The story is read in full (its cache is built normally); then the distractor, " Back to the earlier question." and
the question are read with only some story positions still visible (the others masked from every later token).
The first story position is always kept (it is the attention sink of a text with no start token). k more positions
are kept, chosen by:
    attn_end    attention they received from the story's last position (the "keep in mind" moment), all layers and
                heads summed: chosen when the story ends, without knowing the question
    jspace      how much their J-lens readout (top 25 words, depth 0.49) overlaps with the story's last position's:
                positions that carry what is being held in mind; also chosen without the question
    recency     the last k positions
    random      3 random draws, averaged
    oracle      attention they receive from the question's last position in the full run (knows the question: a
                ceiling for any selection, not a save rule)
k in 0, 1, 2, 4, 8, 16 and "all". margin = log p(correct) - log p(partner's answer); recovery at k =
(margin_k - margin_0) / (margin_all - margin_0), on stories answered correctly with everything kept.
"""
import numpy as np
import torch

from . import hooks as H
from .model_io import enc, set_attn
from .stats import mean_ci, ratio_ci, fmt, above
from .words import g5_items, DISTRACTORS, split_answer
from .g5_resume import BACK

KS = [0, 1, 2, 4, 8, 16]
TOPN = 25
METHODS = ["attn_end", "jspace", "recency", "random", "oracle"]

PREDICTIONS = """B3 (written Dec 9 2026 after Gate 0, before this run). Both story families pooled; bootstrap over stories.
  B3a  A small save file exists: keeping 8 story positions chosen by attention at the end of the story (attn_end)
       recovers at least half of the margin (point estimate) with an interval above 0.
  B3b  J-space knows what matters: at k = 4, jspace selection beats random selection (margin difference, interval
       above 0).
  Descriptive: every method's recovery curve, the smallest k that reaches 50% and 80%, each family separately."""


@torch.no_grad()
def run(C):
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    RO, kr = C.readout, C.READ_K
    lr = C.lens.layers[kr]
    items = g5_items(n_bind=a.g5_items, n_arith=a.g5_items)
    back = enc(tok, BACK)
    for it in items:
        lead, ans = split_answer(tok, it["answer"])
        it["S"], it["Q"], it["ans"] = enc(tok, it["story"]), enc(tok, it["question"]) + lead, ans
    for it in items:
        it["pans"] = items[it["partner"]]["ans"]
    orig = getattr(model.config, "_attn_implementation", None) or "sdpa"
    say(f"  B3: {len(items)} stories")
    rows = []
    g = np.random.default_rng(3)
    for i, it in enumerate(items):
        S = it["S"]
        n = len(S)
        rest = enc(tok, " " + DISTRACTORS[i % len(DISTRACTORS)]) + back + it["Q"]
        set_attn(model, "eager")
        try:
            with H.capture_resid(model, [lr]) as c:
                o = model(input_ids=torch.tensor([S], device=dev), use_cache=False, output_attentions=True)
            att_end = sum(x[0, :, -1, :].float().sum(0) for x in o.attentions).cpu().numpy()     # (n,)
            of = model(input_ids=torch.tensor([S + rest], device=dev), use_cache=False, output_attentions=True)
            att_q = sum(x[0, :, -1, :n].float().sum(0) for x in of.attentions).cpu().numpy()
        finally:
            set_attn(model, orig)
        tops = [set(RO.top(kr, c[lr][0, t], TOPN)[0].tolist()) for t in range(n)]
        mx = RO.scores(kr, c[lr][0]).max(-1).values.cpu().numpy()
        js = np.array([len(tops[t] & tops[-1]) + 1e-3 * mx[t] / (abs(mx).max() + 1e-9) for t in range(n)])
        cand = list(range(1, n))
        order = {"attn_end": sorted(cand, key=lambda t: -att_end[t]),
                 "jspace": sorted(cand, key=lambda t: -js[t]),
                 "recency": sorted(cand, key=lambda t: -t),
                 "oracle": sorted(cand, key=lambda t: -att_q[t])}

        def margin(keep):
            km = [1 if (t == 0 or t in keep) else 0 for t in range(n)]
            lp = H.continue_after(model, S, rest, km)[0]
            return float(lp[it["ans"]] - lp[it["pans"]])

        r = {"kind": it["kind"], "n_story": n, "all": margin(set(range(n))), "k0": margin(set())}
        for k in KS[1:]:
            kk = min(k, n - 1)
            for m in ("attn_end", "jspace", "recency", "oracle"):
                r[f"{m}@{k}"] = margin(set(order[m][:kk]))
            r[f"random@{k}"] = float(np.mean([margin(set(g.choice(cand, kk, replace=False).tolist())) for _ in range(3)]))
        rows.append(r)
        if (i + 1) % 16 == 0 or i + 1 == len(items):
            say(f"    B3 story {i + 1}/{len(items)}")
    res = {"ks": KS, "n_items": len(rows)}
    for fam in ("all", "bind", "arith"):
        R = [r for r in rows if (fam == "all" or r["kind"] == fam) and r["all"] > 0]
        out = {"n_correct_all_kept": len(R), "n_total": len([r for r in rows if fam == "all" or r["kind"] == fam])}
        if R:
            gap = np.array([r["all"] - r["k0"] for r in R])
            out["margin_all"] = mean_ci([r["all"] for r in R])
            out["margin_k0"] = mean_ci([r["k0"] for r in R])
            out["mean_story_len"] = float(np.mean([r["n_story"] for r in R]))
            for m in METHODS:
                curve = []
                for k in KS[1:]:
                    curve.append(ratio_ci([r[f"{m}@{k}"] - r["k0"] for r in R], gap))
                out[m] = curve
                pts = [c[0] for c in curve]
                out[f"{m}_k50"] = next((k for k, p in zip(KS[1:], pts) if p >= 0.5), None)
                out[f"{m}_k80"] = next((k for k, p in zip(KS[1:], pts) if p >= 0.8), None)
            out["jspace_minus_random@4"] = mean_ci([r["jspace@4"] - r["random@4"] for r in R])
        res[fam] = out
    A = res["all"]
    if A.get("n_correct_all_kept"):
        a8 = A["attn_end"][KS[1:].index(8)]
        res["holds"] = {"B3a": bool(a8[0] >= 0.5 and a8[1] > 0), "B3b": above(A["jspace_minus_random@4"])}
    else:
        res["holds"] = {"B3a": False, "B3b": False}
    res["rows"] = rows
    return res


def report(r, say):
    say(f"B3  the save file is the cache ({r['n_items']} stories)")
    for fam in ("all", "bind", "arith"):
        o = r[fam]
        say(f"    {fam}: {o['n_correct_all_kept']}/{o['n_total']} correct with the whole cache kept")
        if not o["n_correct_all_kept"]:
            continue
        say(f"      margin: everything kept {fmt(o['margin_all'], 2)}, only the first position {fmt(o['margin_k0'], 2)}; "
            f"stories are {o['mean_story_len']:.0f} tokens")
        say("      share of the margin recovered, k = " + "  ".join(f"{k:>5d}" for k in r["ks"][1:]))
        for m in METHODS:
            say(f"        {m:9s}                " + "  ".join(f"{c[0]:+5.2f}" for c in o[m])
                + f"    50% at k={o[m + '_k50']}, 80% at k={o[m + '_k80']}")
        say(f"      jspace minus random at k=4 (margin, nats): {fmt(o['jspace_minus_random@4'], 2)}")
    h = r["holds"]
    say(f"    B3a (8 positions chosen at the end of the story are enough) -> {'HOLDS' if h['B3a'] else 'fails'};  "
        f"B3b (J-space beats random) -> {'HOLDS' if h['B3b'] else 'fails'}")
