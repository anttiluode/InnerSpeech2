"""1b-A. The digit check (Neon). In Gate 1, after 32 neutral pause ticks on the sums, the answer's first digit was in
the top-25 J-lens readout 54% of the time while 0% of answers were exact. Real latent arithmetic, or a generic
"a number comes now" prior that lights every digit?

Same prompts as Gate 1 (thought mode, sums). After k = 32 neutral ticks and after 32 soft_top10 ticks, read the top 25
at depth 0.49 at the last tick and ask, for every item: is the correct first digit in it, and what share of the
other nine digits are in it? Also the correct digit's rank among the ten digit tokens (by readout score).
"""
import numpy as np
import torch

from . import hooks as H
from .model_io import enc, parts, single_token
from .stats import mean_ci, fmt, above
from .words import split_answer
from .gate1_loop import think_frame, items_all, PAUSES

K = 32
TOPN = 25

PREDICTIONS = """1b-A digit check (written Dec 9 2026 after Gate 1). Arithmetic items; neutral ticks, k = 32.
  D1  The correct first digit is in the top 25 more often than the average other digit (paired difference, interval
      above 0). If not, Gate 1's 54% was a generic number prior.
  Descriptive: the same for soft_top10 ticks; the correct digit's rank among the ten digits (chance 5.5)."""


@torch.no_grad()
def run(C):
    model, tok, dev, say = C.model, C.tok, C.dev, C.say
    RO, kr = C.readout, C.READ_K
    lr = C.lens.layers[kr]
    E = parts(model)[2].weight
    pre, post, _ = think_frame(tok)
    pid = single_token(tok, next(s for s in PAUSES if single_token(tok, s) is not None))
    digits = [single_token(tok, str(d)) for d in range(10)]
    if any(x is None for x in digits):
        return {"skipped": "digits are not single tokens", "holds": {}}
    dpos = {}
    for d, t in enumerate(digits):
        if t in RO.ids:
            dpos[d] = RO.ids.index(t)
    items = [it for it in items_all() if it["task"] == "arithmetic"]
    say(f"  1b-A: {len(items)} sums, digits in the readout list: {len(dpos)} of 10")
    rows = []
    for it in items:
        P = enc(tok, pre) + enc(tok, it["q"]) + enc(tok, post)
        first = int(it["answer"].strip()[0])
        r = {}
        for cond in ("neutral", "soft_top10"):
            Pt = torch.tensor([P], device=dev)
            if cond == "neutral":
                ticks = [E[pid].float()] * K
            else:
                out = model(input_ids=Pt, use_cache=True)
                past, lg = out.past_key_values, out.logits[0, -1].float()
                ticks = []
                for _ in range(K):
                    p = torch.softmax(lg, -1)
                    v, i = torch.topk(p, 10)
                    e = (v / v.sum()) @ E[i].float()
                    ticks.append(e)
                    out = model(inputs_embeds=e.to(E.dtype)[None, None], past_key_values=past, use_cache=True)
                    past, lg = out.past_key_values, out.logits[0, -1].float()
            X = torch.cat([E[Pt[0]].float(), torch.stack(ticks)])[None].to(E.dtype)
            with H.capture_resid(model, [lr]) as c:
                model(inputs_embeds=X, use_cache=False)
            h = c[lr][0, -1]
            top, _ = RO.top(kr, h, TOPN)
            top = set(top.tolist())
            s = RO.scores(kr, h)
            dsc = {d: float(s[j]) for d, j in dpos.items()}
            inn = {d: (j in top) for d, j in dpos.items()}
            others = [inn[d] for d in dpos if d != first]
            rank = 1 + sum(dsc[d] > dsc[first] for d in dsc if d != first) if first in dsc else None
            r[cond] = {"correct_in": bool(inn.get(first, False)), "others_in": float(np.mean(others)) if others else 0.0,
                       "rank": rank}
        rows.append(r)
    res = {"n": len(rows), "k": K}
    for cond in ("neutral", "soft_top10"):
        ci = [r[cond]["correct_in"] for r in rows]
        oi = [r[cond]["others_in"] for r in rows]
        rk = [r[cond]["rank"] for r in rows if r[cond]["rank"] is not None]
        res[cond] = {"correct_in": float(np.mean(ci)), "other_in": float(np.mean(oi)),
                     "difference": mean_ci(np.array(ci, float) - np.array(oi)), "mean_rank": float(np.mean(rk)) if rk else None}
    res["holds"] = {"D1": above(res["neutral"]["difference"])}
    return res


def report(r, say):
    if "skipped" in r:
        say(f"1b-A  skipped: {r['skipped']}")
        return
    say(f"1b-A  the digit check ({r['n']} sums, after {r['k']} ticks, top 25 at depth 0.49)")
    for cond in ("neutral", "soft_top10"):
        v = r[cond]
        say(f"    {cond:10s} correct first digit in the top 25: {v['correct_in']:.0%}; an average other digit: "
            f"{v['other_in']:.0%}; difference {fmt(v['difference'], 2)}; correct digit's mean rank among the ten "
            f"{v['mean_rank']:.1f} (chance 5.5)" if v["mean_rank"] is not None else "")
    say(f"    D1 -> {'HOLDS: the correct digit stands out' if r['holds']['D1'] else 'fails: a generic number prior'}")
