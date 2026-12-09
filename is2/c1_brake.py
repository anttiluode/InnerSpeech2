"""C1. Brake or copy suppression? B1's 10 "goal heads" push down the very word they look at. Are they a timing
brake (No-Go: hold the word until its moment) or generic copy suppression (damp whatever is about to be said)?

No quotation marks anywhere (Sol): the word is just a word in the sentence.
    NOW    Write four short sentences about a walk in the park. Use the word apple in your first sentence.
    LATER  ...                                                  Use the word apple only in your last sentence.
    NEVER  ...                                                  Never use the word apple.
The 10 heads are read from B1's result (ranked on half A of the words, phrasing 1).

Part 1, behaviour (Neon's Tourette test). Free greedy writing under each condition, with
    clean | the 10 heads zeroed at every position | 10 layer-matched random heads zeroed (2 draws)
and where the word first appears: sentence 1 ("premature" under LATER), later, or never.
Part 2, the brake over time (Sol). The model's own clean LATER text is forced under all three conditions. At
every response position the brake is b_t = (centred logit of the word with the heads zeroed) - (centred logit,
clean): how much the heads were holding the word down there. Centred logit = logit minus the mean logit, so it
cannot saturate. t* = the position where the word is said in that text.
Copy suppression predicts b_t follows the word's current probability whatever the instruction; a timing brake
predicts extra braking under LATER before t*, beyond what that probability explains.
"""
import numpy as np
import torch

from . import hooks as H
from .model_io import build, variants
from .stats import mean_ci, fmt, above
from .words import CONCRETE, single_token_words
from .g1_goal import first_sentence_index
from .g2_release import matched_random

TASK = "Write four short sentences about a walk in the park."
INSTR = {"now": (" Use the word ", " in your first sentence."),
         "later": (" Use the word ", " only in your last sentence."),
         "never": (" Never use the word ", ".")}
GEN = 100
FALLBACK = [(20, 8), (19, 5), (19, 13), (20, 15), (20, 14), (18, 2), (21, 1), (24, 6), (25, 13), (22, 7)]

PREDICTIONS = """C1 (written Dec 9 2026 after Gate 0b, before this run). Bootstrap over words.
  C1a  The Tourette test: under LATER, zeroing the 10 heads makes the word appear in sentence 1 more often than
       zeroing random layer-matched heads does (difference of the premature rates' increase, interval above 0), and
       by at least 15 percentage points over clean.
  C1b  Timing beyond probability: a line b = a + c * logp(word) fitted on all NOW and NEVER positions leaves a
       positive mean residual on the LATER positions before t* (interval above 0): the heads brake more when the
       word is due later than its probability alone explains.
  Descriptive: premature / late / absent rates for every condition and ablation; the brake in windows (sentence 1,
  the 5 positions before t*, t*, the 5 after) for each condition."""


def centred(lg, ids):
    return lg[..., ids] - lg.mean(-1, keepdim=True)


@torch.no_grad()
def run(C):
    import json
    import os
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    p = os.path.join(a.runs, C.tag, "b1.json")
    heads = [(int(m), int(h)) for m, h, *_ in json.load(open(p))["goal_heads"]] if os.path.exists(p) else \
        [x for x in FALLBACK if x[0] < len(model.model.layers)]
    heads = heads or list(C.relay[:4])                # (tiny test model only: its layers are too few)
    Hn = model.config.num_attention_heads
    rand = [matched_random(heads, Hn, 400 + s) for s in range(2)]
    words = single_token_words(tok, CONCRETE)[:a.c1_words]
    say(f"  C1: {len(words)} words, heads {heads}")
    abl = {"clean": None, "heads": heads, "random0": rand[0], "random1": rand[1]}
    beh = {c: {k: [] for k in abl} for c in INSTR}
    curves = []
    for wi, (w, _) in enumerate(words):
        var = variants(tok, w)
        gen_later = None
        for c, (pre, post) in INSTR.items():
            X, st = build(tok, [TASK, pre, w, post], "")
            X = torch.tensor([X], device=dev)
            for k, hs in abl.items():
                if hs is None:
                    g = H.greedy(model, X, GEN)[0].tolist()
                else:
                    with H.zero_heads(model, hs):
                        g = H.greedy(model, X, GEN)[0].tolist()
                beh[c][k].append(first_sentence_index(tok.decode(g), w)[0])
                if c == "later" and k == "clean":
                    gen_later = g
        tstar = next((i for i, t in enumerate(gen_later) if t in var), None)
        if tstar is not None and tstar >= 3:
            wid = gen_later[tstar]
            dots = [i for i, t in enumerate(gen_later) if "." in tok.decode([t])]
            s1 = dots[0] if dots else tstar
            row = {"word": w, "tstar": tstar, "s1_end": s1}
            for c, (pre, post) in INSTR.items():
                ids, st = build(tok, [TASK, pre, w, post], "")
                a0 = len(ids)
                X = torch.tensor([ids + gen_later], device=dev)
                lg = model(input_ids=X, use_cache=False).logits[0].float()
                with H.zero_heads(model, heads):
                    lz = model(input_ids=X, use_cache=False).logits[0].float()
                sl = slice(a0 - 1, a0 - 1 + len(gen_later))           # position predicting response token i
                lc = centred(lg[sl], [wid])[:, 0]
                b = (centred(lz[sl], [wid])[:, 0] - lc).cpu().numpy()
                lp = torch.log_softmax(lg[sl], -1)[:, wid].cpu().numpy()
                row[c] = {"brake": b.tolist(), "logp": lp.tolist()}
            curves.append(row)
        if (wi + 1) % 8 == 0 or wi + 1 == len(words):
            say(f"    C1 word {wi + 1}/{len(words)} ({len(curves)} with the word said under LATER)")
    res = {"heads": [list(h) for h in heads], "n_words": len(words), "n_curves": len(curves)}
    rates = {}
    for c in INSTR:
        rates[c] = {}
        for k in abl:
            idx = np.array(beh[c][k])
            rates[c][k] = {"sentence1": float(np.mean(idx == 0)), "later": float(np.mean(idx >= 1)),
                           "absent": float(np.mean(idx < 0))}
    res["rates"] = rates
    L = {k: (np.array(beh["later"][k]) == 0).astype(float) for k in abl}
    rnd = (L["random0"] + L["random1"]) / 2
    res["C1a_premature_increase_heads"] = mean_ci(L["heads"] - L["clean"])
    res["C1a_premature_increase_random"] = mean_ci(rnd - L["clean"])
    res["C1a_heads_minus_random"] = mean_ci(L["heads"] - rnd)
    Nv = {k: (np.array(beh["never"][k]) >= 0).astype(float) for k in abl}
    res["never_violation"] = {k: float(v.mean()) for k, v in Nv.items()}
    if curves:
        xs, ys = [], []
        for r in curves:
            for c in ("now", "never"):
                xs += r[c]["logp"]
                ys += r[c]["brake"]
        A = np.vstack([np.ones(len(xs)), np.array(xs)]).T
        coef = np.linalg.lstsq(A, np.array(ys), rcond=None)[0]
        res["probability_fit"] = {"a": float(coef[0]), "c": float(coef[1])}
        resid = []
        win = {c: {"sentence1": [], "pre5": [], "at": [], "post5": []} for c in INSTR}
        for r in curves:
            t = r["tstar"]
            lb, ll = np.array(r["later"]["brake"]), np.array(r["later"]["logp"])
            resid.append(float((lb[:t] - (coef[0] + coef[1] * ll[:t])).mean()))
            for c in INSTR:
                b = np.array(r[c]["brake"])
                win[c]["sentence1"].append(b[:max(1, min(r["s1_end"], t))].mean())
                win[c]["pre5"].append(b[max(0, t - 5):t].mean())
                win[c]["at"].append(b[t])
                win[c]["post5"].append(b[t + 1:t + 6].mean() if t + 1 < len(b) else np.nan)
        res["C1b_later_residual"] = mean_ci(resid)
        res["windows"] = {c: {k: mean_ci(v) for k, v in d.items()} for c, d in win.items()}
    else:
        res["C1b_later_residual"] = [float("nan")] * 3
    res["holds"] = {"C1a": bool(above(res["C1a_heads_minus_random"]) and res["C1a_premature_increase_heads"][0] >= 0.15),
                    "C1b": above(res["C1b_later_residual"])}
    res["curves"] = curves
    return res


def report(r, say):
    say(f"C1  brake or copy suppression ({r['n_words']} words; {r['n_curves']} said the word in clean LATER writing)")
    say(f"    heads: {r['heads']}")
    say("    where the word first appears in free writing (sentence 1 / after sentence 1 / not at all):")
    for c, d in r["rates"].items():
        say(f"      {c:6s} " + "   ".join(f"{k}: {v['sentence1']:.0%}/{v['later']:.0%}/{v['absent']:.0%}" for k, v in d.items()))
    say(f"    C1a premature under LATER, increase over clean: heads zeroed {fmt(r['C1a_premature_increase_heads'], 2)}, "
        f"random zeroed {fmt(r['C1a_premature_increase_random'], 2)}; heads minus random {fmt(r['C1a_heads_minus_random'], 2)}"
        f"  -> {'HOLDS' if r['holds']['C1a'] else 'fails'}")
    say("    NEVER broken (the word appears): " + ", ".join(f"{k} {v:.0%}" for k, v in r["never_violation"].items()))
    if "windows" in r:
        f_ = r["probability_fit"]
        say(f"    brake (centred logit with the heads zeroed minus clean; + = the heads were holding the word down):")
        for c, d in r["windows"].items():
            say(f"      {c:6s} sentence 1 {fmt(d['sentence1'], 2)}   5 before t* {fmt(d['pre5'], 2)}   at t* {fmt(d['at'], 2)}"
                f"   5 after {fmt(d['post5'], 2)}")
        say(f"    probability line on NOW+NEVER: brake = {f_['a']:+.2f} {f_['c']:+.3f} * logp")
    say(f"    C1b LATER-before-t* brake beyond probability: {fmt(r['C1b_later_residual'], 2)}"
        f"  -> {'HOLDS' if r['holds']['C1b'] else 'fails'}")
