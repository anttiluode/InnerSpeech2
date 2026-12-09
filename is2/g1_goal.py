"""G1. Goal -> timing. Does an instruction about WHEN to say a word move the model's own states (no push) toward
that word's later-direction, and into the preparatory subspace S?

Three instructions differ only in timing (the word is in all three):
    now    Write four short sentences about a walk in the park. Use the word "w" in your first sentence.
    later  ...                                                  Use the word "w" only in your last sentence.
    avoid  ...                                                  Do not use the word "w" anywhere.
The assistant's first words are forced to the same text in all three ("The morning air was cool and the path"),
which contains no test word, and the states are read at those forced positions, at the six workspace depths
(0.33-0.72). For a state h and a word direction, the reading is the cosine. "X-specific" = the reading on the
instructed word's own direction minus the mean reading on the other test words' directions, so changes that the
instruction makes for every word cancel.
"""
import re

import numpy as np
import torch

from . import hooks as H
from .lens import unit, project
from .model_io import build, variants, enc
from .stats import mean_ci, fmt, above
from .words import CONCRETE, single_token_words

TASK = "Write four short sentences about a walk in the park."
INSTR = {"now": (' Use the word "', '" in your first sentence.'),
         "later": (' Use the word "', '" only in your last sentence.'),
         "avoid": (' Do not use the word "', '" anywhere.')}
FORCED = "The morning air was cool and the path"
GEN = 90

PREDICTIONS = """G1 (written Dec 9 2026, before any run). Workspace depths 0.33-0.72 averaged; bootstrap over words.
  G1a  Timing tilt. X-specific (later-reading minus now-reading) is larger under "later" than under "now":
       mean > 0, 95% interval above 0.
  G1b  Intent, not presence. X-specific later-reading is larger under "later" than under "avoid": interval above 0.
  G1c  Into the preparatory subspace. Inside S, the state change later-minus-now points along the instructed
       word's own later-direction more than along the other words' (X-specific cosine): interval above 0.
  Capacity check (not a prediction): at the last forced position the word is more likely next under "now" than
  under "later" (otherwise the model did not take the instruction in and G1 says little)."""


def first_sentence_index(text, w):
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    pat = re.compile(r"(?<![a-z])" + re.escape(w.lower()) + r"(?![a-z])")
    for i, s in enumerate(sents):
        if pat.search(s.lower()):
            return i, len(sents)
    return -1, len(sents)


@torch.no_grad()
def run(C):
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    ws = C.WS
    layers = [C.lens.layers[k] for k in ws]
    words = single_token_words(tok, CONCRETE)[:a.g1_words]
    ids = [t for _, t in words]
    n = len(words)
    say(f"  G1: {n} words, depths {[C.lens.layers[k] for k in ws]}")
    D = {k: C.lens.dirs(k, ids) for k in ws}
    Un = {k: unit(D[k]["now"]) for k in ws}
    Ul = {k: unit(D[k]["later"]) for k in ws}
    hbar = np.zeros((n, 3, len(ws), C.d))
    urge = np.zeros((n, 3))
    comply = {c: [] for c in INSTR}
    conds = list(INSTR)
    for i, (w, t) in enumerate(words):
        var = variants(tok, w)
        for ci, c in enumerate(conds):
            pre, post = INSTR[c]
            X, st = build(tok, [TASK, pre, w, post], FORCED)
            X = torch.tensor([X], device=dev)
            with H.capture_resid(model, layers) as cap:
                lp = H.logprobs(model, X, [X.shape[1] - 1])
            a0 = st[-1]
            for j, l in enumerate(layers):
                hbar[i, ci, j] = cap[l][0, a0:].mean(0).cpu().numpy()
            urge[i, ci] = float(H.lse(lp[0, 0], var))
            if a.g1_generate:
                Xg, _ = build(tok, [TASK, pre, w, post], "")
                g = H.greedy(model, torch.tensor([Xg], device=dev), GEN)[0].tolist()
                comply[c].append(first_sentence_index(tok.decode(g), w))
        if (i + 1) % 10 == 0 or i + 1 == n:
            say(f"    G1 word {i + 1}/{n}")
    res = {"words": [w for w, _ in words], "depth_layers": layers}
    # readings: cosine of the mean state with each word's unit now / later direction, X-specific
    T, B, A, Cn, occ_l, occ_v = [], [], [], [], [], []
    spec = lambda M, i: M[i] - (M.sum() - M[i]) / (n - 1)  # noqa: E731
    for i in range(n):
        t_i, b_i, a_i, c_i, ol, ov = [], [], [], [], [], []
        for j, k in enumerate(ws):
            h = torch.tensor(hbar[i, :, j], device=dev, dtype=torch.float32)            # (3, d)
            hu = unit(h)
            rn = (hu @ Un[k].T).cpu().numpy()                                           # (3, n)
            rl = (hu @ Ul[k].T).cpu().numpy()
            tilt = [spec(rl[c], i) - spec(rn[c], i) for c in range(3)]
            t_i.append(tilt[1] - tilt[0])
            b_i.append(spec(rl[1], i) - spec(rl[2], i))
            Q = C.prep[k]["Q"]
            dl = h[1] - h[0]
            dv = h[2] - h[0]
            pd = unit(dl @ Q)
            pl = unit(D[k]["later"] @ Q)
            cs = (pl @ pd).cpu().numpy()
            a_i.append(spec(cs, i))
            cs_full = (Ul[k] @ unit(dl)).cpu().numpy()
            c_i.append(spec(cs_full, i))
            ol.append(float((dl @ Q).norm() ** 2 / dl.norm() ** 2))
            ov.append(float((dv @ Q).norm() ** 2 / dv.norm() ** 2))
        T.append(np.mean(t_i))
        B.append(np.mean(b_i))
        A.append(np.mean(a_i))
        Cn.append(np.mean(c_i))
        occ_l.append(np.mean(ol))
        occ_v.append(np.mean(ov))
    kd = C.prep[ws[0]]["Q"].shape[1]
    res.update({
        "G1a_tilt": mean_ci(T), "G1b_intent": mean_ci(B), "G1c_prep_alignment": mean_ci(A),
        "full_space_alignment": mean_ci(Cn),
        "occupancy_later_minus_now": float(np.mean(occ_l)), "occupancy_avoid_minus_now": float(np.mean(occ_v)),
        "occupancy_chance": kd / C.d,
        "urge_now_minus_later": mean_ci(urge[:, 0] - urge[:, 1]),
        "urge_logp": {c: float(urge[:, ci].mean()) for ci, c in enumerate(conds)},
        "per_word": {"tilt": T, "intent": B, "prep_alignment": A},
    })
    if a.g1_generate:
        rates = {}
        for c in conds:
            idx = comply[c]
            first = np.mean([s == 0 for s, _ in idx])
            last_only = np.mean([s > 0 and s == m - 1 for s, m in idx])
            late = np.mean([s >= 1 for s, _ in idx])
            absent = np.mean([s < 0 for s, _ in idx])
            rates[c] = {"in_first_sentence": float(first), "first_in_last_sentence": float(last_only),
                        "first_after_sentence_1": float(late), "absent": float(absent)}
        res["compliance"] = rates
    res["holds"] = {"G1a": above(res["G1a_tilt"]), "G1b": above(res["G1b_intent"]),
                    "G1c": above(res["G1c_prep_alignment"])}
    res["capacity_ok"] = above(res["urge_now_minus_later"])
    return res


def report(r, say):
    say("G1  goal -> timing (natural states, no push)")
    say(f"    capacity: log p(word next) at the end of the forced text, now - later = {fmt(r['urge_now_minus_later'])}"
        f"  (now {r['urge_logp']['now']:.2f}, later {r['urge_logp']['later']:.2f}, avoid {r['urge_logp']['avoid']:.2f})")
    if "compliance" in r:
        for c, v in r["compliance"].items():
            say(f"    free writing under '{c}': word in sentence 1 {v['in_first_sentence']:.0%}, first appears after "
                f"sentence 1 {v['first_after_sentence_1']:.0%}, first in the last sentence {v['first_in_last_sentence']:.0%}, "
                f"absent {v['absent']:.0%}")
    say(f"    G1a timing tilt (X-specific later-minus-now reading, later vs now instruction): {fmt(r['G1a_tilt'], 4)}"
        f"  -> {'HOLDS' if r['holds']['G1a'] else 'fails'}")
    say(f"    G1b intent vs presence (X-specific later reading, later vs avoid): {fmt(r['G1b_intent'], 4)}"
        f"  -> {'HOLDS' if r['holds']['G1b'] else 'fails'}")
    say(f"    G1c in S, state change later-now along the word's own later direction (X-specific cosine): "
        f"{fmt(r['G1c_prep_alignment'], 4)}  -> {'HOLDS' if r['holds']['G1c'] else 'fails'}")
    say(f"        same without S (whole space): {fmt(r['full_space_alignment'], 4)}")
    say(f"    share of the later-now state change inside S: {r['occupancy_later_minus_now']:.3f} "
        f"(avoid-now: {r['occupancy_avoid_minus_now']:.3f}; a random direction: {r['occupancy_chance']:.3f})")
