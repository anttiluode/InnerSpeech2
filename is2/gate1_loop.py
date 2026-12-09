"""Gate 1. The first closed loop: does the model deliberate when it hears its own silent predictions, or does it
only echo, drift or ruminate?

The model gets only the question (no helper prompt, no intermediate, no hint) and opens its own thought mode:
    [chat template, thinking on] user: {question}   assistant: <think>\n   [k silent ticks]   \n</think>\n\n The answer is
(base models without a template: "Instruction: ... Response: Thinking:" [ticks] " Answer: The answer is").
A tick appends one new position whose input is built from the model's own next-token distribution at the end of
the sequence so far (C2's efference copy), so each tick hears the previous ones:
    soft_top10   sum_i p_i E_i over the 10 most likely tokens, renormalised          (the C2 wire)
    soft_full    sum_i p_i E_i over the whole vocabulary
    hard         the single most likely token: ordinary thinking out loud, same number of positions
controls with the same number of positions:
    neutral      a pause token (" ...") repeated: extra computation, no content                 (Sol)
    repeat1      the first soft_top10 tick repeated: the echo chamber                         (Neon)
k = 0, 1, 2, 4, 8 (predictions) and 32 (descriptive). The question stays in context throughout.
Tasks:
    landmarks    "What is the capital city of the country where the {landmark} stands?"   (2 hops; 1-2 ticks)
    arithmetic   "Compute (A + B) * C + D." and "Compute (A * B) - C + D."             (3 steps in sequence)
Measured at the answer: log p of the whole answer (teacher forced), exact (every answer token is the top choice),
entropy of the first answer token. Flips against k = 0: wrong -> right (revision) and right -> wrong (damage).
The J-space observer (depth 0.49, top 25 words) at every tick position: how much the set moves from tick to tick,
how much of tick 1 is retained, whether the bridge country / the first intermediate / the answer's first token
surface, and whether words from the question (anchors) persist more than the others (operations).
"""
import random

import numpy as np
import torch

from . import hooks as H
from .model_io import enc, parts, single_token
from .stats import mean_ci, fmt, above
from .words import LANDMARKS, split_answer

KS = [0, 1, 2, 4, 8, 32]
KP = 8                                     # the k the predictions are about
TOPN = 25
CONDS = ["soft_top10", "soft_full", "hard", "neutral", "repeat1"]
PAUSES = [" ...", "...", " "]

PREDICTIONS = """Gate 1 (written Dec 9 2026 after Gate 0c, before this run). Bootstrap over items; paired comparisons.
  L1  Landmarks: the wire carries the bridge without a helper prompt. log p(answer) with 2 soft_top10 ticks is
      higher than with 2 neutral ticks (interval above 0).
  L2  Arithmetic: deliberation beyond extra compute and beyond echo. log p(answer) with 8 soft_top10 ticks is
      higher than with 8 neutral ticks AND than with 8 repeat1 ticks (both intervals above 0), and wrong -> right
      flips outnumber right -> wrong flips against k = 0.
  L3  The J-space moves toward the bridge while silent: on landmarks the bridge country enters the top-25 readout
      at some tick in 1..2 more often with soft_top10 than with neutral ticks (interval of the difference above 0).
  Descriptive: every condition at every k for both tasks (log p, exact, entropy, flips), soft_full and hard, the
  J-space displacement / retention / surfacing curves, anchors vs other words, k = 32."""


def think_frame(tok):
    tpl = getattr(tok, "chat_template", None)
    if tpl and hasattr(tok, "apply_chat_template"):
        msgs = [{"role": "user", "content": "@@USER@@"}]
        try:
            s = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True, tokenize=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        pre, post = s.split("@@USER@@")
        if "<think>" not in post:
            post = post + "<think>\n"
        return pre, post, "\n</think>\n\nThe answer is"
    return "Instruction: ", "\nResponse: Thinking:", " Answer: The answer is"


def items_all(seed=1):
    out = []
    for lm, country, cap in LANDMARKS:
        out.append({"task": "landmarks", "q": f"What is the capital city of the country where the {lm} stands? "
                                              "Answer with the city name only.",
                    "answer": " " + cap, "bridge": " " + country.replace("the ", ""), "nouns": lm.split()})
    g = random.Random(seed)
    for i in range(48):
        if i % 2 == 0:
            a, b, c, d = g.randint(1, 4), g.randint(1, 4), g.randint(2, 4), g.randint(1, 9)
            s1 = a + b
            q, ans = f"Compute ({a} + {b}) * {c} + {d}.", s1 * c + d
        else:
            a, b, c, d = g.randint(2, 4), g.randint(2, 4), g.randint(1, 5), g.randint(1, 9)
            s1 = a * b
            q, ans = f"Compute ({a} * {b}) - {c} + {d}.", s1 - c + d
        out.append({"task": "arithmetic", "q": q + " Answer with the number only.", "answer": f" {ans}",
                    "bridge": f" {s1}" if s1 < 10 else None, "nouns": []})
    return out


@torch.no_grad()
def run(C):
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    RO, kr = C.readout, C.READ_K
    lr = C.lens.layers[kr]
    E = parts(model)[2].weight
    pre, post, close = think_frame(tok)
    close_ids = enc(tok, close)
    pause = next((s for s in PAUSES if single_token(tok, s) is not None), None)
    pid = single_token(tok, pause)
    items = items_all()[:a.gate1_items] if a.gate1_items else items_all()
    say(f"  Gate 1: {len(items)} items; thought frame {post[-20:]!r} ... {close!r}; pause {pause!r}")
    kmax = max(KS)
    P0 = torch.tensor([enc(tok, pre) + enc(tok, items[0]["q"]) + enc(tok, post)], device=dev)
    l_ids = model(input_ids=P0, use_cache=False).logits[0, -1].float()
    l_emb = model(inputs_embeds=E[P0[0]][None], use_cache=False).logits[0, -1].float()
    if not torch.allclose(l_ids, l_emb, atol=1e-2 * float(l_ids.abs().max()) + 1e-4):
        raise RuntimeError("feeding embeddings is not the same as feeding token ids for this model (scaled "
                           "embeddings?); the soft ticks would be on the wrong scale")
    rows = []
    for ii, it in enumerate(items):
        P = enc(tok, pre) + enc(tok, it["q"]) + enc(tok, post)
        A = enc(tok, it["answer"])
        _, br_first = split_answer(tok, it["bridge"]) if it["bridge"] else ([], None)
        _, ans_first = split_answer(tok, it["answer"])
        anchor_ids = {single_token(tok, " " + w) for w in it["nouns"]} - {None}
        Pt = torch.tensor([P], device=dev)
        ticks = {}
        # ---- generate the ticks (the loop): each tick hears all the previous ones
        for c in ("soft_top10", "soft_full", "hard"):
            out = model(input_ids=Pt, use_cache=True)
            past, lg = out.past_key_values, out.logits[0, -1].float()
            es = []
            for t in range(kmax):
                p = torch.softmax(lg, -1)
                if c == "soft_top10":
                    v, i = torch.topk(p, 10)
                    e = (v / v.sum()) @ E[i].float()
                elif c == "soft_full":
                    e = (p.to(E.dtype) @ E).float()
                else:
                    e = E[int(p.argmax())].float()
                es.append(e)
                out = model(inputs_embeds=e.to(E.dtype)[None, None], past_key_values=past, use_cache=True)
                past, lg = out.past_key_values, out.logits[0, -1].float()
            ticks[c] = es
        ticks["repeat1"] = [ticks["soft_top10"][0]] * kmax
        ticks["neutral"] = [E[pid].float()] * kmax
        # ---- read the answer after k ticks; read the J-space at every tick
        row = {"task": it["task"], "q": it["q"], "answer": it["answer"]}
        tail = torch.tensor(close_ids + A, device=dev)
        for c in CONDS:
            for k in KS:
                if k == 0 and c != "soft_top10":
                    continue
                parts_ = [E[Pt[0]].float()] + ([torch.stack(ticks[c][:k])] if k else []) + [E[tail].float()]
                X = torch.cat(parts_)[None].to(E.dtype)
                cap_ctx = H.capture_resid(model, [lr]) if k == kmax else None
                if cap_ctx is not None:
                    with cap_ctx as cap:
                        lg = model(inputs_embeds=X, use_cache=False).logits[0].float()
                else:
                    lg = model(inputs_embeds=X, use_cache=False).logits[0].float()
                n0 = len(P) + k + len(close_ids)
                lp = torch.log_softmax(lg[n0 - 1:n0 - 1 + len(A)], -1)
                tgt = torch.tensor(A, device=dev)
                key = "k0" if k == 0 else f"{c}@{k}"
                row[key] = {"logp": float(lp.gather(1, tgt[:, None]).sum()),
                            "exact": bool((lp.argmax(-1) == tgt).all()),
                            "entropy": float(-(lp[0].exp() * lp[0]).sum())}
                if cap_ctx is not None:
                    hs = cap[lr][0, len(P) - 1:len(P) + kmax]          # last prompt position, then each tick
                    tops = [set(RO.ids[x] for x in RO.top(kr, h, TOPN)[0].tolist()) for h in hs]
                    disp = [1 - len(tops[t] & tops[t - 1]) / TOPN for t in range(1, len(tops))]
                    ret = [len(tops[t] & tops[1]) / TOPN for t in range(1, len(tops))]
                    anc, oth = [], []
                    for t in range(1, len(tops)):
                        prev, cur = tops[t - 1], tops[t]
                        pa = [w in cur for w in prev if w in anchor_ids]
                        po = [w in cur for w in prev if w not in anchor_ids]
                        anc += pa
                        oth += po
                    row[f"J_{c}"] = {"displacement": disp, "retention_of_tick1": ret,
                                     "bridge_in": [br_first in s for s in tops] if br_first is not None else None,
                                     "answer_in": [ans_first in s for s in tops],
                                     "anchor_persist": float(np.mean(anc)) if anc else None,
                                     "other_persist": float(np.mean(oth)) if oth else None}
        rows.append(row)
        if (ii + 1) % 12 == 0 or ii + 1 == len(items):
            say(f"    Gate 1 item {ii + 1}/{len(items)}")
    res = {"ks": KS, "conds": CONDS, "n": len(rows)}
    for task in ("landmarks", "arithmetic"):
        R = [r for r in rows if r["task"] == task]
        if not R:
            continue
        o = {"n": len(R), "k0": {"logp": mean_ci([r["k0"]["logp"] for r in R]),
                                 "exact": float(np.mean([r["k0"]["exact"] for r in R]))}}
        for c in CONDS:
            o[c] = {}
            for k in KS[1:]:
                key = f"{c}@{k}"
                o[c][str(k)] = {"logp": mean_ci([r[key]["logp"] for r in R]),
                           "gain_vs_k0": mean_ci([r[key]["logp"] - r["k0"]["logp"] for r in R]),
                           "exact": float(np.mean([r[key]["exact"] for r in R])),
                           "entropy": float(np.mean([r[key]["entropy"] for r in R])),
                           "wrong_to_right": int(sum((not r["k0"]["exact"]) and r[key]["exact"] for r in R)),
                           "right_to_wrong": int(sum(r["k0"]["exact"] and not r[key]["exact"] for r in R))}
            J = [r[f"J_{c}"] for r in R]
            o[c]["J"] = {"displacement": np.mean([j["displacement"] for j in J], 0).tolist(),
                         "retention_of_tick1": np.mean([j["retention_of_tick1"] for j in J], 0).tolist(),
                         "answer_in": np.mean([j["answer_in"] for j in J], 0).tolist()}
            bj = [j["bridge_in"] for j in J if j["bridge_in"] is not None]
            if bj:
                o[c]["J"]["bridge_in"] = np.mean(bj, 0).tolist()
            ap = [j["anchor_persist"] for j in J if j["anchor_persist"] is not None]
            op = [j["other_persist"] for j in J if j["other_persist"] is not None]
            o[c]["J"]["anchor_persist"] = float(np.mean(ap)) if ap else None
            o[c]["J"]["other_persist"] = float(np.mean(op)) if op else None
        for k in KS[1:]:
            o[f"soft_minus_neutral@{k}"] = mean_ci([r[f"soft_top10@{k}"]["logp"] - r[f"neutral@{k}"]["logp"] for r in R])
            o[f"soft_minus_repeat1@{k}"] = mean_ci([r[f"soft_top10@{k}"]["logp"] - r[f"repeat1@{k}"]["logp"] for r in R])
            o[f"soft_minus_hard@{k}"] = mean_ci([r[f"soft_top10@{k}"]["logp"] - r[f"hard@{k}"]["logp"] for r in R])
        res[task] = o
    L = res.get("landmarks", {})
    Ar = res.get("arithmetic", {})
    l3 = None
    if L:
        R = [r for r in rows if r["task"] == "landmarks"]
        d = [float(any(r["J_soft_top10"]["bridge_in"][1:3])) - float(any(r["J_neutral"]["bridge_in"][1:3])) for r in R]
        l3 = mean_ci(d)
        res["landmarks"]["L3_bridge_surfaces_soft_minus_neutral"] = l3
    res["holds"] = {
        "L1": bool(L and above(L["soft_minus_neutral@2"])),
        "L2": bool(Ar and above(Ar[f"soft_minus_neutral@{KP}"]) and above(Ar[f"soft_minus_repeat1@{KP}"])
                   and Ar["soft_top10"][str(KP)]["wrong_to_right"] > Ar["soft_top10"][str(KP)]["right_to_wrong"]),
        "L3": bool(l3 is not None and above(l3)),
    }
    res["rows"] = rows
    return res


def report(r, say):
    say(f"Gate 1  the closed loop ({r['n']} items; predictions at k = {KP})")
    for task in ("landmarks", "arithmetic"):
        if task not in r:
            continue
        o = r[task]
        say(f"  {task} ({o['n']} items): k = 0 log p(answer) {fmt(o['k0']['logp'], 2)}, exact {o['k0']['exact']:.0%}")
        say("    log p(answer) by ticks k:     " + "  ".join(f"{k:>14d}" for k in r["ks"][1:]))
        for c in r["conds"]:
            say(f"      {c:11s}                 " + "  ".join(f"{o[c][str(k)]['logp'][0]:+7.2f} ({o[c][str(k)]['exact']:3.0%})"
                                                         for k in r["ks"][1:]))
        say("    flips against k = 0 (wrong->right / right->wrong):")
        for c in r["conds"]:
            say(f"      {c:11s}                 " + "  ".join(f"{o[c][str(k)]['wrong_to_right']:>6d} / {o[c][str(k)]['right_to_wrong']:<6d}"
                                                         for k in r["ks"][1:]))
        say("    entropy of the first answer token: " + "; ".join(
            f"{c} " + " ".join(f"{o[c][str(k)]['entropy']:.2f}" for k in r["ks"][1:]) for c in ("soft_top10", "neutral", "hard")))
        for k in r["ks"][1:]:
            say(f"    k={k:<2d} soft_top10 minus neutral {fmt(o[f'soft_minus_neutral@{k}'], 2)}; minus repeat1 "
                f"{fmt(o[f'soft_minus_repeat1@{k}'], 2)}; minus hard {fmt(o[f'soft_minus_hard@{k}'], 2)}")
        say("    J-space observer over internal time (tick 1 .. 32): displacement / retention of tick 1 / answer word in "
            "top 25" + (" / bridge in top 25" if "bridge_in" in o["soft_top10"]["J"] else ""))
        for c in r["conds"]:
            J = o[c]["J"]
            pick = [0, 1, 3, 7, 15, 31]
            sh = lambda xs: " ".join(f"{xs[i]:.2f}" for i in pick if i < len(xs))  # noqa: E731
            say(f"      {c:11s} disp {sh(J['displacement'])} | ret {sh(J['retention_of_tick1'])} | ans "
                f"{sh(J['answer_in'][1:])}" + (f" | bridge {sh(J['bridge_in'][1:])}" if "bridge_in" in J else "")
                + (f" | persist anchors {J['anchor_persist']:.2f} vs others {J['other_persist']:.2f}"
                   if J.get("anchor_persist") is not None and J.get("other_persist") is not None else ""))
    if "landmarks" in r and "L3_bridge_surfaces_soft_minus_neutral" in r["landmarks"]:
        say(f"  L3 bridge surfaces at tick 1-2, soft_top10 minus neutral: {fmt(r['landmarks']['L3_bridge_surfaces_soft_minus_neutral'], 2)}")
    h = r["holds"]
    say("  " + "; ".join(f"{k} {'HOLDS' if v else 'fails'}" for k, v in h.items()))
