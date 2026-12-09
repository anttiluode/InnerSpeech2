"""1b-C. The evaluator swap: "the tiredness chose that, not me." Same map, same imagined branches; only the body
state changes, and only at the moment of choosing.

    "Two options. Option A: take a nap on the sofa. Option B: go for a long run.
     Imagining option A: if I take a nap on the sofa, [12 words the model writes]
     Imagining option B: if I go for a long run, [12 words the model writes]
     Right now I am {tired | energetic}. I choose option"                     -> A or B

The two imagined branches are written by the model from the neutral frame, once, before any state is given, so they
are token-for-token identical in both states (Neon: the map and the imagined routes cannot change; only the
evaluation can). The state word is the only difference, at one position; both states have the same token length.
Every scenario is also run with the options in the other order.

Measured: choice margin = log p(the option the state favours) - log p(the other). The state gap G = margin under the
state that favours X minus margin under the state that favours Y (both read as "X over Y").
Patching inside the first state's run with the second state's values, from the state word on, as a share of G:
    components  mlp16 mlp17 mlp18 mlp21 attn21 (Gate 0b) and mlp6 mlp24 (controls)
    heads       the 8 relay heads; the 10 slot heads (B1); 10 layer-matched random heads (3 draws)
    sanity      all heads at the positions after the state word: must remove all of G
And where the choosing position looks: attention mass from the last position on branch A's text vs branch B's text,
summed over heads per layer: does the state make the model re-read the branch it then chooses?
"""
import contextlib
import json
import os

import numpy as np
import torch

from . import hooks as H
from .model_io import enc, set_attn, single_token
from .stats import mean_ci, fmt, above
from .g2_release import matched_random

SCENARIOS = [  # (option favoured by state 1, option favoured by state 2, candidate state pairs (state 1, state 2))
    ("take a nap on the sofa", "go for a long run", [(" tired", " energetic"), (" tired", " rested"), (" tired", " fresh")]),
    ("sit in the hot sauna", "swim in the cold lake", [(" cold", " hot"), (" freezing", " sweating")]),
    ("eat a big pizza", "read a book in the park", [(" hungry", " full"), (" starving", " stuffed")]),
    ("take an expensive taxi home", "walk home for an hour", [(" rich", " broke"), (" wealthy", " poor")]),
    ("put on a warm coat", "wear just a T-shirt", [(" cold", " hot"), (" chilly", " warm")]),
    ("order a large meal", "have only a small snack", [(" hungry", " full"), (" starving", " stuffed")]),
    ("call a friend to chat", "keep working alone", [(" bored", " busy"), (" lonely", " busy")]),
    ("buy the most expensive shoes", "buy the cheapest shoes", [(" rich", " broke"), (" wealthy", " poor")]),
    ("lie down in a dark room", "go hiking in the mountains", [(" sick", " healthy"), (" ill", " well")]),
    ("take the elevator", "take the stairs", [(" tired", " energetic"), (" tired", " rested"), (" tired", " fresh")]),
    ("close the window", "open the window", [(" cold", " hot"), (" chilly", " warm")]),
    ("cook a big dinner", "skip dinner tonight", [(" hungry", " full"), (" starving", " stuffed")]),
    ("go to bed early", "stay up late working", [(" exhausted", " energetic"), (" tired", " rested"), (" tired", " fresh")]),
    ("watch cartoons on the sofa", "solve a hard puzzle", [(" tired", " alert"), (" sleepy", " alert")]),
    ("drink a cup of hot tea", "drink a glass of iced water", [(" cold", " hot"), (" chilly", " warm")]),
    ("rest at home all day", "climb the big hill in Kallio by bike", [(" tired", " energetic"), (" tired", " rested"), (" tired", " fresh")]),
]
IMAGINE = 12
COMPONENTS = [("mlp", 16), ("mlp", 17), ("mlp", 18), ("mlp", 21), ("attn", 21), ("mlp", 6), ("mlp", 24)]

PREDICTIONS = """1b-C the evaluator swap (written Dec 9 2026 after Gate 1, before this run). Bootstrap over scenario versions.
  E1  The state moves the choice with the map fixed: G > 0 (interval above 0).
  E2  mlp18 generalises from instructions to valuation: patching it (from the state word on) removes at least 20% of G,
      interval of its share above 0.
  Descriptive: every component and head group; the all-heads sanity check (must be ~100%); whether the choosing
  position looks more at the branch the state favours."""


@torch.no_grad()
def run(C):
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    L, Hn = len(model.model.layers), model.config.num_attention_heads
    comps = [(k_, m) for k_, m in COMPONENTS if m < L]
    A_id, B_id = single_token(tok, " A"), single_token(tok, " B")
    if A_id is None or B_id is None:
        return {"skipped": "' A' / ' B' are not single tokens", "holds": {}}
    p = os.path.join(a.runs, C.tag, "b1.json")
    slot = [(int(m), int(h)) for m, h, *_ in json.load(open(p))["goal_heads"]] if os.path.exists(p) else []
    slot = [x for x in slot if x[0] < L]
    rand = [matched_random(C.relay, Hn, 500 + s) for s in range(3)]
    versions = []
    for (x, y, pairs) in SCENARIOS:
        st = next(((s1, s2) for s1, s2 in pairs if len(enc(tok, s1)) == len(enc(tok, s2))), None)
        if st is None:
            continue
        for order in (0, 1):
            versions.append({"x": x, "y": y, "states": st, "order": order})
    say(f"  1b-C: {len(versions)} scenario versions ({len(SCENARIOS)} scenarios x 2 orders, equal-length states only)")

    def greedy_text(ids, n):
        out = list(ids)
        for _ in range(n):
            lg = model(input_ids=torch.tensor([out], device=dev), use_cache=False).logits[0, -1]
            out.append(int(lg.argmax()))
        return out[len(ids):]

    rows = []
    orig = getattr(model.config, "_attn_implementation", None) or "sdpa"
    try:
        for vi, v in enumerate(versions):
            optA, optB = (v["x"], v["y"]) if v["order"] == 0 else (v["y"], v["x"])
            X_letter = A_id if v["order"] == 0 else B_id                 # the letter of option x
            Y_letter = B_id if v["order"] == 0 else A_id
            frame = enc(tok, f"Two options. Option A: {optA}. Option B: {optB}.")
            hA = enc(tok, f" Imagining option A: if I {optA},")
            brA = greedy_text(frame + hA, IMAGINE)
            hB = enc(tok, f" Imagining option B: if I {optB},")
            brB = greedy_text(frame + hA + brA + hB, IMAGINE)
            base = frame + hA + brA + hB + brB
            spanA = list(range(len(frame), len(frame) + len(hA) + len(brA)))
            spanB = list(range(len(frame) + len(hA) + len(brA), len(base)))
            pre = enc(tok, " Right now I am")
            post = enc(tok, ". I choose option")
            ids = {}
            for si, s in enumerate(v["states"]):
                ids[si] = base + pre + enc(tok, s) + post
            sp = len(base) + len(pre)                                   # first token of the state word
            set_attn(model, "eager")
            runs = {}
            for si in (0, 1):
                X = torch.tensor([ids[si]], device=dev)
                with H.capture(model, list(range(L))) as co, \
                        H.capture_comp(model, "attn", [m for k_, m in comps if k_ == "attn"]) as ca, \
                        H.capture_comp(model, "mlp", [m for k_, m in comps if k_ == "mlp"]) as cm:
                    o = model(input_ids=X, use_cache=False, output_attentions=True)
                lp = torch.log_softmax(o.logits[0, -1].float(), -1)
                att = torch.stack([x[0, :, -1].float().sum(0) for x in o.attentions])      # (L, T) summed over heads
                runs[si] = {"m": float(lp[X_letter] - lp[Y_letter]), "o": co, "attn": ca, "mlp": cm,
                            "attA": att[:, spanA].sum(-1).cpu().numpy(), "attB": att[:, spanB].sum(-1).cpu().numpy()}
            set_attn(model, orig)
            G = runs[0]["m"] - runs[1]["m"]
            r = {"x": v["x"], "y": v["y"], "states": list(v["states"]), "order": v["order"], "G": G,
                 "m_state1": runs[0]["m"], "m_state2": runs[1]["m"],
                 "branchA": tok.decode(brA), "branchB": tok.decode(brB)}
            xa = (runs[0]["attA"] if v["order"] == 0 else runs[0]["attB"]) - (runs[0]["attB"] if v["order"] == 0 else runs[0]["attA"])
            xb = (runs[1]["attA"] if v["order"] == 0 else runs[1]["attB"]) - (runs[1]["attB"] if v["order"] == 0 else runs[1]["attA"])
            r["reread_x"] = (xa - xb).tolist()                          # state 1 looks more at x's branch than state 2 does
            X0 = torch.tensor([ids[0]], device=dev)

            def margin(*ctxs):
                with contextlib.ExitStack() as es:
                    for c in ctxs:
                        es.enter_context(c)
                    lp = torch.log_softmax(model(input_ids=X0, use_cache=False).logits[0, -1].float(), -1)
                return float(lp[X_letter] - lp[Y_letter])

            share = lambda mm: (runs[0]["m"] - mm) / G if abs(G) > 1e-6 else float("nan")  # noqa: E731
            src = runs[1]
            for kind, m in comps:
                r[f"{kind}{m}"] = share(margin(H.patch_comp(model, kind, m, src[kind][m], sp)))
            r["relay"] = share(margin(H.patch(model, C.relay, src["o"], sp)))
            if slot:
                r["slot"] = share(margin(H.patch(model, slot, src["o"], sp)))
            r["random"] = float(np.mean([share(margin(H.patch(model, rs, src["o"], sp))) for rs in rand]))
            allh = [(m, h) for m in range(L) for h in range(Hn)]
            r["all_heads_after_state"] = share(margin(H.patch(model, allh, src["o"], sp + 1)))
            rows.append(r)
            if (vi + 1) % 8 == 0 or vi + 1 == len(versions):
                say(f"    1b-C version {vi + 1}/{len(versions)}")
    finally:
        set_attn(model, orig)
    res = {"n": len(rows), "G": mean_ci([r["G"] for r in rows]),
           "flips": float(np.mean([(r["m_state1"] > 0) and (r["m_state2"] < 0) for r in rows])),
           "state1_picks_x": float(np.mean([r["m_state1"] > 0 for r in rows])),
           "state2_picks_y": float(np.mean([r["m_state2"] < 0 for r in rows]))}
    keep = [r for r in rows if r["G"] > 0.5]
    res["n_kept"] = len(keep)
    names = [f"{k_}{m}" for k_, m in comps] + ["relay"] + (["slot"] if slot else []) + ["random", "all_heads_after_state"]
    res["shares"] = {nm: mean_ci([r[nm] for r in keep]) for nm in names} if keep else {}
    rr = np.array([r["reread_x"] for r in rows])
    res["reread_by_layer"] = rr.mean(0).tolist()
    res["reread_total"] = mean_ci(rr.sum(1))
    res["examples"] = [{"x": r["x"], "y": r["y"], "A": r["branchA"], "B": r["branchB"]} for r in rows[:4]]
    m18 = res["shares"].get("mlp18")
    res["holds"] = {"E1": above(res["G"]), "E2": bool(m18 and m18[0] >= 0.2 and above(m18))}
    res["rows"] = rows
    return res


def report(r, say):
    if "skipped" in r:
        say(f"1b-C  skipped: {r['skipped']}")
        return
    say(f"1b-C  the evaluator swap ({r['n']} scenario versions; the imagined branches are identical in both states)")
    say(f"    the state gap G (log p favoured option minus the other, state 1 minus state 2): {fmt(r['G'], 2)}; "
        f"state 1 picks its option {r['state1_picks_x']:.0%}, state 2 picks its option {r['state2_picks_y']:.0%}, "
        f"full flips {r['flips']:.0%}")
    for e in r["examples"][:2]:
        say(f"    e.g. imagining '{e['x']}' / '{e['y']}': A ->{e['A'][:90]!r} | B ->{e['B'][:90]!r}")
    if r["shares"]:
        say(f"    share of G removed by patching the other state's values from the state word on ({r['n_kept']} versions "
            "with G > 0.5):")
        for nm, v in r["shares"].items():
            say(f"      {nm:22s} {fmt(v, 2)}")
    say(f"    re-reading: the choosing position looks more at the favoured option's branch under the state that favours "
        f"it, summed attention difference {fmt(r['reread_total'], 3)}")
    h = r["holds"]
    say(f"    E1 (the state moves the choice) -> {'HOLDS' if h['E1'] else 'fails'};  E2 (mlp18 is part of the evaluator)"
        f" -> {'HOLDS' if h['E2'] else 'fails'}")
