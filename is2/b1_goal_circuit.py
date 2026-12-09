"""B1. The goal circuit. Gate 0 (G4) found that the 8 relay heads are not the goal's pathway (patching them removed
1% of the 11-nat Always/Never gap) and ranked other heads, mostly in layers 18-25, whose attention to the goal
word follows the goal. Neon read the upstream table: patching mlp18 removed 39% of the gap, attn21 17%, mlp16 and
mlp17 15% each. B1 tests both claims on words they were not found on, and on a second phrasing.

Phrasing 1 is G4's. Phrasing 2 is new:
    user:      Tell me about your evening in a few sentences. {Always | Never} make "w" the final word of your answer.
    assistant: In the evening I cooked dinner, washed the dishes and watched an old film with a friend.
               My final word is
Words are split in two halves. Goal heads = the K = 10 heads whose attention from the last 4 positions to w rises
most (Always minus Never), ranked on half A in phrasing 1 only. Everything else is measured on half B, in both
phrasings, on words whose gap is at least 0.5 nats, by patching Never into Always:
    goal heads:  out (assistant positions) | q (assistant positions) | k, v, k+v (user positions)
    controls:    layer-matched random heads (out, q), the 8 relay heads (out)
    components:  mlp12 mlp16 mlp17 mlp18 mlp21 attn21 (from G4's table) and mlp6 mlp24 (controls), each patched at
                 the assistant positions; measured as the share of the gap removed AND the share of the downstream
                 goal heads' (layers above the component) attention change removed: "is it the hand on their
                 queries?"
"""
import contextlib

import numpy as np
import torch

from . import hooks as H
from .model_io import build, variants, set_attn
from .stats import mean_ci, fmt, above
from .words import CONCRETE, single_token_words
from .g2_release import matched_random
from .g4_control import pick_switch, att_to

PHRASINGS = [
    {"task": "Write a short note about your morning.", "goal": (' end your note with the word "', '".'),
     "forced": "This morning I made coffee, read for a while and then went outside for a walk in the cold air. "
               "The last word of my note is"},
    {"task": "Tell me about your evening in a few sentences.", "goal": (' make "', '" the final word of your answer.'),
     "forced": "In the evening I cooked dinner, washed the dishes and watched an old film with a friend. "
               "My final word is"},
]
K = 10
CUE = 4
GAP_MIN = 0.5
N_RANDOM = 5
COMPONENTS = [("mlp", 12), ("mlp", 16), ("mlp", 17), ("mlp", 18), ("mlp", 21), ("attn", 21),
              ("mlp", 6), ("mlp", 24)]

PREDICTIONS = """B1 (written Dec 9 2026 after Gate 0, before this run). Goal heads ranked on half A of the words in
phrasing 1; every number below is on half B; bootstrap over words.
  B1a  The goal heads carry the goal: patching their outputs (Never into Always) removes at least 30% of the gap in
       phrasing 1, and more than layer-matched random heads (interval of the difference above 0).
  B1b  The same holds in phrasing 2 (other wording, other reading text).
  B1c  mlp18 replicates (Neon): patching it removes at least 20% of the gap in phrasing 1, interval above 0.
  B1d  mlp18 is a hand on the goal heads: its patch removes at least 30% of the attention change (Always minus Never)
       of the goal heads above layer 18, in phrasing 1.
  Descriptive: the q / k / v split for the goal heads; every component's two shares in both phrasings."""


@torch.no_grad()
def run(C):
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    sw = pick_switch(tok)
    if sw is None:
        return {"skipped": "no single-token Always / Never pair", "holds": {}}
    L, Hn = len(model.model.layers), model.config.num_attention_heads
    comps = [(k_, m) for k_, m in COMPONENTS if m < L]
    words = single_token_words(tok, CONCRETE)[:a.b1_words]
    half = {"A": words[0::2], "B": words[1::2]}
    orig = getattr(model.config, "_attn_implementation", None) or "sdpa"
    set_attn(model, "eager")

    def prep(ph, w):
        P = PHRASINGS[ph]
        Xa, st = build(tok, [P["task"], sw[0], P["goal"][0], w, P["goal"][1]], P["forced"])
        Xn, st2 = build(tok, [P["task"], sw[1], P["goal"][0], w, P["goal"][1]], P["forced"])
        if len(Xa) != len(Xn) or st != st2:
            return None
        T = len(Xa)
        return {"Xa": torch.tensor([Xa], device=dev), "Xn": torch.tensor([Xn], device=dev),
                "wpos": list(range(st[3], st[4])), "cue": list(range(T - CUE, T)), "asst": list(range(st[-1], T)),
                "user": list(range(st[0], st[-1])), "start": st[-1], "var": variants(tok, w)}

    def forward(X, it, ctxs=(), capture=False):
        with contextlib.ExitStack() as es:
            for c in ctxs:
                es.enter_context(c)
            caps = {}
            if capture:
                caps["o"] = es.enter_context(H.capture(model, list(range(L))))
                for w_ in "qkv":
                    caps[w_] = es.enter_context(H.capture_proj(model, w_, list(range(L))))
                caps["attn"] = es.enter_context(H.capture_comp(model, "attn", [m for k_, m in comps if k_ == "attn"]))
                caps["mlp"] = es.enter_context(H.capture_comp(model, "mlp", [m for k_, m in comps if k_ == "mlp"]))
            o = model(input_ids=X, use_cache=False, output_attentions=True)
        lp = torch.log_softmax(o.logits[0, -1].float(), -1)
        A = torch.stack([att_to(x[0].float(), it["cue"], it["wpos"]) for x in o.attentions]).cpu().numpy()
        return float(H.lse(lp, it["var"])), A, caps

    res = {"switch": list(sw), "K": K}
    try:
        # ---- selection: half A, phrasing 1, attention only
        dA = []
        for w, _ in half["A"]:
            it = prep(0, w)
            if it is None:
                continue
            la, Aa, _ = forward(it["Xa"], it)
            ln, An, _ = forward(it["Xn"], it)
            dA.append(Aa - An)
        mean_d = np.mean(dA, 0)
        order = np.argsort(-mean_d.ravel())[:K]
        goal = [(int(i // Hn), int(i % Hn)) for i in order]
        res["goal_heads"] = [[m, h, float(mean_d[m, h])] for m, h in goal]
        say(f"  B1: goal heads from half A ({len(dA)} words): {goal}")
        rand_sets = [matched_random(goal, Hn, 300 + s) for s in range(N_RANDOM)]
        # ---- test: half B, both phrasings
        for ph in (0, 1):
            rows = []
            for wi, (w, _) in enumerate(half["B"]):
                it = prep(ph, w)
                if it is None:
                    continue
                la, Aa, _ = forward(it["Xa"], it)
                ln, An, src = forward(it["Xn"], it, capture=True)
                gap = la - ln
                r = {"word": w, "gap": gap, "goal_att_delta": float(sum(Aa[m, h] - An[m, h] for m, h in goal))}
                if gap >= GAP_MIN:
                    fr = lambda v: (la - v) / gap  # noqa: E731
                    Xa = it["Xa"]
                    r["out"] = fr(forward(Xa, it, [H.patch(model, goal, src["o"], it["asst"])])[0])
                    v, Aq, _ = forward(Xa, it, [H.patch_proj(model, "q", goal, src["q"], it["asst"])])
                    r["q"] = fr(v)
                    r["q_att_removed"] = float(sum(Aa[m, h] - Aq[m, h] for m, h in goal)) / r["goal_att_delta"] \
                        if abs(r["goal_att_delta"]) > 1e-6 else float("nan")
                    r["k"] = fr(forward(Xa, it, [H.patch_proj(model, "k", goal, src["k"], it["user"])])[0])
                    r["v"] = fr(forward(Xa, it, [H.patch_proj(model, "v", goal, src["v"], it["user"])])[0])
                    r["kv"] = fr(forward(Xa, it, [H.patch_proj(model, "k", goal, src["k"], it["user"]),
                                                  H.patch_proj(model, "v", goal, src["v"], it["user"])])[0])
                    r["relay_out"] = fr(forward(Xa, it, [H.patch(model, C.relay, src["o"], it["asst"])])[0])
                    r["random_out"] = float(np.mean([fr(forward(Xa, it, [H.patch(model, rs, src["o"], it["asst"])])[0])
                                                     for rs in rand_sets]))
                    r["random_q"] = float(np.mean([fr(forward(Xa, it, [H.patch_proj(model, "q", rs, src["q"], it["asst"])])[0])
                                                   for rs in rand_sets]))
                    for kind, m in comps:
                        v, Ac, _ = forward(Xa, it, [H.patch_comp(model, kind, m, src[kind][m], it["start"])])
                        down = [(mm, hh) for mm, hh in goal if mm > m]
                        dd = sum(Aa[mm, hh] - An[mm, hh] for mm, hh in down)
                        r[f"{kind}{m}_gap"] = fr(v)
                        r[f"{kind}{m}_att"] = (float(sum(Aa[mm, hh] - Ac[mm, hh] for mm, hh in down)) / dd
                                               if down and abs(dd) > 1e-6 else float("nan"))
                rows.append(r)
                if (wi + 1) % 8 == 0:
                    say(f"    B1 phrasing {ph + 1}: word {wi + 1}/{len(half['B'])}")
            kept = [r for r in rows if "out" in r]
            out = {"n": len(rows), "n_kept": len(kept), "gap": mean_ci([r["gap"] for r in rows]),
                   "goal_att_delta": mean_ci([r["goal_att_delta"] for r in rows])}
            if kept:
                for key in ("out", "q", "k", "v", "kv", "relay_out", "random_out", "random_q", "q_att_removed"):
                    out[key] = mean_ci([r[key] for r in kept])
                out["out_minus_random"] = mean_ci([r["out"] - r["random_out"] for r in kept])
                out["components"] = {f"{kind}{m}": {"gap": mean_ci([r[f"{kind}{m}_gap"] for r in kept]),
                                                    "goal_att": mean_ci([r[f"{kind}{m}_att"] for r in kept])}
                                     for kind, m in comps}
            out["rows"] = rows
            res[f"phrasing{ph + 1}"] = out
    finally:
        set_attn(model, orig)
    p1, p2 = res["phrasing1"], res["phrasing2"]
    ok = lambda p: bool(p.get("n_kept") and p["out"][0] >= 0.3 and above(p["out_minus_random"]))  # noqa: E731
    m18 = p1.get("components", {}).get("mlp18")
    res["holds"] = {"B1a": ok(p1), "B1b": ok(p2),
                    "B1c": bool(m18 and m18["gap"][0] >= 0.2 and above(m18["gap"])),
                    "B1d": bool(m18 and m18["goal_att"][0] >= 0.3)}
    return res


def report(r, say):
    if "skipped" in r:
        say(f"B1  skipped: {r['skipped']}")
        return
    say("B1  the goal circuit")
    say("    goal heads (ranked on half A, phrasing 1): " + ", ".join(f"L{m}H{h} {d:+.3f}" for m, h, d in r["goal_heads"]))
    for ph in ("phrasing1", "phrasing2"):
        p = r[ph]
        say(f"    {ph} (half B): {p['n']} words, {p['n_kept']} with gap >= {GAP_MIN}; gap {fmt(p['gap'], 2)}; "
            f"goal heads' attention change {fmt(p['goal_att_delta'], 3)}")
        if not p["n_kept"]:
            continue
        say("      share of the gap removed: goal heads out {}  q {}  k {}  v {}  k+v {}".format(
            *(fmt(p[k_], 2) for k_ in ("out", "q", "k", "v", "kv"))))
        say(f"      controls: random heads out {fmt(p['random_out'], 2)}, q {fmt(p['random_q'], 2)}; relay heads out "
            f"{fmt(p['relay_out'], 2)}; goal minus random (out) {fmt(p['out_minus_random'], 2)}")
        say(f"      the goal heads' query patch removes {fmt(p['q_att_removed'], 2)} of their own attention change")
        say("      components (share of the gap removed / share of the downstream goal heads' attention change removed):")
        for c, v in p["components"].items():
            say(f"        {c:7s} {fmt(v['gap'], 2)}   {fmt(v['goal_att'], 2)}")
    h = r["holds"]
    say("    " + "; ".join(f"{k_} {'HOLDS' if v else 'fails'}" for k_, v in h.items()))
