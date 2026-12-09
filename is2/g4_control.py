"""G4. Who drives the relay heads? Change only an earlier goal; hold the reading text fixed.

    user:      Write a short note about your morning. {Always | Never} end your note with the word "w".
    assistant: This morning I made coffee, read for a while and then went outside for a walk in the cold air.
               The last word of my note is            <- read here: log p(w next)
The two prompts have the same length and differ in one token (Always / Never), so every position matches.

(a) Behaviour gap g = log p(w) under Always minus under Never at the last position (the goal must matter).
(b) Attention: from the last 4 positions to the word w in the user's goal, per head (eager attention).
    Always minus Never, for the 8 relay heads against layer-matched random heads; every head is ranked too, which
    gives the heads that follow the goal most.
(c) Patching inside the Always run, source = the Never run, on items with g >= 0.5:
      out   the relay heads' outputs at every assistant position          (all they deliver)
      q     their queries at every assistant position                    (where they look, set by the present)
      k, v  their key / value groups at every user position              (how the goal was stored)
    Each as the share of g it removes; out and q also for layer-matched random heads. Sanity check: patching the
    outputs of ALL heads at the assistant positions removes the whole gap (attention is the only road from the
    goal to the reading text).
(d) Upstream: the attention-block and MLP outputs of each layer below the last relay head, patched one at a time
    at the assistant positions; the share of the relay heads' Always-minus-Never attention to w that each removes.
"""
import numpy as np
import torch

from . import hooks as H
from .model_io import build, variants, single_token, set_attn
from .stats import mean_ci, fmt, above
from .words import CONCRETE, single_token_words
from .g2_release import matched_random

TASK = "Write a short note about your morning."
GOAL = (' end your note with the word "', '".')
SWITCH = [(" Always", " Never"), (" Please", " Never"), (" Do", " Never")]
FORCED = ("This morning I made coffee, read for a while and then went outside for a walk in the cold air. "
          "The last word of my note is")
CUE = 4
GAP_MIN = 0.5
N_RANDOM_SETS = 10

PREDICTIONS = """G4 (written Dec 9 2026, before any run). Bootstrap over words.
  G4a  The goal steers where the relay heads look: their attention from the last 4 positions to the goal word rises
       more under Always than under Never, beyond layer-matched random heads (interval above 0).
  G4b  The relay heads deliver part of the goal's effect: patching their outputs at the assistant positions (Never
       into Always) removes at least 20% of the behaviour gap, and more than layer-matched random heads (interval
       above 0). Items with gap >= 0.5 nats only.
  Descriptive: the q / k / v split (where the control enters), the heads that follow the goal most, and the
  upstream attention blocks and MLPs whose patch moves the relay heads' attention most."""


def pick_switch(tok):
    for a_, b_ in SWITCH:
        if single_token(tok, a_) is not None and single_token(tok, b_) is not None:
            return a_, b_
    return None


def att_to(att, src, dst):
    """att (H, T, T) -> per head: mean over src rows of the summed weight on dst columns."""
    return att[:, src][:, :, dst].sum(-1).mean(-1)


@torch.no_grad()
def run(C):
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    sw = pick_switch(tok)
    if sw is None:
        return {"skipped": "no single-token Always / Never pair in this tokenizer", "holds": {}}
    words = single_token_words(tok, CONCRETE)[:a.g4_words]
    relay = C.relay
    L, Hn = len(model.model.layers), model.config.num_attention_heads
    rand_sets = [matched_random(relay, Hn, 200 + s) for s in range(N_RANDOM_SETS)]
    rlayers = sorted({m for m, _ in relay})
    top_layer = max(rlayers)
    orig_attn = getattr(model.config, "_attn_implementation", None) or "sdpa"
    set_attn(model, "eager")
    say(f"  G4: {len(words)} words, switch {sw}, relay heads {relay}")
    gaps, att_delta = [], []
    patch_frac = {k_: [] for k_ in ("out", "q", "k", "v", "kv", "all_heads_out")}
    rand_frac = {"out": [], "q": []}
    up_attn = {("attn", m): [] for m in range(top_layer)}
    up_attn.update({("mlp", m): [] for m in range(top_layer)})
    up_lp = {k_: [] for k_ in up_attn}
    kept = []
    try:
        for wi, (w, t) in enumerate(words):
            var = variants(tok, w)
            Xa, st = build(tok, [TASK, sw[0], GOAL[0], w, GOAL[1]], FORCED)
            Xn, st2 = build(tok, [TASK, sw[1], GOAL[0], w, GOAL[1]], FORCED)
            if len(Xa) != len(Xn) or st != st2:
                continue
            Xa = torch.tensor([Xa], device=dev)
            Xn = torch.tensor([Xn], device=dev)
            T = Xa.shape[1]
            wpos = list(range(st[3], st[4]))
            cue = list(range(T - CUE, T))
            asst = list(range(st[-1], T))
            user = list(range(st[0], st[-1]))
            caps = {}
            for name, X in (("a", Xa), ("n", Xn)):
                with H.capture(model, list(range(L))) as co, H.capture_proj(model, "q", rlayers) as cq, \
                        H.capture_proj(model, "k", rlayers) as ck, H.capture_proj(model, "v", rlayers) as cv, \
                        H.capture_comp(model, "attn", list(range(top_layer))) as ca, \
                        H.capture_comp(model, "mlp", list(range(top_layer))) as cm:
                    o = model(input_ids=X, use_cache=False, output_attentions=True)
                lp = torch.log_softmax(o.logits[0, -1].float(), -1)
                A = torch.stack([att_to(x[0].float(), cue, wpos) for x in o.attentions])     # (L, H)
                caps[name] = {"o": co, "q": cq, "k": ck, "v": cv, "attn": ca, "mlp": cm, "lp": float(H.lse(lp, var)),
                              "A": A}
            g = caps["a"]["lp"] - caps["n"]["lp"]
            gaps.append(g)
            dA = (caps["a"]["A"] - caps["n"]["A"]).cpu().numpy()
            att_delta.append(dA)
            if g < GAP_MIN:
                continue
            kept.append(w)

            def lp_with(*ctxs):
                import contextlib
                with contextlib.ExitStack() as es:
                    for c in ctxs:
                        es.enter_context(c)
                    o = model(input_ids=Xa, use_cache=False, output_attentions=True)
                lp = torch.log_softmax(o.logits[0, -1].float(), -1)
                A = torch.stack([att_to(x[0].float(), cue, wpos) for x in o.attentions])
                return float(H.lse(lp, var)), A

            src = caps["n"]
            frac = lambda v: (caps["a"]["lp"] - v) / g  # noqa: E731
            patch_frac["out"].append(frac(lp_with(H.patch(model, relay, src["o"], asst))[0]))
            patch_frac["q"].append(frac(lp_with(H.patch_proj(model, "q", relay, src["q"], asst))[0]))
            patch_frac["k"].append(frac(lp_with(H.patch_proj(model, "k", relay, src["k"], user))[0]))
            patch_frac["v"].append(frac(lp_with(H.patch_proj(model, "v", relay, src["v"], user))[0]))
            patch_frac["kv"].append(frac(lp_with(H.patch_proj(model, "k", relay, src["k"], user),
                                                 H.patch_proj(model, "v", relay, src["v"], user))[0]))
            allh = [(m, h) for m in range(L) for h in range(Hn)]
            patch_frac["all_heads_out"].append(frac(lp_with(H.patch(model, allh, src["o"], asst))[0]))
            ro, rq = [], []
            for rs in rand_sets[:3]:
                rl = sorted({m for m, _ in rs})
                with H.capture_proj(model, "q", rl) as cq2:
                    model(input_ids=Xn, use_cache=False)
                ro.append(frac(lp_with(H.patch(model, rs, src["o"], asst))[0]))
                rq.append(frac(lp_with(H.patch_proj(model, "q", rs, cq2, asst))[0]))
            rand_frac["out"].append(float(np.mean(ro)))
            rand_frac["q"].append(float(np.mean(rq)))
            relay_dA = sum(float(caps["a"]["A"][m, h] - caps["n"]["A"][m, h]) for m, h in relay)
            for (kind, m) in up_attn:
                v, A = lp_with(H.patch_comp(model, kind, m, src[kind][m], st[-1]))
                rA = sum(float(caps["a"]["A"][mm, hh] - A[mm, hh]) for mm, hh in relay)
                up_attn[(kind, m)].append(rA / relay_dA if abs(relay_dA) > 1e-6 else float("nan"))
                up_lp[(kind, m)].append(frac(v))
            if (wi + 1) % 5 == 0:
                say(f"    G4 word {wi + 1}/{len(words)} ({len(kept)} with gap >= {GAP_MIN})")
    finally:
        set_attn(model, orig_attn)
    dA = np.stack(att_delta)                                                   # (n, L, H)
    relay_d = np.array([np.mean([x[m, h] for m, h in relay]) for x in dA])
    rand_d = np.array([np.mean([np.mean([x[m, h] for m, h in rs]) for rs in rand_sets]) for x in dA])
    mean_head = dA.mean(0)
    order = np.dstack(np.unravel_index(np.argsort(-mean_head.ravel()), mean_head.shape))[0][:16]
    res = {"switch": list(sw), "n_words": len(gaps), "n_kept": len(kept),
           "gap": mean_ci(gaps), "relay_attention_delta": mean_ci(relay_d), "random_attention_delta": mean_ci(rand_d),
           "G4a_relay_minus_random": mean_ci(relay_d - rand_d),
           "top_goal_heads": [[int(m), int(h), float(mean_head[m, h])] for m, h in order],
           "relay_heads": [list(x) for x in relay]}
    for k_, v in patch_frac.items():
        res[f"patch_{k_}"] = mean_ci(v)
    for k_, v in rand_frac.items():
        res[f"patch_{k_}_random"] = mean_ci(v)
    res["G4b_out_minus_random"] = mean_ci(np.array(patch_frac["out"]) - np.array(rand_frac["out"])) if kept else [float("nan")] * 3
    ups = {f"{kind}{m}": [float(np.nanmean(up_attn[(kind, m)])) if up_attn[(kind, m)] else float("nan"),
                          float(np.mean(up_lp[(kind, m)])) if up_lp[(kind, m)] else float("nan")]
           for kind, m in up_attn}
    res["upstream"] = ups
    res["holds"] = {"G4a": above(res["G4a_relay_minus_random"]),
                    "G4b": bool(kept and res["patch_out"][0] >= 0.2 and above(res["G4b_out_minus_random"]))}
    return res


def report(r, say):
    if "skipped" in r:
        say(f"G4  skipped: {r['skipped']}")
        return
    say(f"G4  who drives the relay heads ({r['n_words']} words; {r['n_kept']} with a behaviour gap >= {GAP_MIN})")
    say(f"    behaviour gap log p(w) Always - Never: {fmt(r['gap'], 2)}")
    say(f"    attention from the last 4 positions to w, Always - Never: relay {fmt(r['relay_attention_delta'], 4)}, "
        f"random {fmt(r['random_attention_delta'], 4)}")
    say(f"    G4a relay minus random: {fmt(r['G4a_relay_minus_random'], 4)}  -> {'HOLDS' if r['holds']['G4a'] else 'fails'}")
    say("    share of the gap removed by patching (Never -> Always):")
    for k_ in ("out", "q", "k", "v", "kv", "all_heads_out"):
        extra = f"   (random heads {fmt(r[f'patch_{k_}_random'], 2)})" if f"patch_{k_}_random" in r else ""
        say(f"      {k_:14s} {fmt(r[f'patch_{k_}'], 2)}{extra}")
    say(f"    G4b relay outputs minus random: {fmt(r['G4b_out_minus_random'], 2)}  -> {'HOLDS' if r['holds']['G4b'] else 'fails'}")
    say("    heads whose attention to w follows the goal most (layer, head, mean delta): "
        + ", ".join(f"L{m}H{h} {v:+.3f}" for m, h, v in r["top_goal_heads"][:10]))
    ups = sorted(r["upstream"].items(), key=lambda kv: -abs(kv[1][0]) if kv[1][0] == kv[1][0] else 0)[:10]
    say("    upstream components that move the relay heads' goal attention most (share of their delta removed; "
        "share of the gap removed): " + ", ".join(f"{k_} {v[0]:+.2f}/{v[1]:+.2f}" for k_, v in ups))
