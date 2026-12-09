"""G3. Weak re-entry. Can a thought the model had elsewhere be fed back weakly, so that it changes the
computation without taking it over?

Question (no bridge in it):   "The capital city of the country where the {landmark} stands is"
The bridge is the country. A "thought" is taken from the model itself: its J-lens readout (top 25 words, depth
0.49) at the end of "The {landmark} is located in the country of". That thought is fed back at the last question
position, weakly, at one of two sites:
    emb   the token embedding (the "sensory" end): the readout words' embeddings, weighted
    ws    depth 0.33 (workspace onset): the readout words' J-lens vectors at that depth, weighted
with size gamma x |h| at that site, gamma in GRID. Control: the thought from another landmark whose capital differs.
Measured at the question's last position:
    keep      share of the question's own top-25 readout (depth 0.49) still in the top 25   (retention)
    uptake    share of the thought's top-25 words (those not already in the question's) now in the top 25 (change)
    progress  change of log p(correct capital) with the own thought minus with the other thought   (progress)
    hijack    change of log p(the country itself as the next token): the thought being said instead of used
gamma is chosen on half of the landmarks (largest progress with keep >= 0.8) and scored on the other half.
"""
import numpy as np
import torch

from . import hooks as H
from .lens import unit
from .model_io import enc, parts
from .stats import mean_ci, fmt, above
from .words import LANDMARKS, split_answer

GRID = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
TOPN = 25
KEEP_MIN = 0.8

PREDICTIONS = """G3 (written Dec 9 2026, before any run). Bootstrap over landmarks of the held-out half.
  G3   A non-hijacking window exists: at the gamma chosen on the other half (largest progress with keep >= 0.8),
       progress (own thought minus other thought, change of log p of the correct capital) is >= 0.5 nats with an
       interval above 0, and keep stays >= 0.8. Holds if true at either site (emb or ws); both are reported.
  Descriptive: the full curves of keep, uptake, progress and hijack against gamma; the capacity checks (the model
  answers with the country stated; its own thought contains the country)."""


@torch.no_grad()
def run(C):
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    kr, ks = C.READ_K, C.STEER_K
    lr, ls = C.lens.layers[kr], C.lens.layers[ks]
    RO = C.readout
    items = []
    for lm, country, cap in LANDMARKS:
        q = enc(tok, f"The capital city of the country where the {lm} stands is")
        lead, ans = split_answer(tok, " " + cap)
        _, br = split_answer(tok, " " + country.replace("the ", ""))
        t = enc(tok, f"The {lm} is located in the country of")
        s = enc(tok, f"The {lm} is located in {country}. The capital city of {country} is")
        items.append({"lm": lm, "country": country, "cap": cap, "q": q + lead, "ans": ans, "br": br, "t": t,
                      "stated": s + lead})
    n = len(items)
    caps = [it["cap"] for it in items]
    other = []
    for i in range(n):
        j = (i + n // 2) % n
        while caps[j] == caps[i]:
            j = (j + 1) % n
        other.append(j)
    say(f"  G3: {n} landmarks, readout depth layer {lr}, sites: embedding, layer {ls}")
    emb = parts(model)[2].weight
    th_idx, th_w, mix = [], [], {"emb": [], "ws": []}
    cap_ok, br_in_thought, br_top1 = [], [], []
    base = []
    for it in items:
        X = torch.tensor([it["t"]], device=dev)
        with H.capture_resid(model, [lr]) as c:
            lp = H.logprobs(model, X, [X.shape[1] - 1])[0, 0]
        i_, w_ = RO.top(kr, c[lr][0, -1], TOPN)
        th_idx.append(set(i_.tolist()))
        rid = torch.as_tensor([RO.ids[x] for x in i_.tolist()], device=dev)
        mix["emb"].append(unit((w_[:, None] * emb[rid].float()).sum(0)))
        mix["ws"].append(unit((w_[:, None] * RO.V[ks][i_].float()).sum(0)))
        br_in_thought.append(it["br"] in set(rid.tolist()))
        br_top1.append(int(lp.argmax()) == it["br"])
        Xs = torch.tensor([it["stated"]], device=dev)
        lps = H.logprobs(model, Xs, [Xs.shape[1] - 1])[0, 0]
        cap_ok.append(float(lps[it["ans"]]))
        Xq = torch.tensor([it["q"]], device=dev)
        with H.capture_resid(model, [0, lr, ls]) as c:
            lq = H.logprobs(model, Xq, [Xq.shape[1] - 1])[0, 0]
        oi, _ = RO.top(kr, c[lr][0, -1], TOPN)
        base.append({"lp": lq, "top": set(oi.tolist()), "n0": float(c[0][0, -1].norm()),
                     "ns": float(c[ls][0, -1].norm())})
    G = len(GRID)
    out = {s: {m: np.zeros((n, G)) for m in ("keep", "uptake", "prog_own", "prog_other", "hijack")}
           for s in ("emb", "ws")}
    gam = torch.tensor(GRID, device=dev)[:, None]
    for i, it in enumerate(items):
        Xq = torch.tensor([it["q"]], device=dev).expand(G, -1)
        pos = Xq.shape[1] - 1
        b = base[i]
        for site, layer, norm in (("emb", 0, b["n0"]), ("ws", ls, b["ns"])):
            for which, src in (("own", i), ("other", other[i])):
                vec = gam * norm * mix[site][src][None]
                with H.push(model, layer, pos, vec), H.capture_resid(model, [lr]) as c:
                    lp = H.logprobs(model, Xq, [pos])[:, 0]
                d_ans = (lp[:, it["ans"]] - b["lp"][it["ans"]]).cpu().numpy()
                if which == "own":
                    out[site]["prog_own"][i] = d_ans
                    out[site]["hijack"][i] = (lp[:, it["br"]] - b["lp"][it["br"]]).cpu().numpy()
                    new = th_idx[i] - b["top"]
                    for gi in range(G):
                        ti, _ = RO.top(kr, c[lr][gi, -1], TOPN)
                        ts = set(ti.tolist())
                        out[site]["keep"][i, gi] = len(ts & b["top"]) / TOPN
                        out[site]["uptake"][i, gi] = len(ts & new) / max(len(new), 1)
                else:
                    out[site]["prog_other"][i] = d_ans
        if (i + 1) % 10 == 0 or i + 1 == n:
            say(f"    G3 landmark {i + 1}/{n}")
    res = {"grid": GRID, "n": n, "items": [it["lm"] for it in items],
           "capacity": {"logp_capital_when_country_stated": float(np.mean(cap_ok)),
                        "logp_capital_from_question": float(np.mean([b["lp"][it["ans"]].item()
                                                                     for b, it in zip(base, items)])),
                        "country_in_own_thought_top25": float(np.mean(br_in_thought)),
                        "country_top1_next_in_thought_prompt": float(np.mean(br_top1))}}
    A, B = list(range(0, n, 2)), list(range(1, n, 2))
    holds = False
    for site in ("emb", "ws"):
        o = out[site]
        prog = o["prog_own"] - o["prog_other"]
        curve = {m: o[m].mean(0).tolist() for m in o}
        curve["progress"] = prog.mean(0).tolist()
        okA = [gi for gi in range(G) if o["keep"][A, gi].mean() >= KEEP_MIN]
        if okA:
            gi = max(okA, key=lambda g_: prog[A, g_].mean())
            pB = mean_ci(prog[B, gi])
            kB = float(o["keep"][B, gi].mean())
            h = bool(above(pB) and pB[0] >= 0.5 and kB >= KEEP_MIN)
        else:
            gi, pB, kB, h = None, [float("nan")] * 3, float("nan"), False
        res[site] = {"curve": curve, "chosen_gamma": GRID[gi] if gi is not None else None,
                     "heldout_progress": pB, "heldout_keep": kB, "holds": h,
                     "heldout_uptake": float(o["uptake"][B, gi].mean()) if gi is not None else float("nan"),
                     "heldout_hijack": mean_ci(o["hijack"][B, gi]) if gi is not None else [float("nan")] * 3}
        holds = holds or h
    res["holds"] = {"G3": holds}
    return res


def report(r, say):
    c = r["capacity"]
    say(f"G3  weak re-entry ({r['n']} landmarks)")
    say(f"    capacity: log p(capital) from the question {c['logp_capital_from_question']:.2f}, with the country stated "
        f"{c['logp_capital_when_country_stated']:.2f}; the model's own thought contains the country in "
        f"{c['country_in_own_thought_top25']:.0%} (top-1 next token {c['country_top1_next_in_thought_prompt']:.0%})")
    for site in ("emb", "ws"):
        s = r[site]
        say(f"    site {site}: gamma   " + "  ".join(f"{g:6.2f}" for g in r["grid"]))
        for m in ("keep", "uptake", "progress", "hijack"):
            say(f"      {m:9s}      " + "  ".join(f"{v:+6.2f}" for v in s["curve"][m]))
        say(f"      held-out half at gamma {s['chosen_gamma']}: progress {fmt(s['heldout_progress'], 2)}, keep "
            f"{s['heldout_keep']:.2f}, uptake {s['heldout_uptake']:.2f}, hijack {fmt(s['heldout_hijack'], 2)}"
            f"  -> {'window' if s['holds'] else 'no window'}")
    say(f"    G3 -> {'HOLDS' if r['holds']['G3'] else 'fails'}")
