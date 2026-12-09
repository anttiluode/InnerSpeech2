"""C2. The efference copy. B2: the country as text in a silent slot works (+4.2 nats over another landmark's
country); the model's own "about to say the country" state does nothing. Hypothesis (Claude, Sol, Neon): a state
that is about to say France is not a state that has seen France; the word has to be converted into its
"was here" form before it can be fed back. C2 compares formats of the same thought, each against the same format
from another landmark whose capital differs, in B2's slot at volume 1:

    "Thought:" [SLOT] " The capital city of the country where the {landmark} stands is"

    text        the country as tokens                                                      (ceiling, B2's control)
    pre@L       the residual at layer L at the end of "The {landmark} is located in the country of"     (B2's state)
    post@L      the residual at layer L at the country's last token in
                "The {landmark} is located in the country of {country}": the state AFTER the word was read (Sol)
    soft_full   the expected embedding sum_i p_i E_i of the model's own next-token distribution at the end of the
                thought prompt (its native output, not converted by sampling)
    soft_top10  the same over its 10 most likely tokens, renormalised (Neon's sharpness levels)
    soft_top1   the embedding of its single most likely token (the model's own hard choice)
    jmix        B2's 25-word J-lens mix
L = depth 0.49 (layer 13, primary, as B2) and 0.33 (layer 9). Measured: own minus other change of log p(capital),
and hijack (change of log p of the country's first token at the end).
"""
import numpy as np
import torch

from . import hooks as H
from .lens import unit
from .model_io import enc, parts, single_token
from .stats import mean_ci, fmt, above
from .words import LANDMARKS, split_answer
from .g5_resume import SLOTS

TOPN = 25

PREDICTIONS = """C2 (written Dec 9 2026 after Gate 0b, before this run). Volume 1; bootstrap over landmarks.
  C2a  Was-here beats about-to-say: at depth 0.49, (own - other) for post-token state minus (own - other) for
       pre-token state is above 0 (interval).
  C2b  A soft efference copy works: soft_top10's own - other is above 0 (interval) and reaches at least half of the
       text ceiling's own - other (point estimate).
  Descriptive: every format at both depths, soft_full and soft_top1, hijack."""


@torch.no_grad()
def run(C):
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    RO = C.readout
    depths = [C.READ_K, C.STEER_K]
    layers = [C.lens.layers[k] for k in depths]
    slot = next((s for s in SLOTS if single_token(tok, s) is not None), None)
    head = enc(tok, "Thought:")
    sid = enc(tok, slot)
    emb = parts(model)[2].weight
    enorm = float(emb[torch.randint(0, emb.shape[0], (4096,), generator=torch.Generator().manual_seed(0))]
                  .float().norm(dim=-1).median())
    items = []
    for lm, country, cap in LANDMARKS:
        lead, ans = split_answer(tok, " " + cap)
        _, br = split_answer(tok, " " + country.replace("the ", ""))
        it = {"lm": lm, "cap": cap, "ans": ans, "br": br,
              "q": enc(tok, f" The capital city of the country where the {lm} stands is") + lead,
              "ctext": enc(tok, " " + country)}
        t = enc(tok, f"The {lm} is located in the country of")
        X = torch.tensor([t], device=dev)
        with H.capture_resid(model, layers) as c:
            lg = model(input_ids=X, use_cache=False).logits[0, -1].float()
        it["pre"] = {l: c[l][0, -1].clone() for l in layers}
        p = torch.softmax(lg, -1)
        it["soft_full"] = (p.to(emb.dtype) @ emb).float()
        v, i = torch.topk(p, 10)
        it["soft_top10"] = (v / v.sum()) @ emb[i].float()
        it["soft_top1"] = emb[int(p.argmax())].float()
        it["top1_is_country"] = int(p.argmax()) == br
        Xp = torch.tensor([t + it["ctext"]], device=dev)
        with H.capture_resid(model, layers) as c:
            model(input_ids=Xp, use_cache=False)
        it["post"] = {l: c[l][0, -1].clone() for l in layers}
        hk = C.lens.layers[C.READ_K]
        if hk not in it["pre"]:
            raise RuntimeError("read depth not captured")
        ri, rw = RO.top(C.READ_K, it["pre"][hk], TOPN)
        rid = torch.as_tensor([RO.ids[x] for x in ri.tolist()], device=dev)
        it["jmix"] = unit((rw[:, None] * emb[rid].float()).sum(0)) * enorm
        items.append(it)
    n = len(items)
    other = []
    for i in range(n):
        j = (i + n // 2) % n
        while items[j]["cap"] == items[i]["cap"]:
            j = (j + 1) % n
        other.append(j)
    say(f"  C2: {n} landmarks; slot {slot!r}; state layers {layers}; the model's own top-1 next token is the country "
        f"in {np.mean([it['top1_is_country'] for it in items]):.0%}")

    def lp_at(ids, edit=None, spos=None):
        X = torch.tensor([ids], device=dev)
        if edit is None:
            return H.logprobs(model, X, [X.shape[1] - 1])[0, 0]
        with H.edit_resid(model, edit[0], spos, edit[1]):
            return H.logprobs(model, X, [X.shape[1] - 1])[0, 0]

    fmts = ["text"] + [f"{k}@{l}" for l in layers for k in ("pre", "post")] + ["soft_full", "soft_top10", "soft_top1", "jmix"]
    rows = []
    for i, it in enumerate(items):
        base_ids = head + sid + it["q"]
        s0 = len(head)
        lp0 = lp_at(base_ids)
        row = {"lm": it["lm"]}
        for who, src in (("own", it), ("other", items[other[i]])):
            for f in fmts:
                if f == "text":
                    lp = lp_at(head + src["ctext"] + it["q"])
                elif "@" in f:
                    kind, l = f.split("@")
                    vec = src[kind][int(l)]
                    lp = lp_at(base_ids, (int(l), lambda h, _k, s=vec: s[None].expand_as(h)), s0)
                else:
                    vec = src[f]
                    lp = lp_at(base_ids, (0, lambda h, _k, s=vec: s[None].expand_as(h)), s0)
                row[f"{f}_{who}"] = float(lp[it["ans"]] - lp0[it["ans"]])
                if who == "own":
                    row[f"{f}_hijack"] = float(lp[it["br"]] - lp0[it["br"]])
        rows.append(row)
        if (i + 1) % 9 == 0 or i + 1 == n:
            say(f"    C2 landmark {i + 1}/{n}")
    res = {"n": n, "layers": layers, "formats": fmts,
           "top1_is_country": float(np.mean([it["top1_is_country"] for it in items]))}
    for f in fmts:
        own = np.array([r[f"{f}_own"] for r in rows])
        oth = np.array([r[f"{f}_other"] for r in rows])
        res[f] = {"own": mean_ci(own), "own_minus_other": mean_ci(own - oth),
                  "hijack": mean_ci([r[f"{f}_hijack"] for r in rows])}
    l0 = layers[0]
    d = [(r[f"post@{l0}_own"] - r[f"post@{l0}_other"]) - (r[f"pre@{l0}_own"] - r[f"pre@{l0}_other"]) for r in rows]
    res["C2a_post_minus_pre"] = mean_ci(d)
    t10, txt = res["soft_top10"]["own_minus_other"], res["text"]["own_minus_other"]
    res["soft_top10_share_of_text"] = float(t10[0] / txt[0]) if abs(txt[0]) > 1e-9 else float("nan")
    res["holds"] = {"C2a": above(res["C2a_post_minus_pre"]),
                    "C2b": bool(above(t10) and res["soft_top10_share_of_text"] >= 0.5)}
    res["rows"] = rows
    return res


def report(r, say):
    say(f"C2  the efference copy ({r['n']} landmarks; the model's own top-1 next token is the country in "
        f"{r['top1_is_country']:.0%})")
    say("    format          log p(capital) own      own - other               hijack (country said)")
    for f in r["formats"]:
        s = r[f]
        say(f"      {f:13s} {fmt(s['own'], 2)}   {fmt(s['own_minus_other'], 2)}   {fmt(s['hijack'], 2)}")
    say(f"    C2a post-token minus pre-token state (own - other, layer {r['layers'][0]}): {fmt(r['C2a_post_minus_pre'], 2)}"
        f"  -> {'HOLDS' if r['holds']['C2a'] else 'fails'}")
    say(f"    C2b soft top-10 reaches {r['soft_top10_share_of_text']:.0%} of the text ceiling"
        f"  -> {'HOLDS' if r['holds']['C2b'] else 'fails'}")
