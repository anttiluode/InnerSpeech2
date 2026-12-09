"""B2. Feedback as a position, not a push. In G3 the thought was added into the question's own last position; it
never helped and was said instead of used (hijack). Writing the country as text helped enormously (log p of the
capital -5.18 -> -0.25). B2 gives the thought its own silent position before the question, and makes it weak or
strong with a volume knob: its value vectors are multiplied by v in every layer, so every later position hears
it more or less loudly, while where they look is unchanged.

    "Thought:" [SLOT] " The capital city of the country where the {landmark} stands is"

What goes into the slot (each with the matching control from another landmark whose capital differs):
    text     the country written as tokens (" France")                                  positive control
    state    a single placeholder position whose residual at depth 0.49 is replaced by the model's own state at the
             end of "The {landmark} is located in the country of" (the whole thought, d numbers)
    jmix     a single placeholder position whose embedding is the weighted mix of the top-25 J-lens readout words
             of that same state (25 words): G3's thought, but as a position
    none     the placeholder " ..." untouched                                         baseline
Measured at the last position: progress = log p(capital) minus the baseline (none, v = 1); own minus other;
hijack = change of log p(the country's first token) (the thought said instead of used); keep = overlap of the
top-25 readout with the baseline's.
"""
import contextlib

import numpy as np
import torch

from . import hooks as H
from .lens import unit
from .model_io import enc, parts, single_token
from .stats import mean_ci, fmt, above
from .words import LANDMARKS, split_answer
from .g5_resume import SLOTS

VOLUMES = [0.0, 0.25, 0.5, 1.0, 2.0]
TOPN = 25

PREDICTIONS = """B2 (written Dec 9 2026 after Gate 0, before this run). Volume 1 unless said; bootstrap over landmarks.
  B2a  Positive control: the country as text in the slot raises log p(capital) by at least 1 nat over the baseline,
       and own beats other (interval above 0). (The route works when the information is intact.)
  B2b  The whole thought as a silent position: the state slot, own minus other, interval above 0.
  B2c  The 25-word J-space thought as a silent position: the jmix slot, own minus other, interval above 0.
  Descriptive: the volume curves of progress, hijack and keep for every kind; whether some volume gives progress
  with hijack near zero."""


@torch.no_grad()
def run(C):
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    RO, kr = C.readout, C.READ_K
    lr = C.lens.layers[kr]
    slot = next((s for s in SLOTS if single_token(tok, s) is not None), None)
    head = enc(tok, "Thought:")
    emb = parts(model)[2].weight
    enorm = float(emb[torch.randint(0, emb.shape[0], (4096,), generator=torch.Generator().manual_seed(0))]
                  .float().norm(dim=-1).median())
    items = []
    for lm, country, cap in LANDMARKS:
        lead, ans = split_answer(tok, " " + cap)
        _, br = split_answer(tok, " " + country.replace("the ", ""))
        q = enc(tok, f" The capital city of the country where the {lm} stands is") + lead
        items.append({"lm": lm, "cap": cap, "ans": ans, "br": br, "q": q, "ctext": enc(tok, " " + country),
                      "t": enc(tok, f"The {lm} is located in the country of")})
    n = len(items)
    other = []
    for i in range(n):
        j = (i + n // 2) % n
        while items[j]["cap"] == items[i]["cap"]:
            j = (j + 1) % n
        other.append(j)
    for it in items:                                   # the thought: state at depth 0.49 and its J-space mix
        X = torch.tensor([it["t"]], device=dev)
        with H.capture_resid(model, [lr]) as c:
            model(input_ids=X, use_cache=False)
        h = c[lr][0, -1]
        it["state"] = h.clone()
        i_, w_ = RO.top(kr, h, TOPN)
        rid = torch.as_tensor([RO.ids[x] for x in i_.tolist()], device=dev)
        it["jmix"] = unit((w_[:, None] * emb[rid].float()).sum(0)) * enorm
    say(f"  B2: {n} landmarks, slot {slot!r}, thought state at layer {lr}")
    sid = enc(tok, slot)
    kinds = ["text", "state", "jmix"]
    V = len(VOLUMES)
    res_rows = []

    def measure(ids, spos, edit=None):
        X = torch.tensor([ids], device=dev)
        outs = []
        for v in VOLUMES:
            with contextlib.ExitStack() as es:
                if edit is not None:
                    es.enter_context(H.edit_resid(model, edit[0], spos[0], edit[1]))
                es.enter_context(H.scale_proj(model, "v", spos, v))
                cap = es.enter_context(H.capture_resid(model, [lr]))
                lp = H.logprobs(model, X, [X.shape[1] - 1])[0, 0]
            ti, _ = RO.top(kr, cap[lr][0, -1], TOPN)
            outs.append((lp, set(ti.tolist())))
        return outs

    for i, it in enumerate(items):
        o = items[other[i]]
        base_ids = head + sid + it["q"]
        s0 = [len(head)]
        base = measure(base_ids, s0)
        lp0, top0 = base[VOLUMES.index(1.0)]
        row = {"lm": it["lm"]}

        def score(outs, prefix):
            row[prefix + "_ans"] = [float(lp[it["ans"]] - lp0[it["ans"]]) for lp, _ in outs]
            row[prefix + "_br"] = [float(lp[it["br"]] - lp0[it["br"]]) for lp, _ in outs]
            row[prefix + "_keep"] = [len(t & top0) / TOPN for _, t in outs]

        score(base, "none")
        for who, src in (("own", it), ("other", o)):
            ids = head + src["ctext"] + it["q"]
            score(measure(ids, list(range(len(head), len(head) + len(src["ctext"])))), f"text_{who}")
            score(measure(base_ids, s0, (lr, lambda h, _k, s=src["state"]: s[None].expand_as(h))), f"state_{who}")
            score(measure(base_ids, s0, (0, lambda h, _k, s=src["jmix"]: s[None].expand_as(h))), f"jmix_{who}")
        res_rows.append(row)
        if (i + 1) % 9 == 0 or i + 1 == n:
            say(f"    B2 landmark {i + 1}/{n}")
    res = {"volumes": VOLUMES, "n": n, "slot": slot, "thought_layer": lr}
    vi = VOLUMES.index(1.0)
    for k_ in kinds:
        own = np.array([r[f"{k_}_own_ans"] for r in res_rows])
        oth = np.array([r[f"{k_}_other_ans"] for r in res_rows])
        res[k_] = {"progress_own": own.mean(0).tolist(), "own_minus_other": (own - oth).mean(0).tolist(),
                   "hijack": np.array([r[f"{k_}_own_br"] for r in res_rows]).mean(0).tolist(),
                   "keep": np.array([r[f"{k_}_own_keep"] for r in res_rows]).mean(0).tolist(),
                   "at_v1_own": mean_ci(own[:, vi]), "at_v1_own_minus_other": mean_ci(own[:, vi] - oth[:, vi])}
    res["none"] = {"progress": np.array([r["none_ans"] for r in res_rows]).mean(0).tolist()}
    res["holds"] = {"B2a": bool(res["text"]["at_v1_own"][0] >= 1 and above(res["text"]["at_v1_own_minus_other"])),
                    "B2b": above(res["state"]["at_v1_own_minus_other"]),
                    "B2c": above(res["jmix"]["at_v1_own_minus_other"])}
    res["rows"] = res_rows
    return res


def report(r, say):
    say(f"B2  feedback as a position ({r['n']} landmarks; thought state from layer {r['thought_layer']})")
    say("    volume:                " + "  ".join(f"{v:6.2f}" for v in r["volumes"]))
    say("    none   progress        " + "  ".join(f"{x:+6.2f}" for x in r["none"]["progress"]))
    for k_ in ("text", "state", "jmix"):
        s = r[k_]
        for m, lab in (("progress_own", "progress"), ("own_minus_other", "own - other"), ("hijack", "hijack"),
                       ("keep", "keep")):
            say(f"    {k_:6s} {lab:15s} " + "  ".join(f"{x:+6.2f}" for x in s[m]))
        say(f"    {k_:6s} at volume 1: progress {fmt(s['at_v1_own'], 2)}, own - other {fmt(s['at_v1_own_minus_other'], 2)}")
    h = r["holds"]
    say("    B2a (text, positive control) {}; B2b (whole state) {}; B2c (25-word J-space) {}".format(
        *("HOLDS" if h[k_] else "fails" for k_ in ("B2a", "B2b", "B2c"))))
