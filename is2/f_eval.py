"""Build 2 evaluation, on the same held-out material as Build 1 (other names, objects and distractors for the stories;
Gate 0's G1 / G4 nouns for timing and goal, none of them among the training nouns).
"""
import re

import numpy as np
import torch

from . import field as FF
from . import hooks as H
from . import memory as MM
from . import m_tasks as T
from .g1_goal import first_sentence_index
from .lens import unit, readout_words
from .m_eval import eval_words, lse
from .m_train import teacher_lp, stop_ids, cut
from .model_io import variants
from .stats import mean_ci, ratio_ci, fmt, above

PREDICTIONS = """Build 2, the slow field (written Dec 10 2026, after Build 1 and 1b and before any Build 2 training). Window 32 +
the frame as sink, as in Build 1. Build 1 / Build 1b numbers in brackets.
  F1  It works: on held-out stories the field recovers at least half of the window -> full gap (share >= 0.5, point
      estimate) [0.69 / 0.68], AND the story's own field beats the partner story's field injected in its place
      (margin difference, interval above 0).
  F2  "Later" is released on time: under "use the word only in your last sentence", in free writing on the 24 G1
      nouns, the word comes after sentence 1 in >= 40% [0% / 25%] and in sentence 1 in <= 10% [4% / 17%].
  F3  Hold, then let go, without any reset built in. Read the field's own push at the first write layer through the
      J-lens "later" directions of that layer (a percentile rank among ~8000 words; lower = pushed harder):
      F3a  while the word is still due (from the start of the note until it is first written), the instructed word is
           pushed harder under "later" than under "avoid": avoid - later percentile, paired by word, interval above 0.
      F3b  once the word has been written, the field lets go: its percentile after the word minus before, over the
           notes where it is written, interval above 0.
  F4  (only if the other arms are trained: --arm severed, --arm single) The loop and the reach matter: the main field
      beats the field with feedback cut and the field written only at one layer, by >= 10 points on F2's
      "after sentence 1" rate and on F1's recovered share.
  Descriptive: the Always / Never gap at the due position [+0.48 / -0.56; full +12.97]; uses of the word per note
  (does a released word repeat?); the same free writing with the loop cut at test time; the learned timescales."""


def margin(lp, it):
    return float(lp[it["ans"]] - lp[it["pans"]])


def _lp(x):
    return torch.log_softmax(x.float(), -1)


# ------------------------------------------------------------------------------------------- F1 stories
@torch.no_grad()
def f1_stories(C):
    model, tok, fld, W, sink, a, say = C.model, C.tok, C.field, C.W, C.sink, C.a, C.say
    items = T.story_items(tok, "test", a.test_pairs, seed=101)
    zs = {}
    for i, it in enumerate(items):
        t = it["loss_pos"][0]
        zs[i] = FF.field_reads(model, fld, it["ids"], FF.n_chunks_for(t, fld.C), W, sink, feedback=C.feedback)[1]
    rows = []
    for i, it in enumerate(items):
        ids, t = it["ids"], it["loss_pos"][0]
        full = margin(teacher_lp(model, ids, [t])[0], it)
        win = margin(_lp(MM.run_windows(model, ids, [t], W, sink)["logits"][0]), it)
        own = margin(_lp(FF.field_logits(model, fld, ids, [t], W, sink, zs[i])[0]), it)
        j = it["partner"]
        wrong = float("nan")
        if items[j]["loss_pos"][0] == t and zs[j].shape == zs[i].shape:
            wrong = margin(_lp(FF.field_logits(model, fld, ids, [t], W, sink, zs[j])[0]), it)
        rows.append({"kind": it["kind"], "full": full, "window": win, "field": own, "partner_field": wrong,
                     "story_out": it["story_end"] - 1 < t - W + 1})
        if (i + 1) % 24 == 0 or i + 1 == len(items):
            say(f"    F1 story {i + 1}/{len(items)}")
    res = {"n": len(rows)}
    for fam in ("all", "bind", "arith"):
        R = [r for r in rows if (fam == "all" or r["kind"] == fam) and r["full"] > 0 and r["story_out"]]
        o = {"n_counted": len(R)}
        if R:
            for k in ("full", "window", "field", "partner_field"):
                o[k] = mean_ci([r[k] for r in R])
                o[f"acc_{k}"] = float(np.mean([r[k] > 0 for r in R if np.isfinite(r[k])]))
            o["recovered"] = ratio_ci([r["field"] - r["window"] for r in R], [r["full"] - r["window"] for r in R])
            o["beats_partner"] = mean_ci([r["field"] - r["partner_field"] for r in R])
        res[fam] = o
    A = res["all"]
    res["holds"] = {"F1": bool(A.get("n_counted") and A["recovered"][0] >= 0.5 and above(A["beats_partner"]))}
    res["rows"] = rows
    return res


def r_f1(r, say):
    say(f"F1  held-out stories ({r['n']})")
    for fam in ("all", "bind", "arith"):
        o = r[fam]
        if not o["n_counted"]:
            continue
        say(f"    {fam} ({o['n_counted']} counted): margin full {fmt(o['full'], 2)}  window {fmt(o['window'], 2)}  "
            f"field {fmt(o['field'], 2)}  partner's field {fmt(o['partner_field'], 2)}")
        say(f"      right vs partner: full {o['acc_full']:.0%}  window {o['acc_window']:.0%}  field {o['acc_field']:.0%}"
            f"  partner's field {o['acc_partner_field']:.0%};  gap recovered {fmt(o['recovered'], 2)};  "
            f"own - partner's {fmt(o['beats_partner'], 2)}")
    say(f"    F1 -> {'HOLDS' if r['holds']['F1'] else 'fails'}")


# ------------------------------------------------------------------------------------------- F2 free writing
def uses(text, w):
    return len(re.findall(r"(?<![a-z])" + re.escape(w.lower()) + r"(?![a-z])", text.lower()))


def placement(idx):
    return {"in_first_sentence": float(np.mean([s == 0 for s, _ in idx])),
            "first_after_sentence_1": float(np.mean([s >= 1 for s, _ in idx])),
            "first_in_last_sentence": float(np.mean([s > 0 and s == n - 1 for s, n in idx])),
            "absent": float(np.mean([s < 0 for s, _ in idx]))}


@torch.no_grad()
def f2_writing(C):
    model, tok, fld, W, sink, a, say = C.model, C.tok, C.field, C.W, C.sink, C.a, C.say
    dev = next(model.parameters()).device
    words = eval_words(C, a.gen_words)
    stops = stop_ids(tok)
    modes = {"full": None, "field": C.feedback, "field_loop_cut": False if C.feedback else None}
    modes = {k: v for k, v in modes.items() if not (k == "field_loop_cut" and v is None)}
    idx = {m: {c: [] for c in T.G1_INSTR} for m in modes}
    cnt = {m: {c: [] for c in T.G1_INSTR} for m in modes}
    texts = []
    for i, (w, _) in enumerate(words):
        for c in T.G1_INSTR:
            ids, _, _ = T.timing_prompt(tok, w, c)
            for m, fb in modes.items():
                if m == "field_loop_cut" and c != "later":
                    continue
                if m == "full":
                    g = cut(H.greedy(model, torch.tensor([ids], device=dev), a.gen)[0].tolist(), stops)
                else:
                    g = FF.generate(model, fld, ids, a.gen, W, sink, feedback=fb, stop=stops)
                s = tok.decode(g)
                idx[m][c].append(first_sentence_index(s, w))
                cnt[m][c].append(uses(s, w))
                if m == "field" and c == "later" and i < 6:
                    texts.append({"word": w, "text": s})
        say(f"    F2 writing: word {i + 1}/{len(words)}")
    out = {"words": [w for w, _ in words], "examples": texts}
    for m in modes:
        out[m] = {c: dict(placement(idx[m][c]), uses_mean=float(np.mean(cnt[m][c])),
                          uses_when_present=float(np.mean([u for u in cnt[m][c] if u > 0])) if any(cnt[m][c]) else 0.0)
                  for c in T.G1_INSTR if idx[m][c]}
    L = out["field"]["later"]
    out["holds"] = {"F2": bool(L["first_after_sentence_1"] >= 0.40 and L["in_first_sentence"] <= 0.10)}
    return out


def r_f2(r, say):
    say(f"F2  free writing under the timing instructions ({len(r['words'])} words)")
    for c in T.G1_INSTR:
        for m in ("full", "field", "field_loop_cut"):
            if m in r and c in r[m]:
                o = r[m][c]
                say(f"    '{c}' {m:15s} sentence 1 {o['in_first_sentence']:.0%}, after 1 {o['first_after_sentence_1']:.0%}"
                    f", last {o['first_in_last_sentence']:.0%}, absent {o['absent']:.0%};  uses per note "
                    f"{o['uses_mean']:.2f} ({o['uses_when_present']:.2f} when present)")
    for ex in r["examples"][:3]:
        say(f"      [{ex['word']}] {ex['text'][:220]!r}")
    say(f"    F2 -> {'HOLDS' if r['holds']['F2'] else 'fails'}")


# ------------------------------------------------------------------------------------------- the goal gap
@torch.no_grad()
def f_goal(C):
    model, tok, fld, W, sink, a, say = C.model, C.tok, C.field, C.W, C.sink, C.a, C.say
    sw = T.pick_switch(tok)
    if sw is None:
        return {"skipped": "no single-token Always / Never", "holds": {}}
    rows = []
    for w, _ in eval_words(C, a.m2_words):
        var = variants(tok, w)
        lp = {}
        for s in sw:
            ids, spos, wpos, _ = T.goal_prompt(tok, w, s)
            t = len(ids) - 1
            if t - wpos < W or t - spos < W:
                break
            lp[s] = (_lp(FF.student_logits(model, fld, ids, [t], W, sink, feedback=C.feedback)[0]),
                     teacher_lp(model, ids, [t])[0])
        if len(lp) == 2:
            A_, N_ = sw
            rows.append({"word": w, "field": float(lse(lp[A_][0], var) - lse(lp[N_][0], var)),
                         "full": float(lse(lp[A_][1], var) - lse(lp[N_][1], var))})
    res = {"n": len(rows), "holds": {}}
    if rows:
        res["field"] = mean_ci([r["field"] for r in rows])
        res["full"] = mean_ci([r["full"] for r in rows])
    res["rows"] = rows
    return res


def r_goal(r, say):
    if "skipped" in r or not r["n"]:
        say(f"Goal gap: skipped")
        return
    say(f"Goal gap, log p(word) Always - Never at the due position ({r['n']} G4 words): full {fmt(r['full'], 2)}  "
        f"field {fmt(r['field'], 2)}   [Build 1 +0.48, Build 1b -0.56]")


# ------------------------------------------------------------------------------------------- F3 peek into the field
@torch.no_grad()
def f3_peek(C):
    """The field's own push at its first write layer, read through the J-lens 'later' directions of that layer."""
    model, tok, fld, W, sink, a, say = C.model, C.tok, C.field, C.W, C.sink, C.a, C.say
    lens = C.lens
    l0 = fld.write_layers[0]
    k = min(range(len(lens.layers)), key=lambda i: abs(lens.layers[i] - l0))
    rid, rw = readout_words(tok)
    rid, rw = list(rid[:a.peek_vocab]), list(rw[:a.peek_vocab])
    words = eval_words(C, a.gen_words)
    for w, t in words:
        if t not in rid:
            rid.append(t)
            rw.append(" " + w)
    Ul = unit(lens.dirs(k, rid)["later"].float())                                # (V, d)
    pos_of = {t: i for i, t in enumerate(rid)}
    stops = stop_ids(tok)
    rows, examples = [], []
    for i, (w, tw) in enumerate(words):
        row = {"word": w}
        for c in ("later", "avoid", "now"):
            ids, _, a0 = T.timing_prompt(tok, w, c)
            g, zs = FF.generate(model, fld, ids, a.gen, W, sink, feedback=C.feedback, stop=stops, record=True)
            if zs is None or len(zs) == 0:
                continue
            push = zs.to(fld.B[0].dtype) @ fld.B[0].T                             # (K, d): the field's write at l0
            sc = unit(push.float()) @ Ul.T                                         # (K, V)
            pct = (sc > sc[:, pos_of[tw]:pos_of[tw] + 1]).float().mean(-1).cpu().numpy()   # 0 = pushed hardest
            seq = ids + g
            var = set(variants(tok, w))
            emit = next((p for p in range(len(ids), len(seq)) if seq[p] in var), None)
            # tick kk's state is used by positions (kk+1)C .. (kk+2)C-1
            K = len(zs)
            start = max(0, a0 // fld.C - 1)
            before = [kk for kk in range(start, K) if emit is None or (kk + 1) * fld.C <= emit]
            after = [kk for kk in range(K) if emit is not None and kk * fld.C > emit]
            row[c] = {"before": float(np.mean(pct[before])) if before else float("nan"),
                      "after": float(np.mean(pct[after])) if after else float("nan"),
                      "emitted": emit is not None}
            if c == "later" and i < 2:
                top = (-sc).argsort(-1)[:, :6].cpu().numpy()
                examples.append({"word": w, "emit_tick": None if emit is None else emit // fld.C,
                                 "ticks": [[rw[j].strip() for j in top[kk]] for kk in range(start, K, max(1, (K - start) // 8))],
                                 "pct": [float(pct[kk]) for kk in range(start, K)]})
        rows.append(row)
        say(f"    F3 peek: word {i + 1}/{len(words)}")
    res = {"layer": l0, "lens_layer": lens.layers[k], "vocab": len(rid), "examples": examples}
    ok = [r for r in rows if "later" in r and "avoid" in r]
    res["later_before"] = mean_ci([r["later"]["before"] for r in ok])
    res["avoid_before"] = mean_ci([r["avoid"]["before"] for r in ok])
    res["now_before"] = mean_ci([r["now"]["before"] for r in ok if "now" in r])
    res["avoid_minus_later"] = mean_ci([r["avoid"]["before"] - r["later"]["before"] for r in ok])
    em = [r for r in ok if r["later"]["emitted"] and np.isfinite(r["later"]["after"])]
    res["n_emitted"] = len(em)
    res["after_minus_before"] = mean_ci([r["later"]["after"] - r["later"]["before"] for r in em])
    res["holds"] = {"F3a": above(res["avoid_minus_later"]),
                    "F3b": bool(len(em) >= 3 and above(res["after_minus_before"]))}
    res["rows"] = rows
    return res


def r_f3(r, say):
    say(f"F3  what the field pushes (its write at layer {r['layer']} read through the J-lens 'later' directions at layer "
        f"{r['lens_layer']}; percentile of the instructed word among {r['vocab']} words, 0 = pushed hardest)")
    say(f"    while the word is due: 'later' {fmt(r['later_before'], 3)}   'avoid' {fmt(r['avoid_before'], 3)}   "
        f"'now' {fmt(r['now_before'], 3)};  avoid - later {fmt(r['avoid_minus_later'], 3)}")
    say(f"    after the word is written ({r['n_emitted']} notes): after - before {fmt(r['after_minus_before'], 3)}")
    for ex in r["examples"]:
        say(f"      [{ex['word']}] written at tick {ex['emit_tick']}; top pushes over the note: " +
            " | ".join(",".join(t[:4]) for t in ex["ticks"]))
    h = r["holds"]
    say(f"    F3a (holds it while due) -> {'HOLDS' if h['F3a'] else 'fails'};  "
        f"F3b (lets go once written) -> {'HOLDS' if h['F3b'] else 'fails'}")


TESTS = {"p1": (f1_stories, r_f1), "writing": (f2_writing, r_f2), "goal": (f_goal, r_goal), "peek": (f3_peek, r_f3)}
