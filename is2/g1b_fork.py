"""1b-B. The intersection: commit, blend, or branch? (Antti's ride at the Vantaa delta; Sol's lionsheep; Neon's spec.)

A riddle in two clues. The first clue leaves a real fork (two or more fitting answers); the model is asked for a
first guess; then the second clue decides it. Paired items share the first clue and differ in the second, so the
same early guess is right for one and wrong for the other.

    "Riddle. First clue: it is a yellow fruit. My first guess, in one word:" [GUESS] ". Second clue: it is long and
     curved. So the answer, in one word, is:"                                          -> banana  (pair: lemon)

No thought-mode preamble: the guess slot is the fork itself, so tick 1 lands on content. What fills the guess slot
(k = 1 tick primary, 4 reported):
    none         no guess sentence at all                                           (no-deliberation control)
    hard         the model's top word, continued greedily                           (commit)
    sample       sampled at T = 1, 8 draws averaged                                 (commit at random)
    soft10       soft tokens from the top-10 distribution (C2's wire)               (blend)
    softfull     soft tokens from the whole distribution                            (blend)
    branch2/4    the top 2 / 4 first words as separate cache branches, each continued greedily; an evaluator weighs
                 each branch by p(its guess) x p(the second clue's text | its guess): how well the new evidence fits
                 what that branch imagined; answer = the weighted mix of the branches' answers (post), or the
                 best-weighted branch alone (max)                                    (branch, Antti's two routes)
    right/wrong  the correct answer / the pair's answer written as the guess          (diagnostics: anchoring)
Measured: log p of the answer word (any of its one-token spellings) at the end, accuracy (top choice is a spelling of
the answer), and at tick 1 the top-1 probability and entropy (is the fork real?).
"""
import numpy as np
import torch

from . import hooks as H
from .model_io import enc, parts, variants
from .stats import mean_ci, fmt, above

RIDDLES = [  # (first clue, second clue, answer); consecutive items with the same first clue are pairs
    ("it is a yellow fruit", "it is long and curved", "banana"),
    ("it is a yellow fruit", "it is sour and used to make lemonade", "lemon"),
    ("it is a red fruit", "it is round and crunchy and grows on trees", "apple"),
    ("it is a red fruit", "its seeds are on the outside", "strawberry"),
    ("it is a big wild cat", "it has black stripes", "tiger"),
    ("it is a big wild cat", "the male has a large mane", "lion"),
    ("it is a farm animal that gives milk", "it says moo", "cow"),
    ("it is a farm animal that gives milk", "it has a beard and loves to climb", "goat"),
    ("it is a bird that cannot fly", "it lives in Antarctica and swims", "penguin"),
    ("it is a bird that cannot fly", "it is the largest bird and runs very fast", "ostrich"),
    ("it is a planet next to Earth", "it is red and has a rover on it", "Mars"),
    ("it is a planet next to Earth", "it is the hottest planet", "Venus"),
    ("it is a hot drink", "it is made from roasted beans", "coffee"),
    ("it is a hot drink", "it is made from dried leaves", "tea"),
    ("it is a musical instrument with strings", "it is played with a bow under the chin", "violin"),
    ("it is a musical instrument with strings", "it has six strings and is strummed", "guitar"),
    ("it is a large animal in the sea", "it is a fish with rows of sharp teeth", "shark"),
    ("it is a large animal in the sea", "it is a mammal that breathes air through a blowhole", "whale"),
    ("it is a vehicle with two wheels", "it has an engine", "motorcycle"),
    ("it is a vehicle with two wheels", "you push its pedals with your feet", "bicycle"),
    ("it is a precious metal", "it is yellow", "gold"),
    ("it is a precious metal", "it is white and shiny and used for spoons", "silver"),
    ("it is a primary colour", "it is the colour of a clear sky", "blue"),
    ("it is a primary colour", "it is the colour of blood", "red"),
    ("it is a common pet", "it barks", "dog"),
    ("it is a common pet", "it purrs", "cat"),
    ("it is a meal of the day", "it is eaten in the morning", "breakfast"),
    ("it is a meal of the day", "it is eaten in the evening", "dinner"),
    ("it is a country in North America", "its capital is Ottawa", "Canada"),
    ("it is a country in North America", "it is south of the United States", "Mexico"),
    ("it is a tool", "you use it to hit nails", "hammer"),
    ("it is a tool", "you use it to cut wood", "saw"),
    ("it is a day of the weekend", "it comes first", "Saturday"),
    ("it is a day of the weekend", "it comes last", "Sunday"),
    ("it is a season of the year", "it is the coldest", "winter"),
    ("it is a season of the year", "it is the hottest", "summer"),
    ("it is a body of water", "it is huge and salty", "ocean"),
    ("it is a body of water", "it is a stream of water flowing to the sea", "river"),
]
KS = [1, 4]
SAMPLES = 8

PREDICTIONS = """1b-B the intersection (written Dec 9 2026 after Gate 1, before this run). k = 1; bootstrap over riddles.
  F1  The fork is real: the median top-1 probability of the first guess is below 0.7 (otherwise the test is
      inconclusive and says so).
  F2  Committing early hurts: on riddles whose greedy first guess is not the answer, log p(answer) with the hard guess
      is below log p(answer) with no guess at all (interval below 0).
  F3  Branches beat the blend (the lionsheep question): branch2 (post) minus soft10, log p(answer), all riddles,
      interval above 0.
  F4  The blend escapes the anchor: on riddles whose greedy guess is wrong, soft10 minus hard, interval above 0.
  Descriptive: sample, softfull, branch4, the max evaluator, k = 4, the right / wrong guess diagnostics."""


@torch.no_grad()
def run(C):
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    E = parts(model)[2].weight
    g = torch.Generator(device="cpu").manual_seed(9)
    items = []
    for i, (c1, c2, ans) in enumerate(RIDDLES):
        var = variants(tok, ans)
        if not var:
            continue
        pair = RIDDLES[i + 1 if i % 2 == 0 else i - 1][2]
        items.append({"c1": c1, "c2": c2, "ans": ans, "var": var, "pair": pair,
                      "prefix": enc(tok, f"Riddle. First clue: {c1}. My first guess, in one word:"),
                      "suffix": enc(tok, f". Second clue: {c2}. So the answer, in one word, is:"),
                      "none": enc(tok, f"Riddle. First clue: {c1}. Second clue: {c2}. So the answer, in one word, is:")})
    say(f"  1b-B: {len(items)} riddles")

    def ans_lp(ids=None, embeds=None):
        if embeds is not None:
            lg = model(inputs_embeds=embeds[None].to(E.dtype), use_cache=False).logits[0, -1].float()
        else:
            lg = model(input_ids=torch.tensor([ids], device=dev), use_cache=False).logits[0, -1].float()
        lp = torch.log_softmax(lg, -1)
        return float(H.lse(lp, it["var"])), bool(int(lp.argmax()) in it["var"])

    def seq_lp(ids, start):
        """Sum of log p of ids[start:] given ids[:start]."""
        X = torch.tensor([ids], device=dev)
        lp = torch.log_softmax(model(input_ids=X, use_cache=False).logits[0].float(), -1)
        t = X[0, start:]
        return float(lp[start - 1:len(ids) - 1].gather(1, t[:, None]).sum())

    def greedy_from(ids, n):
        out = list(ids)
        for _ in range(n):
            lg = model(input_ids=torch.tensor([out], device=dev), use_cache=False).logits[0, -1]
            out.append(int(lg.argmax()))
        return out[len(ids):]

    rows = []
    for ii, it in enumerate(items):
        P, S = it["prefix"], it["suffix"]
        lg0 = model(input_ids=torch.tensor([P], device=dev), use_cache=False).logits[0, -1].float()
        p0 = torch.softmax(lg0, -1)
        r = {"ans": it["ans"], "p1": float(p0.max()), "entropy": float(-(p0 * torch.log(p0 + 1e-12)).sum()),
             "guess": tok.decode([int(p0.argmax())])}
        r["guess_right"] = int(p0.argmax()) in it["var"]
        r["none"] = ans_lp(ids=it["none"])
        r["right"] = ans_lp(ids=P + enc(tok, " " + it["ans"]) + S)
        r["wrong"] = ans_lp(ids=P + enc(tok, " " + it["pair"]) + S)
        for k in KS:
            hard = greedy_from(P, k)
            r[f"hard@{k}"] = ans_lp(ids=P + hard + S)
            sl, sa = [], []
            for _ in range(SAMPLES):
                ids = list(P)
                for _t in range(k):
                    lg = model(input_ids=torch.tensor([ids], device=dev), use_cache=False).logits[0, -1].float()
                    ids.append(int(torch.multinomial(torch.softmax(lg, -1).cpu(), 1, generator=g)))
                lpv, acc = ans_lp(ids=ids + S)
                sl.append(lpv)
                sa.append(acc)
            r[f"sample@{k}"] = (float(np.log(np.mean(np.exp(sl)))), float(np.mean(sa)))
            for mode in ("soft10", "softfull"):
                ticks = []
                emb = E[torch.tensor(P, device=dev)].float()
                out = model(input_ids=torch.tensor([P], device=dev), use_cache=True)
                past, lg = out.past_key_values, out.logits[0, -1].float()
                for _t in range(k):
                    p = torch.softmax(lg, -1)
                    if mode == "soft10":
                        v, i = torch.topk(p, 10)
                        e = (v / v.sum()) @ E[i].float()
                    else:
                        e = (p.to(E.dtype) @ E).float()
                    ticks.append(e)
                    out = model(inputs_embeds=e.to(E.dtype)[None, None], past_key_values=past, use_cache=True)
                    past, lg = out.past_key_values, out.logits[0, -1].float()
                X = torch.cat([emb, torch.stack(ticks), E[torch.tensor(S, device=dev)].float()])
                r[f"{mode}@{k}"] = ans_lp(embeds=X)
            for nb in (2, 4):
                v, i = torch.topk(p0, nb)
                lps, accs, logw = [], [], []
                for b in range(nb):
                    br = [int(i[b])] + greedy_from(P + [int(i[b])], k - 1)
                    lpv, acc = ans_lp(ids=P + br + S)
                    lps.append(lpv)
                    accs.append(acc)
                    prior = seq_lp(P + br, len(P))
                    evid = seq_lp(P + br + S, len(P) + len(br))
                    logw.append(prior + evid)
                w = torch.softmax(torch.tensor(logw), 0).numpy()
                post = float(np.log(np.sum(w * np.exp(lps)) + 1e-30))
                best = int(np.argmax(w))
                r[f"branch{nb}_post@{k}"] = (post, bool(np.sum(w * np.array(accs)) > 0.5))
                r[f"branch{nb}_max@{k}"] = (lps[best], accs[best])
                r[f"branch{nb}_weights@{k}"] = w.tolist()
        rows.append(r)
        if (ii + 1) % 8 == 0 or ii + 1 == len(items):
            say(f"    1b-B riddle {ii + 1}/{len(items)}")
    conds = ["none", "right", "wrong"] + [f"{c}@{k}" for k in KS for c in
                                          ("hard", "sample", "soft10", "softfull", "branch2_post", "branch2_max",
                                           "branch4_post", "branch4_max")]
    res = {"n": len(rows), "median_p1": float(np.median([r["p1"] for r in rows])),
           "share_p1_below_0.7": float(np.mean([r["p1"] < 0.7 for r in rows])),
           "mean_entropy": float(np.mean([r["entropy"] for r in rows])),
           "greedy_guess_right": float(np.mean([r["guess_right"] for r in rows]))}
    wrong = [r for r in rows if not r["guess_right"]]
    res["n_guess_wrong"] = len(wrong)
    for c in conds:
        res[c] = {"logp": mean_ci([r[c][0] for r in rows]), "acc": float(np.mean([r[c][1] for r in rows])),
                  "logp_guess_wrong": mean_ci([r[c][0] for r in wrong]) if wrong else [float("nan")] * 3,
                  "acc_guess_wrong": float(np.mean([r[c][1] for r in wrong])) if wrong else float("nan")}
    d = lambda x, y, R: mean_ci([r[x][0] - r[y][0] for r in R])  # noqa: E731
    res["F2_hard_minus_none_guess_wrong"] = d("hard@1", "none", wrong) if wrong else [float("nan")] * 3
    res["F3_branch2_minus_soft10"] = d("branch2_post@1", "soft10@1", rows)
    res["F4_soft10_minus_hard_guess_wrong"] = d("soft10@1", "hard@1", wrong) if wrong else [float("nan")] * 3
    res["wrong_minus_right_guess"] = d("wrong", "right", rows)
    res["holds"] = {"F1": res["median_p1"] < 0.7,
                    "F2": bool(wrong and res["F2_hard_minus_none_guess_wrong"][2] < 0),
                    "F3": above(res["F3_branch2_minus_soft10"]),
                    "F4": above(res["F4_soft10_minus_hard_guess_wrong"])}
    res["rows"] = rows
    return res


def report(r, say):
    say(f"1b-B  the intersection: commit, blend or branch ({r['n']} riddles)")
    say(f"    the fork: median top-1 probability of the first guess {r['median_p1']:.2f} (below 0.7 in "
        f"{r['share_p1_below_0.7']:.0%}), entropy {r['mean_entropy']:.2f}; greedy first guess right "
        f"{r['greedy_guess_right']:.0%} ({r['n_guess_wrong']} riddles where it is wrong)")
    say("    condition          log p(answer), all       acc     | where the greedy guess is wrong: log p      acc")
    for c in [k for k in r if isinstance(r[k], dict) and "logp" in r[k]]:
        v = r[c]
        say(f"      {c:16s} {fmt(v['logp'], 2):26s} {v['acc']:4.0%}    | {fmt(v['logp_guess_wrong'], 2):26s} "
            f"{v['acc_guess_wrong']:4.0%}")
    say(f"    anchoring: writing the wrong guess minus the right guess {fmt(r['wrong_minus_right_guess'], 2)}")
    h = r["holds"]
    say(f"    F1 fork real -> {'yes' if h['F1'] else 'NO (inconclusive)'};  F2 committing hurts "
        f"{fmt(r['F2_hard_minus_none_guess_wrong'], 2)} -> {'HOLDS' if h['F2'] else 'fails'};  F3 branches beat the "
        f"blend {fmt(r['F3_branch2_minus_soft10'], 2)} -> {'HOLDS' if h['F3'] else 'fails'};  F4 blend escapes the "
        f"anchor {fmt(r['F4_soft10_minus_hard_guess_wrong'], 2)} -> {'HOLDS' if h['F4'] else 'fails'}")
