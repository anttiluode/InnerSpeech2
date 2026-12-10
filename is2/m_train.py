"""Build 1 training. The teacher is the same frozen model with its full context (the KV cache it normally re-reads);
the student is the windowed model plus the memory. Loss: KL(teacher || student) on the next-token distribution at
positions the window alone cannot handle (t >= sink + W). Only the memory's parameters move.

Each draw is one of: a binding story, an arithmetic story, a timing instruction with the teacher's own answer, or an
Always / Never goal with a forced note (m_tasks). Training material only (TRAIN_NOUNS, training names, objects and
distractors).

Build 1b (weighting="gap"): Build 1 averaged the KL over positions, so the rare positions that carry an intention (the
slot where the "later" word is finally due, the Always / Never word) drowned among positions the window alone already
handles. 1b judges each position against the usual: its weight is how far the window alone falls from the full model
there, KL(full || window), divided by a running mean of that gap over everything seen so far:
    loss = mean_t  [ KL(full || window)_t / running mean ]  *  KL(full || window + memory)_t
And every position where the teacher writes the instructed word is always among a timing draw's loss positions.
(The idea of judging an outcome against the usual one is the old reinforcement-learning baseline; the pointer to try it
here came from the Mimi team's report that it fixed their one-shot memory, zOthix/mimi-brain4-paper. No code shared.)
"""
import json
import os
import random
import time

import torch

from . import hooks as H
from . import memory as MM
from . import m_tasks as T
from .model_io import parts, enc, variants


def teacher_lp(model, ids, ts):
    """log-probs (n, V) of the full-context model at positions ts."""
    dev = next(model.parameters()).device
    base, _, _, _, head = parts(model)
    hs = base(input_ids=torch.tensor([ids], device=dev), use_cache=False).last_hidden_state
    return torch.log_softmax(head(hs[0, ts]).float(), -1)


def stop_ids(tok):
    out = set()
    for s in ("<|im_end|>", "<|endoftext|>"):
        try:
            i = tok.convert_tokens_to_ids(s)
            if isinstance(i, int) and i >= 0:
                out.add(i)
        except Exception:
            pass
    if getattr(tok, "eos_token_id", None) is not None:
        out.add(tok.eos_token_id)
    return out


def cut(ids, stops):
    for i, x in enumerate(ids):
        if x in stops:
            return ids[:i + 1]
    return ids


@torch.no_grad()
def teacher_texts(model, tok, words, gen, path, say):
    """The full-context model's own answers to the timing instructions, for the training words (cached)."""
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    dev = next(model.parameters()).device
    stops = stop_ids(tok)
    out = {}
    t0 = time.time()
    for i, w in enumerate(words):
        for c in T.G1_INSTR:
            ids, _, _ = T.timing_prompt(tok, w, c)
            g = H.greedy(model, torch.tensor([ids], device=dev), gen)[0].tolist()
            out[f"{w}|{c}"] = cut(g, stops)
        if (i + 1) % 20 == 0 or i + 1 == len(words):
            say(f"    teacher answers: {i + 1}/{len(words)} words ({time.time() - t0:.0f} s)")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(path + ".tmp", path)
    return out


class Sampler:
    def __init__(self, tok, words, texts, W, sink, n_loss, seed, word_slots=False):
        self.tok, self.words, self.texts, self.W, self.sink, self.n_loss = tok, words, texts, W, sink, n_loss
        self.word_slots = word_slots
        self.rng = random.Random(seed)
        self.sw = T.pick_switch(tok)

    def draw(self, kind=None):
        rng = self.rng
        kind = kind or rng.choices(["bind", "arith", "timing", "goal"], [0.3, 0.2, 0.3, 0.2])[0]
        lo = self.sink + self.W
        if kind in ("bind", "arith"):
            it = rng.choice(T._story(self.tok, rng, "train", kind, T.TRAIN_DISTRACTORS))
            return kind, it["ids"], [t for t in it["loss_pos"] if t >= lo]
        w = rng.choice(self.words)
        if kind == "timing":
            c = rng.choice(list(T.G1_INSTR))
            ids, _, a0 = T.timing_prompt(self.tok, w, c)
            ids = ids + self.texts[f"{w}|{c}"]
            cand = [t for t in range(a0 - 1, len(ids) - 1) if t >= lo]
            if self.word_slots:                        # the positions that predict the instructed word, always in
                var = set(variants(self.tok, w))
                slots = [t for t in cand if ids[t + 1] in var]
                rest = [t for t in cand if t not in slots]
                ps = sorted(slots + rng.sample(rest, max(0, min(self.n_loss - len(slots), len(rest)))))
                return kind, ids, ps
        else:
            sw = rng.choice(self.sw) if self.sw else ""
            ids, _, _, a0 = T.goal_prompt(self.tok, w, sw)
            cand = [t for t in range(a0, len(ids) - 1) if t >= lo]
            cand = cand + [len(ids) - 1] * max(1, self.n_loss // 4)   # the due position counts more
        ps = sorted(rng.sample(cand, min(self.n_loss, len(cand)))) if cand else []
        return kind, ids, ps


def kl_rows(lp_t, lp_s):
    return (lp_t.exp() * (lp_t - lp_s)).sum(-1)


def train(model, tok, mem, layer, a, out, say):
    """Trains mem in place; checkpoints to out/<a.ckpt_name> (resumes from it). a.weighting: "uniform" (Build 1) or
    "gap" (Build 1b)."""
    W, sink = a.window, T.sink_len(tok)
    gap = getattr(a, "weighting", "uniform") == "gap"
    ck = os.path.join(out, getattr(a, "ckpt_name", "memory.pt"))
    dev = next(model.parameters()).device
    words = T.words_ok(tok, T.TRAIN_NOUNS)[:a.train_words]
    texts = teacher_texts(model, tok, words, a.gen, os.path.join(out, "build1_teacher.json"), say)
    words = [w for w in words if all(f"{w}|{c}" in texts for c in T.G1_INSTR)]
    opt = torch.optim.AdamW(mem.parameters(), lr=a.lr, weight_decay=0.0)
    step, log = 0, []
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cpu")
        mem.load_state_dict(st["mem"])
        if st.get("done"):
            say(f"  memory already trained ({st['step']} steps): {ck}")
            return st.get("log", [])
        opt.load_state_dict(st["opt"])
        step, log = st["step"], st.get("log", [])
        say(f"  resuming training at step {step}")
    samp = Sampler(tok, words, texts, W, sink, a.n_loss, seed=1000 + step, word_slots=gap)
    say(f"  training: {a.steps} steps x {a.accum} draws, window {W} + sink {sink}, memory at layer {layer}, "
        f"{sum(p.numel() for p in mem.parameters()) / 1e6:.2f} M parameters, {len(words)} training words, "
        f"weighting {'window gap (1b)' if gap else 'uniform (1)'}")
    gbar = log[-1].get("gap_mean") if (gap and log) else None   # running mean of the window gap
    acc = {}
    t0 = time.time()
    while step < a.steps:
        lr = a.lr * min(1.0, (step + 1) / 50)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            kind, ids, ps = samp.draw()
            if not ps:
                continue
            with torch.no_grad():
                lp_t = teacher_lp(model, ids, ps)
            Ms, _ = MM.memory_states(mem, model, ids, ps, layer, W, sink)
            lg = MM.run_windows(model, ids, ps, W, sink, mem, layer, Ms)["logits"]
            kl = kl_rows(lp_t, torch.log_softmax(lg.float(), -1))
            if gap:
                with torch.no_grad():
                    lw = MM.run_windows(model, ids, ps, W, sink)["logits"]
                    g = kl_rows(lp_t, torch.log_softmax(lw.float(), -1)).clamp_min(0)
                gm = float(g.mean())
                gbar = gm if gbar is None else 0.99 * gbar + 0.01 * gm
                loss = (g / max(gbar, 1e-6) * kl).mean()
                acc.setdefault(kind + "_floor", []).append(gm)
                acc.setdefault("gap_mean", []).append(gbar)
            else:
                loss = kl.mean()
            (loss / a.accum).backward()
            acc.setdefault(kind, []).append(kl.mean().item())
            if not gap and step % 25 == 0 and len(acc[kind]) == 1:          # the floor, now and then
                with torch.no_grad():
                    lw = MM.run_windows(model, ids, ps, W, sink)["logits"]
                    acc.setdefault(kind + "_floor", []).append(
                        float(kl_rows(lp_t, torch.log_softmax(lw.float(), -1)).mean()))
        torch.nn.utils.clip_grad_norm_(mem.parameters(), 1.0)
        opt.step()
        step += 1
        if step % a.log_every == 0 or step == a.steps:
            row = {"step": step, "minutes": (time.time() - t0) / 60}
            row.update({k: sum(v) / len(v) for k, v in acc.items() if v})
            log.append(row)
            say("    step {step}: ".format(step=step) + ", ".join(
                f"{k} {v:.3f}" for k, v in row.items() if k not in ("step", "minutes"))
                + f"  ({row['minutes']:.1f} min)")
            acc = {}
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save({"mem": mem.state_dict(), "opt": opt.state_dict(), "step": step, "log": log,
                        "done": step >= a.steps, "config": mem_config(mem, layer, W, sink)}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    return log


def mem_config(mem, layer, W, sink):
    return {"heads": mem.Hm, "dk": mem.dk, "dv": mem.dv, "layer": layer, "window": W, "sink": sink}
