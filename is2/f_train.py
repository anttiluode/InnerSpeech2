"""Build 2 training: the same teacher, tasks, training nouns and data order as Build 1. The student is the windowed
model under the slow field; only the field learns.

Loss: KL(full context || windowed + field), plain average over the loss positions (Build 1's weighting; 1b's
window-gap weighting starved the goal and arithmetic, see the README), but with 1b's data fix: the positions where the
teacher writes the instructed word are always among a timing draw's loss positions.
"""
import os
import time

import torch

from . import field as FF
from . import memory as MM
from . import m_tasks as T
from .m_train import teacher_lp, teacher_texts, Sampler, kl_rows


def field_config(field):
    return {"read_layers": field.read_layers, "write_layers": field.write_layers, "dz": field.dz, "chunk": field.C}


def timescales(field):
    """learned timescales in tokens (C / alpha), sorted."""
    return sorted((field.C / field.alpha().detach().float().cpu()).tolist())


def train(model, tok, field, a, out, say, feedback=True):
    W, sink = a.window, T.sink_len(tok)
    ck = os.path.join(out, a.ckpt_name)
    words = T.words_ok(tok, T.TRAIN_NOUNS)[:a.train_words]
    texts = teacher_texts(model, tok, words, a.gen, os.path.join(out, "build1_teacher.json"), say)
    words = [w for w in words if all(f"{w}|{c}" in texts for c in T.G1_INSTR)]
    opt = torch.optim.AdamW(field.parameters(), lr=a.lr, weight_decay=0.0)
    step, log = 0, []
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cpu")
        field.load_state_dict(st["field"])
        if st.get("done"):
            say(f"  field already trained ({st['step']} steps): {ck}")
            return st.get("log", [])
        opt.load_state_dict(st["opt"])
        step, log = st["step"], st.get("log", [])
        say(f"  resuming training at step {step}")
    samp = Sampler(tok, words, texts, W, sink, a.n_loss, seed=1000 + step, word_slots=True)
    say(f"  training: {a.steps} steps x {a.accum} draws, window {W} + sink {sink}, field {field.dz} dims on a "
        f"{field.C}-token clock, read layers {field.read_layers}, write layers {field.write_layers}, "
        f"feedback {'on' if feedback else 'CUT'}, {sum(p.numel() for p in field.parameters()) / 1e6:.2f} M parameters")
    acc = {}
    t0 = time.time()
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, (step + 1) / 50)
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            kind, ids, ps = samp.draw()
            if not ps:
                continue
            with torch.no_grad():
                lp_t = teacher_lp(model, ids, ps)
            K = FF.n_chunks_for(max(ps), field.C)
            means, _ = FF.field_reads(model, field, ids, K, W, sink, feedback=feedback)
            zs = field.run(means)
            lg = FF.field_logits(model, field, ids, ps, W, sink, zs)
            loss = kl_rows(lp_t, torch.log_softmax(lg.float(), -1)).mean()
            (loss / a.accum).backward()
            acc.setdefault(kind, []).append(loss.item())
            if step % 25 == 0 and len(acc[kind]) == 1:
                with torch.no_grad():
                    lw = MM.run_windows(model, ids, ps, W, sink)["logits"]
                    acc.setdefault(kind + "_floor", []).append(
                        float(kl_rows(lp_t, torch.log_softmax(lw.float(), -1)).mean()))
        torch.nn.utils.clip_grad_norm_(field.parameters(), 1.0)
        opt.step()
        step += 1
        if step % a.log_every == 0 or step == a.steps:
            row = {"step": step, "minutes": (time.time() - t0) / 60}
            row.update({k: sum(v) / len(v) for k, v in acc.items() if v})
            ts_ = timescales(field)
            row["tau_median"], row["tau_max"] = ts_[len(ts_) // 2], ts_[-1]
            log.append(row)
            say(f"    step {step}: " + ", ".join(f"{k} {v:.3f}" for k, v in row.items()
                                                 if k not in ("step", "minutes", "tau_median", "tau_max"))
                + f"  | timescales median {row['tau_median']:.0f}, max {row['tau_max']:.0f} tokens"
                + f"  ({row['minutes']:.1f} min)")
            acc = {}
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save({"field": field.state_dict(), "opt": opt.state_dict(), "step": step, "log": log,
                        "done": step >= a.steps, "config": field_config(field)}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    return log
