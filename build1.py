"""InnerSpeech2, Build 1: take the shortcut away and see what has to grow.

    python build1.py                    # Qwen3-1.7B: train the memory, then P1, writing, M1, M2, M3
    python build1.py --tests p1,m1      # some measurements only (training is skipped once memory.pt is done)
    python build1.py --smoke            # tiny random model on CPU (plumbing only)
    python build1.py --tests rot        # the rotation check on the trained memory (no training)
    python build1.py --variant 1b       # Build 1b: the same memory retrained, weighted by the window's failure
    python build1.py --tests writing,m2 --word_set train      # the same tests on the memory's own training nouns

Build 1b (is2/m_train.py): each training position weighted by how far the window alone falls from the full model
there (against a running mean), and the slots where the teacher writes the instructed word always included. Its own
checkpoint (memory_1b.pt) and outputs (build1b_*.json, runs/build1b_results.txt); its predictions are B1-B3 below.

Gates 0-1b showed that the frozen model never holds anything because its KV cache is free: it re-reads. Here the model
(still frozen) sees only a short window (W tokens plus the chat frame as an attention sink), so anything older is
gone, and a small trained delta-rule matrix memory at depth 0.33 is the only road back (is2/memory.py). The memory is
trained to make the windowed model behave like the full-context one (is2/m_train.py). Then Gate 0's instruments go on
it (is2/m_eval.py):

    P1       does it work: held-out stories, answer recovered from the memory, own memory vs the partner's
    writing  capacity check: free writing under "first sentence / last sentence / never"
    M1       G1 again: does a "say it later" trace appear in the memory once holding is needed?
    M2       G4 again: with the goal only in the memory, does mlp18 still read it?
    M3       B3 again: does the memory pack the answer when it writes, or store raw facts for the question to use?

Needs ../OffsetResolvedJspaceLens/runs/<model>/slices.pt (the lens, for M1) and, for M2's slot heads,
runs/<model>/b1.json from gate0b.py. Training writes runs/<model>/memory.pt (resumable) and build1_teacher.json;
results go to runs/build1_results.txt and runs/<model>/build1_<test>.json; live log runs/build1_log.txt.
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import torch

import gate0 as G0
from is2 import lens as LZ
from is2 import memory as MM
from is2 import m_tasks as T
from is2 import m_train, m_eval, m_rot

ORDER = ["p1", "writing", "m1", "m2", "m3", "rot"]
TESTS = dict(m_eval.TESTS, rot=(m_rot.rot_check, m_rot.r_rot))

PREDICTIONS_1B = """Build 1b (written Dec 10 2026, after Build 1's results and before any 1b training). Same memory, data order and
test material as Build 1; only the weighting of training positions changes. Build 1's numbers in brackets.
  B1  "Later" is released: in free writing under "only in your last sentence", window + memory puts the word after
      sentence 1 in >= 40% of the 24 G1 words (Build 1: 0%; full context 88%), and in sentence 1 in <= 10% (4%).
  B2  The goal is carried: the Always - Never gap of log p(word) at the due position, window + memory, >= 3 nats with its
      interval above Build 1's +0.48 (full context +12.97).
  B3  Facts are not lost: P1's share of the window -> full gap recovered on held-out stories >= 0.60 (Build 1: 0.69).
  M1, M2, M3 and the rotation check are re-run on 1b as they stand (read beside Build 1's, no new thresholds)."""


def verdicts_1b(res):
    out = {}
    w = res.get("writing", {}).get("memory", {}).get("later")
    if w:
        out["B1"] = bool(w["first_after_sentence_1"] >= 0.40 and w["in_first_sentence"] <= 0.10)
    g = res.get("m2", {}).get("gap")
    if g:
        out["B2"] = bool(g[0] >= 3.0 and g[1] > 0.48)
    p = res.get("p1", {}).get("all", {}).get("recovered")
    if p:
        out["B3"] = bool(p[0] >= 0.60)
    return out


def run_model(mid, tag, a, say, smoke=None):
    out = os.path.join(a.runs, tag)
    os.makedirs(out, exist_ok=True)
    if smoke:
        model, tok, sl, relay = smoke
    else:
        from is2.model_io import load
        sp = os.path.join(a.orl, "runs", tag, "slices.pt")
        if not os.path.exists(sp):
            say(f"[{tag}] no offset lens at {sp}; point --orl at OffsetResolvedJspaceLens. Skipping {tag}.")
            return None
        say(f"\n[{tag}] loading {mid}")
        model, tok = load(mid, a.device, a.dtype)
        sl = LZ.load_slices(sp)
        relay, _ = G0.relay_heads(a.orl, tag)
    dev = next(model.parameters()).device
    lens = LZ.Lens(model, sl, dev)
    layer = lens.layers[a.mem_depth]
    sink = T.sink_len(tok)
    d = model.config.hidden_size
    mem = MM.DeltaMemory(d, a.mem_heads, a.mem_dk, a.mem_dv).to(dev)
    say(f"[{tag}] window {a.window} + sink {sink} (the chat frame), memory at layer {layer} (depth index "
        f"{a.mem_depth}), {a.mem_heads} heads x {a.mem_dk}/{a.mem_dv}")
    log = m_train.train(model, tok, mem, layer, a, out, say)
    if a.variant == "1b":
        say(PREDICTIONS_1B)
    mem.eval()
    for p in mem.parameters():
        p.requires_grad_(False)
    C = SimpleNamespace(model=model, tok=tok, dev=dev, a=a, say=say, tag=tag, lens=lens, WS=G0.WS, relay=relay,
                        mem=mem, layer=layer, W=a.window, sink=sink)
    results = {"train_log": log, "config": m_train.mem_config(mem, layer, a.window, sink)}
    for name in a.tests:
        jp = os.path.join(out, f"{a.prefix}_{name}{a.suffix}.json")
        if os.path.exists(jp):
            say(f"[{tag}] {name} already done: {jp}")
            results[name] = json.load(open(jp, encoding="utf-8"))
            continue
        t0 = time.time()
        say(f"[{tag}] {name} ...")
        r = TESTS[name][0](C)
        r["minutes"] = (time.time() - t0) / 60
        with open(jp + ".tmp", "w", encoding="utf-8") as f:
            json.dump(G0.jsonable(r), f, indent=1)
        os.replace(jp + ".tmp", jp)
        results[name] = json.load(open(jp, encoding="utf-8"))
        say(f"[{tag}] {name} done in {r['minutes']:.1f} min")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def write_report(all_res, a, path):
    lines = []
    say = lines.append
    say(f"InnerSpeech2 Build {a.variant} results: a short window, a trained matrix memory, and Gate 0's instruments on it")
    if a.word_set == "train":
        say("WORD TESTS ON THE MEMORY'S OWN TRAINING NOUNS (--word_set train), not on Gate 0's held-out nouns.")
    say("=" * 100)
    say(m_eval.PREDICTIONS)
    if a.variant == "1b":
        say("-" * 100)
        say(PREDICTIONS_1B)
    say("=" * 100)
    for tag, res in all_res.items():
        if res is None:
            continue
        say(f"\n##### {tag}")
        c = res["config"]
        say(f"window {c['window']} + sink {c['sink']}; memory at layer {c['layer']}, {c['heads']} heads x "
            f"{c['dk']}/{c['dv']}")
        lg = res["train_log"]
        if lg:
            first, last = lg[0], lg[-1]
            ks = [k for k in last if k not in ("step", "minutes")]
            say("training KL(full || student), nats per position:  first log -> last log")
            for k in sorted(ks):
                say(f"    {k:14s} {first.get(k, float('nan')):.3f} -> {last[k]:.3f}")
        for name in a.tests:
            if name in res:
                say("")
                TESTS[name][1](res[name], say)
    say("\n" + "=" * 100)
    say("Verdicts")
    for tag, res in all_res.items():
        if res:
            vs = [(k, h) for n in a.tests for k, h in res.get(n, {}).get("holds", {}).items()]
            if a.variant == "1b":
                vs = list(verdicts_1b(res).items()) + vs
            say(f"  {tag}: " + ", ".join(f"{k} {'holds' if h else 'fails'}" for k, h in vs))
            if "rot" in res:
                say(f"  {tag} rotation check: {res['rot']['verdict']}")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--tests", default=",".join(ORDER))
    ap.add_argument("--orl", default=os.path.join("..", "OffsetResolvedJspaceLens"))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--mem_depth", type=int, default=3, help="lens depth index of the memory site (3 = 0.33)")
    ap.add_argument("--mem_heads", type=int, default=8)
    ap.add_argument("--mem_dk", type=int, default=64)
    ap.add_argument("--mem_dv", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1500, help="optimizer steps")
    ap.add_argument("--accum", type=int, default=4, help="draws per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n_loss", type=int, default=16, help="loss positions per timing / goal draw")
    ap.add_argument("--train_words", type=int, default=160)
    ap.add_argument("--gen", type=int, default=72, help="tokens of free writing")
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--ckpt_every", type=int, default=100)
    ap.add_argument("--test_pairs", type=int, default=24, help="story pairs per family (48 stories each)")
    ap.add_argument("--gen_words", type=int, default=24)
    ap.add_argument("--m1_words", type=int, default=60)
    ap.add_argument("--m2_words", type=int, default=48)
    ap.add_argument("--m2_gap_min", type=float, default=0.5, help="M2 counts words whose gap is at least this")
    ap.add_argument("--variant", default="1", choices=["1", "1b"])
    ap.add_argument("--word_set", default="test", choices=["test", "train"],
                    help="word tests on Gate 0's held-out nouns (test) or on the memory's training nouns (train)")
    ap.add_argument("--ssai", default=os.path.join("..", "SelfSteeringAI"), help="SelfSteeringAI folder (its rotation)")
    ap.add_argument("--read_frac", type=float, default=0.56, help="depth of the rotation's read layer (SelfSteeringAI)")
    ap.add_argument("--rot_words", type=int, default=24, help="G1 words for the rotation check's timing prompts")
    ap.add_argument("--rot_fit_words", type=int, default=6000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.tests = [t.strip() for t in a.tests.split(",") if t.strip()]
    a.weighting = "gap" if a.variant == "1b" else "uniform"
    a.ckpt_name = "memory_1b.pt" if a.variant == "1b" else "memory.pt"
    a.prefix = "build1b" if a.variant == "1b" else "build1"
    a.suffix = "_trainwords" if a.word_set == "train" else ""
    if a.smoke:
        a.runs = os.path.join(a.runs, "smoke")
        a.device, a.dtype = "cpu", "float32"
        a.window, a.mem_heads, a.mem_dk, a.mem_dv = 8, 2, 8, 8
        a.steps, a.accum, a.n_loss, a.train_words, a.gen = 6, 2, 4, 6, 24
        a.test_pairs, a.gen_words, a.m1_words, a.m2_words, a.log_every, a.ckpt_every = 2, 2, 6, 4, 3, 3
        a.m2_gap_min = -1e9
        a.rot_words, a.rot_fit_words = 4, 150
    os.makedirs(a.runs, exist_ok=True)
    live = os.path.join(a.runs, f"{a.prefix}_log.txt")

    def say(s=""):
        print(s, flush=True)
        with open(live, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    say(f"\n===== build1.py {time.strftime('%Y-%m-%d %H:%M')}  {' '.join(sys.argv[1:])}")
    all_res = {}
    if a.smoke:
        model, tok, sl, relay, _ = G0.smoke_setup()
        all_res["smoke"] = run_model("smoke", "smoke", a, say, (model, tok, sl, relay))
    else:
        for mid in [m.strip() for m in a.models.split(",") if m.strip()]:
            tag = G0.MODELS.get(mid, mid.split("/")[-1])
            all_res[tag] = run_model(mid, tag, a, say)
    tail = "_rot" if a.tests == ["rot"] else ""
    path = os.path.join(a.runs, f"{a.prefix}{tail}{a.suffix}_results.txt")
    lines = write_report(all_res, a, path)
    say("\n".join(lines))
    say(f"wrote {path}")


if __name__ == "__main__":
    main()
