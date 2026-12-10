"""InnerSpeech2, Build 2: the slow field (ephaptic-coupling-like). See is2/field.py and the README.

    python build2.py                      # train the field (main arm), then F1, F2, the goal gap, F3
    python build2.py --tests peek         # one test only (training is skipped once the field is trained)
    python build2.py --arm severed        # the same field with the loop cut (computed from the window alone)
    python build2.py --arm single         # the same field written at one layer only (layer 9)
    python build2.py --word_set train     # the word tests on the training nouns instead of Gate 0's
    python build2.py --smoke              # tiny random model on CPU (plumbing only)

The frozen model sees only its last 32 tokens (Build 1's window). A 128-number field on a 4-token clock blurs what the
model computes at two middle depths and writes back weakly into four depths. Nothing else is added: no reset, no
executive, no timing controller. Uses Build 1's cached teacher answers (runs/<model>/build1_teacher.json).
Outputs: runs/<model>/field_<arm>.pt, runs/<model>/build2_<arm>_<test>.json, runs/build2_<arm>_results.txt.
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
from is2 import field as FF
from is2 import m_tasks as T
from is2 import f_train, f_eval

ORDER = ["p1", "writing", "goal", "peek"]


def run_model(mid, tag, a, say, smoke=None):
    out = os.path.join(a.runs, tag)
    os.makedirs(out, exist_ok=True)
    if smoke:
        model, tok, sl = smoke
    else:
        from is2.model_io import load
        sp = os.path.join(a.orl, "runs", tag, "slices.pt")
        if not os.path.exists(sp):
            say(f"[{tag}] no offset lens at {sp}; point --orl at OffsetResolvedJspaceLens. Skipping {tag}.")
            return None
        say(f"\n[{tag}] loading {mid}")
        model, tok = load(mid, a.device, a.dtype)
        sl = LZ.load_slices(sp)
    dev = next(model.parameters()).device
    L = model.config.num_hidden_layers
    reads = FF.layers_at(FF.READ_FRACS, L)
    writes = FF.layers_at(FF.WRITE_FRACS[:1] if a.arm == "single" else FF.WRITE_FRACS, L)
    fld = FF.SlowField(model.config.hidden_size, reads, writes, dz=a.dz, chunk=a.chunk).to(dev)
    feedback = a.arm != "severed"
    sink = T.sink_len(tok)
    say(f"[{tag}] arm '{a.arm}': window {a.window} + sink {sink}; field {a.dz} dims, a {a.chunk}-token clock, read at "
        f"layers {reads}, written at layers {writes}, loop {'on' if feedback else 'cut'}")
    log = f_train.train(model, tok, fld, a, out, say, feedback=feedback)
    fld.eval()
    for p in fld.parameters():
        p.requires_grad_(False)
    C = SimpleNamespace(model=model, tok=tok, dev=dev, a=a, say=say, tag=tag, lens=LZ.Lens(model, sl, dev),
                        field=fld, feedback=feedback, W=a.window, sink=sink)
    results = {"train_log": log, "config": f_train.field_config(fld), "timescales": f_train.timescales(fld)}
    for name in a.tests:
        jp = os.path.join(out, f"build2_{a.arm}_{name}{a.suffix}.json")
        if os.path.exists(jp):
            say(f"[{tag}] {name} already done: {jp}")
            results[name] = json.load(open(jp, encoding="utf-8"))
            continue
        t0 = time.time()
        say(f"[{tag}] {name} ...")
        r = f_eval.TESTS[name][0](C)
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
    say(f"InnerSpeech2 Build 2 results, arm '{a.arm}': a slow field on a windowed frozen model")
    if a.word_set == "train":
        say("WORD TESTS ON THE TRAINING NOUNS (--word_set train), not on Gate 0's held-out nouns.")
    say("=" * 100)
    say(f_eval.PREDICTIONS)
    say("=" * 100)
    for tag, res in all_res.items():
        if res is None:
            continue
        c = res["config"]
        say(f"\n##### {tag}: field {c['dz']} dims, {c['chunk']}-token clock, read {c['read_layers']}, "
            f"write {c['write_layers']}")
        lg = res["train_log"]
        if lg:
            say("training KL(full || student), nats per position:  first log -> last log")
            for k in sorted(x for x in lg[-1] if x not in ("step", "minutes", "tau_median", "tau_max")):
                say(f"    {k:14s} {lg[0].get(k, float('nan')):.3f} -> {lg[-1][k]:.3f}")
        ts = res["timescales"]
        q = lambda p: ts[min(len(ts) - 1, int(p * len(ts)))]  # noqa: E731
        say(f"learned timescales (tokens): min {ts[0]:.0f}, quartiles {q(0.25):.0f} / {q(0.5):.0f} / {q(0.75):.0f}, "
            f"max {ts[-1]:.0f}  (started 8 .. 256)")
        for name in a.tests:
            if name in res:
                say("")
                f_eval.TESTS[name][1](res[name], say)
    say("\n" + "=" * 100)
    say("Verdicts")
    for tag, res in all_res.items():
        if res:
            say(f"  {tag}: " + ", ".join(f"{k} {'holds' if h else 'fails'}" for n in a.tests
                                         for k, h in res.get(n, {}).get("holds", {}).items()))
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--arm", default="main", choices=["main", "severed", "single"])
    ap.add_argument("--tests", default=",".join(ORDER))
    ap.add_argument("--orl", default=os.path.join("..", "OffsetResolvedJspaceLens"))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--dz", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=4, help="tokens per tick of the slow clock")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n_loss", type=int, default=16)
    ap.add_argument("--train_words", type=int, default=160)
    ap.add_argument("--gen", type=int, default=72)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--ckpt_every", type=int, default=100)
    ap.add_argument("--test_pairs", type=int, default=24)
    ap.add_argument("--gen_words", type=int, default=24)
    ap.add_argument("--m2_words", type=int, default=48)
    ap.add_argument("--peek_vocab", type=int, default=8000)
    ap.add_argument("--word_set", default="test", choices=["test", "train"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.tests = [t.strip() for t in a.tests.split(",") if t.strip()]
    a.ckpt_name = f"field_{a.arm}.pt"
    a.suffix = "_trainwords" if a.word_set == "train" else ""
    if a.smoke:
        a.runs = os.path.join(a.runs, "smoke")
        a.device, a.dtype = "cpu", "float32"
        a.window, a.dz = 8, 6
        a.steps, a.accum, a.n_loss, a.train_words, a.gen = 6, 2, 4, 6, 24
        a.test_pairs, a.gen_words, a.m2_words, a.peek_vocab, a.log_every, a.ckpt_every = 2, 3, 4, 300, 3, 3
    os.makedirs(a.runs, exist_ok=True)
    live = os.path.join(a.runs, f"build2_{a.arm}_log.txt")

    def say(s=""):
        print(s, flush=True)
        with open(live, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    say(f"\n===== build2.py {time.strftime('%Y-%m-%d %H:%M')}  {' '.join(sys.argv[1:])}")
    all_res = {}
    if a.smoke:
        model, tok, sl, relay, _ = G0.smoke_setup()
        all_res["smoke"] = run_model("smoke", "smoke", a, say, (model, tok, sl))
    else:
        for mid in [m.strip() for m in a.models.split(",") if m.strip()]:
            tag = G0.MODELS.get(mid, mid.split("/")[-1])
            all_res[tag] = run_model(mid, tag, a, say)
    path = os.path.join(a.runs, f"build2_{a.arm}{a.suffix}_results.txt")
    lines = write_report(all_res, a, path)
    say("\n".join(lines))
    say(f"wrote {path}")


if __name__ == "__main__":
    main()
