"""InnerSpeech2, Gate 0b: three follow-ups that Gate 0's results asked for (still measurement only, frozen model).

    python gate0b.py                      # Qwen3-1.7B, B1..B3 (same setup as gate0.py: ../OffsetResolvedJspaceLens)
    python gate0b.py --tests b2           # one test
    python gate0b.py --smoke              # tiny random model on CPU (plumbing only)

    B1  the goal circuit: do the late "goal heads" (ranked on half the words) carry the Always/Never goal on the other
        half and in a second phrasing, and is mlp18 the hand on their queries (Neon)?
    B2  feedback as a position: the thought in its own silent slot with a volume knob, as text (positive control),
        as the whole state, and as the 25-word J-space mix
    B3  the save file is the cache: how few story positions must stay visible for the model to resume after the
        squirrel, and does J-space know which ones?

Results: runs/gate0b_results.txt, runs/<model>/b1.json ... b3.json, live log runs/gate0b_log.txt. Finished tests are
skipped on a restart.
"""
import argparse
import json
import os
import sys
import time

import torch

import gate0 as G0
from is2 import lens as LZ
from is2 import b1_goal_circuit, b2_silent_slot, b3_cache_thin

TESTS = {"b1": b1_goal_circuit, "b2": b2_silent_slot, "b3": b3_cache_thin}


def run_model(mid, tag, a, say, smoke=None, tests=None):
    tests = tests or TESTS
    out = os.path.join(a.runs, tag)
    os.makedirs(out, exist_ok=True)
    if smoke:
        model, tok, sl, relay = smoke
    else:
        from is2.model_io import load
        sp = os.path.join(a.orl, "runs", tag, "slices.pt")
        if not os.path.exists(sp):
            say(f"[{tag}] no offset lens at {sp}; skipping")
            return None
        say(f"\n[{tag}] loading {mid}")
        model, tok = load(mid, a.device, a.dtype)
        sl = LZ.load_slices(sp)
        relay, _ = G0.relay_heads(a.orl, tag)
    G0.preflight(tok, say)
    C = G0.make_context(model, tok, sl, tag, a, say, out, relay)
    results = {}
    for name in a.tests:
        jp = os.path.join(out, f"{name}.json")
        if os.path.exists(jp):
            say(f"[{tag}] {name} already done: {jp}")
            results[name] = json.load(open(jp, encoding="utf-8"))
            continue
        t0 = time.time()
        say(f"[{tag}] {name} ...")
        r = tests[name].run(C)
        r["minutes"] = (time.time() - t0) / 60
        with open(jp + ".tmp", "w", encoding="utf-8") as f:
            json.dump(G0.jsonable(r), f, indent=1)
        os.replace(jp + ".tmp", jp)
        results[name] = json.load(open(jp, encoding="utf-8"))
        say(f"[{tag}] {name} done in {r['minutes']:.1f} min")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def write_report(all_res, a, path, tests=None, title="InnerSpeech2 Gate 0b results", when="after Gate 0"):
    tests = tests or TESTS
    lines = []
    say = lines.append
    say(title)
    say("=" * 100)
    say(f"Predictions (written {when}, before this run):")
    for name in a.tests:
        say(tests[name].PREDICTIONS)
    say("=" * 100)
    for tag, res in all_res.items():
        if res is None:
            continue
        say(f"\n##### {tag}")
        for name in a.tests:
            if name in res:
                say("")
                tests[name].report(res[name], say)
    say("\n" + "=" * 100)
    say("Verdicts")
    for tag, res in all_res.items():
        if res:
            say(f"  {tag}: " + ", ".join(f"{k} {'holds' if h else 'fails'}" for name in a.tests
                                         for k, h in res.get(name, {}).get("holds", {}).items()))
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return lines


def main(tests=None, name="gate0b", title="InnerSpeech2 Gate 0b results", when="after Gate 0", doc=None):
    tests = tests or TESTS
    ap = argparse.ArgumentParser(description=doc or __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--tests", default=",".join(tests))
    ap.add_argument("--c1_words", type=int, default=48)
    ap.add_argument("--gate1_items", type=int, default=0, help="0 = all 84")
    ap.add_argument("--orl", default=os.path.join("..", "OffsetResolvedJspaceLens"))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--kdim", type=int, default=0)
    ap.add_argument("--readout_words", type=int, default=30000)
    ap.add_argument("--b1_words", type=int, default=200, help="concrete nouns (all single-token ones by default)")
    ap.add_argument("--g5_items", type=int, default=48, help="stories per family for B3")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.tests = [t.strip() for t in a.tests.split(",") if t.strip()]
    if a.smoke:
        a.runs = os.path.join(a.runs, "smoke")
        a.device, a.dtype = "cpu", "float32"
        a.b1_words, a.g5_items, a.readout_words, a.c1_words = 8, 4, 400, 4
        a.gate1_items = a.gate1_items or 0
    os.makedirs(a.runs, exist_ok=True)
    live = os.path.join(a.runs, f"{name}_log.txt")

    def say(s=""):
        print(s, flush=True)
        with open(live, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    say(f"\n===== {name}.py {time.strftime('%Y-%m-%d %H:%M')}  {' '.join(sys.argv[1:])}")
    all_res = {}
    if a.smoke:
        model, tok, sl, relay, _ = G0.smoke_setup()
        all_res["smoke"] = run_model("smoke", "smoke", a, say, (model, tok, sl, relay), tests)
    else:
        for mid in [m.strip() for m in a.models.split(",") if m.strip()]:
            tag = G0.MODELS.get(mid, mid.split("/")[-1])
            all_res[tag] = run_model(mid, tag, a, say, tests=tests)
    path = os.path.join(a.runs, f"{name}_results.txt")
    lines = write_report(all_res, a, path, tests, title, when)
    say("\n".join(lines))
    say(f"wrote {path}")


if __name__ == "__main__":
    main()
