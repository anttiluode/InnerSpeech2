"""InnerSpeech2, Gate 0: five measurements on a frozen model before anything is built.

ONE command runs all five on Qwen3-1.7B, writes every result as it goes, and can be stopped and restarted at any
point (finished tests are skipped):

    python gate0.py                                   # Qwen3-1.7B, G1..G5 (needs ../OffsetResolvedJspaceLens)
    python gate0.py --models Qwen/Qwen3-1.7B,HuggingFaceTB/SmolLM2-1.7B,allenai/OLMo-2-0425-1B
    python gate0.py --tests g2,g5                     # some tests only
    python gate0.py --smoke                           # tiny random model on CPU (plumbing only, no meaning)

Needs the offset lens that OffsetResolvedJspaceLens already extracted: ../OffsetResolvedJspaceLens/runs/<model>/
slices.pt (and its p37.json for the 8 relay heads). Nothing is re-extracted. Results: runs/gate0_results.txt,
runs/<model>/g1.json ... g5.json, live log runs/gate0_log.txt.

    G1  goal -> timing: does "use w later" (vs "now", vs "don't use w") move the model's own states toward w's
        later-direction, and into the preparatory subspace S?
    G2  preparation + a content-free go: is a push in S quiet now, specific later, released by a generic go,
        and is the release carried by the relay heads?
    G3  weak re-entry: is there a feedback strength at which a thought fed back changes the computation without
        taking it over?
    G4  who drives the relay heads: does an earlier goal change where they look, and which components feed that?
    G5  the interrupted thought: can a saved state (whole, or only its 25-word J-space part) resume an unfinished
        computation after the story is gone?
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from is2 import hooks as H
from is2 import lens as LZ
from is2 import g1_goal, g2_release, g3_reentry, g4_control, g5_resume

MODELS = {"Qwen/Qwen3-1.7B": "Qwen3-1.7B", "HuggingFaceTB/SmolLM2-1.7B": "SmolLM2-1.7B",
          "allenai/OLMo-2-0425-1B": "OLMo-2-1B"}
RELAY_FALLBACK = {   # the paper's top-8 relay heads (OffsetResolvedJspaceLens P37), used if p37.json is missing
    "Qwen3-1.7B": [(18, 12), (17, 6), (15, 8), (10, 6), (24, 2), (14, 4), (16, 5), (19, 6)],
    "SmolLM2-1.7B": [(13, 19), (16, 1), (8, 13), (17, 11), (18, 15), (15, 24), (14, 10), (20, 23)],
    "OLMo-2-1B": [(11, 6), (10, 1), (13, 11), (15, 12), (15, 8), (6, 0), (6, 2), (9, 1)]}
TESTS = {"g1": g1_goal, "g2": g2_release, "g3": g3_reentry, "g4": g4_control, "g5": g5_resume}
STEER_K, READ_K = 3, 5                     # depth indices: 0.33 (push layer), 0.49 (readout / save)
WS = [3, 4, 5, 6, 7, 8]                    # workspace depths 0.33 .. 0.72


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, torch.Tensor):
        return x.tolist()
    if isinstance(x, set):
        return sorted(x)
    return x


def relay_heads(orl, tag):
    p = os.path.join(orl, "runs", tag, "p37.json")
    if os.path.exists(p):
        return [(int(m), int(h)) for m, h, *_ in json.load(open(p))["top_heads"][:8]], p
    return RELAY_FALLBACK.get(tag), "the paper's list"


def preflight(tok, say):
    """Tokenisation facts the tests rely on, printed before anything runs (cheap; read them if a test looks odd)."""
    from is2.model_io import chat_frame, single_token, enc
    from is2.words import CONCRETE, single_token_words, split_answer
    from is2.g4_control import pick_switch
    from is2.g5_resume import SLOTS
    fr = chat_frame(tok)
    say(f"  preflight: chat template {'yes' if fr else 'no (plain Instruction/Response frame)'}"
        + (f"; assistant turn opens with {fr[1][-40:]!r}" if fr else ""))
    say(f"  preflight: {len(single_token_words(tok, CONCRETE))} of {len(CONCRETE)} concrete nouns are one token "
        f"(G1, G4); G4 switch {pick_switch(tok)}; G5 slot {next((x for x in SLOTS if single_token(tok, x)), None)!r}")
    ex = []
    for s_ in (" 5", " red", " Paris", " Kuala Lumpur"):
        lead, first = split_answer(tok, s_)
        ex.append(f"{s_!r} -> lead {[tok.decode([x]) for x in lead]} first {tok.decode([first])!r}")
    say("  preflight: answers " + "; ".join(ex))


def make_context(model, tok, sl, tag, a, say, out, relay):
    dev = next(model.parameters()).device
    d = model.config.hidden_size
    C = SimpleNamespace(model=model, tok=tok, dev=dev, a=a, say=say, tag=tag, d=d, relay=relay,
                        STEER_K=STEER_K, READ_K=READ_K, WS=WS, ctx_passages=None)
    C.lens = LZ.Lens(model, sl, dev)
    kdim = a.kdim or d // 8
    G = LZ.readout_gram(model, os.path.join(out, "readout_gram.pt"))
    C.prep = {}
    stats = {}
    for k in sorted(set(WS + [STEER_K, READ_K])):
        cp = os.path.join(out, f"prep_k{k}_dim{kdim}.pt")
        if os.path.exists(cp):
            sp = torch.load(cp, map_location="cpu")
        else:
            t0 = time.time()
            sp = LZ.prep_space(C.lens, k, G, kdim)
            sp = {kk: (v.cpu() if isinstance(v, torch.Tensor) else v) for kk, v in sp.items()}
            torch.save(sp, cp)
            say(f"  preparatory subspace at depth index {k} (layer {C.lens.layers[k]}): {kdim} dims, "
                f"{time.time() - t0:.0f} s")
        sp["Q"] = sp["Q"].to(dev)
        sp["N"] = sp["N"].to(dev)
        C.prep[k] = sp
        stats[int(C.lens.layers[k])] = {
            "now_influence_in_S_vs_average": sp["now_energy_S"] / max(sp["now_energy_mean"], 1e-30),
            "later_influence_in_S_vs_average": sp["later_energy_S"] / max(sp["later_energy_mean"], 1e-30),
            "R_top": float(sp["ratio"][0]), "R_kdim": float(sp["ratio"][-1]), "R_median_all": float(sp["ratio_all"].median())}
    C.prep_stats = {"kdim": kdim, "per_layer": stats}
    C.lens.clear()                                       # free the per-bin Jacobians (GPU memory)
    rid, rw = LZ.readout_words(tok, a.readout_words)
    C.readout = LZ.Readout(C.lens, rid, rw, sorted(set([STEER_K, READ_K])))

    def hnorm(X, layer, p):
        with torch.no_grad(), H.capture_resid(model, [layer]) as c:
            model(input_ids=X, use_cache=False)
        return float(c[layer][0, p].norm())
    C.hnorm = hnorm
    return C


def run_model(mid, tag, a, say, smoke=None):
    out = os.path.join(a.runs, tag)
    os.makedirs(out, exist_ok=True)
    if smoke:
        model, tok, sl, relay = smoke
        rsrc = "smoke"
    else:
        from is2.model_io import load
        sp = os.path.join(a.orl, "runs", tag, "slices.pt")
        if not os.path.exists(sp):
            say(f"[{tag}] no offset lens at {sp}: run OffsetResolvedJspaceLens's offsetlens.py for this model first "
                f"(or point --orl at that repo). Skipping {tag}.")
            return None
        say(f"\n[{tag}] loading {mid}")
        model, tok = load(mid, a.device, a.dtype)
        say(f"[{tag}] loading the offset lens {sp}")
        sl = LZ.load_slices(sp)
        relay, rsrc = relay_heads(a.orl, tag)
    say(f"[{tag}] relay heads ({rsrc}): {relay}")
    preflight(tok, say)
    C = make_context(model, tok, sl, tag, a, say, out, relay)
    say(f"[{tag}] preparatory subspace S ({C.prep_stats['kdim']} of {C.d} dims): "
        + "; ".join(f"layer {l}: immediate influence {v['now_influence_in_S_vs_average']:.3f}x average, "
                    f"later {v['later_influence_in_S_vs_average']:.2f}x" for l, v in C.prep_stats["per_layer"].items()))
    results = {"prep_stats": C.prep_stats, "relay": [list(x) for x in relay]}
    for name in a.tests:
        jp = os.path.join(out, f"{name}.json")
        if os.path.exists(jp):
            say(f"[{tag}] {name} already done: {jp}")
            results[name] = json.load(open(jp, encoding="utf-8"))
            continue
        t0 = time.time()
        say(f"[{tag}] {name} ...")
        r = TESTS[name].run(C)
        r["minutes"] = (time.time() - t0) / 60
        with open(jp + ".tmp", "w", encoding="utf-8") as f:
            json.dump(jsonable(r), f, indent=1)
        os.replace(jp + ".tmp", jp)
        results[name] = json.load(open(jp, encoding="utf-8"))
        say(f"[{tag}] {name} done in {r['minutes']:.1f} min")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    del model, C
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def write_report(all_res, a, path):
    lines = []
    say = lines.append
    say("InnerSpeech2 Gate 0 results")
    say("=" * 100)
    say("Predictions (written before any run):")
    for name in a.tests:
        say(TESTS[name].PREDICTIONS)
    say("=" * 100)
    for tag, res in all_res.items():
        if res is None:
            continue
        say(f"\n##### {tag}")
        say(f"relay heads: {res['relay']}")
        ps = res["prep_stats"]
        say(f"preparatory subspace S: {ps['kdim']} dims per layer; " + "; ".join(
            f"L{l}: now-influence {v['now_influence_in_S_vs_average']:.3f}x avg, later {v['later_influence_in_S_vs_average']:.2f}x"
            for l, v in ps["per_layer"].items()))
        for name in a.tests:
            if name in res:
                say("")
                TESTS[name].report(res[name], say)
    say("\n" + "=" * 100)
    say("Verdicts")
    for tag, res in all_res.items():
        if res is None:
            continue
        v = []
        for name in a.tests:
            for k, h in res.get(name, {}).get("holds", {}).items():
                v.append(f"{k} {'holds' if h else 'fails'}")
        say(f"  {tag}: " + ", ".join(v))
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return lines


# ------------------------------------------------------------------------------------------- smoke
class FakeTok:
    """Word-level tokenizer for the tiny CPU model: every ' word', digit and punctuation mark is one token."""

    def __init__(self, vocab_size, seed_words=()):
        import re
        self.re = re.compile(r" ?[A-Za-z]+| ?\d| ?[^\sA-Za-z\d]|\s+")
        self.V = vocab_size
        self.s2i, self.i2s = {}, {}
        for w in seed_words:
            self._id(w)

    def _id(self, s):
        if s not in self.s2i:
            if len(self.s2i) < self.V:
                i = len(self.s2i)
                self.s2i[s] = i
                self.i2s[i] = s
            else:
                return hash(s) % self.V
        return self.s2i[s]

    def encode(self, s, add_special_tokens=False):
        return [self._id(p) for p in self.re.findall(s)]

    def decode(self, ids):
        return "".join(self.i2s.get(int(i), f"<{int(i)}>") for i in ids)

    def __len__(self):
        return self.V


def smoke_setup(seed=0, vocab=640, d=32, L=8, Hn=4):
    import transformers
    from is2.offsets import extract
    from is2.words import CONCRETE, NAMES, COLORS, OBJECTS
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=vocab, hidden_size=d, intermediate_size=2 * d, num_hidden_layers=L,
                                   num_attention_heads=Hn, num_key_value_heads=Hn // 2, max_position_embeddings=512,
                                   head_dim=d // Hn)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    seeds = [" " + w for w in CONCRETE + NAMES + COLORS + OBJECTS] + [" Always", " Never", " ...", " France", " Paris"] \
        + [str(i) for i in range(10)] + [" " + str(i) for i in range(10)]
    tok = FakeTok(vocab, seeds)
    g = np.random.default_rng(seed)
    ctx = [list(map(int, g.integers(0, vocab, 144))) for _ in range(4)]
    depths = np.round(np.linspace(0.10, 0.95, 12), 3)
    layers = [int(round(f * (L - 1))) for f in depths]
    tot, A, n, nA = extract(model, ctx, layers, rows=16, log=lambda s: None)
    nb = 6
    sl = {"JwA": (A[:, :nb] / nA).half(), "JwB": ((tot[:, :nb] - A[:, :nb]) / (n - nA)).half(),
          "Ju": (tot[:, nb:] / n).half(), "nA": nA, "nB": n - nA, "layers": layers}
    relay = [(3, 1), (4, 0), (4, 2), (5, 3), (5, 1), (6, 0), (6, 2), (7, 1)]
    passages = [list(map(int, g.integers(0, vocab, 100))) for _ in range(2)]
    return model, tok, sl, relay, passages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--tests", default="g1,g2,g3,g4,g5")
    ap.add_argument("--orl", default=os.path.join("..", "OffsetResolvedJspaceLens"),
                    help="path of the OffsetResolvedJspaceLens repo (for runs/<model>/slices.pt and p37.json)")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--kdim", type=int, default=0, help="dimension of S (default d/8)")
    ap.add_argument("--readout_words", type=int, default=30000)
    ap.add_argument("--g1_words", type=int, default=60)
    ap.add_argument("--g1_generate", type=int, default=1)
    ap.add_argument("--g2_pairs", type=int, default=50)
    ap.add_argument("--g2_skip", type=int, default=300)
    ap.add_argument("--g2_passages", type=int, default=12)
    ap.add_argument("--g4_words", type=int, default=48)
    ap.add_argument("--g5_items", type=int, default=48, help="stories per family (half of them partners)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.tests = [t.strip() for t in a.tests.split(",") if t.strip()]
    if a.smoke:
        a.runs = os.path.join(a.runs, "smoke")
        a.device, a.dtype = "cpu", "float32"
        a.g1_words, a.g2_pairs, a.g2_skip, a.g4_words, a.g5_items, a.readout_words = 6, 4, 0, 4, 4, 400
        a.g1_generate = 1
    os.makedirs(a.runs, exist_ok=True)
    live = os.path.join(a.runs, "gate0_log.txt")

    def say(s=""):
        print(s, flush=True)
        with open(live, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    say(f"\n===== gate0.py {time.strftime('%Y-%m-%d %H:%M')}  {' '.join(sys.argv[1:])}")
    all_res = {}
    if a.smoke:
        model, tok, sl, relay, passages = smoke_setup()
        smoke = (model, tok, sl, relay)
        import is2.words as W
        W.wikitext_passages = lambda tok_, n, need, exclude=(), seed=7: passages
        g2_release.wikitext_passages = W.wikitext_passages
        all_res["smoke"] = run_model("smoke", "smoke", a, say, smoke)
    else:
        for mid in [m.strip() for m in a.models.split(",") if m.strip()]:
            tag = MODELS.get(mid, mid.split("/")[-1])
            all_res[tag] = run_model(mid, tag, a, say)
    path = os.path.join(a.runs, "gate0_results.txt")
    lines = write_report(all_res, a, path)
    say("\n".join(lines))
    say(f"wrote {path}")


if __name__ == "__main__":
    main()
