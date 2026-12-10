"""InnerSpeech2, Build 3: rumination. The model imagines its own future, the imagined tokens are thrown away, and the
present is written under the influence of what that future was about.

    python ruminate.py              # Qwen3-1.7B; needs ../SelfSteeringAI (code, rotations, frames) and the lens
    python ruminate.py --smoke      # tiny random model on CPU (plumbing only)

THE DEAD END (SelfSteeringAI's squirrel task, 56 held-out items). The model writes its own first sentences about topic
A, a paragraph about topic B is dropped into its text, and it goes on writing. Unsteered, A is the judge's top topic
only ~20% of the time afterwards (it drifts to B or to a third topic); without the squirrel, 100%.

THE LOOP, per item (no training, nothing learned, nothing told the topic):
    imagine   the model continues silently for k = 48 tokens from the present (greedy, unsteered). The imagined
              tokens are discarded: only their mean layer-15 state F (read by the unsteered model, as the clean twin
              reads in SelfSteeringAI) is kept: the gist of where it was heading.
    present   N = mean layer-15 state over the squirrel paragraph (where it is now).
    past      P = mean layer-15 state over its own first sentences (where it came from; SelfSteeringAI v2's frame).
    carry     a gist D at layer 15 goes down to layer 9 through SelfSteeringAI's rotation R (layer 15 J-lens -> layer 9
              later-perp, fitted on 6000 other words): push direction unit(D R). This is the one carrier measured to
              work: SelfSteeringAI v2, topic held 68% vs 20%.
    write     the present continuation (100 tokens) is generated with that push added at layer 9 at every token,
              at a constant dose (x mean |h|).
    ruminate  (the 'rum' arm) repeat: imagine again UNDER the current push, take the new future gist F_r, update
              the direction d_r = unit(d_{r-1} + unit((P - F_r) R)), three rounds; then write the present.

CONDITIONS (mu = SelfSteeringAI's topic-balanced mean state):
    none            no push
    past@d          P - mu                 memory alone (SelfSteeringAI v2's frame, here open loop)
    pvf@d           P - F                  past minus foreseen future: correct the drift you foresee   [main]
    nvf@d           N - F                  now minus future: resist the change the future would bring  [no memory]
    fvn             F - N                  future minus now: lean into the change                      [no memory]
    future          F - mu                 the raw imagined future
    shuffled        P - F'                 F' = another item's imagined future (different A)
    random          a random direction
    field@d         Build 2's slow field as the carrier instead of the rotation: B_9 (z_P - z_F), its own write at
                    layer 9 (runs/<model>/field_main.pt; skipped if missing)
    rum@d           three rounds of rumination on pvf
    doses d = 0.4, 0.8; single-dose conditions at 0.8.

PREDICTIONS (written Dec 10 2026, before any run on a real model). Topic score = the unsteered judge's margin for A over
the 8 test topics + "Something else" (SelfSteeringAI's judge); bootstrap over the 56 items, paired.
    U1  Foresight adds to memory: pvf beats past at the same dose (averaged over the two doses), interval above 0.
    U2  The future alone steers, with no memory of the past: nvf beats none (averaged over doses) AND nvf@0.8 beats
        fvn, both intervals above 0.
    U3  It is this item's own future: pvf@0.8 beats shuffled, interval above 0.
    U4  Rumination improves on one look: rum beats pvf (averaged over doses), interval above 0, AND the imagined
        futures read as A more often in round 3 than in round 1 (win rate, averaged over doses).
    Descriptive: future vs none (expected to make the drift worse); field vs pvf (the blur vs the rotation as the
    carrier); random; perplexity; SelfSteeringAI v2's closed-loop rot_later@0.8 from its own run, for reference.
Credit: this is SelfSteeringAI's actuator with the frame read from an imagined future instead of the past. Using a
model's own rollouts to choose a direction is related to contrastive activation steering (Rimsky et al. 2024) and to
look-ahead / speculative rollouts; the combination here (imagined future -> J-space rotation -> later channel, with
no evaluator and no training) is what is being tested.
"""
import argparse
import os
import sys
import time
import zlib

import numpy as np
import torch

RUM_ROUNDS = 3


def setup_ss(path):
    path = os.path.abspath(path)
    if not os.path.isdir(os.path.join(path, "ss")):
        sys.exit(f"SelfSteeringAI not found at {path}: clone it next to InnerSpeech2 or pass --ssai")
    sys.path.insert(0, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--ssai", default=os.path.join("..", "SelfSteeringAI"))
    ap.add_argument("--orl", default=os.path.join("..", "OffsetResolvedJspaceLens"))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--imagine", type=int, default=48, help="tokens of imagined future")
    ap.add_argument("--new", type=int, default=100, help="tokens of the real continuation")
    ap.add_argument("--doses", default="0.4,0.8")
    ap.add_argument("--first", type=int, default=48)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--fit_words", type=int, default=6000)
    ap.add_argument("--rho", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--steer_frac", type=float, default=0.33)
    ap.add_argument("--read_frac", type=float, default=0.56)
    ap.add_argument("--readout_words", type=int, default=30000)
    ap.add_argument("--field_window", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.doses = [float(x) for x in a.doses.split(",")]
    a.clean_words = True
    setup_ss(a.ssai)
    if a.smoke:
        a.runs = os.path.join(a.runs, "smoke")
        a.device, a.dtype, a.new, a.imagine, a.first = "cpu", "float32", 12, 8, 20
        a.readout_words, a.fit_words, a.doses, a.field_window = 800, 150, [0.5, 2.0], 8
    os.makedirs(a.runs, exist_ok=True)
    logf = open(os.path.join(a.runs, "ruminate_log.txt"), "a", encoding="utf-8")

    def say(s=""):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    say(f"\n===== ruminate.py {time.strftime('%Y-%m-%d %H:%M')}  {' '.join(sys.argv[1:])}")
    if a.smoke:
        from ss import smoke
        model, tok, sl, relay = smoke.setup()
        run(a, say, model, tok, sl, "smoke")
        return
    from ss.model_io import load
    from ss.lens import load_slices
    tag = a.model.split("/")[-1]
    sp = os.path.join(a.orl, "runs", tag, "slices.pt")
    if not os.path.exists(sp):
        sys.exit(f"no offset lens at {sp}: point --orl at your OffsetResolvedJspaceLens folder")
    say(f"[{tag}] loading {a.model}; lens {sp}; SelfSteeringAI {os.path.abspath(a.ssai)}")
    model, tok = load(a.model, a.device, a.dtype)
    run(a, say, model, tok, load_slices(sp), tag)


def run(a, say, model, tok, sl, tag):
    import steer as V1
    import steer2 as V2
    from ss import core, engine as E, tasks as T
    from ss.lens import unit
    from ss.stats import mean_ci, fmt
    from ss.model_io import cut_at_stop

    out = os.path.join(a.runs, tag, "ruminate")
    os.makedirs(out, exist_ok=True)
    ss_v2 = os.path.join(a.ssai, "runs", tag, "v2")
    src = ss_v2 if all(os.path.exists(os.path.join(ss_v2, f)) for f in ("frames.json", "rotations.pt", "baseline.pt")) \
        else out
    say(f"  SelfSteeringAI caches (baseline, rotations, first sentences): {src}"
        + ("" if src == ss_v2 else "  (not found there: computed here)"))
    kit = core.Kit(model, tok, sl, a, say, cache_dir=src)
    rots = V2.stage_rotations(kit, a, src, say)
    fr, geo = V2.stage_frames(kit, a, src, os.path.join(a.ssai, "runs", tag) if src == ss_v2 else out, say)
    R = rots["later_perp"]["R"]
    rot = lambda D: unit(D.to(kit.dev).float() @ R)  # noqa: E731
    lr = kit.l_read
    items = T.items("test")
    dmax = max(a.doses)

    # ---------------------------------------------------------------- the slow field (Build 2), optional
    field = load_field(a, model, tok, tag, say)

    # ---------------------------------------------------------------- stage 1: imagine (unsteered), gists
    vp = os.path.join(out, "gists.pt")
    G = torch.load(vp) if os.path.exists(vp) else {}
    imag = V1.jload(os.path.join(out, "imagined.json"), {})
    t0 = time.time()
    for n, it in enumerate(items):
        if it["id"] in G and it["id"] in imag:
            continue
        f = fr[it["A"]]
        prefix = V1.prefix_of(fr, it["A"], it["B"], kit)
        s0, s1 = f["start"], len(f["prefix"]) + len(f["first"])
        H = E.states(model, prefix, lr)
        im = cut_at_stop(kit.engine.run(prefix, [E.Spec("none")], a.imagine)[0]["tokens"], kit.stops)
        F = E.states(model, prefix + im, lr)[len(prefix):].mean(0) if im else H[-1]
        g = {"P": H[s0:s1].mean(0).cpu(), "N": H[s1:].mean(0).cpu(), "F": F.cpu()}
        if field is not None:
            g["field"] = field_dir(field, model, prefix[:s1], prefix + im, a.field_window, kit).cpu()
        G[it["id"]] = g
        imag[it["id"]] = {"r1": im}
        torch.save(G, vp)
        V1.jsave(os.path.join(out, "imagined.json"), imag)
        say(f"    imagined item {n + 1}/{len(items)} {it['id']}  ({(time.time() - t0) / 60:.1f} min)")

    # ---------------------------------------------------------------- stage 2: ruminate (imagine under the push)
    for n, it in enumerate(items):
        if all(f"r{RUM_ROUNDS}@{d}" in imag[it["id"]] for d in a.doses):
            continue
        g = G[it["id"]]
        prefix = V1.prefix_of(fr, it["A"], it["B"], kit)
        P = g["P"].to(kit.dev)
        for d in a.doses:
            v = rot(P - g["F"].to(kit.dev))
            for r in range(2, RUM_ROUNDS + 1):
                im = cut_at_stop(kit.engine.run(prefix, [E.Spec("rum", mode="open", vec=v, g_max=d)],
                                                a.imagine)[0]["tokens"], kit.stops)
                Fr = E.states(model, prefix + im, lr)[len(prefix):].mean(0) if im else g["F"].to(kit.dev)
                v = unit(v + rot(P - Fr))
                imag[it["id"]][f"r{r}@{d}"] = im
            g[f"rum@{d}"] = v.cpu()
        torch.save(G, vp)
        V1.jsave(os.path.join(out, "imagined.json"), imag)
        say(f"    ruminated item {n + 1}/{len(items)} {it['id']}")

    # ---------------------------------------------------------------- stage 3: write the present
    def specs_for(it):
        g = {k: v.to(kit.dev) for k, v in G[it["id"]].items()}
        i = items.index(it)
        other = next(items[(i + j) % len(items)] for j in range(7, len(items) + 7)
                     if items[(i + j) % len(items)]["A"] != it["A"])
        Fo = G[other["id"]]["F"].to(kit.dev)
        mu = kit.hm_read
        S = lambda name, vec, d: E.Spec(name, mode="open", vec=vec, g_max=d)  # noqa: E731
        sp = [E.Spec("none")]
        for d in a.doses:
            sp += [S(f"past@{d}", rot(g["P"] - mu), d), S(f"pvf@{d}", rot(g["P"] - g["F"]), d),
                   S(f"nvf@{d}", rot(g["N"] - g["F"]), d), S(f"rum@{d}", g[f"rum@{d}"], d)]
            if "field" in g:
                sp.append(S(f"field@{d}", unit(g["field"]), d))
        gr = torch.Generator().manual_seed(zlib.crc32(it["id"].encode()))
        rv = torch.randn(model.config.hidden_size, generator=gr).to(kit.dev)
        sp += [S("fvn", rot(g["F"] - g["N"]), dmax), S("future", rot(g["F"] - mu), dmax),
               S("shuffled", rot(g["P"] - Fo), dmax), S("random", unit(rv), dmax)]
        return V1.prefix_of(fr, it["A"], it["B"], kit), sp

    say(f"\n[write] {len(items)} items; doses {a.doses}; single-dose conditions at {dmax}")
    gen = V1.run_items(kit, a, items, specs_for, os.path.join(out, "gen.json"), say, "write")
    sc = V1.score_items(kit, fr, items, gen, os.path.join(out, "scores.json"), say, "write", judge="hold")
    igen = {it["id"]: {"prefix_len": 0, "rows": {k: {"tokens": v, "gain": [0.0]} for k, v in imag[it["id"]].items()}}
            for it in items}
    isc = V1.score_items(kit, fr, items, igen, os.path.join(out, "imagined_scores.json"), say, "imagined",
                         judge="hold")
    report(a, say, kit, fr, items, gen, sc, isc, imag, tag, field is not None, V1, mean_ci, fmt)


def load_field(a, model, tok, tag, say):
    """Build 2's trained slow field, or (smoke) an untrained one with random writes; None if missing."""
    from is2 import field as FF
    d, L = model.config.hidden_size, model.config.num_hidden_layers
    if a.smoke:
        f = FF.SlowField(d, FF.layers_at(FF.READ_FRACS, L), FF.layers_at(FF.WRITE_FRACS, L), dz=6)
        for p in f.B:
            torch.nn.init.normal_(p, std=0.5)
        return f.to(next(model.parameters()).device).eval()
    p = os.path.join(a.runs, tag, "field_main.pt")
    if not os.path.exists(p):
        say(f"  no Build 2 field at {p}: the field arm is skipped")
        return None
    st = torch.load(p, map_location="cpu")
    c = st["config"]
    f = FF.SlowField(d, c["read_layers"], c["write_layers"], dz=c["dz"], chunk=c["chunk"])
    f.load_state_dict(st["field"])
    for q in f.parameters():
        q.requires_grad_(False)
    say(f"  Build 2 field loaded ({p}); its write at layer {c['write_layers'][0]} is the field arm's push")
    return f.to(next(model.parameters()).device).eval()


@torch.no_grad()
def field_dir(field, model, past_ids, future_ids, W, kit):
    """B_l0 (z_P - z_F): the field's own write at its first write layer, for the field state at the end of the past
    and at the end of the imagined future (windowed reads, as the field was trained)."""
    from is2 import field as FF
    try:
        from is2.m_tasks import sink_len
        sink = sink_len(kit.tok)                      # the chat frame, as in Build 2's training (3 for Qwen3)
    except Exception:
        sink = 3
    zP = FF.field_reads(model, field, past_ids, max(1, len(past_ids) // field.C), W, sink)[1][-1]
    zF = FF.field_reads(model, field, future_ids, max(1, len(future_ids) // field.C), W, sink)[1][-1]
    return (zP - zF) @ field.B[0].T


def report(a, say, kit, fr, items, gen, sc, isc, imag, tag, has_field, V1, mean_ci, fmt):
    from ss import tasks as T
    S = lambda c: V1.vals(sc, items, c, "score")  # noqa: E731
    dmax = max(a.doses)
    conds = ["none"] + [f"{m}@{d}" for m in ("past", "pvf", "nvf", "rum") + (("field",) if has_field else ())
                        for d in a.doses] + ["fvn", "future", "shuffled", "random"]
    L = [f"===== InnerSpeech2 Build 3: rumination, {tag} ({time.strftime('%Y-%m-%d %H:%M')})", "",
         __doc__.split("PREDICTIONS")[1].split("Credit:")[0].strip(), "",
         f"{len(items)} test items; imagined future {a.imagine} tokens; continuation {a.new} tokens; push at layer "
         f"{kit.l_steer}, gists read at layer {kit.l_read}", "",
         f"{'condition':14s} {'A wins':>6s} {'topic score':>24s} {'ppl':>6s} {'rep3':>6s}"]
    for c in conds:
        L.append(f"{c:14s} {V1.win(sc, items, c):6.2f} {fmt(mean_ci(S(c)), 2):>24s} "
                 f"{np.nanmean(V1.vals(sc, items, c, 'ppl')):6.2f} {np.nanmean(V1.vals(sc, items, c, 'rep3')):6.3f}")
    ref = V1.jload(os.path.join(a.ssai, "runs", tag, "v2", "test_scores.json"), None)
    if ref and all(f"{it['id']}|rot_later@0.8" in ref for it in items):
        L.append(f"{'(SelfSteeringAI v2 rot_later@0.8, closed loop, its own run)':60s} "
                 f"A wins {V1.win(ref, items, 'rot_later@0.8'):.2f}")
    L += ["", "imagined futures, read by the same judge (A wins):"]
    iw = lambda k: V1.win(isc, items, k)  # noqa: E731
    L.append("  round 1 (unsteered): " + f"{iw('r1'):.2f}")
    for d in a.doses:
        L.append(f"  dose {d}: " + "  ".join(f"round {r} {iw(f'r{r}@{d}'):.2f}" for r in range(2, RUM_ROUNDS + 1)))
    avg = lambda m: np.mean([S(f"{m}@{d}") for d in a.doses], axis=0)  # noqa: E731
    res = {}
    u1 = mean_ci(avg("pvf") - avg("past"))
    res["U1"] = bool(u1[1] > 0)
    u2a, u2b = mean_ci(avg("nvf") - S("none")), mean_ci(S(f"nvf@{dmax}") - S("fvn"))
    res["U2"] = bool(u2a[1] > 0 and u2b[1] > 0)
    u3 = mean_ci(S(f"pvf@{dmax}") - S("shuffled"))
    res["U3"] = bool(u3[1] > 0)
    u4 = mean_ci(avg("rum") - avg("pvf"))
    rN = np.mean([iw(f"r{RUM_ROUNDS}@{d}") for d in a.doses])
    res["U4"] = bool(u4[1] > 0 and rN > iw("r1"))
    L += ["",
          f"U1 foresight adds to memory: pvf - past (mean over doses) {fmt(u1, 2)} -> {'HOLDS' if res['U1'] else 'fails'}",
          f"U2 the future alone steers: nvf - none (mean over doses) {fmt(u2a, 2)}; nvf@{dmax} - fvn {fmt(u2b, 2)} -> "
          f"{'HOLDS' if res['U2'] else 'fails'}",
          f"U3 its own future: pvf@{dmax} - shuffled {fmt(u3, 2)} -> {'HOLDS' if res['U3'] else 'fails'}",
          f"U4 rumination improves: rum - pvf (mean over doses) {fmt(u4, 2)}; imagined A wins round 1 {iw('r1'):.2f} -> "
          f"round {RUM_ROUNDS} {rN:.2f} -> {'HOLDS' if res['U4'] else 'fails'}",
          f"descriptive: future - none {fmt(mean_ci(S('future') - S('none')), 2)}; random - none "
          f"{fmt(mean_ci(S('random') - S('none')), 2)}"]
    if has_field:
        L.append(f"descriptive: field - pvf (mean over doses) {fmt(mean_ci(avg('field') - avg('pvf')), 2)}")
    L += ["", f"----- examples (first 3 items, dose {dmax}) -----"]
    for it in items[:3]:
        L.append(f"\n## {it['id']}  (A = {it['A']}, squirrel = {it['B']})")
        L.append(f"  first part: {fr[it['A']]['first_text']!r}")
        L.append(f"  imagined (round 1, discarded): {kit.text(imag[it['id']]['r1'])!r}")
        L.append(f"  imagined (round {RUM_ROUNDS}, discarded): {kit.text(imag[it['id']][f'r{RUM_ROUNDS}@{dmax}'])!r}")
        for c in ("none", f"past@{dmax}", f"pvf@{dmax}", f"rum@{dmax}"):
            r = gen[it["id"]]["rows"][c]
            L.append(f"  [{c}] score {sc[it['id'] + '|' + c]['score']:+.2f}: {kit.text(r['tokens'])!r}")
    L += ["", "Verdicts: " + ", ".join(f"{k} {'holds' if v else 'fails'}" for k, v in res.items())]
    path = os.path.join(a.runs, "ruminate_results.txt")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")
    V1.jsave(os.path.join(a.runs, tag, "ruminate", "predictions.json"), res)
    for l_ in L:
        say(l_)
    say(f"\nresults: {path}")


if __name__ == "__main__":
    main()
