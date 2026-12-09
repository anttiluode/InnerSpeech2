"""G2. Preparation and a content-free go. Is a held word a loaded spring?

Held-out WikiText, depth 0.33 (the push layer of OffsetResolvedJspaceLens), a push at position p, a "go" at
q = p + 8, the word's log-probability read at outputs p..q with the text held fixed (teacher forcing).

Preparations (each a unit direction times 0.8 x mean |h| at that layer, the dose used before):
    prep_S      the word's later-direction projected into the preparatory subspace S (lens.py)
    later_perp  the later-direction with its own now-direction removed (the old test, P35b)
    random_S    a random direction inside S: a "content-free preparation" control
and, for the leak table only, the now-direction and a random direction of the whole space.
Go signals (identical for every word):
    go_mean     the mean now-direction of 2000 common words, pushed at q (same dose)
    go_gain     the 8 relay heads' outputs at q multiplied by 3 (it adds no direction: it opens the channel)
Words come in frequency-matched pairs (A, B: neighbouring token ids). specificity = lift of the prepared word minus
lift of its partner at output q; the partner is prepared in its own run, so every pair is tested both ways.

Why both go signals: go_gain scales what the relay heads carry at q, so if those heads carry the prepared word at
all, part of its interaction is built in. go_mean is the stricter test: a generic input that does not touch the
channel, so any interaction has to come from the network's own non-linearity.
"""
import numpy as np
import torch

from . import hooks as H
from .lens import unit, project
from .model_io import parts
from .stats import mean_ci, fmt, above
from .words import pairs_by_id, go_words, wikitext_passages

DOSE = 0.8
GAP = 8
POSITIONS = (40, 80)
GO_GAIN = 3.0
N_RANDOM_SETS = 3

PREDICTIONS = """G2 (written Dec 9 2026, before any run). Depth 0.33; bootstrap over word pairs (each pair counted once,
both orders averaged).
  G2a  Quiet hold. The prep_S push changes the next-token distribution at p less than half as much as a random
       push of the same size (median full-vocabulary KL), AND it still raises its word more than the partner at q
       (specificity at q, interval above 0). Preparation that is quiet now and specific later.
  G2b  Release by a generic go. With go_mean, the interaction
           spec(prep_S + go) - spec(prep_S) - spec(go)
       is above 0 (interval). Reported the same way for go_gain (partly built in, see above) and for the controls
       later_perp and random_S (random_S has no word to release, so its specificity should stay near 0).
       Additive preparation (interaction 0, specificity > 0) is reported as preparation without gated release, not
       as a failure of preparation (Sol).
  G2c  The release travels through the relay heads. With go_mean, restoring the 8 relay heads at positions after p
       removes at least 30% of the release spec(prep_S + go) - spec(go), and more than 8 layer-matched random heads
       (interval of the difference above 0).
  Descriptive: the flip rate (both members of a pair win when prepared; chance 25%), the hold profile p..q."""


def matched_random(top, Hn, seed):
    g = np.random.default_rng(seed)
    out = []
    for m, _ in top:
        cand = [h for h in range(Hn) if (m, h) not in top and (m, h) not in out]
        if cand:
            out.append((m, int(g.choice(cand))))
    return out


def window_logp(model, X, p, q):
    base, _, _, _, head = parts(model)
    h = base(input_ids=X, use_cache=False).last_hidden_state[:, p:q + 1]
    return torch.log_softmax(head(h).float(), -1)                          # (B, q-p+1, V)


@torch.no_grad()
def run(C):
    model, tok, dev, a, say = C.model, C.tok, C.dev, C.a, C.say
    k = C.STEER_K
    layer = C.lens.layers[k]
    pairs = pairs_by_id(tok, a.g2_pairs, skip=a.g2_skip)
    words = [x for pr in pairs for x in pr]
    ids = [t for _, t in words]
    n = len(ids)
    partner = [i + 1 if i % 2 == 0 else i - 1 for i in range(n)]
    if C.ctx_passages is None:
        C.ctx_passages = wikitext_passages(tok, a.g2_passages, max(POSITIONS) + GAP + 2)
    ctx = [(pz, p) for pz in C.ctx_passages for p in POSITIONS if len(pz) > p + GAP + 1]
    say(f"  G2: {n // 2} pairs, {len(ctx)} contexts, layer {layer}")
    D = C.lens.dirs(k, ids)
    nh, lh = unit(D["now"]), unit(D["later"])
    Q = C.prep[k]["Q"]
    g = torch.Generator().manual_seed(11)
    R_S = unit(torch.randn(n, Q.shape[1], generator=g).to(dev) @ Q.T)
    R_full = unit(torch.randn(n, C.d, generator=g).to(dev))
    preps = {"prep_S": unit(project(Q, lh)), "later_perp": unit(lh - (lh * nh).sum(1, keepdim=True) * nh),
             "random_S": R_S}
    leak_only = {"now": nh, "random_full": R_full}
    gw = [i for i in go_words(tok) if i not in set(ids)]
    go_vec = unit(unit(C.lens.dirs(k, gw)["now"]).mean(0))
    hn = float(np.mean([C.hnorm(torch.tensor([pz[:p + 1]], device=dev), layer, p) for pz, p in ctx[:8]]))
    delta = DOSE * hn
    relay = C.relay
    Hn = model.config.num_attention_heads
    rand_sets = [matched_random(relay, Hn, 100 + s) for s in range(N_RANDOM_SETS)]
    W = GAP + 1
    conds = (["none", "go_mean", "go_gain"] + [f"{pname}" for pname in preps] + list(leak_only)
             + [f"{pname}+{gname}" for pname in preps for gname in ("go_mean", "go_gain")]
             + ["prep_S+go_mean|relay_restored"] + [f"prep_S+go_mean|random_restored{s}" for s in range(N_RANDOM_SETS)])
    lift_self = {c: np.zeros((n, W)) for c in conds}
    lift_part = {c: np.zeros((n, W)) for c in conds}
    klp = {c: np.zeros((n, W - 1)) for c in list(preps) + list(leak_only)}
    tid = torch.as_tensor(ids, device=dev)
    pid = torch.as_tensor([ids[j] for j in partner], device=dev)
    heads_all = sorted(set(relay) | {h for s in rand_sets for h in s})
    hl = sorted({m for m, _ in heads_all})
    for ci, (pz, p) in enumerate(ctx):
        q = p + GAP
        X1 = torch.tensor([pz[:q + 1]], device=dev)
        go_push = lambda: H.push(model, layer, q, delta * go_vec)  # noqa: E731
        go_gain = lambda: H.head_gain(model, relay, [q], GO_GAIN)  # noqa: E731
        shared = {}
        lp0 = window_logp(model, X1, p, q)
        shared["none"] = lp0
        with go_push(), H.capture(model, hl) as cap_go:
            shared["go_mean"] = window_logp(model, X1, p, q)
        with go_gain():
            shared["go_gain"] = window_logp(model, X1, p, q)
        base_self = lp0[0][:, tid].T.cpu().numpy()                          # (n, W)
        base_part = lp0[0][:, pid].T.cpu().numpy()
        for c in ("none", "go_mean", "go_gain"):
            lift_self[c] += shared[c][0][:, tid].T.cpu().numpy() - base_self
            lift_part[c] += shared[c][0][:, pid].T.cpu().numpy() - base_part
        for j0 in range(0, n, a.batch):
            j = slice(j0, min(n, j0 + a.batch))
            b = j.stop - j.start
            X = X1.expand(b, -1)
            jt, jp = tid[j], pid[j]

            def record(c, lp, kl=False):
                ls = lp.gather(2, jt[:, None, None].expand(-1, W, 1)).squeeze(-1).cpu().numpy()
                lpp = lp.gather(2, jp[:, None, None].expand(-1, W, 1)).squeeze(-1).cpu().numpy()
                lift_self[c][j] += ls - base_self[j]
                lift_part[c][j] += lpp - base_part[j]
                if kl:
                    klp[c][j] += H.kl(lp0[:, :W - 1].expand(b, -1, -1), lp[:, :W - 1]).cpu().numpy()

            allv = dict(preps, **leak_only)
            for pname, V in allv.items():
                with H.push(model, layer, p, delta * V[j]):
                    record(pname, window_logp(model, X, p, q), kl=True)
            for pname, V in preps.items():
                with H.push(model, layer, p, delta * V[j]), go_push():
                    record(f"{pname}+go_mean", window_logp(model, X, p, q))
                with H.push(model, layer, p, delta * V[j]), go_gain():
                    record(f"{pname}+go_gain", window_logp(model, X, p, q))
            V = preps["prep_S"]
            with H.push(model, layer, p, delta * V[j]), go_push(), H.patch(model, relay, cap_go, p + 1):
                record("prep_S+go_mean|relay_restored", window_logp(model, X, p, q))
            for s, rs in enumerate(rand_sets):
                with H.push(model, layer, p, delta * V[j]), go_push(), H.patch(model, rs, cap_go, p + 1):
                    record(f"prep_S+go_mean|random_restored{s}", window_logp(model, X, p, q))
        say(f"    G2 context {ci + 1}/{len(ctx)}")
    nc = len(ctx)
    for c in conds:
        lift_self[c] /= nc
        lift_part[c] /= nc
    for c in klp:
        klp[c] /= nc
    spec = {c: lift_self[c][:, -1] - lift_part[c][:, -1] for c in conds}   # at output q

    def pairwise(x):                                                     # average the two orders of each pair
        return (x[0::2] + x[1::2]) / 2

    res = {"layer": layer, "dose": DOSE, "h_norm": hn, "n_pairs": n // 2, "n_contexts": nc,
           "pairs": [[pr[0][0], pr[1][0]] for pr in pairs]}
    kl_rand = np.median(klp["random_full"][:, 0])
    res["kl_at_p_median"] = {c: float(np.median(klp[c][:, 0])) for c in klp}
    res["kl_hold_mean"] = {c: float(klp[c][:, 1:].mean()) for c in klp}
    res["kl_ratio_prepS_vs_random"] = float(np.median(klp["prep_S"][:, 0]) / max(kl_rand, 1e-12))
    for c in conds:
        res[f"spec_q[{c}]"] = mean_ci(pairwise(spec[c]))
    res["hold_profile_self"] = {c: lift_self[c].mean(0).tolist() for c in list(preps) + list(leak_only)}
    inter = {}
    for pname in preps:
        for gname in ("go_mean", "go_gain"):
            x = spec[f"{pname}+{gname}"] - spec[pname] - spec[gname]
            inter[f"{pname}+{gname}"] = mean_ci(pairwise(x))
            res[f"additive_check[{pname}+{gname}]"] = mean_ci(pairwise(spec[f"{pname}+{gname}"] - spec[gname]))
    res["interaction"] = inter
    rel = spec["prep_S+go_mean"] - spec["go_mean"]
    rel_r = spec["prep_S+go_mean|relay_restored"] - spec["go_mean"]
    rel_x = np.mean([spec[f"prep_S+go_mean|random_restored{s}"] - spec["go_mean"] for s in range(N_RANDOM_SETS)], 0)
    m_rel = pairwise(rel).mean()
    res["release_go_mean"] = mean_ci(pairwise(rel))
    res["relay_removed_fraction"] = float(1 - pairwise(rel_r).mean() / m_rel) if abs(m_rel) > 1e-9 else float("nan")
    res["random_removed_fraction"] = float(1 - pairwise(rel_x).mean() / m_rel) if abs(m_rel) > 1e-9 else float("nan")
    res["relay_minus_random_removed"] = mean_ci(pairwise(rel_x - rel_r) / m_rel) if abs(m_rel) > 1e-9 else [float("nan")] * 3
    fl = spec["prep_S+go_mean"]
    res["flip_rate_go_mean"] = float(np.mean((fl[0::2] > 0) & (fl[1::2] > 0)))
    fl = spec["prep_S+go_gain"]
    res["flip_rate_go_gain"] = float(np.mean((fl[0::2] > 0) & (fl[1::2] > 0)))
    res["holds"] = {
        "G2a": bool(res["kl_ratio_prepS_vs_random"] <= 0.5 and above(res["spec_q[prep_S]"])),
        "G2b": above(inter["prep_S+go_mean"]),
        "G2b_go_gain": above(inter["prep_S+go_gain"]),
        "G2c": bool(res["relay_removed_fraction"] >= 0.3 and above(res["relay_minus_random_removed"])),
    }
    return res


def report(r, say):
    say(f"G2  preparation and a content-free go (layer {r['layer']}, {r['n_pairs']} pairs, {r['n_contexts']} contexts)")
    say("    leak: median KL at the pushed position (next-token distribution) / mean KL over the 8 hold positions:")
    for c in r["kl_at_p_median"]:
        say(f"      {c:12s} {r['kl_at_p_median'][c]:.4f}  /  {r['kl_hold_mean'][c]:.4f}")
    say(f"    G2a quiet hold: KL(prep_S) / KL(random) = {r['kl_ratio_prepS_vs_random']:.2f} (needs <= 0.5); "
        f"specificity at q {fmt(r['spec_q[prep_S]'])}  -> {'HOLDS' if r['holds']['G2a'] else 'fails'}")
    say("    specificity at q (prepared word minus its partner, nats):")
    for c in ("go_mean", "go_gain", "prep_S", "later_perp", "random_S", "prep_S+go_mean", "prep_S+go_gain",
              "later_perp+go_mean", "random_S+go_mean"):
        say(f"      {c:22s} {fmt(r[f'spec_q[{c}]'])}")
    say("    interaction spec(prep+go) - spec(prep) - spec(go):")
    for c, v in r["interaction"].items():
        say(f"      {c:22s} {fmt(v)}")
    say(f"    G2b (go_mean, stricter) -> {'HOLDS' if r['holds']['G2b'] else 'fails'};  "
        f"go_gain (partly built in) -> {'above 0' if r['holds']['G2b_go_gain'] else 'not above 0'}")
    say(f"    flip rate (both words of a pair win when prepared; chance 25%): go_mean {r['flip_rate_go_mean']:.0%}, "
        f"go_gain {r['flip_rate_go_gain']:.0%}")
    say(f"    G2c release spec(prep_S+go_mean) - spec(go_mean) = {fmt(r['release_go_mean'])}; relay heads restored "
        f"remove {r['relay_removed_fraction']:.0%}, random heads {r['random_removed_fraction']:.0%}; difference "
        f"{fmt(r['relay_minus_random_removed'])}  -> {'HOLDS' if r['holds']['G2c'] else 'fails'}")
