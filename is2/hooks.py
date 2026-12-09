"""Interventions on the residual stream, on single attention heads and on whole components.

Residual: h_l = input of block l (h_0 = embeddings). A push / replacement "at (l, pos)" edits h_l at position pos.

Heads: a head's output is its slice of the input to o_proj (head-major in Qwen3, Llama/SmolLM2 and OLMo-2), as in
OffsetResolvedJspaceLens (ol/heads.py, from which capture / patch are copied). Query / key / value slices are the
outputs of q_proj / k_proj / v_proj; with grouped-query attention a key/value head is shared by
n_heads / n_kv_heads query heads, so patching the key or value of head h patches its whole group (reported).
In Qwen3 the q/k norms are per head and act after the projection, so a per-head projection patch is exact there.
"""
import contextlib

import torch

from .model_io import parts, out_tensor, replace_out


def n_heads(model):
    return model.config.num_attention_heads


def n_kv(model):
    return getattr(model.config, "num_key_value_heads", None) or n_heads(model)


def o_projs(model):
    return [lay.self_attn.o_proj for lay in parts(model)[1]]


def head_dim(model):
    return o_projs(model)[0].in_features // n_heads(model)


def _pos_list(pos):
    return [pos] if isinstance(pos, int) else list(pos)


def _up(x):
    return x if x.dtype == torch.float64 else x.float()


def _resid_module(model, layer):
    base, layers, emb, _, _ = parts(model)
    return emb if layer == 0 else layers[layer - 1]


# ------------------------------------------------------------------------------------------- residual
@contextlib.contextmanager
def edit_resid(model, layer, pos, fn):
    """Replaces h_layer[:, p] by fn(h_layer[:, p], i) for each p = pos[i]; only on passes that cover the positions."""
    ps = _pos_list(pos)

    def hook(m, i, o):
        h = out_tensor(o)
        if h.shape[1] <= max(ps):
            return o
        h = h.clone()
        up = torch.float64 if h.dtype == torch.float64 else torch.float32
        for k, p in enumerate(ps):
            h[:, p, :] = fn(h[:, p, :].to(up), k).to(h.dtype)
        return replace_out(o, h)
    hk = _resid_module(model, layer).register_forward_hook(hook)
    try:
        yield
    finally:
        hk.remove()


def push(model, layer, pos, vecs):
    """Adds vecs (B, d) or (d,) to h_layer at pos."""
    return edit_resid(model, layer, pos, lambda h, k: h + vecs.to(h.device, h.dtype))


@contextlib.contextmanager
def capture_resid(model, layers):
    """dict layer -> (B, T, d) float32 copy of h_layer."""
    st, hks = {}, []
    for l in layers:
        hks.append(_resid_module(model, l).register_forward_hook(
            lambda m, i, o, l=l: st.__setitem__(l, _up(out_tensor(o).detach()))))
    try:
        yield st
    finally:
        for h in hks:
            h.remove()


# ------------------------------------------------------------------------------------------- heads
@contextlib.contextmanager
def capture(model, layers):
    """Records the o_proj inputs of the given layers: dict layer -> (B, T, H*dh)."""
    store, hooks = {}, []
    ops = o_projs(model)
    for m in layers:
        hooks.append(ops[m].register_forward_pre_hook(lambda mod, args, m=m: store.__setitem__(m, args[0].detach())))
    try:
        yield store
    finally:
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def patch(model, heads, source, positions):
    """For each (layer, head), replace that head's o_proj input at the given positions (an int = that position
    and every later one) with source[layer] (B or 1, T, H*dh)."""
    dh = head_dim(model)
    by_layer = {}
    for m, h in heads:
        by_layer.setdefault(m, []).append(h)
    ops = o_projs(model)
    hooks = []
    for m, hs in by_layer.items():
        def pre(mod, args, m=m, hs=hs):
            x = args[0].clone()
            src = source[m].to(x.dtype)
            if src.shape[0] != x.shape[0]:
                src = src.expand(x.shape[0], -1, -1)
            ps = list(range(positions, x.shape[1])) if isinstance(positions, int) else \
                [p for p in positions if p < x.shape[1]]
            for h in hs:
                x[:, ps, h * dh:(h + 1) * dh] = src[:, ps, h * dh:(h + 1) * dh]
            return (x,) + tuple(args[1:])
        hooks.append(ops[m].register_forward_pre_hook(pre))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def head_gain(model, heads, positions, factor):
    """Multiplies each (layer, head)'s output (its o_proj input slice) at the given positions by factor: a
    content-free 'open the gate' on those heads (it adds no direction of its own; it scales what they read)."""
    dh = head_dim(model)
    by_layer = {}
    for m, h in heads:
        by_layer.setdefault(m, []).append(h)
    ops = o_projs(model)
    hooks = []
    ps0 = _pos_list(positions)
    for m, hs in by_layer.items():
        def pre(mod, args, hs=hs):
            x = args[0]
            ps = [p for p in ps0 if p < x.shape[1]]
            if not ps:
                return None
            x = x.clone()
            for h in hs:
                x[:, ps, h * dh:(h + 1) * dh] *= factor
            return (x,) + tuple(args[1:])
        hooks.append(ops[m].register_forward_pre_hook(pre))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def _proj(model, layer, which):
    a = parts(model)[1][layer].self_attn
    return {"q": a.q_proj, "k": a.k_proj, "v": a.v_proj}[which]


@contextlib.contextmanager
def capture_proj(model, which, layers):
    """dict layer -> output of q_proj / k_proj / v_proj (B, T, width)."""
    st, hks = {}, []
    for m in layers:
        hks.append(_proj(model, m, which).register_forward_hook(
            lambda mod, i, o, m=m: st.__setitem__(m, o.detach())))
    try:
        yield st
    finally:
        for h in hks:
            h.remove()


@contextlib.contextmanager
def patch_proj(model, which, heads, source, positions):
    """Replace the query ('q'), key ('k') or value ('v') slice of each (layer, head) at the given positions with
    source[layer]. For 'k' / 'v' the slice is the head's key/value group."""
    dh = head_dim(model)
    grp = n_heads(model) // n_kv(model)
    by_layer = {}
    for m, h in heads:
        s = h if which == "q" else h // grp
        if s not in by_layer.setdefault(m, []):
            by_layer[m].append(s)
    hks = []
    for m, sl in by_layer.items():
        def hook(mod, i, o, m=m, sl=sl):
            ps = [p for p in _pos_list(positions) if p < o.shape[1]]
            if not ps:
                return o
            o = o.clone()
            src = source[m].to(o.dtype)
            if src.shape[0] != o.shape[0]:
                src = src.expand(o.shape[0], -1, -1)
            for s in sl:
                o[:, ps, s * dh:(s + 1) * dh] = src[:, ps, s * dh:(s + 1) * dh]
            return o
        hks.append(_proj(model, m, which).register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hks:
            h.remove()


# ------------------------------------------------------------------------------------------- components
def _comp(model, layer, which):
    lay = parts(model)[1][layer]
    return lay.self_attn if which == "attn" else lay.mlp


@contextlib.contextmanager
def capture_comp(model, which, layers):
    """dict layer -> output of the whole attention block ('attn') or MLP ('mlp') of that layer (B, T, d)."""
    st, hks = {}, []
    for m in layers:
        hks.append(_comp(model, m, which).register_forward_hook(
            lambda mod, i, o, m=m: st.__setitem__(m, out_tensor(o).detach())))
    try:
        yield st
    finally:
        for h in hks:
            h.remove()


@contextlib.contextmanager
def patch_comp(model, which, layer, source, start):
    """Replace the attention-block or MLP output of one layer at positions >= start with source (B or 1, T, d)."""
    def hook(mod, i, o):
        x = out_tensor(o)
        if x.shape[1] <= start:
            return o
        x = x.clone()
        src = source.to(x.dtype)
        if src.shape[0] != x.shape[0]:
            src = src.expand(x.shape[0], -1, -1)
        x[:, start:] = src[:, start:x.shape[1]]
        return replace_out(o, x)
    hk = _comp(model, layer, which).register_forward_hook(hook)
    try:
        yield
    finally:
        hk.remove()


# ------------------------------------------------------------------------------------------- outputs
def logprobs(model, X, positions=None):
    """log-softmax of the next-token distribution at the given positions (all if None): (B, P, V) float32."""
    lg = model(input_ids=X, use_cache=False).logits
    if positions is not None:
        lg = lg[:, positions]
    return torch.log_softmax(lg.float(), -1)


def kl(lp_ref, lp):
    """KL(ref || other) per row over the last axis, both log-probs."""
    return (lp_ref.exp() * (lp_ref - lp)).sum(-1)


def lse(lp, ids):
    """log of the summed probability of several token ids: lp (..., V), ids list -> (...)."""
    return torch.logsumexp(lp[..., ids], -1)


@torch.no_grad()
def greedy(model, X, steps):
    """Greedy continuation with a KV cache. X (B, T). Returns (B, steps) new token ids."""
    out = model(input_ids=X, use_cache=True)
    past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1)
    toks = [nxt]
    for _ in range(steps - 1):
        out = model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1)
        toks.append(nxt)
    return torch.stack(toks, 1)


@contextlib.contextmanager
def scale_proj(model, which, positions, factor, layers=None):
    """Multiply the whole q / k / v projection output at the given positions by factor, in every layer (or the
    given layers). With 'v' this is a volume knob on those positions: how loudly they speak to every later
    position, without changing where anyone looks."""
    ps0 = _pos_list(positions)
    ls = range(len(parts(model)[1])) if layers is None else layers
    hks = []
    for m in ls:
        def hook(mod, i, o):
            ps = [p for p in ps0 if p < o.shape[1]]
            if not ps:
                return o
            o = o.clone()
            o[:, ps] *= factor
            return o
        hks.append(_proj(model, m, which).register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hks:
            h.remove()


@torch.no_grad()
def continue_after(model, first_ids, rest_ids, keep_mask=None, positions=None):
    """Read first_ids with full attention (its cache is built normally), then read rest_ids on top of that cache
    with some of first_ids' positions hidden from every later token (keep_mask: list of 0/1 over first_ids).
    Returns log-probs at the given positions of rest_ids (default: the last). This is "the story was read in
    full, then part of its cache was dropped"."""
    dev = model.device
    X1 = torch.tensor([first_ids], device=dev)
    out = model(input_ids=X1, use_cache=True)
    past = out.past_key_values
    km = [1] * len(first_ids) if keep_mask is None else list(keep_mask)
    mask = torch.tensor([km + [1] * len(rest_ids)], device=dev)
    X2 = torch.tensor([rest_ids], device=dev)
    lg = model(input_ids=X2, past_key_values=past, attention_mask=mask, use_cache=True).logits
    ps = [len(rest_ids) - 1] if positions is None else positions
    return torch.log_softmax(lg[0, ps].float(), -1)


@contextlib.contextmanager
def zero_heads(model, heads):
    """Zero each (layer, head)'s output at every position, on every call (also during cached generation)."""
    dh = head_dim(model)
    by_layer = {}
    for m, h in heads:
        by_layer.setdefault(m, []).append(h)
    ops = o_projs(model)
    hks = []
    for m, hs in by_layer.items():
        def pre(mod, args, hs=hs):
            x = args[0].clone()
            for h in hs:
                x[..., h * dh:(h + 1) * dh] = 0
            return (x,) + tuple(args[1:])
        hks.append(ops[m].register_forward_pre_hook(pre))
    try:
        yield
    finally:
        for h in hks:
            h.remove()
