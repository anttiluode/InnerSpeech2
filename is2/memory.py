"""Build 1: a frozen model that sees only a short window, plus a small trained matrix memory.

Gates 0-1b found that a frozen transformer never holds anything: the KV cache is free and lossless, so it re-reads.
Here that shortcut is removed.

THE WINDOW. Every prediction at position t is computed by its own forward pass over
    the first `sink` tokens (the attention sink, StreamingLLM)  +  the last W tokens  t-W+1 .. t,
with their original position ids. An ordinary sliding-window attention mask would NOT cut anything: information
hops one window per layer, so 28 layers x 32 tokens reach ~900 tokens back (tests/test_memory.py found this the
hard way). With one pass per window, a token older than W has no road to t at any depth, except the memory.

THE MEMORY (one site, at residual layer l = the input of block l):
    write source of token s: h_l at the last position of s's own window (the state just after reading s)
        k_s (unit per head), v_s, write gate beta_s in (0, 1)
    delta rule (Widrow-Hoff; DeltaNet, Schlag et al. 2021 / Yang et al. 2024):   M <- M + beta_s (v_s - M k_s) k_s^T
    token s is written when it LEAVES the window, so the window ending at t reads M_t = the state after writing
    s = sink .. t-W (exactly the tokens it cannot see; the sink is never written, it stays visible).
    read, at every position j of the window: h_l[j] <- h_l[j] + W_o (M_t q_j)   (W_o starts at zero, so the untrained
    memory is exactly the window-only model).
Only the memory trains; the model is frozen. Credit: a short context plus a compressive / delta-rule memory is known
engineering (Infini-attention, Munkhdalai et al. 2024; Recurrent Memory Transformer, Bulatov et al. 2022; Titans,
Behrouz et al. 2025; DeltaNet). What this repo adds is the measurement afterwards: put the Gate 0 instruments on it
and see whether the holding circuits that were absent in the frozen model appear once they are needed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_io import parts, out_tensor, replace_out


class DeltaMemory(nn.Module):
    def __init__(self, d, heads=8, dk=64, dv=64):
        super().__init__()
        self.Hm, self.dk, self.dv = heads, dk, dv
        self.q = nn.Linear(d, heads * dk, bias=False)
        self.k = nn.Linear(d, heads * dk, bias=False)
        self.v = nn.Linear(d, heads * dv, bias=False)
        self.beta = nn.Linear(d, heads)
        self.o = nn.Linear(heads * dv, d, bias=False)
        for lin in (self.q, self.k, self.v):
            nn.init.normal_(lin.weight, std=d ** -0.5)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)                 # beta = 0.5 everywhere at the start
        nn.init.zeros_(self.o.weight)                  # untrained memory = window-only model, exactly

    def _norm(self, h):
        x = h.to(self.o.weight.dtype)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

    def project_write(self, hw):
        """write sources hw (T, d) -> k (Hm, T, dk) unit, v (Hm, T, dv), beta (Hm, T)."""
        x = self._norm(hw)
        T = x.shape[0]
        k = F.normalize(self.k(x).view(T, self.Hm, self.dk).transpose(0, 1), dim=-1)
        v = self.v(x).view(T, self.Hm, self.dv).transpose(0, 1)
        beta = torch.sigmoid(self.beta(x)).transpose(0, 1)
        return k, v, beta

    def states(self, k, v, beta, times, W, sink):
        """{t: M_t (Hm, dv, dk)}: the delta-rule state after writing positions sink .. t-W in order."""
        M = k.new_zeros(self.Hm, self.dv, self.dk)
        out, s = {}, sink
        for t in sorted(set(times)):
            while s <= t - W:
                err = v[:, s] - torch.einsum("hvk,hk->hv", M, k[:, s])
                M = M + torch.einsum("hv,hk->hvk", beta[:, s, None] * err, k[:, s])
                s += 1
            out[t] = M
        return out

    def read(self, h, M):
        """h (B, n, d) window states at layer l, M (B, Hm, dv, dk) -> (vector to add (B, n, d), raw read (B, Hm, n, dv))."""
        x = self._norm(h)
        B, n, _ = x.shape
        q = F.normalize(self.q(x).view(B, n, self.Hm, self.dk).transpose(1, 2), dim=-1)
        r = torch.einsum("bhvk,bhnk->bhnv", M, q)
        return self.o(r.transpose(1, 2).reshape(B, n, self.Hm * self.dv)), r


# ------------------------------------------------------------------------------------------- windows
def window(ids, t, W, sink):
    """(tokens, position ids) of the window ending at t: the whole prefix if it is short, else sink + last W."""
    if t < sink + W:
        pos = list(range(t + 1))
    else:
        pos = list(range(sink)) + list(range(t - W + 1, t + 1))
    return [ids[p] for p in pos], pos


class _Stop(Exception):
    pass


def _groups(ts, W, sink):
    """indices of ts grouped by window length (equal-length windows go in one batch)."""
    g = {}
    for i, t in enumerate(ts):
        g.setdefault(min(t + 1, sink + W), []).append(i)
    return list(g.values())


@torch.no_grad()
def write_sources(model, ids, ts, layer, W, sink, chunk=64):
    """h_layer at the last position of each window ending at t in ts: (len(ts), d) float32. Runs blocks < layer only."""
    dev = next(model.parameters()).device
    blocks = parts(model)[1]
    out = [None] * len(ts)
    for grp in _groups(ts, W, sink):
        for c in range(0, len(grp), chunk):
            sub = grp[c:c + chunk]
            wins = [window(ids, ts[i], W, sink) for i in sub]
            # an explicit all-ones mask: without it, newer transformers read the jump in position ids (sink ->
            # window) as two packed sequences and wall the sink off
            X = torch.tensor([w[0] for w in wins], device=dev)
            P = torch.tensor([w[1] for w in wins], device=dev)
            box = {}

            def hook(m, i, o):
                box["h"] = out_tensor(o)[:, -1].float()
                raise _Stop
            hk = blocks[layer - 1].register_forward_hook(hook)
            try:
                parts(model)[0](input_ids=X, position_ids=P, attention_mask=torch.ones_like(X), use_cache=False)
            except _Stop:
                pass
            finally:
                hk.remove()
            for j, i in enumerate(sub):
                out[i] = box["h"][j]
    return torch.stack(out, 0)


def run_windows(model, ids, ts, W, sink, mem=None, layer=None, Ms=None, capture=(), add_override=None,
                chunk=32, hooks=None):
    """One pass per window ending at t (in ts). With mem: at layer `layer` every window position gets
    W_o (M_t q_j) added, M_t = Ms[t]. Returns dict:
        logits   (n, V) at the last position of each window
        h[l]     (n, d) the residual h_l at the last position, for l in capture (with layer: the value BEFORE the
                 memory's add at that layer; other layers after it)
        add      (n, d) the memory's add at the last position;  read (n, Hm, dv) its raw read
    add_override: {t: (len, d) tensor} replaces the memory's add over the whole window of t (patching).
    hooks: a function(ts_of_this_batch) -> context manager, entered around each batch (component patches)."""
    import contextlib
    dev = next(model.parameters()).device
    base, blocks, _, _, head = parts(model)
    res = {"logits": [None] * len(ts), "add": [None] * len(ts), "read": [None] * len(ts),
           "h": {l: [None] * len(ts) for l in capture}}
    for grp in _groups(ts, W, sink):
        for c in range(0, len(grp), chunk):
            sub = grp[c:c + chunk]
            tt = [ts[i] for i in sub]
            wins = [window(ids, t, W, sink) for t in tt]
            X = torch.tensor([w[0] for w in wins], device=dev)
            P = torch.tensor([w[1] for w in wins], device=dev)
            box, hks = {}, []

            def cap(m, i, o, l):
                box[l] = out_tensor(o)[:, -1].float()

            def memhook(m, i, o):
                h = out_tensor(o)
                box[("pre", layer)] = h[:, -1].float()
                M = torch.stack([Ms[t] for t in tt], 0)
                add, r = mem.read(h, M)
                if add_override is not None:
                    add = torch.stack([add_override[t].to(add.dtype) if t in add_override else add[j]
                                       for j, t in enumerate(tt)], 0)
                box["add"], box["read"] = add[:, -1], r[:, :, -1]
                return replace_out(o, h + add.to(h.dtype))
            for l in capture:
                if mem is None or l != layer:
                    hks.append((blocks[l - 1] if l >= 1 else parts(model)[2]).register_forward_hook(
                        lambda m, i, o, l=l: cap(m, i, o, l)))
            if mem is not None:
                hks.append(blocks[layer - 1].register_forward_hook(memhook))
            try:
                with (hooks(tt) if hooks else contextlib.nullcontext()):
                    hs = base(input_ids=X, position_ids=P, attention_mask=torch.ones_like(X),
                              use_cache=False).last_hidden_state
                lg = head(hs[:, -1])
            finally:
                for hk in hks:
                    hk.remove()
            for j, i in enumerate(sub):
                res["logits"][i] = lg[j]
                if mem is not None:
                    res["add"][i], res["read"][i] = box["add"][j], box["read"][j]
                for l in capture:
                    res["h"][l][i] = box[("pre", layer)][j] if (mem is not None and l == layer) else box[l][j]
    res["logits"] = torch.stack(res["logits"], 0)
    if mem is not None:
        res["add"], res["read"] = torch.stack(res["add"], 0), torch.stack(res["read"], 0)
    for l in capture:
        res["h"][l] = torch.stack(res["h"][l], 0)
    return res


def memory_states(mem, model, ids, ts, layer, W, sink, hw=None, beta_fn=None):
    """M_t for each t in ts, from the write sources of ids (computed unless hw is given). beta_fn edits the gates."""
    need = max(ts) - W + 1
    if hw is None:
        hw = write_sources(model, ids, list(range(max(need, 1))), layer, W, sink)
    k, v, beta = mem.project_write(hw)
    if beta_fn is not None:
        beta = beta_fn(beta)
    return mem.states(k, v, beta, ts, W, sink), (k, v, beta)


def student_logits(model, ids, ts, W, sink, mem=None, layer=None, **kw):
    """Logits at the last position of each window ending at t (n, V): window-only (mem None) or with the memory."""
    if mem is None:
        return run_windows(model, ids, ts, W, sink)["logits"]
    Ms, _ = memory_states(mem, model, ids, ts, layer, W, sink)
    return run_windows(model, ids, ts, W, sink, mem, layer, Ms, **kw)["logits"]


@torch.no_grad()
def generate(model, ids, steps, W, sink, mem=None, layer=None, stop=None):
    """Greedy continuation, one window pass per new token; with mem the state is rebuilt from the write sources,
    which are kept as the sequence grows (each new token's source comes from its own window pass)."""
    ids = list(ids)
    hw = write_sources(model, ids, list(range(len(ids))), layer, W, sink) if mem is not None else None
    out = []
    for _ in range(steps):
        t = len(ids) - 1
        if mem is None:
            lg = run_windows(model, ids, [t], W, sink)["logits"][0]
        else:
            Ms, _ = memory_states(mem, model, ids, [t], layer, W, sink, hw=hw[:max(t - W + 1, 1)])
            lg = run_windows(model, ids, [t], W, sink, mem, layer, Ms)["logits"][0]
        nxt = int(lg.argmax())
        ids.append(nxt)
        out.append(nxt)
        if mem is not None:
            hw = torch.cat([hw, write_sources(model, ids, [len(ids) - 1], layer, W, sink)], 0)
        if stop is not None and nxt in stop:
            break
    return out
