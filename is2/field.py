"""Build 2: a slow field. A small, low-resolution recurrent state that the frozen model writes and that weakly writes
back into the frozen model at several depths at once (an ephaptic-coupling-like loop).

Inspiration, not proof: Pinotsis & Miller (Cerebral Cortex 2023) report that the slow extracellular field over a
working-memory network is more stable than the neurons that generate it, carries the memory across two areas, and may
feed back on those neurons (Haken's slaving principle). Here that is only a recipe: a slow, low-dimensional state
that integrates the fast computation and biases it weakly, everywhere at once.

THE WINDOW is Build 1's (memory.py): every prediction at t is its own pass over the chat frame (sink) plus the last W
tokens, so anything older can only come back through the field.

THE FIELD (dz = 128 numbers), on a slow clock of one tick per chunk of C = 4 tokens:
    read    (blur over depth and over time) at the read layers R (default depth 0.39 and 0.54: layers 11 and 15):
              m_{k,l} = mean over the chunk's C positions of RMS-normalised h_l
              r_k     = sum_l A_l m_{k,l}
    update  z_k = (1 - alpha) * z_{k-1} + alpha * tanh(r_k + U z_{k-1} + b)
              alpha is learned per dimension, starting from timescales spread from 2 to 64 chunks (8 to 256 tokens)
    write   (weak, at several depths) at the write layers S (default depth 0.33, 0.47, 0.61, 0.75: layers 9, 13, 17, 21):
              h_l[j] += B_l z_{c(j)-1}      for every position j of every window, c(j) = j // C
            i.e. each token is processed under the field as it stood when that token's chunk began. B_l start at zero,
            so the untrained field is exactly the window-only model.
    the loop: the read pass for chunk k is itself run under the field (writes at 9 and 13 change what is read at 11
            and 15), so the computation shapes the field and the field shapes the computation. feedback=False cuts
            that: the field is then computed from the window alone (a passive blur).
Gradient: the read states m_{k,l} are treated as constants for the gradient (the forward pass is exact; the path
z -> h -> next z is not differentiated). The whole field sequence is recomputed with gradient from them, so the read
maps, the timescales and the write maps all learn, with full backpropagation through the slow clock.

No reset, no executive, no timing controller is built in. Whether the field lets go of something once it is done is
measured (f_eval F3), not programmed.
"""
import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import window, _groups
from .model_io import parts, out_tensor, replace_out

READ_FRACS = (0.39, 0.54)
WRITE_FRACS = (0.33, 0.47, 0.61, 0.75)


def layers_at(fracs, n_layers):
    out = []
    for f in fracs:
        l = max(1, min(n_layers - 1, int(round(f * n_layers))))
        if l not in out:
            out.append(l)
    return out


class SlowField(nn.Module):
    def __init__(self, d, read_layers, write_layers, dz=128, chunk=4, tau=(2.0, 64.0)):
        super().__init__()
        self.read_layers, self.write_layers = list(read_layers), list(write_layers)
        self.dz, self.C = dz, chunk
        self.A = nn.ModuleList([nn.Linear(d, dz, bias=False) for _ in self.read_layers])
        for lin in self.A:
            nn.init.normal_(lin.weight, std=d ** -0.5)
        self.U = nn.Linear(dz, dz)
        nn.init.normal_(self.U.weight, std=0.3 * dz ** -0.5)
        nn.init.zeros_(self.U.bias)
        taus = torch.logspace(float(torch.log10(torch.tensor(tau[0]))), float(torch.log10(torch.tensor(tau[1]))), dz)
        a0 = 1.0 / taus
        self.alpha_logit = nn.Parameter(torch.log(a0 / (1 - a0)))
        self.B = nn.ParameterList([nn.Parameter(torch.zeros(d, dz)) for _ in self.write_layers])

    @property
    def dtype(self):
        return self.U.weight.dtype

    def alpha(self):
        return torch.sigmoid(self.alpha_logit)

    def norm(self, h):
        x = h.to(self.dtype)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

    def step(self, z, ms):
        """z (dz,), ms: list over read layers of (d,) chunk means -> next z."""
        r = sum(A(m) for A, m in zip(self.A, ms))
        a = self.alpha()
        return (1 - a) * z + a * torch.tanh(r + self.U(z))

    def run(self, means):
        """means: list over chunks of [ (d,) per read layer ] -> (K, dz) field states z_0 .. z_{K-1}."""
        z = torch.zeros(self.dz, dtype=self.dtype, device=self.U.weight.device)
        out = []
        for ms in means:
            z = self.step(z, ms)
            out.append(z)
        return torch.stack(out, 0) if out else torch.zeros(0, self.dz, dtype=self.dtype, device=self.U.weight.device)

    def z_for(self, zs, positions):
        """the field each position is processed under: z_{c(j)-1} (zeros before the first chunk is complete)."""
        rows = []
        zero = torch.zeros(self.dz, dtype=self.dtype, device=self.U.weight.device)
        for j in positions:
            k = j // self.C - 1
            rows.append(zs[k] if 0 <= k < len(zs) else zero)
        return torch.stack(rows, 0)


class _Stop(Exception):
    pass


@contextlib.contextmanager
def _hooks(model, field, Zw, read_cap=None, stop_after=None, scale=1.0):
    """write B_l Zw at the write layers (Zw (B, n, dz) or None), capture (before the write) the read layers into
    read_cap, and stop the pass after the deepest captured layer if stop_after is set."""
    blocks = parts(model)[1]
    hks = []
    wmap = {l: i for i, l in enumerate(field.write_layers)}
    layers = sorted(set(field.write_layers) | (set(field.read_layers) if read_cap is not None else set()))

    def mk(l):
        def hook(m, i, o):
            h = out_tensor(o)
            if read_cap is not None and l in field.read_layers:
                read_cap[l] = h
            if l == stop_after:
                raise _Stop
            if Zw is not None and l in wmap:
                add = Zw @ field.B[wmap[l]].T
                return replace_out(o, h + (scale * add).to(h.dtype))
            return o
        return hook
    for l in layers:
        hks.append(blocks[l - 1].register_forward_hook(mk(l)))
    try:
        yield
    finally:
        for hk in hks:
            hk.remove()


def _batch(ids, ts, W, sink, dev):
    wins = [window(ids, t, W, sink) for t in ts]
    X = torch.tensor([w[0] for w in wins], device=dev)
    P = torch.tensor([w[1] for w in wins], device=dev)
    return X, P, [w[1] for w in wins]


@torch.no_grad()
def tick_read(model, field, ids, k, zs, W, sink, feedback=True):
    """One tick of the slow clock: the pass of the window ending at chunk k's last position, run under the field zs
    (feedback) or without it, stopped after the deepest read layer. Returns [ (d,) chunk mean per read layer ]."""
    dev = next(model.parameters()).device
    C = field.C
    X, P, pos = _batch(ids, [k * C + C - 1], W, sink, dev)
    Zw = field.z_for(zs if zs is not None else [], pos[0])[None] if feedback else None
    cap = {}
    with _hooks(model, field, Zw, read_cap=cap, stop_after=max(field.read_layers)):
        try:
            parts(model)[0](input_ids=X, position_ids=P, attention_mask=torch.ones_like(X), use_cache=False)
        except _Stop:
            pass
    return [field.norm(cap[l][0, -C:]).mean(0) for l in field.read_layers]


@torch.no_grad()
def field_reads(model, field, ids, n_chunks, W, sink, feedback=True):
    """Runs the slow clock over the first n_chunks chunks of ids. Returns (means, zs): means[k] = the chunk means read
    at tick k; zs (n_chunks, dz) = the field states, no gradient."""
    dev = next(model.parameters()).device
    means, zs = [], []
    z = torch.zeros(field.dz, dtype=field.dtype, device=dev)
    for k in range(n_chunks):
        ms = tick_read(model, field, ids, k, torch.stack(zs, 0) if zs else None, W, sink, feedback)
        means.append(ms)
        z = field.step(z, ms)
        zs.append(z)
    zs = torch.stack(zs, 0) if zs else torch.zeros(0, field.dz, dtype=field.dtype, device=dev)
    return means, zs


def field_logits(model, field, ids, ts, W, sink, zs, chunk=16, capture=(), scale=1.0):
    """Logits (n, V) at the last position of each window ending at t in ts, every window position processed under
    the field zs (with gradient if zs has it). capture: residual layers to return at the last position (after the
    field's write at that layer)."""
    dev = next(model.parameters()).device
    base, blocks, _, _, head = parts(model)
    out = [None] * len(ts)
    caps = {l: [None] * len(ts) for l in capture}
    for grp in _groups(ts, W, sink):
        for c in range(0, len(grp), chunk):
            sub = grp[c:c + chunk]
            X, P, pos = _batch(ids, [ts[i] for i in sub], W, sink, dev)
            Zw = torch.stack([field.z_for(zs, p) for p in pos], 0) if zs is not None else None
            box, hks = {}, []
            for l in capture:
                hks.append(blocks[l - 1].register_forward_hook(
                    lambda m, i, o, l=l: box.__setitem__(l, out_tensor(o)[:, -1].float())))
            try:
                with _hooks(model, field, Zw, scale=scale):
                    hs = base(input_ids=X, position_ids=P, attention_mask=torch.ones_like(X),
                              use_cache=False).last_hidden_state
                lg = head(hs[:, -1])
            finally:
                for hk in hks:
                    hk.remove()
            for j, i in enumerate(sub):
                out[i] = lg[j]
                for l in capture:
                    caps[l][i] = box[l][j]
    lg = torch.stack(out, 0)
    if capture:
        return lg, {l: torch.stack(v, 0) for l, v in caps.items()}
    return lg


def n_chunks_for(t, C):
    """chunks whose field state some position <= t is processed under: z_0 .. z_{t//C - 1}."""
    return max(0, t // C)


def student_logits(model, field, ids, ts, W, sink, feedback=True, grad=False):
    """The windowed model under the field: logits at ts. grad: recompute the field with gradient from the reads."""
    K = n_chunks_for(max(ts), field.C)
    means, zs = field_reads(model, field, ids, K, W, sink, feedback=feedback)
    if grad:
        zs = field.run(means)
    return field_logits(model, field, ids, ts, W, sink, zs)


@torch.no_grad()
def generate(model, field, ids, steps, W, sink, feedback=True, stop=None, record=False):
    """Greedy continuation, one window pass per new token; the slow clock ticks every C tokens.
    record: also return the field state at every tick (K, dz) and the tick positions."""
    ids = list(ids)
    C = field.C
    dev = next(model.parameters()).device
    K = n_chunks_for(len(ids) - 1, C)
    means, zs = field_reads(model, field, ids, K, W, sink, feedback=feedback)
    zs = list(zs)
    out = []
    for _ in range(steps):
        t = len(ids) - 1
        need = n_chunks_for(t, C)
        while len(zs) < need:                                     # a chunk completed: one tick of the slow clock
            ms = tick_read(model, field, ids, len(zs), torch.stack(zs, 0) if zs else None, W, sink, feedback)
            prev = zs[-1] if zs else torch.zeros(field.dz, dtype=field.dtype, device=dev)
            zs.append(field.step(prev, ms))
        Zs = torch.stack(zs, 0) if zs else None
        lg = field_logits(model, field, ids, [t], W, sink, Zs)[0]
        nxt = int(lg.argmax())
        ids.append(nxt)
        out.append(nxt)
        if stop is not None and nxt in stop:
            break
    if record:
        return out, (torch.stack(zs, 0) if zs else None)
    return out
