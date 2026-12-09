"""The offset-resolved J-lens (loaded from OffsetResolvedJspaceLens), word directions, the J-lens readout, and the
preparatory subspace.

Lens (from that repo, runs/<model>/slices.pt): at 12 depths k, layer l = sl["layers"][k], the mean Jacobian
d h_L / d h_l split by token offset tau into bins 0 | 1 | 2-4 | 5-16 | 17-48 | 49-95, kept "weighted" (shares of the
broad lens; halves A / B) and "unweighted" (sums over the bin's offsets). For word w with readout row u_w:
    now_w   = u_w J_0                     (the push that most raises w as the very next token)
    later_w = u_w sum_{bins >= 1} J_b     (the push that most raises w over the next 1..95 positions)
    full_w  = now_w + later_w             (the ordinary J-lens vector)
The J-lens readout of a state h at depth k is the score <h, full_w(k)> for every word of a word list.

Preparatory subspace (Sol's trade-off, Dec 9): a push delta at layer l changes the next-token logits by
A_now delta = U_c J_0 delta and the logits tau positions later by U_c J_tau delta (U_c = readout rows of the WHOLE
vocabulary, centred over tokens, because adding the same number to every logit changes nothing). With
    M_now   = J_0^T G J_0,     M_later = sum_{bins b >= 1} Jbar_b^T G Jbar_b,     G = U_c^T U_c,
(Jbar_b = the bin's average per-position Jacobian, so each bin counts as one representative later position), the
directions with the most future influence per unit of immediate influence maximise
    R(delta) = delta^T M_later delta / delta^T (M_now + eps I) delta,
a generalised eigenproblem. Its top k eigenvectors span S, the preparatory subspace. An exact output-null space
need not exist (A_now may have full rank); S is the "most independent of immediate expression" part, and whether
pushes in S are actually quiet on live text is measured (G2), not assumed. eps = 1e-3 * trace(M_now) / d.
"""
import os

import numpy as np
import torch

from .model_io import readout_vectors

BIN_WIDTHS = [1, 1, 3, 12, 32, 47]          # offsets per bin: 0 | 1 | 2-4 | 5-16 | 17-48 | 49-95


def unit(x):
    return x / (x.norm(dim=-1, keepdim=True) + 1e-12)


class Lens:
    def __init__(self, model, sl, device):
        self.model, self.sl, self.dev = model, sl, device
        self.layers = [int(x) for x in sl["layers"]]
        self._J = {}

    def depth_of_layer(self, layer):
        return self.layers.index(layer)

    def J(self, k, part):
        """(d, d) float32 on the device: 'now', 'later', 'full', or ('bin', b) for the per-position average of bin b."""
        key = (k, part)
        if key not in self._J:
            sl = self.sl
            if isinstance(part, tuple):
                M = sl["Ju"][k, part[1]].float() / BIN_WIDTHS[part[1]]
            else:
                nA, nB = sl["nA"], sl["nB"]
                Jw = (nA * sl["JwA"][k].float() + nB * sl["JwB"][k].float()) / (nA + nB)
                M = {"now": Jw[0], "later": Jw[1:].sum(0), "full": Jw.sum(0)}[part]
            self._J[key] = M.to(self.dev)
        return self._J[key]

    def dirs(self, k, ids):
        """dict now / later / full -> (N, d) float32 raw (not unit) word directions at depth k."""
        U = readout_vectors(self.model, torch.as_tensor(ids, device=self.model.device)).to(self.dev)
        now, later = U @ self.J(k, "now"), U @ self.J(k, "later")
        return {"now": now, "later": later, "full": now + later}

    def clear(self):
        self._J.clear()


def load_slices(path):
    sl = torch.load(path, map_location="cpu")
    for key in ("JwA", "JwB", "Ju", "nA", "nB", "layers"):
        if key not in sl:
            raise ValueError(f"{path} has no '{key}': not an OffsetResolvedJspaceLens slices.pt")
    return sl


# ------------------------------------------------------------------------------------------- readout
class Readout:
    """J-lens readout over a word list at chosen depths: scores = V_k h, V_k = full-lens vectors of the words."""

    def __init__(self, lens, ids, words, depths):
        self.ids, self.words = list(ids), list(words)
        self.V = {k: lens.dirs(k, self.ids)["full"].half() for k in depths}

    def scores(self, k, h):
        return (self.V[k].float() @ h.float().T).T if h.dim() == 2 else self.V[k].float() @ h.float()

    def top(self, k, h, n=25):
        """(indices into the word list, weights) of the top-n words; weights = score minus the n-th score,
        normalised to sum 1 (a rank-like weighting that ignores the arbitrary offset of the scores)."""
        s = self.scores(k, h)
        v, i = torch.topk(s, n)
        w = (v - v[-1]).clamp_min(0) + 1e-6
        return i, w / w.sum()


def readout_words(tok, limit=30000):
    """Single tokens that are a space plus letters (any case, 2-14 letters), plus the digits, lowest ids first."""
    ids, words = [], []
    for i in range(len(tok)):
        s = tok.decode([i])
        if (s.startswith(" ") and s[1:].isascii() and s[1:].isalpha() and 2 <= len(s) - 1 <= 14) or \
                (len(s.strip()) == 1 and s.strip().isdigit()):
            ids.append(i)
            words.append(s.strip())
            if len(ids) >= limit:
                break
    return ids, words


# ------------------------------------------------------------------------------------------- prep space
@torch.no_grad()
def readout_gram(model, cache=None, chunk=8192):
    """G = U_c^T U_c over the whole output vocabulary (rows centred), float64 (d, d)."""
    if cache and os.path.exists(cache):
        return torch.load(cache)
    from .model_io import parts
    _, _, _, norm, head = parts(model)
    Vn, d = head.weight.shape
    g = norm.weight.float()
    S = torch.zeros(d, dtype=torch.float64, device=head.weight.device)
    G = torch.zeros(d, d, dtype=torch.float64, device=head.weight.device)
    for i in range(0, Vn, chunk):
        U = head.weight[i:i + chunk].float() * g[None]
        S += U.sum(0).double()
        G += (U.T @ U).double()
    mu = S / Vn
    G = (G - Vn * torch.outer(mu, mu)).cpu()
    if cache:
        torch.save(G, cache)
    return G


def prep_space(lens, k, G, kdim, eps_rel=1e-3):
    """Returns dict: Q (d, kdim) orthonormal basis of S (float32, device), ratio (kdim,) the generalised eigenvalues
    R of its directions (largest first), ratio_all (d,), and N (d, kdim): the kdim directions with the smallest
    immediate influence alone (eigenvectors of M_now), for comparison."""
    J0 = lens.J(k, "now").double().cpu()
    Gd = G.double()
    Mn = J0.T @ Gd @ J0
    Ml = torch.zeros_like(Mn)
    for b in range(1, len(BIN_WIDTHS)):
        Jb = lens.J(k, ("bin", b)).double().cpu()
        Ml += Jb.T @ Gd @ Jb
    d = Mn.shape[0]
    Mn = (Mn + Mn.T) / 2
    Ml = (Ml + Ml.T) / 2
    eps = eps_rel * float(torch.trace(Mn)) / d
    L = torch.linalg.cholesky(Mn + eps * torch.eye(d, dtype=torch.float64))
    Li = torch.linalg.inv(L)
    C = Li @ Ml @ Li.T
    C = (C + C.T) / 2
    lam, Y = torch.linalg.eigh(C)                      # ascending
    X = Li.T @ Y[:, -kdim:].flip(1)
    Q, _ = torch.linalg.qr(X)
    evn, Vn = torch.linalg.eigh(Mn)
    return {"Q": Q.float().to(lens.dev), "ratio": lam[-kdim:].flip(0).float(), "ratio_all": lam.flip(0).float(),
            "N": Vn[:, :kdim].float().to(lens.dev), "eps": eps,
            "now_energy_S": float(torch.trace(Q.T @ Mn @ Q) / kdim), "now_energy_mean": float(torch.trace(Mn) / d),
            "later_energy_S": float(torch.trace(Q.T @ Ml @ Q) / kdim), "later_energy_mean": float(torch.trace(Ml) / d)}


def project(Q, x):
    """Orthogonal projection of rows of x onto span(Q)."""
    return (x @ Q) @ Q.T


def rel_np(a):
    return np.asarray(a, dtype=np.float64)
