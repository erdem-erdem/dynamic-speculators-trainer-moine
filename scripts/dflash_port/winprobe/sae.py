"""TopK sparse autoencoder used as the learned up-projection (WINPROBE option B, 2026-12-03).

z = TopK(ReLU(W_enc (x̃ - b_dec) + b_enc)),  x̂ = W_dec z + b_dec,  x̃ = (x - μ) / σ per dimension.
Decoder columns are kept at unit norm. AuxK (Gao et al. 2024): the residual is reconstructed from the top k_aux
pre-activations of latents that have not fired for `dead_after` tokens.
"""

from __future__ import annotations

import torch
from torch import nn


class Standardizer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))

    def forward(self, x):
        return (x.float() - self.mu) / self.sd

    def inverse(self, x):
        return x * self.sd + self.mu


class TopKSAE(nn.Module):
    def __init__(self, d: int, m: int, k: int = 64, k_aux: int = 256, dead_after: int = 2_000_000, seed: int = 0):
        super().__init__()
        self.d, self.m, self.k, self.k_aux, self.dead_after = d, m, k, k_aux, dead_after
        g = torch.Generator().manual_seed(seed)
        W = torch.randn(d, m, generator=g)
        W /= W.norm(dim=0, keepdim=True)
        self.W_dec = nn.Parameter(W)  # [d, m], unit columns
        self.W_enc = nn.Parameter(W.t().clone())  # [m, d]
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.register_buffer("since_fired", torch.zeros(m, dtype=torch.long))

    def pre(self, x):
        return (x - self.b_dec) @ self.W_enc.t() + self.b_enc

    def encode(self, x):
        """Sparse codes [N, m] with exactly k non-negative entries per row (ties/zeros allowed)."""
        a = torch.relu(self.pre(x))
        v, i = a.topk(self.k, dim=-1)
        return torch.zeros_like(a).scatter_(-1, i, v)

    def decode(self, z):
        return z @ self.W_dec.t() + self.b_dec

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.data /= self.W_dec.data.norm(dim=0, keepdim=True).clamp_min(1e-8)

    def loss(self, x):
        """Normalized MSE (= fraction of variance unexplained on the batch) + AuxK / 32. Updates dead counters."""
        pre = self.pre(x)
        a = torch.relu(pre)
        v, i = a.topk(self.k, dim=-1)
        z = torch.zeros_like(a).scatter_(-1, i, v)
        xh = self.decode(z)
        var = (x - x.mean(0)).pow(2).sum(-1).mean().clamp_min(1e-8)
        err = x - xh
        fvu = err.pow(2).sum(-1).mean() / var
        with torch.no_grad():
            fired = torch.zeros(self.m, dtype=torch.bool, device=x.device)
            fired[i[v > 0].unique()] = True
            self.since_fired += x.shape[0]
            self.since_fired[fired] = 0
            dead = self.since_fired > self.dead_after
        aux = torch.zeros((), device=x.device)
        n_dead = int(dead.sum())
        if n_dead > 0:
            ka = min(self.k_aux, n_dead)
            ad = torch.relu(pre).masked_fill(~dead, 0.0)
            va, ia = ad.topk(ka, dim=-1)
            za = torch.zeros_like(ad).scatter_(-1, ia, va)
            eh = za @ self.W_dec.t()
            aux = (err.detach() - eh).pow(2).sum(-1).mean() / err.detach().pow(2).sum(-1).mean().clamp_min(1e-8)
        return fvu + aux / 32.0, {"fvu": float(fvu.detach()), "aux": float(aux.detach()), "dead": n_dead / self.m}


class MLPUp(nn.Module):
    """Dense MLP up-projection (WINPROBE bonus, 2026-12-03): h = GELU(W1 x̃ + b1) in R^m, x̂ = W2 h + b2.

    Trained by reconstruction like the SAE, so the m-dimensional features must keep the input's information and
    cannot collapse; no sparsity, no dead-latent handling. Same interface as TopKSAE (encode, decode, forward, loss).
    """

    def __init__(self, d: int, m: int, seed: int = 0):
        super().__init__()
        self.d, self.m = d, m
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.up = nn.Linear(d, m)
            self.down = nn.Linear(m, d)

    def encode(self, x):
        return torch.nn.functional.gelu(self.up(x))

    def decode(self, h):
        return self.down(h)

    def forward(self, x):
        h = self.encode(x)
        return self.decode(h), h

    def normalize_decoder(self):
        pass

    def loss(self, x):
        xh, _ = self(x)
        var = (x - x.mean(0)).pow(2).sum(-1).mean().clamp_min(1e-8)
        fvu = (x - xh).pow(2).sum(-1).mean() / var
        return fvu, {"fvu": float(fvu.detach()), "aux": 0.0, "dead": 0.0}
