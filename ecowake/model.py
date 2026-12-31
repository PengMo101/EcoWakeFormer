"""Wake-aware graph Transformer policy (Section III-D)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9


class RBF(nn.Module):
    """Radial basis encoding psi of normalised distance (in rotor diameters)."""

    def __init__(self, n=12, max_dist=24.0):
        super().__init__()
        self.register_buffer("centres", torch.linspace(0.0, max_dist, n))
        self.width = max_dist / (n - 1)

    def forward(self, d):
        return torch.exp(-((d.unsqueeze(-1) - self.centres) / self.width) ** 2)


class BiasedAttention(nn.Module):
    """Multi-head attention with additive bias b_ij^h = lam_w^h Phi_ij + lam_d^h psi(d_ij) (Eq. 9).

    bias_mode: "wake" (directed, Eq. 9), "distance" (symmetric distance bias only) or "none".
    """

    def __init__(self, dim, heads, bias_mode="wake", n_rbf=12):
        super().__init__()
        self.h, self.dk, self.mode = heads, dim // heads, bias_mode
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        if bias_mode in ("wake", "distance"):
            self.rbf = RBF(n_rbf)
            self.lam_d = nn.Linear(n_rbf, heads, bias=False)
        if bias_mode == "wake":
            self.lam_w = nn.Parameter(torch.ones(heads))

    def forward(self, xq, xk, phi=None, dist=None, key_valid=None):
        r, lq, d = xq.shape
        lk = xk.shape[1]
        q = self.q(xq).view(r, lq, self.h, self.dk).transpose(1, 2)
        k = self.k(xk).view(r, lk, self.h, self.dk).transpose(1, 2)
        v = self.v(xk).view(r, lk, self.h, self.dk).transpose(1, 2)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        if self.mode in ("wake", "distance"):
            s = s + self.lam_d(self.rbf(dist)).permute(0, 3, 1, 2)
        if self.mode == "wake":
            s = s + self.lam_w.view(1, -1, 1, 1) * phi.unsqueeze(1)
        if key_valid is not None:
            s = s.masked_fill(~key_valid[:, None, None, :], NEG)
        out = (s.softmax(-1) @ v).transpose(1, 2).reshape(r, lq, d)
        return self.o(out)


class EncoderLayer(nn.Module):
    def __init__(self, dim, heads, bias_mode):
        super().__init__()
        self.attn = BiasedAttention(dim, heads, bias_mode)
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.ReLU(), nn.Linear(4 * dim, dim))

    def forward(self, h, phi, dist, valid):
        h = self.n1(h + self.attn(h, h, phi, dist, valid))
        return self.n2(h + self.ff(h))


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class EcoWakeFormer(nn.Module):
    def __init__(self, n_raster, ctx_dim, grid, width=128, layers=4, heads=8, patch=4,
                 logit_clip=10.0, bias_mode="wake", eco_attention=True, phi_scale=10.0):
        super().__init__()
        self.phi_scale, self.xi, self.eco = phi_scale, logit_clip, eco_attention
        feat = n_raster + 2
        self.cell_embed = mlp(feat, width, width)
        self.node_embed = mlp(feat, width, width)
        self.encoder = nn.ModuleList(EncoderLayer(width, heads, bias_mode) for _ in range(layers))
        self.cand_attn = BiasedAttention(width, heads, bias_mode)
        self.ctx = mlp(ctx_dim, width, width)
        self.query = mlp(3 * width, width, width)
        if eco_attention:
            self.stem = nn.Sequential(nn.Conv2d(n_raster, width, patch, stride=patch), nn.ReLU(),
                                      nn.Conv2d(width, width, 1))
            n_tok = (grid // patch) ** 2
            self.pos = nn.Parameter(torch.zeros(1, n_tok, width))
            self.eco_attn = nn.MultiheadAttention(width, heads, batch_first=True)
            self.eco_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def encode_static(self, feat, raster):
        """feat (R, C, n_raster + 2), raster (R, n_raster, G, G)."""
        out = {"cell": self.cell_embed(feat), "node": self.node_embed(feat)}
        if self.eco:
            e = self.stem(raster).flatten(2).transpose(1, 2)
            out["eco"] = e + self.pos
        return out

    def forward(self, static, phi, dist, placed, placed_valid, ctx, mask):
        """Logits over candidate cells.

        phi (R, C, C) wake coupling, dist (C, C) in rotor diameters, placed (R, t) cell indices,
        placed_valid (R, t), ctx (R, ctx_dim), mask (R, C) feasible cells.
        """
        cell = static["cell"]
        r, c, d = cell.shape
        t = placed.shape[1]
        if t > 0:
            h = torch.gather(static["node"], 1, placed.unsqueeze(-1).expand(r, t, d))
            rows = torch.gather(phi, 1, placed.unsqueeze(-1).expand(r, t, c))
            phi_pp = torch.gather(rows, 2, placed.unsqueeze(1).expand(r, t, t)) * self.phi_scale
            drow = dist[placed]                                          # (R, t, C)
            dist_pp = torch.gather(drow, 2, placed.unsqueeze(1).expand(r, t, t))
            for layer in self.encoder:
                h = layer(h, phi_pp, dist_pp, placed_valid)
            phi_cp = torch.gather(phi, 2, placed.unsqueeze(1).expand(r, c, t)) * self.phi_scale
            dist_cp = drow.transpose(1, 2)
            wake_ctx = self.cand_attn(cell, h, phi_cp, dist_cp, placed_valid)
        else:
            wake_ctx = torch.zeros_like(cell)
        q = self.query(torch.cat([cell, wake_ctx, self.ctx(ctx).unsqueeze(1).expand(r, c, d)], -1))
        if self.eco:
            e = static["eco"]
            q = self.eco_norm(q + self.eco_attn(q, e, e, need_weights=False)[0])
        logits = self.xi * torch.tanh(self.head(q).squeeze(-1))
        return logits.masked_fill(~mask, NEG)
