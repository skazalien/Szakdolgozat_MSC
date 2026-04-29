"""
model.py
--------
Fast-LiDARNet — Tier A (BEV 2-D CNN backbone).

Architecture
------------
Input : BEV image  (B, 3, 256, 256)

Backbone: 4 residual conv blocks with progressive downsampling
    Block 1: 3  → 16  channels, stride 2  →  128×128
    Block 2: 16 → 16  channels, stride 2  →   64×64
    Block 3: 16 → 32  channels, stride 2  →   32×32
    Block 4: 32 → 64  channels, stride 2  →   16×16
    → Global average pool → 64-d feature vector

Head (per lookahead k = 0 … K-1):
    Linear(64, 5)  →  [gamma, log_nu, log_alpha, log_beta, x_det]
        gamma     : mean of evidential distribution (= deterministic curvature)
        nu        : softplus(log_nu)          > 0
        alpha     : softplus(log_alpha) + 1   > 1  (required for finite variance)
        beta      : softplus(log_beta)         > 0
        x_det     : raw deterministic curvature (supervised with L1 only)

    In practice gamma == x_det during inference; x_det is kept as a
    separate branch following the paper's "deterministic" ablation model.

Uncertainty (computed post-inference, not stored in forward pass):
    Var[x_k] = beta_k / (nu_k * (alpha_k - 1))

Reference: arXiv:2105.09932, Section III-A and III-B.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as cfg


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class _ResBlock(nn.Module):
    """2-D residual block with optional stride-2 downsampling."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1,      padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class FastLiDARNet(nn.Module):
    """
    BEV-based Fast-LiDARNet (Tier A).

    Parameters
    ----------
    k_lookahead : int
        Number of future curvature heads (default from config).
    """

    def __init__(self, k_lookahead: int = cfg.K_LOOKAHEAD):
        super().__init__()
        self.k = k_lookahead

        # --- Backbone ---
        self.backbone = nn.Sequential(
            _ResBlock( 3, 16, stride=2),   # → 128×128
            _ResBlock(16, 16, stride=2),   # →  64×64
            _ResBlock(16, 32, stride=2),   # →  32×32
            _ResBlock(32, 64, stride=2),   # →  16×16
            nn.AdaptiveAvgPool2d(1),       # →  1×1
        )
        feat_dim = 64

        # --- Per-lookahead heads ---
        # Each head outputs 5 values: [gamma, log_nu, log_alpha, log_beta, x_det]
        self.heads = nn.ModuleList([
            nn.Linear(feat_dim, 5) for _ in range(k_lookahead)
        ])

    def forward(self, bev: torch.Tensor):
        """
        Parameters
        ----------
        bev : (B, 3, H, W) float32

        Returns
        -------
        preds : list of K tensors, each (B, 5)
            Order per column: [gamma, nu, alpha, beta, x_det]
            nu, alpha, beta already have activations applied.
        """
        feat = self.backbone(bev).flatten(1)   # (B, 64)

        preds = []
        for head in self.heads:
            raw = head(feat)                            # (B, 5)
            gamma    = raw[:, 0:1]
            log_nu   = raw[:, 1:2]
            log_alph = raw[:, 2:3]
            log_beta = raw[:, 3:4]
            x_det    = raw[:, 4:5]

            nu    = F.softplus(log_nu)
            alpha = F.softplus(log_alph) + 1.0          # alpha > 1
            beta  = F.softplus(log_beta)

            preds.append(torch.cat([gamma, nu, alpha, beta, x_det], dim=1))  # (B, 5)

        return preds   # list of K tensors (B, 5)


# ---------------------------------------------------------------------------
# Uncertainty helper
# ---------------------------------------------------------------------------

def epistemic_variance(nu: torch.Tensor,
                        alpha: torch.Tensor,
                        beta: torch.Tensor) -> torch.Tensor:
    """Var[x_k] = beta / (nu * (alpha - 1)).  Clamp denominator for stability."""
    denom = nu * (alpha - 1.0).clamp(min=1e-6)
    return beta / denom.clamp(min=1e-6)
