"""
model_3d.py
-----------
Fast-LiDARNet — 3-D Sparse Convolution backbone (paper-faithful).

Architecture (arXiv:2105.09932, Section III-A)
----------------------------------------------
Input : SparseConvTensor  features=(N, C_in)  coords=(N, 4) [batch, z, y, x]
        spatial_shape = (30, 400, 400)
        C_in = cfg.VOXEL_FEATURE_CHANNELS  (3: mean intensity, log count, height_std)

Backbone: initial SubMConv + 4 residual sparse blocks + 4 stride-2 downsampling
          convolutions, matching the paper's channel progression 16→16→32→64.

    Initial : SubMConv3d(C_in → 16)
    Block 1 : SubMConv residual  16→16   | DownConv stride-2  16→16  → (15,200,200)
    Block 2 : SubMConv residual  16→16   | DownConv stride-2  16→32  → ( 8,100,100)
    Block 3 : SubMConv residual  32→32   | DownConv stride-2  32→64  → ( 4, 50, 50)
    Block 4 : SubMConv residual  64→64   | DownConv stride-2  64→64  → ( 2, 25, 25)
    → .dense()  →  (B, 64, 2, 25, 25)
    → AdaptiveAvgPool3d(1)  →  64-d feature vector

Head (per lookahead k = 0 … K-1):
    Linear(64, 5)  →  [gamma, nu, alpha, beta, x_det]
    (identical to model.py — same evidential regression formulation)

Installation
------------
    CUDA 11.8 : pip install spconv-cu118
    CUDA 12.1 : pip install spconv-cu121
    CUDA 12.4 : pip install spconv-cu124

    Check your CUDA version with: nvcc --version
    spconv wheel index: https://github.com/traveller59/spconv
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import spconv.pytorch as spconv
except ImportError as e:
    raise ImportError(
        "spconv is required for the 3-D sparse backbone.\n"
        "Install with: pip install spconv-cu118  (adjust for your CUDA version).\n"
        f"Original error: {e}"
    )

import config as cfg
from preprocess_3d import SPATIAL_SHAPE


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class _SubMResBlock(spconv.SparseModule):
    """
    Submanifold sparse residual block.

    Both convolutions operate at the same spatial resolution (SubMConv3d),
    so the active voxel set is unchanged and residual addition is well-defined.
    Channel change (in_ch != out_ch) is handled by a 1×1×1 SubMConv shortcut.

    Parameters
    ----------
    indice_key : str
        Shared key for all SubMConv3d layers at this resolution level.
        spconv caches the neighbour index table once per key, saving
        computation when multiple convolutions share the same spatial layout.
    """

    def __init__(self, in_ch: int, out_ch: int, indice_key: str):
        super().__init__()
        self.conv1 = spconv.SubMConv3d(
            in_ch, out_ch, kernel_size=3, padding=1, bias=False,
            indice_key=indice_key)
        self.bn1   = nn.BatchNorm1d(out_ch, eps=1e-3, momentum=0.01)

        self.conv2 = spconv.SubMConv3d(
            out_ch, out_ch, kernel_size=3, padding=1, bias=False,
            indice_key=indice_key)
        self.bn2   = nn.BatchNorm1d(out_ch, eps=1e-3, momentum=0.01)

        # Shortcut: 1×1×1 SubMConv when channel dimension changes
        if in_ch != out_ch:
            self.shortcut = spconv.SubMConv3d(
                in_ch, out_ch, kernel_size=1, bias=False,
                indice_key=indice_key + '_sc')
            self.bn_sc = nn.BatchNorm1d(out_ch, eps=1e-3, momentum=0.01)
        else:
            self.shortcut = None

    def forward(self, x: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        residual = x

        out = self.conv1(x)
        out = out.replace_feature(F.relu(self.bn1(out.features)))

        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))

        if self.shortcut is not None:
            residual = self.shortcut(x)
            residual = residual.replace_feature(self.bn_sc(residual.features))

        out = out.replace_feature(F.relu(out.features + residual.features))
        return out


class _DownConv(spconv.SparseModule):
    """
    Stride-2 sparse convolution for spatial downsampling.
    Applied after each residual block, as described in the paper:
    'an additional sparse convolution with stride of 2 after each block'.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = spconv.SparseConv3d(
            in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn   = nn.BatchNorm1d(out_ch, eps=1e-3, momentum=0.01)

    def forward(self, x: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        out = self.conv(x)
        out = out.replace_feature(F.relu(self.bn(out.features)))
        return out


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class FastLiDARNet3D(nn.Module):
    """
    3-D sparse convolution Fast-LiDARNet (paper-faithful backbone).

    Parameters
    ----------
    k_lookahead   : int   — number of future curvature heads
    spatial_shape : tuple — (Z, Y, X) voxel grid dimensions; must match
                            SPATIAL_SHAPE in preprocess_3d.py
    """

    def __init__(self,
                 k_lookahead:   int   = cfg.K_LOOKAHEAD,
                 spatial_shape: tuple = SPATIAL_SHAPE):
        super().__init__()
        self.k             = k_lookahead
        self.spatial_shape = list(spatial_shape)   # spconv wants a list

        # --- Initial feature extraction (no spatial change) ---
        self.init_conv = spconv.SparseSequential(
            spconv.SubMConv3d(cfg.VOXEL_FEATURE_CHANNELS, 16,
                              kernel_size=3, padding=1,
                              bias=False, indice_key='init'),
            nn.BatchNorm1d(16, eps=1e-3, momentum=0.01),
            nn.ReLU(),
        )

        # --- Block 1: 16 ch, spatial (30, 400, 400) ---
        self.block1 = _SubMResBlock(16, 16, indice_key='res0')
        self.down1  = _DownConv(16, 16)
        # → (15, 200, 200)

        # --- Block 2: 16 ch, spatial (15, 200, 200) ---
        self.block2 = _SubMResBlock(16, 16, indice_key='res1')
        self.down2  = _DownConv(16, 32)
        # → (8, 100, 100)

        # --- Block 3: 32 ch, spatial (8, 100, 100) ---
        self.block3 = _SubMResBlock(32, 32, indice_key='res2')
        self.down3  = _DownConv(32, 64)
        # → (4, 50, 50)

        # --- Block 4: 64 ch, spatial (4, 50, 50) ---
        self.block4 = _SubMResBlock(64, 64, indice_key='res3')
        self.down4  = _DownConv(64, 64)
        # → (2, 25, 25)  — converted to dense then pooled

        # --- Global pooling (dense domain) ---
        self.pool = nn.AdaptiveAvgPool3d(1)     # (B, 64, 2, 25, 25) → (B, 64, 1, 1, 1)

        feat_dim = 64

        # --- Per-lookahead heads (identical to 2-D model) ---
        self.heads = nn.ModuleList([
            nn.Linear(feat_dim, 5) for _ in range(k_lookahead)
        ])

    def forward(self, sparse_input: spconv.SparseConvTensor):
        """
        Parameters
        ----------
        sparse_input : SparseConvTensor
            features : (N_total, VOXEL_FEATURE_CHANNELS) float32
            indices  : (N_total, 4) int32  [batch, z, y, x]
            spatial_shape : (Z, Y, X)
            batch_size : int

        Returns
        -------
        preds : list of K tensors, each (B, 5)
            [gamma, nu, alpha, beta, x_det] — same layout as model.py
        """
        x = self.init_conv(sparse_input)

        x = self.block1(x)
        x = self.down1(x)

        x = self.block2(x)
        x = self.down2(x)

        x = self.block3(x)
        x = self.down3(x)

        x = self.block4(x)
        x = self.down4(x)

        # Convert sparse → dense, then global-average-pool
        dense = x.dense()                          # (B, 64, 2, 25, 25)
        feat  = self.pool(dense).flatten(1)         # (B, 64)

        # Evidential heads (identical logic to model.py)
        preds = []
        for head in self.heads:
            raw      = head(feat)                  # (B, 5)
            gamma    = raw[:, 0:1]
            log_nu   = raw[:, 1:2]
            log_alph = raw[:, 2:3]
            log_beta = raw[:, 3:4]
            x_det    = raw[:, 4:5]

            nu    = F.softplus(log_nu)
            alpha = F.softplus(log_alph) + 1.0     # alpha > 1
            beta  = F.softplus(log_beta) + 0.05    # §7 ablation: floor against NIG degenerate min (β→0)

            preds.append(
                torch.cat([gamma, nu, alpha, beta, x_det], dim=1)
            )

        return preds   # list of K tensors (B, 5)


# ---------------------------------------------------------------------------
# Re-export uncertainty helper (unchanged from model.py)
# ---------------------------------------------------------------------------

def epistemic_variance(nu:    torch.Tensor,
                        alpha: torch.Tensor,
                        beta:  torch.Tensor) -> torch.Tensor:
    """Var[x_k] = beta / (nu * (alpha - 1)).  Clamp denominator for stability."""
    denom = nu * (alpha - 1.0).clamp(min=1e-6)
    return beta / denom.clamp(min=1e-6)
