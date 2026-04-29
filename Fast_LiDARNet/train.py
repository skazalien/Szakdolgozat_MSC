"""
train.py
--------
Behavioural Cloning training for Fast-LiDARNet.

Loss (per lookahead k, paper eq. 5)
------------------------------------
    scale_k  = 1 + exp(-y_k^2 / (2 * sigma^2))          # up-weight near-zero curvatures
    L_mae    = |y_k - gamma_k|
    L_nll    = evidential negative log-likelihood
    L_reg    = |y_k - gamma_k| * (2*alpha_k + nu_k)
    L_total  = sum_k  scale_k * (ALPHA_MAE * L_mae + L_nll + L_reg)

Usage
-----
    python train.py
"""

import math
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

try:
    from tqdm import tqdm
    _TQDM = True
except ImportError:
    _TQDM = False

import config as cfg
from model import FastLiDARNet


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DemoDataset(Dataset):
    """Loads demonstrations saved by record.py."""

    def __init__(self, path: str, augment: bool = True):
        with open(path, 'rb') as f:
            frames = pickle.load(f)

        # Filter low-curvature-dominant frames are kept but up-weighted via loss
        self._frames  = frames
        self._augment = augment
        print(f"Dataset: {len(frames)} frames loaded from {path}")

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, idx: int):
        frame  = self._frames[idx]
        bev    = frame['bev'].copy()         # (3, H, W) float32
        labels = frame['labels'].copy()      # (K,)      float32

        if self._augment:
            bev, labels = _augment(bev, labels)

        return torch.from_numpy(bev), torch.from_numpy(labels)


# ---------------------------------------------------------------------------
# Data augmentation (paper §IV-B)
# ---------------------------------------------------------------------------

def _augment(bev: np.ndarray, labels: np.ndarray):
    """
    Random yaw-rotation augmentation on the BEV image.

    A random rotation in ±10° is applied to the BEV grid (using scipy to
    avoid importing heavy dependencies at module level).  The curvature
    labels are corrected so the model learns to return to the centreline
    within 20 metres.
    """
    import scipy.ndimage as ndi

    angle_deg = np.random.uniform(-10.0, 10.0)
    # Rotate each channel independently (no reshape needed for 2-D)
    rotated = np.stack([
        ndi.rotate(bev[c], angle_deg, reshape=False, order=1, mode='constant', cval=0.0)
        for c in range(bev.shape[0])
    ], axis=0)

    # Curvature correction: steer back to centre in 20 m at target speed
    # correction = -sin(angle_rad) / 20.0  (small-angle approximation)
    correction = -math.sin(math.radians(angle_deg)) / 20.0
    corrected_labels = labels + correction

    # Random BEV scale ±5%
    scale = np.random.uniform(0.95, 1.05)
    rotated = np.clip(rotated * scale, 0.0, 1.0)

    return rotated.astype(np.float32), corrected_labels.astype(np.float32)


# ---------------------------------------------------------------------------
# Evidential loss
# ---------------------------------------------------------------------------

def evidential_loss(preds: list, labels: torch.Tensor,
                     alpha_mae: float = cfg.ALPHA_MAE,
                     sigma: float     = cfg.SIGMA_CURVATURE):
    """
    Compute the combined evidential loss over all K lookahead heads.

    Returns
    -------
    total_loss : torch.Tensor  — combined loss for backprop
    mean_l1    : float         — pure L1 curvature error (used for checkpointing)
    """
    total  = torch.zeros(1, device=labels.device)
    l1_sum = 0.0

    for k, pred in enumerate(preds):
        y      = labels[:, k]
        gamma  = pred[:, 0]
        nu     = pred[:, 1]
        alpha  = pred[:, 2]
        beta   = pred[:, 3]

        scale = 1.0 + torch.exp(-y ** 2 / (2.0 * sigma ** 2))
        l_mae = torch.abs(y - gamma)

        omega = 2.0 * beta * (1.0 + nu)
        l_nll = (
            0.5 * torch.log(math.pi / nu.clamp(min=1e-6))
            - alpha * torch.log(omega.clamp(min=1e-6))
            + (alpha + 0.5) * torch.log(((y - gamma) ** 2 * nu + omega).clamp(min=1e-6))
            + torch.lgamma(alpha.clamp(min=1e-6))
            - torch.lgamma((alpha + 0.5).clamp(min=1e-6))
        )
        l_reg = torch.abs(y - gamma) * (2.0 * alpha + nu)

        total  = total + (scale * (alpha_mae * l_mae + l_nll + l_reg)).mean()
        l1_sum += l_mae.mean().item()

    return total / len(preds), l1_sum / len(preds)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train() -> None:
    if not os.path.exists(cfg.DEMO_PATH):
        raise FileNotFoundError(
            f"Demonstrations not found at {cfg.DEMO_PATH}.\n"
            f"Run record.py first."
        )

    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(cfg.LOG_DIR,        exist_ok=True)

    cuda_available = torch.cuda.is_available()
    device         = torch.device('cuda' if cuda_available else 'cpu')

    if cuda_available:
        torch.backends.cudnn.benchmark = True   # auto-tune kernels for fixed input shape
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"Device: {gpu_name}  ({vram_gb:.1f} GB VRAM)")
    else:
        n_threads = os.cpu_count() or 1
        torch.set_num_threads(n_threads)
        print(f"Device: cpu  ({n_threads} threads)")

    # num_workers > 0 deadlocks or causes high CPU usage on Windows (spawn method).
    # Keep it at 0; the bottleneck with a pre-loaded in-memory dataset is the GPU,
    # not data loading.
    dataset    = DemoDataset(cfg.DEMO_PATH, augment=True)
    dataloader = DataLoader(dataset, batch_size=cfg.BC_BATCH_SIZE,
                            shuffle=True,
                            num_workers=0,
                            pin_memory=cuda_available)

    model = FastLiDARNet(k_lookahead=cfg.K_LOOKAHEAD).to(device)
    optim = torch.optim.Adam(model.parameters(),
                              lr=cfg.BC_LR,
                              weight_decay=cfg.BC_WEIGHT_DECAY,
                              betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg.BC_EPOCHS)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training for {cfg.BC_EPOCHS} epochs ...")

    log_path = os.path.join(cfg.LOG_DIR, 'train_loss.csv')
    with open(log_path, 'w') as lf:
        lf.write('epoch,total_loss,l1_loss,lr,elapsed_s\n')

    best_l1     = float('inf')
    epoch_times = []

    for epoch in range(1, cfg.BC_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        epoch_l1   = 0.0
        n_batches  = 0
        t0         = time.time()

        if _TQDM:
            batch_iter = tqdm(dataloader,
                              desc=f"Epoch {epoch:4d}/{cfg.BC_EPOCHS}",
                              leave=False, unit='batch',
                              bar_format='{l_bar}{bar:20}{r_bar}')
        else:
            batch_iter = dataloader

        for bev, labels in batch_iter:
            bev    = bev.to(device)
            labels = labels.to(device)

            optim.zero_grad()
            try:
                preds        = model(bev)
                loss, l1_val = evidential_loss(preds, labels)
                loss.backward()
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    torch.cuda.empty_cache()
                    raise RuntimeError(
                        f"CUDA out of memory with batch_size={cfg.BC_BATCH_SIZE}. "
                        f"Lower BC_BATCH_SIZE in config.py and retry."
                    ) from None
                raise
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            epoch_loss += loss.item()
            epoch_l1   += l1_val
            n_batches  += 1

            if _TQDM:
                batch_iter.set_postfix(l1=f'{l1_val:.5f}')

        scheduler.step()
        elapsed     = time.time() - t0
        avg_loss    = epoch_loss / max(n_batches, 1)
        avg_l1      = epoch_l1   / max(n_batches, 1)
        lr_now      = scheduler.get_last_lr()[0]

        epoch_times.append(elapsed)
        avg_epoch_s = sum(epoch_times[-10:]) / len(epoch_times[-10:])
        eta_s       = avg_epoch_s * (cfg.BC_EPOCHS - epoch)
        eta_str     = f"{int(eta_s // 60)}m{int(eta_s % 60)}s"

        # ★ checkpoint on L1 (pure curvature error), not total loss
        marker = ''
        if avg_l1 < best_l1:
            best_l1 = avg_l1
            torch.save(model.state_dict(),
                       os.path.join(cfg.CHECKPOINT_DIR, 'fast_lidarnet_best.pt'))
            marker = '  ★'

        with open(log_path, 'a') as lf:
            lf.write(f'{epoch},{avg_loss:.6f},{avg_l1:.6f},{lr_now:.6f},{elapsed:.1f}\n')

        print(f"  Epoch {epoch:4d}/{cfg.BC_EPOCHS}  "
              f"total={avg_loss:+9.4f}  L1={avg_l1:.5f}  "
              f"lr={lr_now:.2e}  {elapsed:.1f}s  ETA {eta_str}{marker}")

    torch.save(model.state_dict(), cfg.MODEL_PATH)
    print(f"\nTraining complete.")
    print(f"  Best L1 curvature error : {best_l1:.5f}")
    print(f"  Best checkpoint         → checkpoints/fast_lidarnet_best.pt")
    print(f"  Final model             → {cfg.MODEL_PATH}")


if __name__ == '__main__':
    train()
