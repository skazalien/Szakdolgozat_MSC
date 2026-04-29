"""
train_3d.py
-----------
Behavioural Cloning training for Fast-LiDARNet with 3-D sparse backbone.

Identical loss function to train.py; differences:
  - Sparse DataLoader (custom collate function) and the 3-D model.
  - Episode-level 80/20 train/val split: frames that share an episode_id
    are kept together; the last 20% of shuffled episodes form the val set.
    Falls back to a sequential 80/20 block split for pkl files recorded
    before episode_id was added (backward compatible).
  - Validation pass (model.eval + no_grad) at the end of every epoch.
  - best.pt is saved on lowest *validation* L1, not training L1.

Log columns (train_3d_loss.csv)
---------------------------------
    epoch, train_loss, train_l1, val_loss, val_l1, lr, elapsed_s

Usage
-----
    python train_3d.py
"""

import math
import os
import pickle
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

try:
    import spconv.pytorch as spconv
except ImportError:
    raise ImportError("Install spconv: pip install spconv-cu118  (match your CUDA version)")

try:
    from tqdm import tqdm
    _TQDM = True
except ImportError:
    _TQDM = False

import config as cfg
from model_3d      import FastLiDARNet3D
from preprocess_3d import SPATIAL_SHAPE, scan_to_sparse

_VAL_SPLIT  = 0.2   # fraction of episodes held out for validation
_SPLIT_SEED = 42    # fixed seed for reproducible split


# ---------------------------------------------------------------------------
# Episode-level train/val split
# ---------------------------------------------------------------------------

def _split_frames(frames: list,
                  val_fraction: float = _VAL_SPLIT,
                  seed: int = _SPLIT_SEED):
    """
    Split a flat frame list into train and val subsets.

    If frames contain an 'episode_id' key (recorded with the updated
    record.py), episodes are shuffled deterministically and the last
    val_fraction of them form the val set — guaranteeing that no val frame
    shares a location with a train frame.

    For legacy pkl files without 'episode_id', the list is divided at the
    80% index boundary (episodes were recorded sequentially, so the last
    20% of frames correspond to the last ~20% of episodes).

    Returns
    -------
    train_frames : list[dict]
    val_frames   : list[dict]
    n_episodes   : int   — number of distinct episodes found (or estimated)
    split_mode   : str   — 'episode-level' or 'sequential block (legacy)'
    """
    if frames and 'episode_id' in frames[0]:
        by_ep = defaultdict(list)
        for f in frames:
            by_ep[f['episode_id']].append(f)

        ep_ids = sorted(by_ep.keys())
        rng = random.Random(seed)
        rng.shuffle(ep_ids)

        n_val     = max(1, round(len(ep_ids) * val_fraction))
        val_ids   = set(ep_ids[-n_val:])
        train_ids = set(ep_ids[:-n_val])

        train_frames = [f for f in frames if f['episode_id'] in train_ids]
        val_frames   = [f for f in frames if f['episode_id'] in val_ids]
        return train_frames, val_frames, len(ep_ids), 'episode-level'
    else:
        split_idx    = int(len(frames) * (1.0 - val_fraction))
        train_frames = frames[:split_idx]
        val_frames   = frames[split_idx:]
        n_ep_est     = max(1, round(len(frames) / 200))
        return train_frames, val_frames, n_ep_est, 'sequential block (legacy)'


# ---------------------------------------------------------------------------
# Episode-level split over .npz index
# ---------------------------------------------------------------------------

def _split_npz(episode_ids: np.ndarray,
               val_fraction: float = _VAL_SPLIT,
               seed: int = _SPLIT_SEED):
    """
    Shuffle unique episode IDs deterministically, hold out the last
    val_fraction for validation, and return frame-level index arrays.

    Returns
    -------
    train_idx : np.ndarray (int64) — indices into the flat frame list
    val_idx   : np.ndarray (int64)
    n_eps     : int                — total distinct episodes
    """
    unique_eps = sorted({int(e) for e in episode_ids.tolist()})
    rng = random.Random(seed)
    rng.shuffle(unique_eps)

    n_val    = max(1, round(len(unique_eps) * val_fraction))
    val_set  = set(unique_eps[-n_val:])

    is_val = np.fromiter(
        (int(e) in val_set for e in episode_ids.tolist()),
        dtype=bool, count=len(episode_ids))

    train_idx = np.nonzero(~is_val)[0]
    val_idx   = np.nonzero( is_val)[0]
    return train_idx, val_idx, len(unique_eps)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class NpzDataset(Dataset):
    """
    Lazy-loading dataset backed by per-frame .npz files (one file per frame,
    organised in episode sub-folders).  Paired with `convert_pkl_to_npz.py`.

    Each worker opens only the frames in its batch → dataset state duplicated
    across workers is a tiny index, not the full 8+ GB of tensor data.
    """

    def __init__(self,
                 rel_paths: np.ndarray,
                 base_dir:  str,
                 augment:   bool = True):
        self._paths   = [str(p) for p in rel_paths]
        self._base    = base_dir
        self._augment = augment

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, idx: int):
        path = os.path.join(self._base, self._paths[idx])
        with np.load(path) as d:
            feats  = d['feats'].astype(np.float32, copy=True)
            coords = d['coords'].astype(np.int32,  copy=True)
            labels = d['labels'].astype(np.float32, copy=True)

        if self._augment:
            feats, coords, labels = _augment_sparse(feats, coords, labels)

        return feats, coords, torch.from_numpy(labels)


class DemoDataset3D(Dataset):
    """Legacy in-memory dataset (used only when no .npz index exists)."""

    def __init__(self, frames: list, augment: bool = True):
        self._frames  = frames
        self._augment = augment

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, idx: int):
        frame  = self._frames[idx]
        feats  = frame['feats'].copy()
        coords = frame['coords'].copy()
        labels = frame['labels'].copy()

        if self._augment:
            feats, coords, labels = _augment_sparse(feats, coords, labels)

        return feats, coords, torch.from_numpy(labels)


# ---------------------------------------------------------------------------
# Curvature-bin balanced sampler
# ---------------------------------------------------------------------------

def _make_curv_balanced_sampler(labels_train: np.ndarray):
    # Without rebalancing, ~80-90% of frames have |curv| < 0.005 (straights),
    # so L1 collapses model output toward zero AND systematically biases the
    # heads toward the (non-zero) mean of the residual asymmetry — every head's
    # val gamma_mean was slightly negative in the prior retrain, producing the
    # constant +0.019 left-curvature command on straights that catastrophically
    # drifted the uniform / evidential modes.
    #
    # Two strategies, selectable via cfg.BIN_STRATEGY:
    #   'sqrt'  — 5 magnitude bins, weight = 1/sqrt(count). Soft balancing,
    #             preserves residual distribution skew (legacy approach).
    #   'wayve' — 8 SIGNED bins after Bewley et al. 2019 (Wayve), weight =
    #             1/count. Hard upsampling: every bin contributes equal
    #             expected sample count per epoch. Symmetric across sign so
    #             left and right curvatures are seen equally often, breaking
    #             the straight-road sign bias.
    mid = labels_train[:, cfg.K_LOOKAHEAD // 2].astype(np.float64)

    if cfg.BIN_STRATEGY == 'wayve':
        edges  = np.array(cfg.WAYVE_BIN_EDGES, dtype=np.float64)
        bin_id = np.digitize(mid, edges)                         # 0..len(edges)
        counts = np.bincount(bin_id, minlength=len(edges) + 1).astype(np.float64)
        inv    = np.where(counts > 0, 1.0 / counts, 0.0)
    elif cfg.BIN_STRATEGY == 'sqrt':
        mag    = np.abs(mid)
        edges  = np.array([0.005, 0.02, 0.05, 0.10], dtype=np.float64)
        bin_id = np.digitize(mag, edges)
        counts = np.bincount(bin_id, minlength=len(edges) + 1).astype(np.float64)
        inv    = np.where(counts > 0, 1.0 / np.sqrt(counts), 0.0)
    else:
        raise ValueError(f"Unknown BIN_STRATEGY: {cfg.BIN_STRATEGY!r}")

    weights = inv[bin_id].astype(np.float64)
    sampler = WeightedRandomSampler(
        weights=weights.tolist(),
        num_samples=len(weights),
        replacement=True,
    )
    return sampler, counts


# ---------------------------------------------------------------------------
# DataLoader worker init — per-worker numpy seed
# ---------------------------------------------------------------------------

def _worker_init_fn(worker_id: int) -> None:
    """Re-seed numpy per worker — Windows spawn inherits identical numpy state
    across all workers, which would collapse augmentation diversity."""
    seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Data augmentation
# ---------------------------------------------------------------------------

def _augment_sparse(feats:  np.ndarray,
                    coords: np.ndarray,
                    labels: np.ndarray):
    """
    Sparse-domain augmentation matching paper §IV-B.

    Yaw rotation ±10°:
        Rotate (x_idx, y_idx) around the grid centre.
        Coords that fall outside the grid after rotation are dropped.
        Curvature labels are corrected so the model learns to return to
        the centreline within 20 m.

    Intensity scale ±5%:
        Multiply mean intensity by a uniform factor in [0.95, 1.05].
    """
    from preprocess_3d import _XY_VOXELS

    angle_deg = np.random.uniform(-10.0, 10.0)
    angle_rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)

    z_idx = coords[:, 0].astype(np.float32)
    y_idx = coords[:, 1].astype(np.float32)
    x_idx = coords[:, 2].astype(np.float32)

    cx = cy = _XY_VOXELS / 2.0
    x_c = x_idx - cx
    y_c = y_idx - cy

    x_rot = cos_a * x_c - sin_a * y_c + cx
    y_rot = sin_a * x_c + cos_a * y_c + cy

    x_new = np.round(x_rot).astype(np.int32)
    y_new = np.round(y_rot).astype(np.int32)

    valid  = (x_new >= 0) & (x_new < _XY_VOXELS) & \
             (y_new >= 0) & (y_new < _XY_VOXELS)
    x_new  = x_new[valid]
    y_new  = y_new[valid]
    z_new  = z_idx[valid].astype(np.int32)
    feats  = feats[valid]

    new_coords = np.stack([z_new, y_new, x_new], axis=1)

    # Merge voxels that collide after rotation by averaging mean intensity.
    unique_coords, inverse = np.unique(new_coords, axis=0, return_inverse=True)
    n_vox = unique_coords.shape[0]
    feat_sum   = np.zeros(n_vox, dtype=np.float64)
    feat_count = np.zeros(n_vox, dtype=np.float64)
    np.add.at(feat_sum,   inverse, feats[:, 0].astype(np.float64))
    np.add.at(feat_count, inverse, 1.0)
    feats_out = (feat_sum / np.maximum(feat_count, 1.0)).astype(np.float32)

    scale = np.random.uniform(0.95, 1.05)
    feats_out = np.clip(feats_out * scale, 0.0, 1.0)[:, None]   # (M, 1)

    correction = -math.sin(angle_rad) / 20.0
    labels_out = (labels + correction).astype(np.float32)

    return feats_out, unique_coords.astype(np.int32), labels_out


# ---------------------------------------------------------------------------
# DataLoader collate function
# ---------------------------------------------------------------------------

def sparse_collate(batch):
    """
    Assemble a mini-batch of variable-size sparse samples into a single
    SparseConvTensor.
    """
    all_feats  = []
    all_coords = []
    all_labels = []

    for b_idx, (feats, coords, labels) in enumerate(batch):
        batch_col = np.full((coords.shape[0], 1), b_idx, dtype=np.int32)
        coords_4d = np.concatenate([batch_col, coords], axis=1)
        all_feats.append(feats)
        all_coords.append(coords_4d)
        all_labels.append(labels)

    feats_cat  = torch.from_numpy(np.concatenate(all_feats,  axis=0))
    coords_cat = torch.from_numpy(np.concatenate(all_coords, axis=0))
    labels_cat = torch.stack(all_labels, dim=0)

    return feats_cat, coords_cat, labels_cat, len(batch)


# ---------------------------------------------------------------------------
# Evidential loss (identical to train.py)
# ---------------------------------------------------------------------------

def evidential_loss(preds:     list,
                    labels:    torch.Tensor,
                    alpha_mae: float = cfg.ALPHA_MAE,
                    sigma:     float = cfg.SIGMA_CURVATURE) -> dict:
    """
    Returns a dict with keys:
        total      — combined loss tensor (backprop target)
        gamma_l1   — evidential head (gamma) mean-absolute error
        det_l1     — deterministic head (x_det) mean-absolute error
        nll        — NIG negative log-likelihood component
        uncert     — mean epistemic std  (sqrt of beta/(nu*(alpha-1)))
        per_head   — list of K dicts with per-head diagnostics
                     (gamma_l1, det_l1, nll, uncert, gamma_mean, gamma_std,
                      nu_mean, alpha_mean, beta_mean) for head-collapse
                     debugging (see project_fast_lidarnet_evidential_instability).
    All scalar keys are plain Python floats.
    """
    total    = torch.zeros(1, device=labels.device)
    gamma_l1 = 0.0
    det_l1   = 0.0
    nll_sum  = 0.0
    uncert   = 0.0
    per_head = []

    for k, pred in enumerate(preds):
        y     = labels[:, k]
        gamma = pred[:, 0]
        nu    = pred[:, 1]
        alpha = pred[:, 2]
        beta  = pred[:, 3]
        x_det = pred[:, 4]

        # §7 ablation: straight-frame loss upweight (Liu eq. 5 scale factor) disabled.
        # Rationale: scale = 1 + exp(-y²/2σ²) assigns weight 2.0 on y=0 (straight) frames
        # and 1.33 on |y|>0.10 (corners), which doubles the gradient signal of the
        # 65%-dominant straight bin. Any residual γ-asymmetry (measured val γ_mean ≈
        # -0.005) gets baked in → cumulative left-drift in closed-loop. Replacing
        # with uniform scale=1 lets the sqrt-balanced sampler carry the full
        # straight/corner trade-off, without loss-side amplification.
        # scale  = 1.0 + torch.exp(-y ** 2 / (2.0 * sigma ** 2))   # paper-faithful (Liu eq. 5)
        scale  = torch.ones_like(y)                                # §7 ablation
        l_mae  = torch.abs(y - gamma)
        l_det  = torch.abs(y - x_det)   # diagnostic only (not in paper loss)

        omega  = 2.0 * beta * (1.0 + nu)
        l_nll  = (
            0.5 * torch.log(math.pi / nu.clamp(min=1e-6))
            - alpha * torch.log(omega.clamp(min=1e-6))
            + (alpha + 0.5) * torch.log(
                ((y - gamma) ** 2 * nu + omega).clamp(min=1e-6))
            + torch.lgamma(alpha.clamp(min=1e-6))
            - torch.lgamma((alpha + 0.5).clamp(min=1e-6))
        )
        l_reg  = l_mae * (2.0 * alpha + nu)

        # Paper eq. 5: L = Σ_k (1 + exp(-y²/2σ²)) · [α·L_MAE + L_NLL + L_R]
        total   = total + (scale * (alpha_mae * l_mae + l_nll + l_reg)).mean()

        head_gamma_l1 = l_mae.mean().item()
        head_det_l1   = l_det.mean().item()
        head_nll      = l_nll.mean().item()

        # Epistemic std: sqrt(beta / (nu * (alpha - 1))), clamped for stability
        ep_var = (beta / (nu.clamp(min=1e-6) * (alpha - 1).clamp(min=1e-6)))
        head_uncert = ep_var.clamp(min=0).sqrt().mean().item()

        gamma_l1 += head_gamma_l1
        det_l1   += head_det_l1
        nll_sum  += head_nll
        uncert   += head_uncert

        per_head.append({
            'gamma_l1':   head_gamma_l1,
            'det_l1':     head_det_l1,
            'nll':        head_nll,
            'uncert':     head_uncert,
            'gamma_mean': gamma.mean().item(),
            'gamma_std':  gamma.std().item(),
            'nu_mean':    nu.mean().item(),
            'alpha_mean': alpha.mean().item(),
            'beta_mean':  beta.mean().item(),
        })

    K = len(preds)
    return {
        'total':    total / K,
        'gamma_l1': gamma_l1 / K,
        'det_l1':   det_l1   / K,
        'nll':      nll_sum  / K,
        'uncert':   uncert   / K,
        'per_head': per_head,
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train() -> None:
    ckpt_dir      = cfg.CHECKPOINT_DIR
    snapshot_dir  = os.path.join(ckpt_dir, 'snapshots')
    log_dir       = cfg.LOG_DIR
    snapshot_every = 5    # save a training snapshot every N epochs for post-hoc analysis
    os.makedirs(ckpt_dir,     exist_ok=True)
    os.makedirs(snapshot_dir, exist_ok=True)
    os.makedirs(log_dir,      exist_ok=True)

    cuda_available = torch.cuda.is_available()
    device         = torch.device('cuda' if cuda_available else 'cpu')

    if cuda_available:
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"Device: {gpu_name}  ({vram_gb:.1f} GB VRAM)")
    else:
        n_threads = os.cpu_count() or 1
        torch.set_num_threads(n_threads)
        print(f"Device: cpu  ({n_threads} threads)")

    # ------------------------------------------------------------------ #
    # Data loading                                                         #
    # ------------------------------------------------------------------ #
    # Preferred path: per-frame .npz index produced by convert_pkl_to_npz.py.
    # Workers lazy-load single frames (~KB each) instead of duplicating the
    # monolithic 8+ GB pickle — so num_workers > 0 is safe on Windows spawn.
    npz_root  = Path(cfg.MAIN_PATH) / 'demos' / 'frames_3d'
    meta_path = npz_root / 'meta.npz'
    legacy_pkl = cfg.DEMO_PATH.replace('demonstrations.pkl',
                                       'demonstrations_3d.pkl')

    if meta_path.exists():
        print(f"Using .npz index: {meta_path}")
        with np.load(meta_path, allow_pickle=True) as meta:
            rel_paths    = meta['rel_paths']
            episode_ids  = meta['episode_ids']
            labels_all   = meta['labels']     # (N, K) float32

        train_idx, val_idx, n_episodes = _split_npz(episode_ids)
        split_mode   = 'episode-level (npz)'
        labels_train = labels_all[train_idx]

        train_dataset = NpzDataset(rel_paths[train_idx],
                                   str(npz_root), augment=True)
        val_dataset   = NpzDataset(rel_paths[val_idx],
                                   str(npz_root), augment=False)

        n_train_frames = len(train_idx)
        n_val_frames   = len(val_idx)
        total_frames   = len(rel_paths)

    elif os.path.exists(legacy_pkl):
        print(f"WARNING: no .npz index at {meta_path}")
        print(f"         falling back to legacy pkl: {legacy_pkl}")
        print(f"         run `python convert_pkl_to_npz.py` once for "
              f"num_workers-safe training.")

        with open(legacy_pkl, 'rb') as f:
            all_frames = pickle.load(f)
        train_frames, val_frames, n_episodes, split_mode = _split_frames(all_frames)

        train_dataset = DemoDataset3D(train_frames, augment=True)
        val_dataset   = DemoDataset3D(val_frames,   augment=False)

        labels_train   = np.stack([f['labels'] for f in train_frames],
                                  axis=0).astype(np.float32)
        n_train_frames = len(train_frames)
        n_val_frames   = len(val_frames)
        total_frames   = len(all_frames)

    else:
        raise FileNotFoundError(
            f"No training data found.\n"
            f"  Expected .npz index at : {meta_path}\n"
            f"  Or legacy pkl at       : {legacy_pkl}\n"
            f"Run record.py --sparse first, then convert_pkl_to_npz.py."
        )

    print(f"Loaded  : {total_frames} frames  "
          f"({n_episodes} episodes, {split_mode} split)")
    print(f"  Train : {n_train_frames} frames")
    print(f"  Val   : {n_val_frames} frames  ({_VAL_SPLIT:.0%} held out)")

    # With NpzDataset each worker holds only a tiny path index (~MB), so
    # spawning multiple workers is safe. 8 train / 4 val saturates an
    # 8C/16T class CPU; lower if you hit contention or RAM pressure.
    use_npz = isinstance(train_dataset, NpzDataset)
    train_workers = 8 if use_npz else 0
    val_workers   = 4 if use_npz else 0
    persistent    = use_npz
    prefetch      = 4 if use_npz else None

    train_sampler, bin_counts = _make_curv_balanced_sampler(labels_train)
    if cfg.BIN_STRATEGY == 'wayve':
        edges_str = " | ".join(f"{e:+.3f}" for e in cfg.WAYVE_BIN_EDGES)
        print(f"Curv-bin counts (signed, edges {edges_str}, 8 bins): "
              f"{bin_counts.astype(int).tolist()}  → wayve hard upsampling enabled")
    else:
        print(f"Curv-bin counts (|mid|<.005, <.02, <.05, <.10, ≥.10) : "
              f"{bin_counts.astype(int).tolist()}  → sqrt-soft balancing enabled")

    train_loader = DataLoader(train_dataset,
                              batch_size=cfg.BC_BATCH_SIZE,
                              sampler=train_sampler,
                              num_workers=train_workers,
                              pin_memory=cuda_available,
                              persistent_workers=persistent,
                              prefetch_factor=prefetch,
                              worker_init_fn=_worker_init_fn if use_npz else None,
                              collate_fn=sparse_collate)
    val_loader   = DataLoader(val_dataset,
                              batch_size=cfg.BC_BATCH_SIZE,
                              shuffle=False,
                              num_workers=val_workers,
                              pin_memory=cuda_available,
                              persistent_workers=persistent,
                              prefetch_factor=prefetch,
                              worker_init_fn=_worker_init_fn if use_npz else None,
                              collate_fn=sparse_collate)

    model = FastLiDARNet3D(k_lookahead=cfg.K_LOOKAHEAD).to(device)
    optim = torch.optim.Adam(model.parameters(),
                              lr=cfg.BC_LR,
                              weight_decay=cfg.BC_WEIGHT_DECAY,
                              betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=cfg.BC_EPOCHS)

    print(f"Model parameters : {sum(p.numel() for p in model.parameters()):,}")
    print(f"Spatial shape    : {SPATIAL_SHAPE}")
    print(f"Training for {cfg.BC_EPOCHS} epochs ...\n")

    log_path = os.path.join(log_dir, 'train_3d_loss.csv')
    with open(log_path, 'w') as lf:
        lf.write('epoch,'
                 'train_loss,train_gamma_l1,train_det_l1,train_nll,train_uncert,'
                 'val_loss,val_gamma_l1,val_det_l1,val_nll,val_uncert,'
                 'lr,elapsed_s\n')

    # Per-head diagnostic log (long format: one row per (epoch, split, k)).
    # Enables head-collapse detection — see project_fast_lidarnet_evidential_instability.
    per_head_path = os.path.join(log_dir, 'train_3d_per_head.csv')
    with open(per_head_path, 'w') as phf:
        phf.write('epoch,split,k,gamma_l1,det_l1,nll,uncert,'
                  'gamma_mean,gamma_std,nu_mean,alpha_mean,beta_mean\n')

    scaler = GradScaler('cuda', enabled=cuda_available)

    best_val_l1 = float('inf')
    epoch_times = []

    for epoch in range(1, cfg.BC_EPOCHS + 1):

        # ------------------------------------------------------------------ #
        # Training pass                                                        #
        # ------------------------------------------------------------------ #
        model.train()
        train_loss_sum    = 0.0
        train_gamma_l1    = 0.0
        train_det_l1      = 0.0
        train_nll         = 0.0
        train_uncert      = 0.0
        n_train           = 0
        t0                = time.time()

        # Per-head accumulators (list of dicts summed across batches)
        train_per_head = [
            {'gamma_l1': 0.0, 'det_l1': 0.0, 'nll': 0.0, 'uncert': 0.0,
             'gamma_mean': 0.0, 'gamma_std': 0.0,
             'nu_mean': 0.0, 'alpha_mean': 0.0, 'beta_mean': 0.0}
            for _ in range(cfg.K_LOOKAHEAD)
        ]

        if _TQDM:
            batch_iter = tqdm(train_loader,
                              desc=f"Epoch {epoch:4d}/{cfg.BC_EPOCHS} [train]",
                              leave=False, unit='batch',
                              bar_format='{l_bar}{bar:20}{r_bar}')
        else:
            batch_iter = train_loader

        for feats, coords, labels, batch_size in batch_iter:
            feats  = feats.to(device,  non_blocking=True)
            coords = coords.to(device, non_blocking=True).int()
            labels = labels.to(device, non_blocking=True)

            sparse_input = spconv.SparseConvTensor(
                feats, coords, SPATIAL_SHAPE, batch_size)

            optim.zero_grad(set_to_none=True)
            try:
                with autocast('cuda', enabled=cuda_available):
                    preds   = model(sparse_input)
                    metrics = evidential_loss(preds, labels)
                scaler.scale(metrics['total']).backward()
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    torch.cuda.empty_cache()
                    raise RuntimeError(
                        f"CUDA OOM at batch_size={cfg.BC_BATCH_SIZE}. "
                        f"Lower BC_BATCH_SIZE in config.py and retry."
                    ) from None
                raise
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()

            train_loss_sum += metrics['total'].item()
            train_gamma_l1 += metrics['gamma_l1']
            train_det_l1   += metrics['det_l1']
            train_nll      += metrics['nll']
            train_uncert   += metrics['uncert']
            n_train        += 1

            for k, head in enumerate(metrics['per_head']):
                for key, val in head.items():
                    train_per_head[k][key] += val

            if _TQDM:
                batch_iter.set_postfix(gamma_l1=f"{metrics['gamma_l1']:.5f}",
                                       det_l1=f"{metrics['det_l1']:.5f}")

        scheduler.step()
        N = max(n_train, 1)
        avg_train_loss     = train_loss_sum / N
        avg_train_gamma_l1 = train_gamma_l1 / N
        avg_train_det_l1   = train_det_l1   / N
        avg_train_nll      = train_nll      / N
        avg_train_uncert   = train_uncert   / N

        # ------------------------------------------------------------------ #
        # Validation pass                                                      #
        # ------------------------------------------------------------------ #
        model.eval()
        val_loss_sum    = 0.0
        val_gamma_l1    = 0.0
        val_det_l1      = 0.0
        val_nll         = 0.0
        val_uncert      = 0.0
        n_val           = 0

        val_per_head = [
            {'gamma_l1': 0.0, 'det_l1': 0.0, 'nll': 0.0, 'uncert': 0.0,
             'gamma_mean': 0.0, 'gamma_std': 0.0,
             'nu_mean': 0.0, 'alpha_mean': 0.0, 'beta_mean': 0.0}
            for _ in range(cfg.K_LOOKAHEAD)
        ]

        with torch.no_grad():
            for feats, coords, labels, batch_size in val_loader:
                feats  = feats.to(device,  non_blocking=True)
                coords = coords.to(device, non_blocking=True).int()
                labels = labels.to(device, non_blocking=True)

                sparse_input = spconv.SparseConvTensor(
                    feats, coords, SPATIAL_SHAPE, batch_size)
                preds   = model(sparse_input)
                metrics = evidential_loss(preds, labels)

                val_loss_sum += metrics['total'].item()
                val_gamma_l1 += metrics['gamma_l1']
                val_det_l1   += metrics['det_l1']
                val_nll      += metrics['nll']
                val_uncert   += metrics['uncert']
                n_val        += 1

                for k, head in enumerate(metrics['per_head']):
                    for key, val in head.items():
                        val_per_head[k][key] += val

        M = max(n_val, 1)
        avg_val_loss     = val_loss_sum / M
        avg_val_gamma_l1 = val_gamma_l1 / M
        avg_val_det_l1   = val_det_l1   / M
        avg_val_nll      = val_nll      / M
        avg_val_uncert   = val_uncert   / M

        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]

        epoch_times.append(elapsed)
        avg_epoch_s = sum(epoch_times[-10:]) / len(epoch_times[-10:])
        eta_s   = avg_epoch_s * (cfg.BC_EPOCHS - epoch)
        eta_str = f"{int(eta_s // 60)}m{int(eta_s % 60)}s"

        # Best checkpoint saved on validation gamma L1
        marker = ''
        if avg_val_gamma_l1 < best_val_l1:
            best_val_l1 = avg_val_gamma_l1
            torch.save(model.state_dict(),
                       os.path.join(ckpt_dir, 'fast_lidarnet_3d_best.pt'))
            marker = '  ★'

        # Snapshot every N epochs for post-hoc analysis (head-collapse forensics,
        # ensemble experiments, "when did fusion break" investigations).
        if epoch % snapshot_every == 0 or epoch == cfg.BC_EPOCHS:
            torch.save(model.state_dict(),
                       os.path.join(snapshot_dir, f'ep{epoch:03d}.pt'))

        with open(log_path, 'a') as lf:
            lf.write(f'{epoch},'
                     f'{avg_train_loss:.6f},{avg_train_gamma_l1:.6f},'
                     f'{avg_train_det_l1:.6f},{avg_train_nll:.6f},{avg_train_uncert:.6f},'
                     f'{avg_val_loss:.6f},{avg_val_gamma_l1:.6f},'
                     f'{avg_val_det_l1:.6f},{avg_val_nll:.6f},{avg_val_uncert:.6f},'
                     f'{lr_now:.6f},{elapsed:.1f}\n')

        # Per-head diagnostic rows (long format)
        with open(per_head_path, 'a') as phf:
            for k in range(cfg.K_LOOKAHEAD):
                tr = {key: v / N for key, v in train_per_head[k].items()}
                phf.write(f'{epoch},train,{k},'
                          f'{tr["gamma_l1"]:.6f},{tr["det_l1"]:.6f},{tr["nll"]:.6f},'
                          f'{tr["uncert"]:.6f},{tr["gamma_mean"]:.6f},'
                          f'{tr["gamma_std"]:.6f},{tr["nu_mean"]:.6f},'
                          f'{tr["alpha_mean"]:.6f},{tr["beta_mean"]:.6f}\n')
            for k in range(cfg.K_LOOKAHEAD):
                va = {key: v / M for key, v in val_per_head[k].items()}
                phf.write(f'{epoch},val,{k},'
                          f'{va["gamma_l1"]:.6f},{va["det_l1"]:.6f},{va["nll"]:.6f},'
                          f'{va["uncert"]:.6f},{va["gamma_mean"]:.6f},'
                          f'{va["gamma_std"]:.6f},{va["nu_mean"]:.6f},'
                          f'{va["alpha_mean"]:.6f},{va["beta_mean"]:.6f}\n')

        print(f"  Epoch {epoch:4d}/{cfg.BC_EPOCHS}  "
              f"train[ γ={avg_train_gamma_l1:.5f}  det={avg_train_det_l1:.5f} ]  "
              f"val[ γ={avg_val_gamma_l1:.5f}  det={avg_val_det_l1:.5f}  unc={avg_val_uncert:.4f} ]  "
              f"lr={lr_now:.2e}  {elapsed:.1f}s  ETA {eta_str}{marker}")

    model_path_3d = cfg.MODEL_PATH.replace('.pt', '_3d.pt')
    torch.save(model.state_dict(), model_path_3d)
    print(f"\nTraining complete.")
    print(f"  Best val L1 curvature error : {best_val_l1:.5f}")
    print(f"  Best checkpoint             → checkpoints/fast_lidarnet_3d_best.pt")
    print(f"  Final model                 → {model_path_3d}")
    print(f"  Training log                → {log_path}")
    print(f"  Per-head diagnostic log     → {per_head_path}")
    print(f"  Snapshot dir (every {snapshot_every} ep)  → {snapshot_dir}")


if __name__ == '__main__':
    train()
