"""
bin_distribution.py
-------------------
Print the curvature-bin distribution of the dataset using the same
BIN_STRATEGY logic as train_3d.py — first on the FULL dataset, then on the
seeded train/val split.

Mirrors:
    - cfg.BIN_STRATEGY ('sqrt' or 'wayve')
    - cfg.WAYVE_BIN_EDGES
    - train_3d._SPLIT_SEED  (= 42)
    - train_3d._VAL_SPLIT   (= 0.2)
    - train_3d._make_curv_balanced_sampler   (uses the K//2 head as label)

Usage
-----
    python bin_distribution.py                              # auto-detect (meta.npz preferred, .pkl fallback)
    python bin_distribution.py demos/demonstrations_3d.pkl  # legacy monolithic pickle
    python bin_distribution.py demos/frames_3d/meta.npz     # per-frame .npz index
    python bin_distribution.py --bin-strategy wayve
    python bin_distribution.py --seed 7

The data_path argument accepts either a `.pkl` (legacy monolithic dump from
record.py --sparse) or a `meta.npz` (per-frame index from convert_pkl_to_npz.py).
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

import config as cfg

# Re-use the train pipeline's split function so this script is guaranteed to
# match what training actually does — no copy-paste drift.
from train_3d import _split_npz, _SPLIT_SEED, _VAL_SPLIT


# ---------------------------------------------------------------------------
# Source loading — accept either meta.npz or legacy .pkl
# ---------------------------------------------------------------------------

def load_dataset(path: Path):
    """
    Returns
    -------
    labels       : (N, K) float32   — curvature labels per lookahead head
    episode_ids  : (N,)   int64     — episode id per frame
    source_kind  : str              — 'npz' or 'pkl'
    """
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=True) as meta:
            labels      = np.asarray(meta['labels'])
            episode_ids = np.asarray(meta['episode_ids'])
        return labels, episode_ids, 'npz'

    if path.suffix == '.pkl':
        with open(path, 'rb') as f:
            frames = pickle.load(f)
        if not frames:
            raise RuntimeError(f"{path} is empty")

        labels = np.stack([np.asarray(fr['labels'], dtype=np.float32)
                           for fr in frames], axis=0)
        if 'episode_id' in frames[0]:
            episode_ids = np.array([int(fr['episode_id']) for fr in frames],
                                    dtype=np.int64)
        else:
            # Legacy pkl without per-frame episode_id — fall back to a
            # synthetic episode_id that gives a sequential 80/20 split
            # (matches the legacy `_split_frames` fallback exactly).
            n = len(frames)
            split_at = int(n * (1.0 - _VAL_SPLIT))
            episode_ids = np.zeros(n, dtype=np.int64)
            episode_ids[split_at:] = 1
            print(f"  [warn] {path.name} has no per-frame episode_id — "
                  f"using sequential 80/20 split (legacy fallback).")
        return labels, episode_ids, 'pkl'

    raise ValueError(f"Unsupported file extension: {path.suffix} "
                     f"(expected .npz or .pkl)")


def autodetect_default_path() -> Path:
    """Pick the default dataset source if the user passes nothing."""
    meta_path = Path(cfg.MAIN_PATH) / 'demos' / 'frames_3d' / 'meta.npz'
    if meta_path.exists():
        return meta_path
    legacy_pkl = Path(cfg.DEMO_PATH.replace('demonstrations.pkl',
                                             'demonstrations_3d.pkl'))
    if legacy_pkl.exists():
        return legacy_pkl
    return meta_path  # report the missing canonical path


# ---------------------------------------------------------------------------
# Bin computation — identical to train_3d._make_curv_balanced_sampler
# ---------------------------------------------------------------------------

def compute_bins(labels: np.ndarray, strategy: str):
    """
    Returns
    -------
    bin_id        : (N,) int       — bin index per frame
    counts        : (B,) float64   — frame count in each bin
    weights_per   : (N,) float64   — sampler weight per frame (1/sqrt(count) or 1/count)
    edges         : (E,) float64   — edges used (informational)
    bin_labels    : list[str]      — human-readable label per bin
    """
    mid = labels[:, cfg.K_LOOKAHEAD // 2].astype(np.float64)

    if strategy == 'wayve':
        edges  = np.array(cfg.WAYVE_BIN_EDGES, dtype=np.float64)
        bin_id = np.digitize(mid, edges)
        counts = np.bincount(bin_id, minlength=len(edges) + 1).astype(np.float64)
        inv    = np.where(counts > 0, 1.0 / counts, 0.0)

        bin_labels = []
        bin_labels.append(f"(-inf,  {edges[0]:+.3f})")
        for i in range(len(edges) - 1):
            bin_labels.append(f"[{edges[i]:+.3f}, {edges[i+1]:+.3f})")
        bin_labels.append(f"[{edges[-1]:+.3f}, +inf)")

    elif strategy == 'sqrt':
        mag    = np.abs(mid)
        edges  = np.array([0.005, 0.02, 0.05, 0.10], dtype=np.float64)
        bin_id = np.digitize(mag, edges)
        counts = np.bincount(bin_id, minlength=len(edges) + 1).astype(np.float64)
        inv    = np.where(counts > 0, 1.0 / np.sqrt(counts), 0.0)

        bin_labels = []
        bin_labels.append(f"|κ| < {edges[0]:.3f}        (straights)")
        for i in range(len(edges) - 1):
            bin_labels.append(f"|κ| ∈ [{edges[i]:.3f}, {edges[i+1]:.3f})")
        bin_labels.append(f"|κ| ≥ {edges[-1]:.3f}        (sharpest curves)")

    else:
        raise ValueError(f"Unknown BIN_STRATEGY: {strategy!r}")

    weights_per = inv[bin_id].astype(np.float64)
    return bin_id, counts, weights_per, edges, bin_labels


def expected_proportions(weights_per: np.ndarray, bin_id: np.ndarray, n_bins: int):
    """
    Per-epoch sampled proportion of each bin under
    WeightedRandomSampler(num_samples=N, replacement=True).
    """
    total = weights_per.sum()
    if total <= 0:
        return np.zeros(n_bins, dtype=np.float64)
    expected = np.zeros(n_bins, dtype=np.float64)
    for b in range(n_bins):
        expected[b] = weights_per[bin_id == b].sum() / total
    return expected


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def print_distribution(title: str,
                        bin_labels: list,
                        counts: np.ndarray,
                        expected: np.ndarray = None) -> None:
    n_total = counts.sum()
    print(f"\n=== {title}  (N = {int(n_total):,}) ===")

    has_exp = expected is not None
    cols = ['bin', 'label', 'count', 'count %']
    if has_exp:
        cols += ['sampler %', 'multiplier']
    print(f"  {cols[0]:>4}  {cols[1]:<32}  "
          f"{cols[2]:>10}  {cols[3]:>9}"
          + (f"  {cols[4]:>10}  {cols[5]:>10}" if has_exp else ""))
    print(f"  {'-'*4}  {'-'*32}  {'-'*10}  {'-'*9}"
          + (f"  {'-'*10}  {'-'*10}" if has_exp else ""))

    for b, (lbl, c) in enumerate(zip(bin_labels, counts)):
        pct = 100.0 * c / n_total if n_total > 0 else 0.0
        row = f"  {b:>4}  {lbl:<32}  {int(c):>10,}  {pct:>8.2f}%"
        if has_exp:
            ex   = 100.0 * expected[b]
            mult = (ex / pct) if pct > 1e-9 else float('nan')
            row += f"  {ex:>9.2f}%  {mult:>9.2f}x"
        print(row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Curvature-bin distribution: full dataset + seeded train/val split.")
    parser.add_argument('data_path', nargs='?', default=None,
                        help='Optional path to meta.npz OR .pkl. '
                             'Default: auto-detect (meta.npz preferred, .pkl fallback).')
    parser.add_argument('--bin-strategy', default=None, choices=['sqrt', 'wayve'],
                        help=f'Override cfg.BIN_STRATEGY (current: {cfg.BIN_STRATEGY!r})')
    parser.add_argument('--seed', type=int, default=_SPLIT_SEED,
                        help=f'Train/val split seed (default {_SPLIT_SEED})')
    parser.add_argument('--val-fraction', type=float, default=_VAL_SPLIT,
                        help=f'Val episode fraction (default {_VAL_SPLIT})')
    args = parser.parse_args()

    strategy = args.bin_strategy or cfg.BIN_STRATEGY
    path = Path(args.data_path) if args.data_path else autodetect_default_path()

    if not path.exists():
        print(f"ERROR: dataset not found at {path}", file=sys.stderr)
        print("Pass an explicit path:", file=sys.stderr)
        print("    python bin_distribution.py path/to/meta.npz", file=sys.stderr)
        print("    python bin_distribution.py path/to/demonstrations_3d.pkl", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {path} ...")
    labels_all, episode_ids, kind = load_dataset(path)
    n_total = len(labels_all)
    n_eps   = len({int(e) for e in episode_ids.tolist()})
    print(f"Loaded {n_total:,} frames across {n_eps} episodes  "
          f"(source={kind!r}, K_LOOKAHEAD={cfg.K_LOOKAHEAD}, "
          f"label_dim={labels_all.shape[1]})")
    print(f"Strategy: {strategy!r}   Split seed: {args.seed}   "
          f"Val fraction: {args.val_fraction:.0%}")

    # ---- 100% (full dataset) ---------------------------------------------
    bin_id_all, counts_all, _, _, bin_labels = compute_bins(labels_all, strategy)
    n_bins = len(counts_all)
    print_distribution("FULL DATASET (100%)", bin_labels, counts_all)

    # ---- Train / val split ------------------------------------------------
    train_idx, val_idx, _ = _split_npz(
        episode_ids, val_fraction=args.val_fraction, seed=args.seed)

    n_train = len(train_idx)
    n_val   = len(val_idx)
    print(f"\nEpisode-level split: {n_train:,} train frames "
          f"({100*n_train/n_total:.1f}%), {n_val:,} val frames "
          f"({100*n_val/n_total:.1f}%)")

    # ---- TRAIN subset (this is what feeds the WeightedRandomSampler) -----
    labels_train = labels_all[train_idx]
    bin_id_tr, counts_tr, weights_tr, _, _ = compute_bins(labels_train, strategy)
    expected_tr = expected_proportions(weights_tr, bin_id_tr, n_bins)
    print_distribution("TRAIN SUBSET (raw counts -> sampler-weighted expected proportion)",
                       bin_labels, counts_tr, expected=expected_tr)

    # ---- VAL subset (no sampler — val is iterated as-is) -----------------
    labels_val = labels_all[val_idx]
    _, counts_va, _, _, _ = compute_bins(labels_val, strategy)
    print_distribution("VAL SUBSET (no resampling, raw distribution)",
                       bin_labels, counts_va)

    # ---- Train vs Val skew warning ---------------------------------------
    print("\n--- Train <-> Val raw distribution drift (percentage points) ---")
    print(f"  {'bin':>4}  {'label':<32}  {'train %':>9}  {'val %':>9}  {'dpp':>7}")
    for b, lbl in enumerate(bin_labels):
        pct_tr = 100.0 * counts_tr[b] / max(n_train, 1)
        pct_va = 100.0 * counts_va[b] / max(n_val, 1)
        d      = pct_va - pct_tr
        flag   = '  !!' if abs(d) > 5.0 else ''
        print(f"  {b:>4}  {lbl:<32}  {pct_tr:>8.2f}%  {pct_va:>8.2f}%  {d:>+6.2f}{flag}")

    # ---- Effective sampler intensity per frame ---------------------------
    print(f"\nSampler weight stats (train):  "
          f"min={weights_tr.min():.4g}  max={weights_tr.max():.4g}  "
          f"max/min={weights_tr.max()/max(weights_tr.min(),1e-12):.1f}x")


if __name__ == '__main__':
    main()
