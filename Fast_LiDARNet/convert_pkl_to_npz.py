"""
convert_pkl_to_npz.py
---------------------
One-time conversion: monolithic demonstrations_3d.pkl → per-frame .npz files
organised in episode folders, plus a meta.npz index.

Why
---
An 8.8 GB pickle is loaded entirely into RAM by pickle.load(). On Windows,
DataLoader workers spawn (no copy-on-write) and each worker duplicates the
full dataset → 4 workers × 8.8 GB blows past 32 GB RAM and freezes the box.

Per-frame .npz files let workers lazy-load only the frames in each batch, so
enabling num_workers > 0 becomes safe and training speeds up significantly.

Layout produced
---------------
    demos/frames_3d/
        meta.npz                 — rel_paths, episode_ids, labels (N, K)
        episode_000001/
            frame_000001.npz     — feats, coords, labels
            frame_000002.npz
            ...
        episode_000002/
            ...

Usage
-----
    python convert_pkl_to_npz.py
    python convert_pkl_to_npz.py --pkl path/to/other.pkl --out demos/other_3d
"""

import argparse
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import config as cfg


def _default_pkl() -> str:
    return cfg.DEMO_PATH.replace('demonstrations.pkl', 'demonstrations_3d.pkl')


def _default_out() -> Path:
    return Path(cfg.MAIN_PATH) / 'demos' / 'frames_3d'


def convert(pkl_path: str, out_dir: Path) -> None:
    if not os.path.exists(pkl_path):
        print(f"ERROR: pickle not found at {pkl_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading {pkl_path} ...")
    t0 = time.time()
    with open(pkl_path, 'rb') as f:
        frames = pickle.load(f)
    print(f"  loaded {len(frames):,} frames in {time.time() - t0:.1f}s")

    if not frames:
        print("ERROR: pickle contains no frames", file=sys.stderr)
        sys.exit(1)

    sample = frames[0]
    has_ep = 'episode_id' in sample
    print(f"  keys        : {list(sample.keys())}")
    print(f"  feats shape : {sample['feats'].shape} {sample['feats'].dtype}")
    print(f"  coords shape: {sample['coords'].shape} {sample['coords'].dtype}")
    print(f"  labels shape: {sample['labels'].shape} {sample['labels'].dtype}")
    print(f"  episode_id  : {'yes' if has_ep else 'no (falling back to 0)'}")

    by_ep: dict = defaultdict(list)
    for f in frames:
        by_ep[f.get('episode_id', 0)].append(f)
    print(f"  episodes    : {len(by_ep)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing to   : {out_dir}")

    rel_paths    = []
    episode_ids  = []
    labels_list  = []
    n_total      = 0
    t0           = time.time()

    for ep_id in sorted(by_ep.keys()):
        ep_frames = by_ep[ep_id]
        ep_dir = out_dir / f'episode_{int(ep_id):06d}'
        ep_dir.mkdir(exist_ok=True)

        for idx, frame in enumerate(ep_frames):
            fname = f'frame_{idx:06d}.npz'
            out_path = ep_dir / fname
            np.savez(out_path,
                     feats=frame['feats'],
                     coords=frame['coords'],
                     labels=frame['labels'])

            rel_paths.append(f'{ep_dir.name}/{fname}')
            episode_ids.append(int(ep_id))
            labels_list.append(frame['labels'])
            n_total += 1

        if (ep_id % 25 == 0) or (n_total == len(frames)):
            elapsed = time.time() - t0
            print(f"  ep {int(ep_id):6d}: {len(ep_frames):4d} frames "
                  f"| total written {n_total:,}/{len(frames):,} "
                  f"({elapsed:.1f}s)")

    rel_paths_np   = np.asarray(rel_paths, dtype=object)
    episode_ids_np = np.asarray(episode_ids, dtype=np.int64)
    labels_np      = np.stack(labels_list, axis=0).astype(np.float32)

    meta_path = out_dir / 'meta.npz'
    np.savez(meta_path,
             rel_paths=rel_paths_np,
             episode_ids=episode_ids_np,
             labels=labels_np)

    print(f"\nDone:")
    print(f"  frames written : {n_total:,}")
    print(f"  episodes       : {len(by_ep)}")
    print(f"  meta index     : {meta_path}")
    print(f"  elapsed        : {time.time() - t0:.1f}s")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl', default=_default_pkl(),
                        help='source demonstrations_3d.pkl')
    parser.add_argument('--out', default=str(_default_out()),
                        help='output folder for frames_3d/')
    args = parser.parse_args()

    convert(args.pkl, Path(args.out))
