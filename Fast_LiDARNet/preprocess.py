"""
preprocess.py
-------------
Converts a raw (N, 4) LiDAR point cloud into a Bird's-Eye-View (BEV) image
suitable for input to the Fast-LiDARNet 2-D CNN backbone (Tier A).

BEV grid layout
---------------
    Size:        BEV_SIZE × BEV_SIZE  (default 256 × 256)
    Resolution:  BEV_RESOLUTION m / pixel  (default 0.2 m)
    Field of view: BEV_SIZE * BEV_RESOLUTION = 51.2 m × 51.2 m
    Origin:      centre of grid = vehicle position

Channels (3 total)
------------------
    0 — max height of points in cell, normalised to [0, 1]
        (mapped from [-3 m, +3 m] linearly)
    1 — log10(1 + point_count) per cell, normalised to [0, 1]
        (max clipped at log10(1 + MAX_PTS_PER_CELL))
    2 — mean intensity of points in cell  (already 0–1 from CARLA)

Points outside the BEV FOV are discarded.
"""

import math
import numpy as np

import config as cfg

# Constants derived from config
_HALF      = cfg.BEV_SIZE * cfg.BEV_RESOLUTION / 2.0   # half-width in metres
_MAX_PTS   = 32                                          # clip for log normalisation
_Z_MIN     = -3.0
_Z_MAX     =  3.0


def scan_to_bev(scan: np.ndarray) -> np.ndarray:
    """
    Convert a preprocessed point cloud to a BEV image.

    Parameters
    ----------
    scan : np.ndarray, shape (N, 4), dtype float32
        Columns: [x, y, z, intensity] in the vehicle-local frame.
        x = forward, y = left, z = up.

    Returns
    -------
    np.ndarray, shape (3, BEV_SIZE, BEV_SIZE), dtype float32
        Three-channel BEV image ready for the CNN.
        Returns a zero image if *scan* is None or empty.
    """
    H = W = cfg.BEV_SIZE
    bev = np.zeros((3, H, W), dtype=np.float32)

    if scan is None or scan.shape[0] == 0:
        return bev

    # CARLA LiDAR local frame: x=forward, y=right, z=up
    # BEV convention: pixel row 0 = forward (top of image)
    #                 pixel col 0 = left
    x   = scan[:, 0]
    y   = scan[:, 1]
    z   = scan[:, 2]
    intensity = scan[:, 3]

    # Filter to BEV FOV
    mask = (
        (x >= -_HALF) & (x < _HALF) &
        (y >= -_HALF) & (y < _HALF)
    )
    x, y, z, intensity = x[mask], y[mask], z[mask], intensity[mask]

    if x.shape[0] == 0:
        return bev

    # Convert to pixel indices
    # x forward → row index decreases (row 0 = furthest forward)
    row = np.floor((_HALF - x) / cfg.BEV_RESOLUTION).astype(np.int32)
    col = np.floor((_HALF - y) / cfg.BEV_RESOLUTION).astype(np.int32)

    # Clip to valid range (floating-point edge cases)
    row = np.clip(row, 0, H - 1)
    col = np.clip(col, 0, W - 1)

    # Accumulate per-cell statistics using np.add.at
    max_height  = np.full((H, W), _Z_MIN, dtype=np.float32)
    count       = np.zeros((H, W),       dtype=np.float32)
    intensity_s = np.zeros((H, W),       dtype=np.float32)
    count_i     = np.zeros((H, W),       dtype=np.float32)

    np.maximum.at(max_height, (row, col), z)
    np.add.at(count,          (row, col), 1.0)
    np.add.at(intensity_s,    (row, col), intensity)
    np.add.at(count_i,        (row, col), 1.0)

    # Channel 0: normalised max height
    bev[0] = np.clip((max_height - _Z_MIN) / (_Z_MAX - _Z_MIN), 0.0, 1.0)

    # Channel 1: log-normalised point count
    log_count_max = math.log10(1 + _MAX_PTS)
    bev[1] = np.clip(np.log10(1 + count) / log_count_max, 0.0, 1.0)

    # Channel 2: mean intensity (zero where no points)
    valid = count_i > 0
    bev[2, valid] = intensity_s[valid] / count_i[valid]

    return bev
