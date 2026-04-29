"""
preprocess_3d.py
----------------
Converts a raw (N, 4) LiDAR point cloud into spconv-ready sparse tensor inputs,
replacing the BEV projection used by the 2-D CNN backbone.

Coordinate system (vehicle-local, CARLA convention)
----------------------------------------------------
    x = forward,  y = right,  z = up

Voxel index mapping
-------------------
    x_idx = floor((x + XY_HALF) / VOXEL_SIZE)   0 … XY_VOXELS-1
    y_idx = floor((y + XY_HALF) / VOXEL_SIZE)   0 … XY_VOXELS-1
    z_idx = floor((z - Z_MIN)   / VOXEL_SIZE)   0 … Z_VOXELS-1

spconv coordinate order: [z_idx, y_idx, x_idx]  (batch index prepended by collate)

Input features (1 channel per occupied voxel — Backup_2 baseline)
-----------------------------------------------------------------
    ch0 = mean intensity of raw points in the voxel

Spatial shape (fixed, must match model_3d.py)
---------------------------------------------
    (Z_VOXELS, XY_VOXELS, XY_VOXELS) = (30, 400, 400)

After 4x stride-2 downsampling in the backbone:
    Z:  30 → 15 → 8 → 4 → 2
    XY: 400 → 200 → 100 → 50 → 25
    Final dense feature map: (B, 64, 2, 25, 25) → GlobalAvgPool → (B, 64)
"""

import math
import numpy as np
import config as cfg

# ---------------------------------------------------------------------------
# Grid constants (derived from existing config — must stay consistent)
# ---------------------------------------------------------------------------

_XY_HALF   = cfg.BEV_SIZE * cfg.BEV_RESOLUTION / 2.0        # 40.0 m
_XY_VOXELS = cfg.BEV_SIZE                                    # 400
_Z_MIN     = -3.0                                            # metres
_Z_MAX     =  3.0                                            # metres
_Z_VOXELS  = int(round((_Z_MAX - _Z_MIN) / cfg.VOXEL_SIZE_M))  # 30

# Exported so model_3d.py and train_3d.py can import the fixed shape
SPATIAL_SHAPE = (_Z_VOXELS, _XY_VOXELS, _XY_VOXELS)         # (30, 400, 400)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scan_to_sparse(scan: np.ndarray):
    """
    Convert a preprocessed point cloud to spconv sparse tensor inputs.

    Parameters
    ----------
    scan : np.ndarray, shape (N, 4), dtype float32
        Columns: [x, y, z, intensity] in vehicle-local frame.
        Points have already been range-filtered and voxel-quantised by
        LidarSensor._callback() (lidar_sensor.py).

    Returns
    -------
    feats  : np.ndarray (M, 1) float32   — per-voxel mean intensity
    coords : np.ndarray (M, 3) int32     — [z_idx, y_idx, x_idx]
             (no batch index; prepend it in the DataLoader collate function)

    If scan is None or empty, returns a single dummy voxel at the origin so
    the model can still produce a (valid but uninformative) prediction.
    """
    C = cfg.VOXEL_FEATURE_CHANNELS

    if scan is None or scan.shape[0] == 0:
        return (np.zeros((1, C), dtype=np.float32),
                np.zeros((1, 3), dtype=np.int32))

    x         = scan[:, 0]
    y         = scan[:, 1]
    z         = scan[:, 2]
    intensity = scan[:, 3]

    # --- Filter to FOV and Z range ---
    # Tree canopy and overhead objects above Z_MAX are excluded here,
    # solving the BEV max-height contamination problem.
    mask = (
        (x >= -_XY_HALF) & (x <  _XY_HALF) &
        (y >= -_XY_HALF) & (y <  _XY_HALF) &
        (z >=  _Z_MIN)   & (z <  _Z_MAX)
    )
    x, y, z, intensity = x[mask], y[mask], z[mask], intensity[mask]

    if x.shape[0] == 0:
        return (np.zeros((1, C), dtype=np.float32),
                np.zeros((1, 3), dtype=np.int32))

    # --- Convert to voxel indices ---
    x_idx = np.floor((x + _XY_HALF) / cfg.VOXEL_SIZE_M).astype(np.int32)
    y_idx = np.floor((y + _XY_HALF) / cfg.VOXEL_SIZE_M).astype(np.int32)
    z_idx = np.floor((z - _Z_MIN)   / cfg.VOXEL_SIZE_M).astype(np.int32)

    x_idx = np.clip(x_idx, 0, _XY_VOXELS - 1)
    y_idx = np.clip(y_idx, 0, _XY_VOXELS - 1)
    z_idx = np.clip(z_idx, 0, _Z_VOXELS  - 1)

    # spconv order: [z, y, x]
    raw_coords = np.stack([z_idx, y_idx, x_idx], axis=1)   # (N, 3) int32

    # --- Aggregate mean intensity per occupied voxel via scatter-add ---
    unique_coords, inverse = np.unique(raw_coords, axis=0, return_inverse=True)
    n_vox = unique_coords.shape[0]

    feat_sum   = np.zeros(n_vox, dtype=np.float64)
    feat_count = np.zeros(n_vox, dtype=np.float64)
    np.add.at(feat_sum,   inverse, intensity)
    np.add.at(feat_count, inverse, 1.0)
    feats = (feat_sum / np.maximum(feat_count, 1.0)).astype(np.float32)
    feats = feats[:, None]                                  # (M, 1)

    return feats, unique_coords.astype(np.int32)            # (M, 1), (M, 3)
