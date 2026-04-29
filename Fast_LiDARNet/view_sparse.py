"""
view_sparse.py
--------------
Interactive viewer for sparse 3-D LiDAR frames recorded by record.py (--sparse).

Usage
-----
    python view_sparse.py                          # loads default demos/demonstrations_3d.pkl
    python view_sparse.py --pkl path/to/file.pkl
    python view_sparse.py --pkl ... --frame 42    # open at specific frame

Controls
--------
    Slider / ← →   — navigate frames
    "Go to:" + Enter — jump to frame number
    Mouse drag (3D) — rotate point cloud
    Scroll (3D)     — zoom
"""

import argparse
import os
import pickle
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.widgets as mwidgets
import mpl_toolkits.mplot3d  # noqa: F401  (registers '3d' projection)

# ---------------------------------------------------------------------------
# Grid constants — must match preprocess_3d.py exactly
# ---------------------------------------------------------------------------
_VOXEL   = 0.2     # metres per voxel
_XY_HALF = 40.0    # metres  (400 voxels * 0.2 m / 2)
_Z_MIN   = -3.0
_Z_MAX   =  3.0


def _voxel_to_real(coords: np.ndarray):
    """coords: (M,3) int32 [z_idx, y_idx, x_idx] → x,y,z in metres"""
    z_idx = coords[:, 0].astype(float)
    y_idx = coords[:, 1].astype(float)
    x_idx = coords[:, 2].astype(float)
    x = x_idx * _VOXEL - _XY_HALF + _VOXEL / 2   # forward
    y = y_idx * _VOXEL - _XY_HALF + _VOXEL / 2   # right
    z = z_idx * _VOXEL + _Z_MIN   + _VOXEL / 2   # up
    return x, y, z


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------

def view(pkl_path: str, start_frame: int = 0) -> None:
    print(f"Loading {pkl_path} …")
    with open(pkl_path, 'rb') as f:
        frames = pickle.load(f)

    n = len(frames)
    if n == 0:
        print("No frames in file.")
        return
    print(f"Loaded {n} frames.")
    start_frame = max(0, min(start_frame, n - 1))

    # ------------------------------------------------------------------ #
    # Aggregate voxel-count statistics (resolves the thesis claim of how  #
    # many active voxels a typical scan produces)                          #
    # ------------------------------------------------------------------ #
    voxel_counts = np.array([f['coords'].shape[0] for f in frames], dtype=np.int64)
    feat_dims    = np.array([f['feats'].shape[1] if f['feats'].ndim > 1 else 1
                              for f in frames], dtype=np.int64)
    pcts = np.percentile(voxel_counts, [1, 5, 25, 50, 75, 95, 99])
    print(f"\n=== Active voxel statistics (over {n} frames) ===")
    print(f"  feats.shape per voxel : {feat_dims[0]} channel(s)")
    print(f"  voxel count min       : {voxel_counts.min():>7,}")
    print(f"  voxel count max       : {voxel_counts.max():>7,}")
    print(f"  voxel count mean      : {voxel_counts.mean():>7,.0f}")
    print(f"  voxel count median    : {int(pcts[3]):>7,}")
    print(f"  percentiles (1/5/25/50/75/95/99):")
    print(f"    {' / '.join(f'{int(p):,}' for p in pcts)}")
    print(f"  std / coefficient of var: {voxel_counts.std():>7,.0f}  / {voxel_counts.std()/voxel_counts.mean()*100:.1f}%")
    print()

    # ------------------------------------------------------------------ #
    # Figure layout                                                        #
    # ------------------------------------------------------------------ #
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor('#1a1a1a')
    fig.canvas.manager.set_window_title("Sparse LiDAR Viewer")

    # 3-D scatter (main, left)
    ax3d = fig.add_subplot(1, 2, 1, projection='3d')
    ax3d.set_facecolor('#111111')
    ax3d.set_xlabel('x  fwd (m)',  color='#aaaaaa', labelpad=4)
    ax3d.set_ylabel('y  right (m)', color='#aaaaaa', labelpad=4)
    ax3d.set_zlabel('z  up (m)',   color='#aaaaaa', labelpad=4)
    ax3d.tick_params(colors='#888888')
    ax3d.xaxis.pane.fill = False
    ax3d.yaxis.pane.fill = False
    ax3d.zaxis.pane.fill = False
    ax3d.xaxis.pane.set_edgecolor('#333333')
    ax3d.yaxis.pane.set_edgecolor('#333333')
    ax3d.zaxis.pane.set_edgecolor('#333333')
    ax3d.set_xlim(-_XY_HALF, _XY_HALF)
    ax3d.set_ylim(-_XY_HALF, _XY_HALF)
    ax3d.set_zlim(_Z_MIN, _Z_MAX)
    ax3d.set_box_aspect([2, 2, 0.3])   # flatten Z so the scene looks natural
    ax3d.invert_yaxis()               # y=right should appear on the right
    ax3d.view_init(elev=30, azim=-60)

    # BEV (top-right)
    ax_bev = fig.add_axes([0.55, 0.38, 0.41, 0.55])
    ax_bev.set_facecolor('#111111')
    ax_bev.set_xlabel('y  right (m)', color='#aaaaaa')
    ax_bev.set_ylabel('x  fwd (m)',   color='#aaaaaa')
    ax_bev.tick_params(colors='#888888')
    ax_bev.set_xlim(-_XY_HALF, _XY_HALF)
    ax_bev.set_ylim(-_XY_HALF, _XY_HALF)
    ax_bev.set_aspect('equal')
    ax_bev.grid(color='#2a2a2a', linewidth=0.5)
    ax_bev.plot(0, 0, '+', color='#00ff88', markersize=9, markeredgewidth=1.5)

    # Info (bottom-right)
    ax_info = fig.add_axes([0.55, 0.15, 0.41, 0.20])
    ax_info.set_facecolor('#1a1a1a')
    ax_info.axis('off')
    info_text = ax_info.text(0.03, 0.95, '', transform=ax_info.transAxes,
                              va='top', ha='left', fontsize=9,
                              fontfamily='monospace', color='white',
                              bbox=dict(facecolor='#242424', edgecolor='#555',
                                        boxstyle='round,pad=0.5'))

    # Slider
    ax_slider = fig.add_axes([0.05, 0.06, 0.65, 0.035])
    ax_slider.set_facecolor('#2a2a2a')
    slider = mwidgets.Slider(ax_slider, 'Frame', 0, n - 1,
                              valinit=start_frame, valstep=1, color='#4488cc')
    slider.label.set_color('white')
    slider.valtext.set_color('white')

    # Go-to text box
    ax_tb = fig.add_axes([0.75, 0.06, 0.10, 0.035])
    textbox = mwidgets.TextBox(ax_tb, 'Go to:', initial=str(start_frame),
                                color='#2a2a2a', hovercolor='#3a3a3a',
                                label_pad=0.1)
    textbox.label.set_color('white')

    # Scatter handles (empty at start)
    sc3d = ax3d.scatter([], [], [], s=2, c=[], cmap='plasma',
                         vmin=_Z_MIN, vmax=_Z_MAX, depthshade=True)
    sc_bev = ax_bev.scatter([], [], s=1.5, c=[], cmap='plasma',
                             vmin=_Z_MIN, vmax=_Z_MAX, linewidths=0)

    # Colorbar on the 3D axes
    sm = plt.cm.ScalarMappable(cmap='plasma',
                                norm=plt.Normalize(vmin=_Z_MIN, vmax=_Z_MAX))
    cbar = fig.colorbar(sm, ax=ax3d, fraction=0.025, pad=0.08, shrink=0.6)
    cbar.set_label('z  (m)', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')

    # ------------------------------------------------------------------ #
    # Update                                                               #
    # ------------------------------------------------------------------ #
    _current  = [start_frame]
    _updating = [False]

    def _update(idx: int):
        if _updating[0]:
            return
        _updating[0] = True
        idx = int(max(0, min(idx, n - 1)))
        _current[0] = idx

        frame  = frames[idx]
        coords = frame['coords']   # (M, 3)
        feats  = frame['feats']    # (M, 1) — mean intensity
        labels = frame['labels']   # (K,)

        x, y, z   = _voxel_to_real(coords)
        intensity = feats[:, 0]
        sizes     = np.clip(intensity * 6 + 1.0, 0.5, 6.0)

        # 3-D scatter
        sc3d._offsets3d = (x, y, z)
        sc3d.set_array(z)
        sc3d.set_sizes(sizes)

        # BEV
        sc_bev.set_offsets(np.c_[y, x])
        sc_bev.set_array(z)
        sc_bev.set_sizes(sizes)

        # Info
        ep_id    = frame.get('episode_id', '?')
        curv_str = '  '.join(f'{v:+.5f}' for v in labels)
        # Percentile rank of this frame's voxel count within the full dataset
        n_vox    = coords.shape[0]
        rank_pct = (voxel_counts < n_vox).sum() / n * 100
        info_text.set_text(
            f"Frame      : {idx} / {n - 1}\n"
            f"Episode ID : {ep_id}\n"
            f"feats.shape: {feats.shape}      (M voxels × {feats.shape[1] if feats.ndim > 1 else 1} channel)\n"
            f"coords.shape: {coords.shape}\n"
            f"Voxels     : {n_vox:,}  (rank {rank_pct:.0f}% — dataset median {int(np.median(voxel_counts)):,})\n"
            f"Dataset rng: [{voxel_counts.min():,} .. {voxel_counts.max():,}]  mean {voxel_counts.mean():,.0f}\n"
            f"\nCurvatures (k=0…{len(labels)-1}):\n  {curv_str}"
        )

        ax3d.set_title(f"3-D point cloud  —  frame {idx}",
                       color='white', pad=8)
        ax_bev.set_title(f"Top-down BEV", color='white', pad=4)

        slider.set_val(idx)
        textbox.set_val(str(idx))
        fig.canvas.draw_idle()
        _updating[0] = False

    slider.on_changed(lambda v: _update(int(v)))
    textbox.on_submit(lambda t: _update(int(t)) if t.isdigit() else None)
    fig.canvas.mpl_connect('key_press_event',
                            lambda e: _update(_current[0] + (1 if e.key == 'right'
                                              else -1 if e.key == 'left' else 0)))

    _update(start_frame)
    plt.tight_layout(rect=[0, 0.10, 1, 1])
    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    _default = os.path.join(os.path.dirname(__file__),
                             'demos', 'demonstrations_3d.pkl')
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl',   default=_default)
    parser.add_argument('--frame', type=int, default=0)
    args = parser.parse_args()

    if not os.path.exists(args.pkl):
        print(f"File not found: {args.pkl}")
        sys.exit(1)

    view(args.pkl, args.frame)
