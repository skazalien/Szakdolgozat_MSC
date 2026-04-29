"""
visualize_log.py
----------------
2D top-down map visualizer for drive3d log files.

Loads drive3d log CSVs, the matching OpenDRIVE map, and overlays the
driven route on a 2-D top-down view.

Discovers logs in two layouts (both supported simultaneously):
    1) hierarchical (current):  LOG_DIR/{Map}/{method}/log_{nn}.csv
    2) flat (legacy):           LOG_DIR/drive3d_{map}_{method}_log_{nn}.csv

Usage
-----
    python visualize_log.py                                # every log
    python visualize_log.py --map Town01                   # one map
    python visualize_log.py --map Town01 --method none     # one map+method
    python visualize_log.py --map Town01 --method none --file 0   # one log
    python visualize_log.py logs/Town01/none/log_00.csv    # explicit file(s)
    python visualize_log.py --save                         # write PNG too
"""

import argparse
import glob
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, PowerNorm, LogNorm, LinearSegmentedColormap

import config as cfg


# --- Custom metric colormaps ---------------------------------------------
# disagreement: light pink → deep red  (warm / "alert" channel)
# uncert:       light blue → dark blue (cool / "knowledge" channel)
# Both start from a soft pastel and ramp to a saturated dark — keeps the
# low-value end visually weighted on a white background, so the two metric
# bands have comparable perceived thickness.
_DISAGREEMENT_RED = LinearSegmentedColormap.from_list(
    'disagreement_red', ['#f5b8b8', '#3a0000'])
_UNCERT_BLUE      = LinearSegmentedColormap.from_list(
    'uncert_blue',      ['#a8d3ea', '#08306b'])

for _cmap in (_DISAGREEMENT_RED, _UNCERT_BLUE):
    try:
        mpl.colormaps.register(_cmap)
    except (AttributeError, ValueError):
        # Older matplotlib API or already registered — fall back quietly.
        try:
            plt.register_cmap(name=_cmap.name, cmap=_cmap)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Map-slug ↔ config key helpers
# ---------------------------------------------------------------------------

def _slug_to_map_key(slug: str):
    """'Campus-Final' → 'Campus_Final', 'Town01' → 'Town01', or None."""
    key = slug.replace('-', '_')
    return key if key in cfg.XODR_PATHS else None


def _parse_log_name(path: str):
    """
    Extract (map_slug, method, counter) from a drive3d log path.

    Tries the hierarchical layout first (LOG_DIR/{Map}/{method}/log_{nn}.csv),
    then falls back to the legacy flat name (drive3d_{map}_{method}_log_{nn}.csv).
    Returns None if neither matches.
    """
    norm_path = os.path.normpath(path)
    parts_dir = norm_path.split(os.sep)
    base      = os.path.splitext(parts_dir[-1])[0]

    # Hierarchical: .../{Map}/{method}/log_{nn}.csv
    if len(parts_dir) >= 3 and base.startswith('log_'):
        try:
            counter = int(base.split('_')[-1])
        except ValueError:
            counter = -1
        slug   = parts_dir[-3]
        method = parts_dir[-2]
        return slug, method, counter

    # Legacy flat: drive3d_{slug}_{method}_log_{nn}
    parts = base.split('_')
    if len(parts) >= 5 and parts[0] == 'drive3d':
        try:
            counter = int(parts[-1])
        except ValueError:
            counter = -1
        return parts[1], parts[2], counter

    return None


# ---------------------------------------------------------------------------
# OpenDRIVE geometry sampling
# ---------------------------------------------------------------------------

def _sample_geom(x0: float, y0: float, hdg: float,
                 length: float, geom_el: ET.Element,
                 density: float = 3.0) -> np.ndarray:
    """Return (N, 2) array of sampled points along one <geometry> element."""
    n    = max(4, int(length * density))
    s    = np.linspace(0.0, length, n)
    kids = list(geom_el)
    tag  = kids[0].tag.lower() if kids else 'line'
    el   = kids[0] if kids else None

    if tag == 'line' or el is None:
        xs = x0 + s * math.cos(hdg)
        ys = y0 + s * math.sin(hdg)

    elif tag == 'arc':
        k = float(el.get('curvature', 0.0))
        if abs(k) < 1e-9:
            xs = x0 + s * math.cos(hdg)
            ys = y0 + s * math.sin(hdg)
        else:
            xs = x0 + (np.sin(hdg + k * s) - math.sin(hdg)) / k
            ys = y0 - (np.cos(hdg + k * s) - math.cos(hdg)) / k

    elif tag == 'spiral':
        cs   = float(el.get('curvStart', 0.0))
        ce   = float(el.get('curvEnd',   0.0))
        hdgs = hdg + cs * s + (ce - cs) * s ** 2 / (2.0 * max(length, 1e-9))
        cos_h = np.cos(hdgs)
        sin_h = np.sin(hdgs)
        xs = x0 + np.array([np.trapz(cos_h[:i + 1], s[:i + 1]) for i in range(n)])
        ys = y0 + np.array([np.trapz(sin_h[:i + 1], s[:i + 1]) for i in range(n)])

    else:
        # poly3 / paramPoly3 — approximate as line
        xs = x0 + s * math.cos(hdg)
        ys = y0 + s * math.sin(hdg)

    return np.column_stack([xs, ys])


def load_xodr(xodr_path: str) -> list[dict]:
    """
    Parse an OpenDRIVE file.
    Returns list of dicts: {'pts': (N,2), 'width': float, 'junction': bool}
    """
    tree  = ET.parse(xodr_path)
    root  = tree.getroot()
    roads = []

    for road_el in root.iter('road'):
        plan_view = road_el.find('planView')
        if plan_view is None:
            continue

        is_junction = road_el.get('junction', '-1') != '-1'

        # Reference-line points
        segs = []
        for geom in plan_view.findall('geometry'):
            try:
                x0     = float(geom.get('x',      0))
                y0     = float(geom.get('y',      0))
                hdg    = float(geom.get('hdg',    0))
                length = float(geom.get('length', 0))
            except (TypeError, ValueError):
                continue
            if length < 0.1:
                continue
            segs.append(_sample_geom(x0, y0, hdg, length, geom))

        if not segs:
            continue
        pts = np.concatenate(segs, axis=0)

        # Lane width estimate
        width = 3.5
        lanes_el = road_el.find('lanes')
        if lanes_el is not None:
            ls = lanes_el.find('laneSection')
            if ls is not None:
                n_driving = 0
                w_sum     = 0.0
                for side in ('left', 'right'):
                    side_el = ls.find(side)
                    if side_el is None:
                        continue
                    for lane in side_el.findall('lane'):
                        if lane.get('type') == 'driving':
                            n_driving += 1
                            w_el = lane.find('width')
                            if w_el is not None:
                                w_sum += float(w_el.get('a', 3.5))
                if n_driving > 0:
                    width = max(w_sum, 2.5)

        roads.append({'pts': pts, 'width': width, 'junction': is_junction})

    return roads


# ---------------------------------------------------------------------------
# Road rendering (draw road outlines from centerline + width)
# ---------------------------------------------------------------------------

def _offset_polyline(pts: np.ndarray, offset: float) -> np.ndarray:
    """Polyline offset perpendicular to its tangent. Positive = left (90° CCW)."""
    if len(pts) < 2:
        return pts.copy()
    diffs   = np.diff(pts, axis=0)
    lens    = np.linalg.norm(diffs, axis=1, keepdims=True).clip(min=1e-9)
    normals = np.column_stack([-diffs[:, 1], diffs[:, 0]]) / lens

    n = np.zeros_like(pts)
    n[0]    = normals[0]
    n[-1]   = normals[-1]
    n[1:-1] = (normals[:-1] + normals[1:]) / 2.0
    n      /= np.linalg.norm(n, axis=1, keepdims=True).clip(min=1e-9)
    return pts + offset * n


def _make_metric_lc(pts: np.ndarray, values: np.ndarray,
                    cmap_name: str, norm,
                    linewidth: float = 3.5, zorder: int = 5) -> LineCollection:
    """LineCollection coloured per-segment by signal midpoint."""
    segments = np.stack([pts[:-1], pts[1:]], axis=1)
    midvals  = (values[:-1] + values[1:]) / 2.0
    lc       = LineCollection(segments, cmap=plt.get_cmap(cmap_name), norm=norm,
                              linewidth=linewidth, zorder=zorder)
    lc.set_array(midvals)
    return lc


def _build_norm(kind: str, vmin: float, vmax: float, gamma: float):
    """Return a matplotlib norm that makes heavy-tailed metric data readable."""
    if vmax <= vmin:
        vmax = vmin + 1e-9
    if kind == 'log':
        return LogNorm(vmin=max(vmin, 1e-6), vmax=max(vmax, 1e-5))
    if kind == 'power':
        return PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax)
    return Normalize(vmin=vmin, vmax=vmax)


def _road_outline(pts: np.ndarray, half_w: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute left and right edge polylines offset from centerline pts."""
    if len(pts) < 2:
        return pts, pts

    # Unit normals (perpendicular to each segment, pointing left)
    diffs   = np.diff(pts, axis=0)
    lengths = np.linalg.norm(diffs, axis=1, keepdims=True).clip(min=1e-9)
    normals = np.column_stack([-diffs[:, 1], diffs[:, 0]]) / lengths

    # Per-point normal: average of adjacent segment normals
    n = np.zeros_like(pts)
    n[0]    = normals[0]
    n[-1]   = normals[-1]
    n[1:-1] = (normals[:-1] + normals[1:]) / 2.0
    norms   = np.linalg.norm(n, axis=1, keepdims=True).clip(min=1e-9)
    n       = n / norms

    left  = pts + half_w * n
    right = pts - half_w * n
    return left, right


def draw_map(ax: plt.Axes, roads: list[dict],
             road_color='#2a2a2a', road_fill='#3c3c3c',
             junction_fill='#4a4040') -> None:
    """Draw all roads as filled polygons on ax."""
    for road in roads:
        pts    = road['pts']
        half_w = road['width'] / 2.0
        fill   = junction_fill if road['junction'] else road_fill

        left, right = _road_outline(pts, half_w)
        poly_x = np.concatenate([left[:, 0], right[::-1, 0]])
        poly_y = np.concatenate([left[:, 1], right[::-1, 1]])
        ax.fill(poly_x, poly_y, color=fill, zorder=1, linewidth=0)

    # Lane centre lines
    for road in roads:
        ax.plot(road['pts'][:, 0], road['pts'][:, 1],
                color='#555555', linewidth=0.4, zorder=2)


# ---------------------------------------------------------------------------
# Log loading
# ---------------------------------------------------------------------------

def load_log(path: str):
    """Load CSV log; returns structured array or None on error."""
    try:
        data = np.genfromtxt(path, delimiter=',', names=True, dtype=None,
                             encoding='utf-8')
        return data
    except Exception as exc:
        print(f"  [warn] could not load {path}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Per-map figure builder
# ---------------------------------------------------------------------------

CMAP = cm.get_cmap('plasma')
METHOD_COLORS = {
    'evidential': '#ff6b35',
    'uniform':    '#35b0ff',
    'none':       '#a0ff35',
}


def build_figure(map_key: str, log_entries: list[tuple[str, str, np.ndarray]],
                 save_dir=None,
                 metric_overlay: bool = False,
                 metric_offset:  float = 0.35,
                 metric_stride:  float = 0.0,
                 metric_norm:    str   = 'power',
                 metric_gamma:   float = 0.5,
                 disagreement_cmap: str = 'disagreement_red',
                 uncert_cmap:       str = 'uncert_blue') -> None:
    """
    Draw one figure for map_key with all its log_entries overlaid.

    log_entries: list of (method, log_path, data_array)
    """
    xodr_path = cfg.XODR_PATHS.get(map_key)
    if xodr_path is None or not os.path.exists(xodr_path):
        print(f"  [warn] XODR not found for {map_key}: {xodr_path}")
        return

    print(f"Loading XODR: {xodr_path}")
    roads = load_xodr(xodr_path)
    if not roads:
        print(f"  [warn] No roads parsed from {xodr_path}")
        return

    fig, ax = plt.subplots(figsize=(14, 14), facecolor='white')
    ax.set_facecolor('white')
    ax.set_aspect('equal')
    ax.tick_params(colors='#444444')
    ax.spines[:].set_color('#888888')
    ax.set_title(f'{map_key}', color='#222222', fontsize=14, pad=10)
    ax.set_xlabel('X  [m]', color='#444444')
    ax.set_ylabel('Y  [m]', color='#444444')

    draw_map(ax, roads,
             road_color='#cccccc',
             road_fill='#e8e8e8',
             junction_fill='#dadada')

    # Compute global vmin/vmax across logs so colours are comparable.
    dis_vals_all = []
    unc_vals_all = []
    if metric_overlay:
        for _, _, data in log_entries:
            names = data.dtype.names
            if names is None:
                continue
            if 'disagreement' in names:
                dis_vals_all.append(np.asarray(data['disagreement'], dtype=float))
            if 'uncert' in names:
                unc_vals_all.append(np.asarray(data['uncert'], dtype=float))
        if len(log_entries) > 1:
            print("  [info] metric overlay: multiple logs share the same axes — "
                  "consider --file N to isolate one")

    def _pct_range(arrs):
        if not arrs:
            return 0.0, 1.0
        v = np.concatenate(arrs)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return 0.0, 1.0
        lo, hi = np.percentile(v, [2.0, 98.0])
        if hi - lo < 1e-9:
            hi = lo + 1e-9
        return float(lo), float(hi)

    dis_vmin, dis_vmax = _pct_range(dis_vals_all)
    unc_vmin, unc_vmax = _pct_range(unc_vals_all)

    dis_norm = _build_norm(metric_norm, dis_vmin, dis_vmax, metric_gamma)
    unc_norm = _build_norm(metric_norm, unc_vmin, unc_vmax, metric_gamma)

    palette    = plt.get_cmap('tab10')
    handles    = []
    dis_lc_ref = None
    unc_lc_ref = None
    n_logs     = len(log_entries)
    # With multiple overlaid logs and stride == 0, the metric lines for each log
    # stack at the same offset and (because the trajectories differ slightly) blur
    # into a wider band. Keep ONE log's metric visible; show the others as plain
    # path lines. If the user wants to see all logs' metrics, --metric-stride > 0
    # spreads them sideways.
    metric_single = metric_overlay and n_logs > 1 and metric_stride <= 1e-9
    if metric_single:
        first_name = os.path.basename(log_entries[0][1])
        print(f"  [info] --metric with {n_logs} logs: rendering metric overlay only "
              f"for {first_name}; other logs shown as path-only. "
              f"Use --metric-stride 1.5 to spread all, or --file N to pick one.")

    for idx, (method, log_path, data) in enumerate(log_entries):
        if 'x' not in data.dtype.names or 'y' not in data.dtype.names:
            print(f"  [warn] {log_path} has no x/y columns — skipping trace")
            continue

        xs = data['x'].astype(float)
        ys = -data['y'].astype(float)

        pts_xy = np.column_stack([xs, ys])

        names           = data.dtype.names or ()
        render_metric   = metric_overlay and (not metric_single or idx == 0)
        has_disagree    = render_metric and 'disagreement' in names
        has_uncert      = render_metric and 'uncert'       in names
        do_metric       = has_disagree or has_uncert

        is_blackout = False
        if 'blackout' in names:
            try:
                bo = np.asarray(data['blackout']).astype(float)
                is_blackout = bool(np.any(bo > 0.5))
            except (ValueError, TypeError):
                is_blackout = False
        bo_tag = ' [B]' if is_blackout else ''

        dist_tag = ''
        if 'dist_m' in names and len(data) > 0:
            try:
                dist_arr = np.asarray(data['dist_m']).astype(float)
                travelled = float(dist_arr[-1] - dist_arr[0])
                dist_tag = f"  {travelled:.0f}m"
            except (ValueError, TypeError, IndexError):
                pass

        label  = f"{method}{bo_tag}  ({os.path.basename(log_path)}{dist_tag})"

        # Perpendicular stride so overlaid logs don't stack on top of each other.
        # Center-aligned: with n_logs=3 -> offsets {-stride, 0, +stride}.
        row_shift = (idx - (n_logs - 1) / 2.0) * metric_stride if n_logs > 1 else 0.0

        if do_metric:
            if has_disagree:
                pts_left = _offset_polyline(pts_xy, +metric_offset + row_shift)
                vals     = np.asarray(data['disagreement'], dtype=float)
                lc_d     = _make_metric_lc(pts_left, vals, disagreement_cmap,
                                           dis_norm, linewidth=3.5, zorder=5)
                ax.add_collection(lc_d)
                dis_lc_ref = lc_d
            if has_uncert:
                pts_right = _offset_polyline(pts_xy, -metric_offset + row_shift)
                vals      = np.asarray(data['uncert'], dtype=float)
                lc_u      = _make_metric_lc(pts_right, vals, uncert_cmap,
                                            unc_norm, linewidth=3.5, zorder=5)
                ax.add_collection(lc_u)
                unc_lc_ref = lc_u

            handles.append(plt.Line2D([0], [0], color='#444444', linewidth=1.5,
                                      label=label))
        else:
            color    = palette(idx % 10)
            segments = np.stack([pts_xy[:-1], pts_xy[1:]], axis=1)
            lc       = LineCollection(segments, color=color, linewidth=1.4,
                                      alpha=0.85, zorder=5)
            ax.add_collection(lc)
            handles.append(plt.Line2D([0], [0], color=color, linewidth=2,
                                      label=label))

        # Start / end markers
        ax.scatter(xs[0],  ys[0],  s=60,  color='#00ff88', zorder=6,
                   marker='o', label=None)
        ax.scatter(xs[-1], ys[-1], s=60,  color='#ff4444', zorder=6,
                   marker='x', linewidths=2, label=None)

    # Colorbars for the metric overlay
    if metric_overlay and (dis_lc_ref is not None or unc_lc_ref is not None):
        if dis_lc_ref is not None:
            cb = fig.colorbar(dis_lc_ref, ax=ax, fraction=0.035, pad=0.02,
                              location='left')
            cb.set_label(f'disagreement  (left of path, +{metric_offset:.2f} m)',
                         color='#222222')
            cb.ax.yaxis.set_tick_params(color='#444444')
            for lbl in cb.ax.get_yticklabels():
                lbl.set_color('#222222')
        if unc_lc_ref is not None:
            cb = fig.colorbar(unc_lc_ref, ax=ax, fraction=0.035, pad=0.02,
                              location='right')
            cb.set_label(f'epistemic uncert  (right of path, -{metric_offset:.2f} m)',
                         color='#222222')
            cb.ax.yaxis.set_tick_params(color='#444444')
            for lbl in cb.ax.get_yticklabels():
                lbl.set_color('#222222')

    # Legend — placed BELOW the axes so it never covers the route.
    # ncol keeps the bar shallow when many logs are overlaid.
    legend_obj = None
    if handles:
        handles += [
            plt.Line2D([0], [0], marker='o', color='w',
                       markerfacecolor='#00ff88', markersize=8,
                       label='start', linewidth=0),
            plt.Line2D([0], [0], marker='x', color='#ff4444',
                       markersize=8, label='end', linewidth=2),
        ]
        ncol = min(len(handles), 4)
        legend_obj = ax.legend(handles=handles,
                               loc='upper center',
                               bbox_to_anchor=(0.5, -0.08),
                               ncol=ncol,
                               facecolor='white', edgecolor='#888888',
                               labelcolor='#222222', fontsize=9,
                               frameon=True)

    ax.autoscale_view()
    plt.tight_layout()
    # tight_layout doesn't reserve space for an out-of-axes legend; carve out
    # a strip at the bottom of the figure so the legend is visible on screen.
    if legend_obj is not None:
        fig.subplots_adjust(bottom=0.16)

    if save_dir is not None:
        out = os.path.join(save_dir, f'map_{map_key}.png')
        extra = (legend_obj,) if legend_obj is not None else ()
        fig.savefig(out, dpi=150, bbox_inches='tight',
                    bbox_extra_artists=extra,
                    facecolor=fig.get_facecolor())
        print(f"  Saved: {out}")

    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description='Visualize drive3d log files on a 2D map.')
    parser.add_argument('files',   nargs='*',       help='CSV log files (default: all in LOG_DIR)')
    parser.add_argument('--save',   action='store_true', help='Save PNG next to each figure')
    parser.add_argument('--map',    default=None,    help='Filter by map slug (e.g. Campus_Final)')
    parser.add_argument('--method', default=None,    help='Filter by fusion method (e.g. none, evidential, uniform)')
    parser.add_argument('--file',   type=int, nargs='+', metavar='N',
                        help='Show only log(s) with this counter index (e.g. --file 12 or --file 0 5 12)')
    parser.add_argument('--metric', action='store_true',
                        help='Render two offset polylines coloured by disagreement (left) '
                             'and epistemic uncertainty (right).')
    parser.add_argument('--metric-offset',     type=float, default=0.35,
                        help='Perpendicular offset of each metric line in metres (default 0.35 — '
                             'tuned so the two thick lines visually touch at typical map zoom).')
    parser.add_argument('--metric-stride',     type=float, default=0.0,
                        help='Per-log perpendicular stride so overlapping logs do not stack '
                             '(default 0 = disabled, original two-curve layout). Try 0.8 to '
                             'spread multiple overlaid logs sideways.')
    parser.add_argument('--metric-norm',       default='power',
                        choices=['linear', 'power', 'log'],
                        help='Colorscale norm for heavy-tailed metric data (default power). '
                             'Use "power" with --metric-gamma to stretch low values; "log" for '
                             'multiplicatively-scaled spikes; "linear" for the classical view.')
    parser.add_argument('--metric-gamma',      type=float, default=0.5,
                        help='Gamma exponent for --metric-norm power (default 0.5 — '
                             'smaller = stronger stretching of low values).')
    parser.add_argument('--disagreement-cmap', default='disagreement_red',
                        help='matplotlib colormap name for disagreement (default disagreement_red: '
                             'vivid red → dark red). Use e.g. plasma or Reds for alternatives.')
    parser.add_argument('--uncert-cmap',       default='uncert_blue',
                        help='matplotlib colormap name for epistemic uncertainty (default uncert_blue: '
                             'light blue → dark blue). Use e.g. viridis or Blues for alternatives.')
    args = parser.parse_args()

    # Collect log files — both layouts:
    #   hierarchical  LOG_DIR/{Map}/{method}/log_*.csv
    #   legacy flat   LOG_DIR/drive3d_*_log_*.csv
    if args.files:
        log_files = args.files
    else:
        hier   = glob.glob(os.path.join(cfg.LOG_DIR, '*', '*', 'log_*.csv'))
        legacy = glob.glob(os.path.join(cfg.LOG_DIR, 'drive3d_*_log_*.csv'))
        log_files = sorted(hier + legacy)

    if not log_files:
        print(f'No log files found in {cfg.LOG_DIR}')
        sys.exit(0)

    file_filter = set(args.file) if args.file else None

    # Group by map key
    by_map: dict[str, list] = {}
    for path in log_files:
        parsed = _parse_log_name(path)
        if parsed is None:
            print(f'  [skip] unrecognised filename: {path}')
            continue
        slug, method, counter = parsed
        if args.map and slug.replace('-', '_').lower() != args.map.replace('-', '_').lower():
            continue
        if args.method and method.lower() != args.method.lower():
            continue
        if file_filter is not None and counter not in file_filter:
            continue
        map_key = _slug_to_map_key(slug)
        if map_key is None:
            print(f'  [skip] unknown map slug "{slug}" in {path}')
            continue
        data = load_log(path)
        if data is None:
            continue
        by_map.setdefault(map_key, []).append((method, path, data))

        dist_str = ''
        names = data.dtype.names or ()
        if 'dist_m' in names and len(data) > 0:
            try:
                d = np.asarray(data['dist_m']).astype(float)
                dist_str = f", dist={float(d[-1] - d[0]):.0f}m"
            except (ValueError, TypeError, IndexError):
                pass

        print(f'  Loaded  {os.path.basename(path)}  '
              f'({len(data)} rows{dist_str}, map={map_key}, method={method})')

    if not by_map:
        print('No valid log files to display.')
        sys.exit(0)

    save_dir = cfg.LOG_DIR if args.save else None
    for map_key, entries in by_map.items():
        build_figure(map_key, entries, save_dir=save_dir,
                     metric_overlay=args.metric,
                     metric_offset=args.metric_offset,
                     metric_stride=args.metric_stride,
                     metric_norm=args.metric_norm,
                     metric_gamma=args.metric_gamma,
                     disagreement_cmap=args.disagreement_cmap,
                     uncert_cmap=args.uncert_cmap)


if __name__ == '__main__':
    main()
