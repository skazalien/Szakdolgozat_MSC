"""
analyze_log.py
--------------
Single-log evaluator that produces the same metric set used in the
thesis chapter 7 tables (mean/median/max |lat|, |lat|>1m / >2m frame-ratios,
blackout-window mean |lat|, recovery time statistics).

Usage
-----
    python analyze_log.py logs/Town01/evidential/log_07.csv
    python analyze_log.py logs/Town01/evidential/log_07.csv --recover-thr 0.3
    python analyze_log.py logs/Town01/evidential/log_07.csv --slow-frames 50
    python analyze_log.py logs/Town01/evidential/log_07.csv --csv          # raw key=value lines
"""

import argparse
import csv
import statistics
import sys
from pathlib import Path


def load_log(path: Path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"{path} contains no data rows")
    return rows


def f(name, rows, default=0.0):
    return [float(r.get(name, default) or default) for r in rows]


def i(name, rows, default=0):
    return [int(float(r.get(name, default) or default)) for r in rows]


def percentiles(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return {}
    return {
        'p50': s[n // 2],
        'p75': s[int(n * 0.75)],
        'p90': s[int(n * 0.90)],
        'p95': s[int(n * 0.95)],
        'p99': s[int(n * 0.99)],
    }


def recovery_events(blo, lat, recover_thr, max_window=200):
    """Frames-to-recover after every blackout exit."""
    n = len(blo)
    events = []
    for k in range(1, n):
        if blo[k - 1] == 1 and blo[k] == 0:
            recovered_at = max_window
            for j in range(k, min(k + max_window, n)):
                if lat[j] < recover_thr:
                    recovered_at = j - k
                    break
            events.append(recovered_at)
    return events


def analyze(path: Path, recover_thr: float, slow_frames: int):
    rows = load_log(path)
    n = len(rows)
    lat_signed = f('lat_off_m', rows)
    lat = [abs(v) for v in lat_signed]
    blo = i('blackout', rows)
    isj = i('is_junction', rows)
    dist_arr = f('dist_m', rows)
    dist = dist_arr[-1] - dist_arr[0]

    speed = f('speed_kmh', rows)
    mdl = f('mdl_curv', rows)
    steer = f('steer', rows)
    unc = f('uncert', rows)
    dis = f('disagreement', rows)

    inb_lat = [lat[k] for k in range(n) if blo[k] == 1]
    inb_lat_signed = [lat_signed[k] for k in range(n) if blo[k] == 1]
    inb_mdl = [mdl[k] for k in range(n) if blo[k] == 1]
    inb_steer = [steer[k] for k in range(n) if blo[k] == 1]
    inb_unc = [unc[k] for k in range(n) if blo[k] == 1]
    out_unc = [unc[k] for k in range(n) if blo[k] == 0]
    inb_dis = [dis[k] for k in range(n) if blo[k] == 1]
    out_dis = [dis[k] for k in range(n) if blo[k] == 0]

    blackout_pct = sum(blo) / n * 100
    junction_pct = sum(isj) / n * 100

    pcts = percentiles(lat)
    unc_pcts = percentiles(unc)
    dis_pcts = percentiles(dis)
    events = recovery_events(blo, lat, recover_thr=recover_thr)
    n_slow = sum(1 for v in events if v >= slow_frames)

    return {
        'path': str(path),
        'frames': n,
        'distance_m': dist,
        'mean_speed_kmh': statistics.mean(speed) if speed else 0.0,
        'blackout_pct': blackout_pct,
        'junction_pct': junction_pct,
        'mean_lat': statistics.mean(lat),
        'median_lat': statistics.median(lat),
        'max_lat': max(lat),
        'p90_lat': pcts.get('p90', 0.0),
        'p95_lat': pcts.get('p95', 0.0),
        'p99_lat': pcts.get('p99', 0.0),
        'lat_gt_1m_pct': sum(1 for v in lat if v > 1.0) / n * 100,
        'lat_gt_2m_pct': sum(1 for v in lat if v > 2.0) / n * 100,
        'BO_mean_lat': statistics.mean(inb_lat) if inb_lat else 0.0,
        'BO_signed_lat_mean': statistics.mean(inb_lat_signed) if inb_lat_signed else 0.0,
        'BO_mdl_mean': statistics.mean(inb_mdl) if inb_mdl else 0.0,
        'BO_steer_mean': statistics.mean(inb_steer) if inb_steer else 0.0,
        # ---- Bizonytalanság (uncert: episodic uncertainty, disagreement: head std) ----
        'unc_mean':   statistics.mean(unc) if unc else 0.0,
        'unc_median': statistics.median(unc) if unc else 0.0,
        'unc_max':    max(unc) if unc else 0.0,
        'unc_p90':    unc_pcts.get('p90', 0.0),
        'unc_p95':    unc_pcts.get('p95', 0.0),
        'unc_p99':    unc_pcts.get('p99', 0.0),
        'BO_unc_mean':     statistics.mean(inb_unc)  if inb_unc  else 0.0,
        'NORMAL_unc_mean': statistics.mean(out_unc)  if out_unc  else 0.0,
        'unc_BO_to_normal_ratio': (statistics.mean(inb_unc) / statistics.mean(out_unc))
                                   if (inb_unc and out_unc and statistics.mean(out_unc) > 0)
                                   else 0.0,
        'dis_mean':   statistics.mean(dis) if dis else 0.0,
        'dis_median': statistics.median(dis) if dis else 0.0,
        'dis_max':    max(dis) if dis else 0.0,
        'dis_p95':    dis_pcts.get('p95', 0.0),
        'BO_dis_mean':     statistics.mean(inb_dis)  if inb_dis  else 0.0,
        'NORMAL_dis_mean': statistics.mean(out_dis)  if out_dis  else 0.0,
        # ---- Recovery ----
        'recovery_count': len(events),
        'recovery_median_fr': statistics.median(events) if events else 0,
        'recovery_mean_fr': statistics.mean(events) if events else 0,
        'recovery_slow_count': n_slow,
        'recovery_slow_total': len(events),
        'recover_thr_m': recover_thr,
        'slow_frames_thr': slow_frames,
    }


def render_table(stats):
    """Print the chapter 7-style table for a single log."""
    p = stats
    fps = 30  # tick rate for second conversion (matches drive_3d)

    rec_med_s = p['recovery_median_fr'] / fps
    rec_mean_s = p['recovery_mean_fr'] / fps
    rec_med_str = (f"{p['recovery_median_fr']:.1f} fr ({rec_med_s:.2f} s)"
                    if p['recovery_count'] > 0 else "n.a.")
    rec_mean_str = (f"{p['recovery_mean_fr']:.1f} fr ({rec_mean_s:.2f} s)"
                     if p['recovery_count'] > 0 else "n.a.")
    slow_str = (f"{p['recovery_slow_count']}/{p['recovery_slow_total']} "
                 f"({100*p['recovery_slow_count']/max(p['recovery_slow_total'],1):.0f}%)"
                 if p['recovery_count'] > 0 else "n.a.")

    rows = [
        ("Frame-k szama / megtett tav",
         f"{p['frames']} / {p['distance_m']:.0f} m"),
        ("Atlagos sebesseg (km/h)",
         f"{p['mean_speed_kmh']:.1f}"),
        ("Blackout / Junction frame-arany",
         f"{p['blackout_pct']:.1f}%  /  {p['junction_pct']:.1f}%"),
        ("", ""),
        ("mean |lat| (m)",                   f"{p['mean_lat']:.3f}"),
        ("median |lat| (m)",                 f"{p['median_lat']:.3f}"),
        ("max |lat| (m)",                    f"{p['max_lat']:.3f}"),
        ("|lat| > 1 m frame-arany",          f"{p['lat_gt_1m_pct']:.1f}%"),
        ("|lat| > 2 m frame-arany",          f"{p['lat_gt_2m_pct']:.1f}%"),
        ("p90 / p95 / p99 |lat| (m)",
         f"{p['p90_lat']:.2f} / {p['p95_lat']:.2f} / {p['p99_lat']:.2f}"),
        ("", ""),
        ("mean |lat| BLACKOUT alatt (m)",    f"{p['BO_mean_lat']:.3f}"),
        ("signed lat mean BO (m)",           f"{p['BO_signed_lat_mean']:+.3f}"),
        ("mdl_curv mean BO (bias)",          f"{p['BO_mdl_mean']:+.4f}"),
        ("steer mean BO (bias)",             f"{p['BO_steer_mean']:+.4f}"),
        ("", ""),
        ("uncert mean / median / max",
         f"{p['unc_mean']:.4f} / {p['unc_median']:.4f} / {p['unc_max']:.4f}"),
        ("uncert p90 / p95 / p99",
         f"{p['unc_p90']:.4f} / {p['unc_p95']:.4f} / {p['unc_p99']:.4f}"),
        ("uncert BO mean / NORMAL mean",
         (f"{p['BO_unc_mean']:.4f} / {p['NORMAL_unc_mean']:.4f}  "
          f"(BO/NORMAL = {p['unc_BO_to_normal_ratio']:.1f}x)"
          if p['BO_unc_mean'] > 0 else f"n.a. / {p['NORMAL_unc_mean']:.4f}")),
        ("disagreement mean / median / max",
         f"{p['dis_mean']:.4f} / {p['dis_median']:.4f} / {p['dis_max']:.4f}"),
        ("disagreement p95",                 f"{p['dis_p95']:.4f}"),
        ("disagreement BO mean / NORMAL mean",
         (f"{p['BO_dis_mean']:.4f} / {p['NORMAL_dis_mean']:.4f}"
          if p['BO_dis_mean'] > 0 else f"n.a. / {p['NORMAL_dis_mean']:.4f}")),
        ("", ""),
        (f"recovery median (frame, |lat|<{p['recover_thr_m']:.1f} m)", rec_med_str),
        ("recovery atlag",                   rec_mean_str),
        (f"lassu recovery (>= {p['slow_frames_thr']} fr blackout-exit utan)", slow_str),
        (f"# blackout-exit esemeny",         f"{p['recovery_count']}"),
    ]

    label_width = max(len(r[0]) for r in rows)
    val_width   = max(len(r[1]) for r in rows)

    bar = "+" + "-" * (label_width + 2) + "+" + "-" * (val_width + 2) + "+"
    print(bar)
    print(f"| {'Metrika'.ljust(label_width)} | {'Ertek'.ljust(val_width)} |")
    print(bar)
    for label, val in rows:
        if label == "":
            print(bar)
        else:
            print(f"| {label.ljust(label_width)} | {val.ljust(val_width)} |")
    print(bar)
    print(f"\nForras: {p['path']}")


def render_csv(stats):
    """Machine-readable key=value lines for piping to other tools."""
    for k in sorted(stats.keys()):
        print(f"{k}={stats[k]}")


def main():
    parser = argparse.ArgumentParser(
        description="Single-log evaluator producing the chapter 7 metric table.")
    parser.add_argument('log', help='Path to one drive_3d log CSV.')
    parser.add_argument('--recover-thr', type=float, default=0.3,
                        help='|lat| threshold (m) below which a recovery is '
                             'considered complete (default 0.3).')
    parser.add_argument('--slow-frames', type=int, default=50,
                        help='Frame count above which a recovery is flagged as '
                             '"slow" (default 50, ~1.7 s @ 30 Hz).')
    parser.add_argument('--csv', action='store_true',
                        help='Print machine-readable key=value lines instead '
                             'of the formatted table.')
    args = parser.parse_args()

    path = Path(args.log)
    if not path.exists():
        print(f"ERROR: log not found: {path}", file=sys.stderr)
        sys.exit(1)

    stats = analyze(path,
                    recover_thr=args.recover_thr,
                    slow_frames=args.slow_frames)

    if args.csv:
        render_csv(stats)
    else:
        render_table(stats)


if __name__ == '__main__':
    main()
