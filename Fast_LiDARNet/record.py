"""
record.py
---------
PID expert driver that records demonstrations for Behavioural Cloning pretraining.

Usage
-----
    python record.py              # BEV mode  (2-D backbone, default)
    python record.py --sparse     # Sparse mode (3-D backbone)

Output format
-------------
    BEV    mode → DEMO_PATH                  : list[{'bev':   ndarray, 'labels': ndarray}]
    Sparse mode → DEMO_PATH (…_3d.pkl)       : list[{'feats': ndarray, 'coords': ndarray, 'labels': ndarray}]
"""

import collections
import math
import os
import pickle
import random
import sys
import time

import numpy as np

_carla_root = os.environ.get('CARLA_ROOT', r'C:\carla')
sys.path.insert(0, os.path.join(_carla_root, 'PythonAPI', 'carla'))

import carla
from agents.navigation.controller import VehiclePIDController

import argparse

import config as cfg
from corridor_selector import build_corridors, build_lane_continuity, get_corridor_spawn_points
from lidar_sensor import LidarSensor
from preprocess    import scan_to_bev
from preprocess_3d import scan_to_sparse


# ---------------------------------------------------------------------------
# Chain-path helpers
# ---------------------------------------------------------------------------

def _probe_to_corridor(junc_entry_wp: carla.Waypoint,
                        target_road_set: set,
                        spacing: float = 1.0,
                        max_steps: int = 300) -> bool:
    """
    Follow a junction connector from junc_entry_wp, staying on the same
    connector road (road_id), until we exit the junction.
    Returns True if the first non-junction road is in target_road_set.
    """
    connector_road = junc_entry_wp.road_id
    wp = junc_entry_wp
    for _ in range(max_steps):
        nexts = wp.next(spacing)
        if not nexts:
            return False
        on_connector = [n for n in nexts if n.road_id == connector_road]
        nxt = on_connector[0] if on_connector else nexts[0]
        if not nxt.is_junction:
            return str(nxt.road_id) in target_road_set
        wp = nxt
    return False


def _build_chain_path(carla_map: carla.Map,
                       start_location: carla.Location,
                       chain_ids: list,
                       all_corridors: list,
                       spacing: float = 2.0,
                       start_lane: str = 'fwd',
                       lane_continuity: dict = None) -> list:
    """
    Build a continuous waypoint path through an ordered sequence of corridors.

    At each corridor boundary the function probes every available junction
    lane and picks the connector whose exit lands on the next corridor in the
    chain.  Walking stays on the connector's own road_id to avoid branching.

    Parameters
    ----------
    chain_ids     : e.g. [8, 14, 3]
    all_corridors : full list returned by build_corridors(excluded_ids=[])
    start_lane    : 'fwd' (lane_id < 0) or 'opp' (lane_id > 0).
                    Applied ONLY to the initial waypoint of the first corridor.
                    All subsequent waypoints follow wp.next() naturally — the
                    lane_id sign may flip across junctions (see diagram), which
                    is correct: it reflects the road reference direction, not
                    the travel direction.
    """
    corr_by_id = {c['id']: c for c in all_corridors}
    road_sets  = [{str(r) for r in corr_by_id[cid]['roads']} for cid in chain_ids]

    wp = carla_map.get_waypoint(start_location, project_to_road=True,
                                 lane_type=carla.LaneType.Driving)
    if wp is None:
        return []

    # Enforce lane side on the FIRST waypoint only.
    # After this point lane_id is never checked — wp.next() follows travel
    # direction regardless of sign, so the chain is built lane-agnostically.
    if start_lane == 'fwd' and wp.lane_id > 0:
        candidate = wp.get_right_lane()
        if (candidate is not None
                and candidate.lane_id < 0
                and candidate.lane_type == carla.LaneType.Driving):
            wp = candidate
    elif start_lane == 'opp' and wp.lane_id < 0:
        candidate = wp.get_left_lane()
        if (candidate is not None
                and candidate.lane_id > 0
                and candidate.lane_type == carla.LaneType.Driving):
            wp = candidate

    # Find which corridor index we're starting on
    target_idx = 0
    for i, rs in enumerate(road_sets):
        if str(wp.road_id) in rs:
            target_idx = i
            break

    path = [wp]

    for _ in range(20_000):
        if target_idx >= len(road_sets):
            break

        cur   = path[-1]
        nexts = cur.next(spacing)
        if not nexts:
            break

        junc_opts    = [n for n in nexts if n.is_junction]
        nonjunc_opts = [n for n in nexts if not n.is_junction]

        # Prefer staying on the current corridor.
        # When multiple lanes share the same road_id, use pre-computed
        # lane_continuity to compare: pick the candidate whose entry_wp
        # (first waypoint in travel direction) is closest to the exit_wp
        # (last waypoint) of the current lane.  This is a pure spatial
        # continuity check — lane_id sign is irrelevant.
        on_curr = [n for n in nonjunc_opts if str(n.road_id) in road_sets[target_idx]]
        if on_curr:
            if len(on_curr) == 1 or lane_continuity is None:
                path.append(on_curr[0])
            else:
                cur_key  = (str(cur.road_id), cur.lane_id)
                cur_exit = (lane_continuity[cur_key][1].transform.location
                            if cur_key in lane_continuity
                            else cur.transform.location)

                def _entry_dist(n, _exit=cur_exit):
                    key = (str(n.road_id), n.lane_id)
                    if lane_continuity and key in lane_continuity:
                        return lane_continuity[key][0].transform.location.distance(_exit)
                    return n.transform.location.distance(cur.transform.location)

                path.append(min(on_curr, key=_entry_dist))
            continue

        # At junction boundary — navigate toward the next corridor
        if junc_opts:
            if target_idx + 1 >= len(road_sets):
                break   # no next corridor; end of chain

            next_roads = road_sets[target_idx + 1]

            # Pick the connector lane that exits onto the next corridor
            chosen = next(
                (j for j in junc_opts if _probe_to_corridor(j, next_roads, spacing)),
                junc_opts[0],   # fallback: first option
            )

            # Walk through the junction on the chosen connector road
            connector_road = chosen.road_id
            j_wp = chosen
            path.append(j_wp)
            while True:
                j_nexts = j_wp.next(spacing)
                if not j_nexts:
                    break
                on_conn = [n for n in j_nexts if n.road_id == connector_road]
                j_nxt   = on_conn[0] if on_conn else j_nexts[0]
                path.append(j_nxt)
                if not j_nxt.is_junction:
                    # Determine which corridor the exit road belongs to
                    exit_str = str(j_nxt.road_id)
                    for _adv in range(target_idx + 1, len(road_sets)):
                        if exit_str in road_sets[_adv]:
                            target_idx = _adv
                            break
                    else:
                        target_idx += 1
                    break
                j_wp = j_nxt
            continue

        # Not on current corridor and no junction ahead.
        # Check if we've jumped directly into a later corridor
        # (happens when lane_id flips at a junction and next() skips the
        # short OPP segment, landing on the following corridor's road).
        jumped = False
        for _nxt_wp in nonjunc_opts:
            _rs = str(_nxt_wp.road_id)
            for _adv in range(target_idx + 1, len(road_sets)):
                if _rs in road_sets[_adv]:
                    target_idx = _adv
                    path.append(_nxt_wp)
                    jumped = True
                    break
            if jumped:
                break
        if not jumped:
            break

    return path


# ---------------------------------------------------------------------------
# Chain definition parser
# ---------------------------------------------------------------------------

def _parse_chain_def(chain_def) -> tuple:
    """
    Parse one entry from config.CORRIDOR_CHAINS.

    Accepts:
        [8, 14, 3]               — plain list, defaults to 'fwd' start
        ([4, 10, 2], 'opp')      — tuple (id_list, start_lane_str)

    Returns
    -------
    (chain_ids: list[int], start_lane: str)
        start_lane is 'fwd' (lane_id < 0) or 'opp' (lane_id > 0).
    """
    if (isinstance(chain_def, (list, tuple))
            and len(chain_def) == 2
            and isinstance(chain_def[1], str)):
        return list(chain_def[0]), chain_def[1]
    return list(chain_def), 'fwd'


# ---------------------------------------------------------------------------
# Collision sensor helper
# ---------------------------------------------------------------------------

def _nearest_odo_entry(buf, target_odo: float, tol: float):
    """Return the buffer entry whose odometry is closest to target_odo, or
    None if no entry is within tol metres.  Buffer entries are tuples whose
    first element is the odometry; the rest is opaque metadata (e.g. data
    payload + is_nudge flag) that the caller unpacks."""
    best_entry = None
    best_dist  = float('inf')
    for entry in buf:
        odo = entry[0]
        d = abs(odo - target_odo)
        if d < best_dist:
            best_dist = d
            best_entry = entry
        elif odo > target_odo + tol:
            break
    return best_entry if (best_entry is not None and best_dist <= tol) else None


def _smooth_label_at(curv_buf, target_odo: float,
                      half_window_m: float, max_gap_m: float):
    """
    Compute the curvature label at *target_odo* from *curv_buf*.

    Two modes — both reject nudge-tagged samples:

    half_window_m > 0
        Triangle-weighted average of every clean sample within
        +/-half_window_m of target_odo. Smooths the tick-level spikes that
        PERTURB_RECOVER introduces so neighbouring k heads carry consistent
        labels — necessary for the paper's multi-head fusion to have
        anything coherent to average. Falls back to linear-interp below if
        the window contains zero clean samples (e.g. the entire window is
        masked by a nudge phase).

    half_window_m == 0
        Pure linear interpolation between the two clean samples bracketing
        target_odo. This is the literal §IV-B reading: "we use the linear
        interpolation to obtain future curvatures yk".

    Returns None when no clean sample lies within max_gap_m of the target,
    so the caller drops the frame instead of fabricating a label across a
    nudge-induced data gap.
    """
    if half_window_m > 0.0:
        samples = []
        weights = []
        for odo, curv, is_nudge in curv_buf:
            if is_nudge:
                continue
            d = abs(odo - target_odo)
            if d > half_window_m:
                continue
            samples.append(curv)
            weights.append(1.0 - d / half_window_m)
        if samples:
            return float(np.average(samples, weights=weights))
        # Fall through: window emptied by nudges → try linear interp.

    before = None   # (odo, curv) with odo <= target
    after  = None   # (odo, curv) with odo >= target
    for odo, curv, is_nudge in curv_buf:
        if is_nudge:
            continue
        if odo <= target_odo and (before is None or odo > before[0]):
            before = (odo, curv)
        if odo >= target_odo and (after is None or odo < after[0]):
            after = (odo, curv)

    if before is None and after is None:
        return None
    if before is None:
        return float(after[1])  if (after[0]  - target_odo) <= max_gap_m else None
    if after  is None:
        return float(before[1]) if (target_odo - before[0]) <= max_gap_m else None
    if min(target_odo - before[0], after[0] - target_odo) > max_gap_m:
        return None
    if after[0] == before[0]:
        return float(before[1])
    t = (target_odo - before[0]) / (after[0] - before[0])
    return float(before[1] + t * (after[1] - before[1]))


def _attach_collision_sensor(world: carla.World,
                              ego: carla.Vehicle) -> tuple:
    """
    Attach a collision sensor to ego.  Returns (sensor, flag) where flag is a
    one-element list; flag[0] becomes True on the first collision event.
    Uses a list so the lambda closure can mutate it without nonlocal.
    """
    flag   = [False]
    bp     = world.get_blueprint_library().find('sensor.other.collision')
    sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)
    sensor.listen(lambda _: flag.__setitem__(0, True))
    return sensor, flag


# ---------------------------------------------------------------------------
# Corridor-path builder
# ---------------------------------------------------------------------------

def _build_corridor_path(carla_map: carla.Map,
                          start_location: carla.Location,
                          corridor_road_ids: list,
                          spacing: float = 2.0,
                          right_side: bool = True) -> list:
    """
    Walk waypoints along the full corridor starting from *start_location*.

    Parameters
    ----------
    right_side : bool
        True  → FWD — stay on right-side lanes (lane_id < 0, <right> in XODR,
                       travelling in the road's reference direction).
        False → OPP — stay on left-side lanes  (lane_id > 0, <left> in XODR,
                       travelling opposite to the road's reference direction).
    """
    wp = carla_map.get_waypoint(
        start_location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    if wp is None:
        return []

    # Enforce the requested lane side at the starting waypoint.
    if right_side and wp.lane_id >= 0:
        wp = wp.get_right_lane()
    elif not right_side and wp.lane_id <= 0:
        wp = wp.get_left_lane()
    if wp is None or wp.lane_type != carla.LaneType.Driving:
        return []

    lane_sign     = wp.lane_id < 0          # True = right side, False = left
    allowed_roads = set(str(r) for r in corridor_road_ids)

    path = [wp]
    while True:
        nexts = path[-1].next(spacing)
        if not nexts:
            break
        # Stay on the same side of the road (avoids crossing to opposing lane
        # at road junctions where lane IDs can change sign).
        same_side = [n for n in nexts if (n.lane_id < 0) == lane_sign]
        nxt = same_side[0] if same_side else None
        if nxt is None or nxt.is_junction:
            break
        if str(nxt.road_id) not in allowed_roads:
            break
        path.append(nxt)

    return path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample_spawn_lat_offset() -> float:
    """Sample a lateral spawn offset (metres) from the two-tier mixture:
    standard uniform ±cfg.SPAWN_LATERAL_OFFSET_MAX_M most of the time,
    radical uniform ±cfg.SPAWN_LATERAL_OFFSET_RADICAL_M with probability
    cfg.SPAWN_RADICAL_FRACTION. Returns 0.0 if the standard range is 0.0
    (disabled)."""
    std_max = cfg.SPAWN_LATERAL_OFFSET_MAX_M
    if std_max <= 0.0:
        return 0.0
    if random.random() < cfg.SPAWN_RADICAL_FRACTION:
        rad_max = cfg.SPAWN_LATERAL_OFFSET_RADICAL_M
        return random.uniform(-rad_max, +rad_max)
    return random.uniform(-std_max, +std_max)


def _speed_ms(vehicle: carla.Vehicle) -> float:
    v = vehicle.get_velocity()
    return math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)


def _get_wheelbase(vehicle: carla.Vehicle) -> float:
    try:
        wheels  = vehicle.get_physics_control().wheels
        front_x = max(w.position.x for w in wheels)
        rear_x  = min(w.position.x for w in wheels)
        wb_m    = abs(front_x - rear_x) / 100.0
        if 2.0 <= wb_m <= 4.5:
            return wb_m
    except Exception:
        pass
    return 2.87


def _get_max_steer_rad(vehicle: carla.Vehicle) -> float:
    return math.radians(vehicle.get_physics_control().wheels[0].max_steer_angle)


def _pid_curvature(control: carla.VehicleControl,
                    wheelbase: float,
                    max_steer_rad: float) -> float:
    # Bicycle-model curvature implied by the PID's commanded steer.
    # Replaces _geom_curv_at_path as the supervision signal: ego-frame label
    # (paper's y = omega/v analog) so PERTURB_RECOVER frames carry the lateral
    # correction signal — a road-geometry label is invariant to ego position
    # and provides no gradient for "return to lane" behaviour.
    return math.tan(control.steer * max_steer_rad) / wheelbase


def _geom_curv_at_path(path: list, wp_idx: int) -> float:
    # Signed road-centerline curvature (1/m) at the path waypoint just behind
    # the ego — kept for ablation/debug. No longer the live supervision signal:
    # see _pid_curvature above. Sign convention: positive = right turn.
    # Returns 0.0 at path endpoints where a 3-point window cannot be formed.
    i = max(1, min(wp_idx - 1, len(path) - 2))
    if i < 1 or i >= len(path) - 1:
        return 0.0
    p_prv = path[i - 1].transform.location
    p_c   = path[i    ].transform.location
    p_nxt = path[i + 1].transform.location
    ax = p_c.x   - p_prv.x
    ay = p_c.y   - p_prv.y
    bx = p_nxt.x - p_c.x
    by = p_nxt.y - p_c.y
    la = math.hypot(ax, ay)
    lb = math.hypot(bx, by)
    if la < 1e-3 or lb < 1e-3:
        return 0.0
    sin_dyaw = (ax * by - ay * bx) / (la * lb)
    sin_dyaw = max(-1.0, min(1.0, sin_dyaw))
    dyaw = math.asin(sin_dyaw)
    return dyaw / ((la + lb) / 2.0)


def _make_pid(vehicle: carla.Vehicle) -> VehiclePIDController:
    return VehiclePIDController(
        vehicle,
        args_lateral     = {'K_P': cfg.STEER_KP,    'K_I': cfg.STEER_KI,
                            'K_D': cfg.STEER_KD,    'dt': cfg.DELTA_SECONDS},
        args_longitudinal= {'K_P': cfg.THROTTLE_KP, 'K_I': cfg.THROTTLE_KI,
                            'K_D': cfg.THROTTLE_KD, 'dt': cfg.DELTA_SECONDS},
    )


def _update_spectator(world: carla.World, vehicle: carla.Vehicle) -> None:
    t   = vehicle.get_transform()
    yaw = math.radians(t.rotation.yaw)
    cam = carla.Location(
        x=t.location.x - 10.0 * math.cos(yaw),
        y=t.location.y - 10.0 * math.sin(yaw),
        z=t.location.z + 6.0,
    )
    world.get_spectator().set_transform(
        carla.Transform(cam, carla.Rotation(pitch=-15.0, yaw=t.rotation.yaw))
    )


# ---------------------------------------------------------------------------
# Main recording loop
# ---------------------------------------------------------------------------

def record(n_episodes: int = cfg.N_DEMO_EPISODES,
           use_sparse: bool = False) -> None:
    # --- Connect ---
    client = carla.Client(cfg.HOST, cfg.PORT)
    client.set_timeout(cfg.TIMEOUT)
    world  = client.get_world()

    if world.get_map().name.split('/')[-1] != cfg.MAP:
        print(f"Loading map {cfg.MAP} ...")
        world = client.load_world(cfg.MAP)
        time.sleep(2.0)
        world = client.get_world()

    carla_map = world.get_map()

    # Synchronous mode
    settings = world.get_settings()
    settings.synchronous_mode    = True
    settings.fixed_delta_seconds = cfg.DELTA_SECONDS
    settings.no_rendering_mode   = cfg.NO_RENDERING
    world.apply_settings(settings)

    corridor_spawns = get_corridor_spawn_points(carla_map)
    if not corridor_spawns:
        raise RuntimeError(
            "No corridor spawn points found. "
            "Check XODR_PATH and MIN_CORRIDOR_LENGTH_M in config.py."
        )

    # Group spawn points by corridor ID so each corridor is sampled uniformly
    # Group by corridor, separated into forward and opposite-lane spawn lists.
    # Forward spawns:  use the spawn transform directly (lane_id < 0 in OpenDRIVE).
    # Opposite spawns: get the left-lane waypoint from each forward spawn point;
    #                  if a left lane exists on the same road it is the oncoming lane
    #                  and drives in the opposite direction under waypoint.next().
    spawns_by_corridor  = {}   # cid -> list of (tf, cid, clen, ckind, croads, lane)
    for sp_tf, cid, clen, ckind, croads in corridor_spawns:
        wp = carla_map.get_waypoint(sp_tf.location, project_to_road=True,
                                    lane_type=carla.LaneType.Driving)
        if wp is None:
            continue
        # Forward lane entry
        spawns_by_corridor.setdefault(cid, {'fwd': [], 'opp': []})
        spawns_by_corridor[cid]['fwd'].append((sp_tf, cid, clen, ckind, croads))
        # Opposite lane entry — get_left_lane() returns the adjacent lane
        # travelling in the opposite direction on a two-way road.
        opp_wp = wp.get_left_lane()
        if (opp_wp is not None
                and opp_wp.lane_type == carla.LaneType.Driving
                and opp_wp.lane_id > 0          # must be <left> in XODR
                and str(opp_wp.road_id) in set(str(r) for r in croads)):
            opp_tf = carla.Transform(
                carla.Location(x=opp_wp.transform.location.x,
                               y=opp_wp.transform.location.y,
                               z=sp_tf.location.z + 0.1),
                opp_wp.transform.rotation,
            )
            spawns_by_corridor[cid]['opp'].append((opp_tf, cid, clen, ckind, croads))

    corridor_ids = list(spawns_by_corridor.keys())

    print(f"Qualifying corridors : {len(corridor_ids)}")
    for cid in sorted(spawns_by_corridor.keys()):
        d   = spawns_by_corridor[cid]
        _, _, clen, ckind, croads = d['fwd'][0]
        print(f"  C{cid:>2}  {clen:7.1f} m  {ckind:8}  {len(croads)} road(s)  "
              f"({len(d['fwd'])} fwd spawn pts, {len(d['opp'])} opp spawn pts)")
    print(f"\nRecording {n_episodes} fwd + {n_episodes} opp episodes → {cfg.DEMO_PATH}\n")

    all_frames      = []
    episode         = 0
    ego             = None
    lidar           = None
    n_perturbations = 0   # global counter — alternation is continuous across all episodes

    # --- Recording log (CSV) ---
    import glob as _glob
    _existing_logs = _glob.glob(os.path.join(cfg.LOG_DIR, 'record_log_*.csv'))
    _log_path = os.path.join(cfg.LOG_DIR, f'record_log_{len(_existing_logs):02d}.csv')
    os.makedirs(cfg.LOG_DIR, exist_ok=True)
    rec_log = open(_log_path, 'w', encoding='utf-8')
    rec_log.write('episode_id,pass_type,corridor_id,corridor_kind,'
                  'corr_len_m,n_frames,ep_perturbations,collision,skipped,skip_reason\n')
    print(f"Record log : {_log_path}\n")

    # Two passes: forward lanes first, then opposite lanes.
    # Opposite-lane pass is skipped for any corridor that has no opp spawn pts.
    passes = [('FWD', 'fwd'), ('OPP', 'opp')]

    try:
        for pass_label, lane_key in passes:
            # Only run opposite pass for corridors that actually have opp spawns
            eligible = [cid for cid in corridor_ids
                        if spawns_by_corridor[cid][lane_key]]
            if not eligible:
                print(f"\n  No {pass_label} spawn points found — skipping pass.\n")
                continue

            print(f"\n--- {pass_label} pass ({n_episodes} episodes) ---\n")
            ep_in_pass = 0

            while ep_in_pass < n_episodes:
                # ---------------------------------------------------------- #
                # Pick a corridor uniformly, then a random spawn within it    #
                # ---------------------------------------------------------- #
                corr_id = random.choice(eligible)
                spawn_tf, corr_id, corr_len, corr_kind, corr_roads = \
                    random.choice(spawns_by_corridor[corr_id][lane_key])

                path = _build_corridor_path(carla_map, spawn_tf.location,
                                            corr_roads, spacing=2.0,
                                            right_side=(pass_label == 'FWD'))
                # Reject spawns in the last one-third of the corridor so every
                # episode covers at least two-thirds of the total corridor length.
                min_waypoints = int(corr_len / 2.0 * 2 / 3)  # corr_len/spacing * 2/3
                if len(path) < max(5, min_waypoints):
                    rec_log.write(f'{episode},{pass_label},{corr_id},{corr_kind},'
                                  f'{corr_len:.1f},0,0,0,1,short_path\n')
                    rec_log.flush()
                    continue

                # spawn_tf for OPP pass is already snapped to the opp waypoint;
                # for FWD pass snap to nearest driving waypoint as before.
                if pass_label == 'FWD':
                    wp_snap = carla_map.get_waypoint(
                        spawn_tf.location, project_to_road=True,
                        lane_type=carla.LaneType.Driving
                    )
                    # Enforce right-side lane (lane_id < 0 = <right> in XODR)
                    if wp_snap is not None and wp_snap.lane_id >= 0:
                        right = wp_snap.get_right_lane()
                        wp_snap = (right if right is not None
                                   and right.lane_id < 0
                                   and right.lane_type == carla.LaneType.Driving
                                   else None)
                    if wp_snap is not None:
                        spawn_tf = carla.Transform(
                            carla.Location(x=wp_snap.transform.location.x,
                                           y=wp_snap.transform.location.y,
                                           z=spawn_tf.location.z + 0.1),
                            wp_snap.transform.rotation,
                        )

                # ---------------------------------------------------------- #
                # Apply two-tier lateral spawn offset (§6.X — recovery data)  #
                # ---------------------------------------------------------- #
                # Each episode starts with a random lateral offset from a
                # two-tier mixture: standard (±STANDARD) most of the time,
                # radical (±RADICAL) with SPAWN_RADICAL_FRACTION probability.
                spawn_lat_offset = _sample_spawn_lat_offset()
                if spawn_lat_offset != 0.0:
                    yaw_rad = math.radians(spawn_tf.rotation.yaw)
                    right_x = -math.sin(yaw_rad)
                    right_y =  math.cos(yaw_rad)
                    spawn_tf = carla.Transform(
                        carla.Location(
                            x=spawn_tf.location.x + spawn_lat_offset * right_x,
                            y=spawn_tf.location.y + spawn_lat_offset * right_y,
                            z=spawn_tf.location.z),
                        spawn_tf.rotation,
                    )

                # ---------------------------------------------------------- #
                # Spawn ego vehicle                                            #
                # ---------------------------------------------------------- #
                bp = world.get_blueprint_library().find('vehicle.tesla.model3')
                bp.set_attribute('role_name', 'hero')
                ego = world.try_spawn_actor(bp, spawn_tf)
                if ego is None:
                    rec_log.write(f'{episode},{pass_label},{corr_id},{corr_kind},'
                                  f'{corr_len:.1f},0,0,0,1,spawn_failed\n')
                    rec_log.flush()
                    continue

                world.tick()

                # ---------------------------------------------------------- #
                # Attach LiDAR                                                 #
                # ---------------------------------------------------------- #
                lidar = LidarSensor(world, ego)
                lidar.start()
                world.tick()   # one tick so sensor initialises

                col_sensor, col_flag = _attach_collision_sensor(world, ego)

                # ---------------------------------------------------------- #
                # PID controller                                               #
                # ---------------------------------------------------------- #
                pid           = _make_pid(ego)
                wheelbase     = _get_wheelbase(ego)
                max_steer_rad = _get_max_steer_rad(ego)
                wp_idx        = 0
                ADVANCE_DIST  = 2.5

                odometry_dist  = 0.0
                prev_ego_loc   = ego.get_location()
                curv_odo_buf   = collections.deque()   # (odo, curvature)
                repr_odo_buf   = collections.deque()   # (odo, frame_repr)

                episode_frames = []
                done           = False
                tick           = 0

                # Perturbation state machine
                # States: 'normal' → 'nudge' → 'recover' → 'normal'
                # Two tiers run on the same state machine: the standard PERTURB
                # (small magnitude, frequent) and the STRONG_PERTURB (large
                # magnitude, rare, mid-straight only). The is_strong_perturb flag
                # tracks which tier the current cycle belongs to so the recover
                # phase uses the correct duration.
                perturb_state          = 'normal'
                perturb_ticks_left     = 0
                perturb_sign           = 1   # set on each nudge from global n_perturbations
                perturb_mag            = cfg.PERTURB_STEER_MAGS[0]   # sampled per nudge
                is_strong_perturb      = False                       # tier flag
                last_strong_perturb_dist = -float('inf')             # cooldown tracker (per episode)
                ep_perturbations       = 0   # per-episode count for logging
                ep_strong_perturbs     = 0   # per-episode strong-tier count
                # State *during* the previous tick's apply_control() — the tick
                # whose control produced the curvature we'll measure this tick.
                # Used for is_nudge tagging to avoid the 1-tick off-by-one where
                # the last nudge tick's curvature leaks past the filter.
                last_apply_state   = 'normal'
                # Armed when nudge ends: while > 0, buffer entries are still
                # tagged is_nudge=True because the vehicle's angular velocity
                # from the nudge takes a few ticks to decay even though PID
                # is now in control.
                settle_ticks_left  = 0

                print(f"  Episode {episode + 1}/{n_episodes} "
                      f"C{corr_id} ({corr_kind}, {corr_len:.0f} m, {pass_label}) "
                      f"waypoints={len(path)}")

                while not done:
                    world.tick()
                    tick += 1

                    if col_flag[0]:
                        done = True
                        break

                    ego_loc = ego.get_location()
                    while (wp_idx < len(path) - 1 and
                           ego_loc.distance(path[wp_idx].transform.location) < ADVANCE_DIST):
                        wp_idx += 1

                    if wp_idx >= len(path) - 1:
                        done = True
                        break

                    if tick % 10 == 0:
                        _update_spectator(world, ego)

                    # --- Perturbation state machine ---
                    # Non-chain corridors contain no junction crossings, so the
                    # strong-perturb headroom check is satisfied by ensuring
                    # there are enough waypoints remaining for the recovery to
                    # complete within the corridor.
                    remaining_wp = len(path) - 1 - wp_idx
                    has_recovery_headroom = (remaining_wp > 50)   # ~30m at typical waypoint spacing

                    if perturb_state == 'normal':
                        # Tier 1: STRONG perturbation (rare, large magnitude, geometric gates)
                        if (has_recovery_headroom
                                and _speed_ms(ego) > cfg.STRONG_PERTURB_MIN_SPEED_MS
                                and odometry_dist - last_strong_perturb_dist > cfg.STRONG_PERTURB_COOLDOWN_M
                                and random.random() < cfg.STRONG_PERTURB_PROB):
                            perturb_state            = 'nudge'
                            perturb_ticks_left       = cfg.STRONG_PERTURB_TICKS
                            perturb_sign             = 1 if n_perturbations % 2 == 0 else -1
                            perturb_mag              = random.choice(cfg.STRONG_PERTURB_STEER_MAGS)
                            is_strong_perturb        = True
                            last_strong_perturb_dist = odometry_dist
                            n_perturbations         += 1
                            ep_perturbations        += 1
                            ep_strong_perturbs      += 1
                        # Tier 2: standard PERTURB (small magnitude, frequent — UNCHANGED)
                        elif (_speed_ms(ego) > cfg.FILTER_SPEED_MS * 3
                                and random.random() < cfg.PERTURB_PROB):
                            perturb_state      = 'nudge'
                            perturb_ticks_left = cfg.PERTURB_TICKS
                            perturb_sign       = 1 if n_perturbations % 2 == 0 else -1
                            perturb_mag        = random.choice(cfg.PERTURB_STEER_MAGS)
                            is_strong_perturb  = False
                            n_perturbations   += 1
                            ep_perturbations  += 1

                    if perturb_state == 'nudge':
                        # Override PID steer with a fixed side-nudge
                        control = pid.run_step(cfg.TARGET_SPEED_KMH, path[wp_idx])
                        control.steer = float(
                            np.clip(perturb_mag * perturb_sign, -1.0, 1.0)
                        )
                        applied_state = 'nudge'
                        ego.apply_control(control)
                        perturb_ticks_left -= 1
                        if perturb_ticks_left <= 0:
                            perturb_state      = 'recover'
                            # Strong-tier nudges produce larger displacement → need
                            # longer recovery window for PID to bring vehicle back.
                            perturb_ticks_left = (cfg.STRONG_PERTURB_RECOVER_TICKS
                                                  if is_strong_perturb
                                                  else cfg.PERTURB_RECOVER_TICKS)
                            # Arm settle window — angular velocity decays over
                            # the next few ticks even though PID is in control.
                            settle_ticks_left  = cfg.PERTURB_SETTLE_TICKS
                    elif perturb_state == 'recover':
                        # Let PID drive normally — record recovery curvature
                        control = pid.run_step(cfg.TARGET_SPEED_KMH, path[wp_idx])
                        applied_state = 'recover'
                        ego.apply_control(control)
                        perturb_ticks_left -= 1
                        if perturb_ticks_left <= 0:
                            perturb_state = 'normal'
                    else:
                        # Normal PID
                        control = pid.run_step(cfg.TARGET_SPEED_KMH, path[wp_idx])
                        applied_state = 'normal'
                        ego.apply_control(control)

                    # Odometry update (uses ego_loc already obtained above)
                    step_dist      = prev_ego_loc.distance(ego_loc)
                    odometry_dist += step_dist
                    prev_ego_loc   = ego_loc

                    speed = _speed_ms(ego)
                    curv  = _pid_curvature(control, wheelbase, max_steer_rad)
                    scan  = lidar.get_scan()

                    if use_sparse:
                        frame_repr = scan_to_sparse(scan)  # (feats, coords)
                    else:
                        frame_repr = scan_to_bev(scan)     # ndarray (3, H, W)

                    # Tag each buffer entry with whether the curvature/scan it
                    # carries was produced (or contaminated) by a nudge.  curv
                    # this tick reflects the control queued at the end of the
                    # PREVIOUS tick (CARLA's world.tick() at the top of the
                    # loop steps physics with that prior control), so we use
                    # last_apply_state — not the post-transition perturb_state.
                    # We also keep tagging during the settle window because the
                    # vehicle's angular velocity from the nudge takes a few
                    # ticks to decay before PID-driven curvature is measurable.
                    is_nudge = (last_apply_state == 'nudge') or (settle_ticks_left > 0)
                    curv_odo_buf.append((odometry_dist, curv,       is_nudge))
                    repr_odo_buf.append((odometry_dist, frame_repr, is_nudge))
                    last_apply_state = applied_state
                    if settle_ticks_left > 0:
                        settle_ticks_left -= 1

                    # Prune entries more than K metres + slack behind current
                    odo_cutoff = odometry_dist - cfg.K_LOOKAHEAD * cfg.LABEL_DELTA_M - 2.0
                    while curv_odo_buf and curv_odo_buf[0][0] < odo_cutoff:
                        curv_odo_buf.popleft()
                    while repr_odo_buf and repr_odo_buf[0][0] < odo_cutoff:
                        repr_odo_buf.popleft()

                    if speed < cfg.FILTER_SPEED_MS:
                        continue

                    # Skip the current tick if we're mid-nudge (forced steer
                    # would corrupt the label).  Recovery and normal frames
                    # proceed to label assembly below.
                    if perturb_state == 'nudge':
                        continue

                    # Meter-based label generation (Solution 2):
                    # LiDAR snapshot from K metres ago → labels at +1m … +Km ahead.
                    # Symmetric smoothing: every head uses the same half-window
                    # so neighbouring heads carry consistent labels for fusion
                    # modes; PERTURB amplitudes are softened in cfg so recovery
                    # signal is not erased by the smoothing.
                    odo_past  = odometry_dist - cfg.K_LOOKAHEAD * cfg.LABEL_DELTA_M
                    tol       = cfg.LABEL_DELTA_M * 0.5
                    smooth_w  = cfg.LABEL_SMOOTH_WINDOW_M
                    past_entry = _nearest_odo_entry(repr_odo_buf, odo_past, tol)
                    if past_entry is not None and not past_entry[2]:
                        past_repr = past_entry[1]
                        labels_list = []
                        ok = True
                        for kk in range(1, cfg.K_LOOKAHEAD + 1):
                            c_val = _smooth_label_at(
                                curv_odo_buf,
                                odo_past + kk * cfg.LABEL_DELTA_M,
                                half_window_m = smooth_w,
                                max_gap_m     = tol,
                            )
                            if c_val is None:
                                # no clean sample within max_gap_m of target → reject
                                ok = False
                                break
                            labels_list.append(c_val)
                        if ok:
                            labels = np.array(labels_list, dtype=np.float32)
                            if use_sparse:
                                feats, coords = past_repr
                                episode_frames.append(
                                    {'feats': feats, 'coords': coords,
                                     'labels': labels, 'episode_id': episode})
                            else:
                                episode_frames.append(
                                    {'bev': past_repr, 'labels': labels,
                                     'episode_id': episode})

                col_sensor.stop()
                col_sensor.destroy()

                if col_flag[0]:
                    print(f"    → collision — restarting episode")
                    rec_log.write(f'{episode},{pass_label},{corr_id},{corr_kind},'
                                  f'{corr_len:.1f},0,{ep_perturbations},1,0,\n')
                    rec_log.flush()
                    lidar.stop();  lidar = None
                    ego.destroy(); ego   = None
                    world.tick()
                    continue   # ep_in_pass not incremented → same episode retried

                print(f"    → {len(episode_frames)} frames recorded  "
                      f"({ep_perturbations} perturbations, {ep_strong_perturbs} strong)")
                rec_log.write(f'{episode},{pass_label},{corr_id},{corr_kind},'
                              f'{corr_len:.1f},{len(episode_frames)},{ep_perturbations},0,0,\n')
                rec_log.flush()
                all_frames.extend(episode_frames)
                episode    += 1
                ep_in_pass += 1

                # ---------------------------------------------------------- #
                # Cleanup                                                      #
                # ---------------------------------------------------------- #
                lidar.stop();  lidar = None
                ego.destroy(); ego   = None
                world.tick()

        # ------------------------------------------------------------------ #
        # Chain pass — user-defined multi-corridor sequences                  #
        # ------------------------------------------------------------------ #
        if cfg.CORRIDOR_CHAINS:
            # Load ALL corridors (ignore exclusions) so chain segments like
            # C14 that are excluded from the regular pool can still be used.
            all_corrs_full = build_corridors(cfg.XODR_PATH,
                                             min_length_m=0.0,
                                             excluded_ids=[])

            # Pre-compute entry/exit waypoints for every Driving lane in the
            # corridors referenced by any chain.  Used by _build_chain_path to
            # resolve multi-lane ambiguity via spatial continuity.
            _chain_corr_ids = set()
            for _cd in cfg.CORRIDOR_CHAINS:
                _ids, _ = _parse_chain_def(_cd)
                _chain_corr_ids.update(_ids)
            _chain_corrs   = [c for c in all_corrs_full if c['id'] in _chain_corr_ids]
            lane_continuity = build_lane_continuity(carla_map, _chain_corrs)
            print(f"Lane continuity entries: {len(lane_continuity)}")

            total_chain_eps = len(cfg.CORRIDOR_CHAINS) * cfg.N_CHAIN_EPISODES_PER_CHAIN
            print(f"\n--- CHAIN pass  "
                  f"({len(cfg.CORRIDOR_CHAINS)} chains × "
                  f"{cfg.N_CHAIN_EPISODES_PER_CHAIN} episodes = "
                  f"{total_chain_eps} total) ---\n")

            # Pre-build OPP spawns for corridors that have no FWD pool entry.
            # Keyed by corridor id; each value is a list of (tf, cid, None, None, roads).
            _opp_chain_spawn_cache: dict = {}

            corr_by_id_full = {c['id']: c for c in all_corrs_full}

            def _opp_spawns_for(cid: int) -> list:
                if cid in _opp_chain_spawn_cache:
                    return _opp_chain_spawn_cache[cid]
                if cid not in corr_by_id_full:
                    _opp_chain_spawn_cache[cid] = []
                    return []
                allowed = set(str(r) for r in corr_by_id_full[cid]['roads'])
                result  = []
                for sp in carla_map.get_spawn_points():
                    wp = carla_map.get_waypoint(
                        sp.location, project_to_road=True,
                        lane_type=carla.LaneType.Driving)
                    if wp is None or wp.lane_id <= 0:
                        continue
                    if str(wp.road_id) not in allowed:
                        continue
                    opp_tf = carla.Transform(
                        carla.Location(x=wp.transform.location.x,
                                       y=wp.transform.location.y,
                                       z=sp.location.z + 0.1),
                        wp.transform.rotation,
                    )
                    result.append((opp_tf, cid, None, None,
                                   corr_by_id_full[cid]['roads']))
                _opp_chain_spawn_cache[cid] = result
                return result

            for chain_def in cfg.CORRIDOR_CHAINS:
                chain_ids, start_lane = _parse_chain_def(chain_def)
                chain_label = 'C' + '=>C'.join(str(c) for c in chain_ids)
                first_cid   = chain_ids[0]

                # Spawn points for the first corridor
                if start_lane == 'fwd':
                    chain_spawns = spawns_by_corridor.get(first_cid, {}).get('fwd', [])
                else:
                    # OPP start: use corridor's lane_id > 0 side.
                    # Prefer pre-built OPP spawns from the regular pool if available,
                    # otherwise scan the map spawn points directly.
                    chain_spawns = (spawns_by_corridor.get(first_cid, {}).get('opp', [])
                                    or _opp_spawns_for(first_cid))

                if not chain_spawns:
                    print(f"  {chain_label}: no {start_lane} spawn points on C{first_cid} — skipping\n")
                    rec_log.write(f'{episode},CHAIN,"{chain_label}",chain,'
                                  f'0.0,0,0,0,1,no_spawn_points\n')
                    rec_log.flush()
                    continue

                print(f"  Chain {chain_label}  ({cfg.N_CHAIN_EPISODES_PER_CHAIN} episodes, {start_lane} start)")

                chain_ep = 0
                while chain_ep < cfg.N_CHAIN_EPISODES_PER_CHAIN:
                    # Try several spawn points and keep the one that yields the
                    # longest path.  A random spawn can land near a lane end or
                    # wrong side and produce a stub path — retrying avoids that.
                    candidates = list(chain_spawns)
                    random.shuffle(candidates)
                    MAX_SPAWN_TRIES  = min(len(candidates), 15)
                    EARLY_ACCEPT_LEN = 20   # stop searching once this many wps

                    best_path = []
                    best_tf   = None
                    for cand in candidates[:MAX_SPAWN_TRIES]:
                        cand_tf = cand[0]

                        wp_snap = carla_map.get_waypoint(
                            cand_tf.location, project_to_road=True,
                            lane_type=carla.LaneType.Driving,
                        )
                        if wp_snap is not None:
                            if start_lane == 'fwd' and wp_snap.lane_id > 0:
                                cand_lane = wp_snap.get_right_lane()
                                if (cand_lane is not None
                                        and cand_lane.lane_id < 0
                                        and cand_lane.lane_type == carla.LaneType.Driving):
                                    wp_snap = cand_lane
                            elif start_lane == 'opp' and wp_snap.lane_id < 0:
                                cand_lane = wp_snap.get_left_lane()
                                if (cand_lane is not None
                                        and cand_lane.lane_id > 0
                                        and cand_lane.lane_type == carla.LaneType.Driving):
                                    wp_snap = cand_lane
                            cand_tf = carla.Transform(
                                carla.Location(x=wp_snap.transform.location.x,
                                               y=wp_snap.transform.location.y,
                                               z=cand_tf.location.z + 0.1),
                                wp_snap.transform.rotation,
                            )

                        cand_path = _build_chain_path(
                            carla_map, cand_tf.location,
                            chain_ids, all_corrs_full, spacing=2.0,
                            start_lane=start_lane,
                            lane_continuity=lane_continuity,
                        )
                        if len(cand_path) > len(best_path):
                            best_path = cand_path
                            best_tf   = cand_tf
                        if len(best_path) >= EARLY_ACCEPT_LEN:
                            break

                    if len(best_path) < 7:
                        print(f"    Episode {chain_ep + 1}: path too short "
                              f"(best={len(best_path)} wps over {MAX_SPAWN_TRIES} tries) — skipping")
                        rec_log.write(f'{episode},CHAIN,"{chain_label}",chain,'
                                      f'{len(best_path) * 2.0:.1f},0,0,0,1,short_path\n')
                        rec_log.flush()
                        chain_ep += 1
                        continue

                    spawn_tf = best_tf
                    path     = best_path

                    # Two-tier lateral spawn offset (§6.X — recovery data).
                    # Same helper as FWD/OPP pass above.
                    spawn_lat_offset = _sample_spawn_lat_offset()
                    if spawn_lat_offset != 0.0:
                        yaw_rad = math.radians(spawn_tf.rotation.yaw)
                        right_x = -math.sin(yaw_rad)
                        right_y =  math.cos(yaw_rad)
                        spawn_tf = carla.Transform(
                            carla.Location(
                                x=spawn_tf.location.x + spawn_lat_offset * right_x,
                                y=spawn_tf.location.y + spawn_lat_offset * right_y,
                                z=spawn_tf.location.z),
                            spawn_tf.rotation,
                        )

                    bp = world.get_blueprint_library().find('vehicle.tesla.model3')
                    bp.set_attribute('role_name', 'hero')
                    ego = world.try_spawn_actor(bp, spawn_tf)
                    if ego is None:
                        rec_log.write(f'{episode},CHAIN,"{chain_label}",chain,'
                                      f'{len(path) * 2.0:.1f},0,0,0,1,spawn_failed\n')
                        rec_log.flush()
                        continue

                    world.tick()

                    lidar = LidarSensor(world, ego)
                    lidar.start()
                    world.tick()

                    col_sensor, col_flag = _attach_collision_sensor(world, ego)

                    pid           = _make_pid(ego)
                    wheelbase     = _get_wheelbase(ego)
                    max_steer_rad = _get_max_steer_rad(ego)
                    wp_idx        = 0
                    ADVANCE_DIST  = 2.5

                    odometry_dist  = 0.0
                    prev_ego_loc   = ego.get_location()
                    curv_odo_buf   = collections.deque()   # (odo, curvature)
                    repr_odo_buf   = collections.deque()   # (odo, frame_repr)

                    episode_frames = []
                    done           = False
                    tick           = 0

                    # Perturbation state machine — same as regular pass, but
                    # only allowed in straight corridor segments (suppressed
                    # near junctions where precise pathing is required).
                    # Two tiers: standard PERTURB and STRONG_PERTURB (see config).
                    perturb_state            = 'normal'
                    perturb_ticks_left       = 0
                    perturb_sign             = 1
                    perturb_mag              = cfg.PERTURB_STEER_MAGS[0]   # sampled per nudge
                    is_strong_perturb        = False                       # tier flag
                    last_strong_perturb_dist = -float('inf')               # cooldown tracker
                    ep_perturbations         = 0
                    ep_strong_perturbs       = 0
                    # See regular pass: track state at apply_control time so
                    # the last nudge tick's curvature is tagged as nudge.
                    last_apply_state   = 'normal'
                    # Settle window so residual angular momentum after the
                    # nudge release stays tagged as nudge.
                    settle_ticks_left  = 0

                    print(f"    Episode {chain_ep + 1}/{cfg.N_CHAIN_EPISODES_PER_CHAIN}  "
                          f"{chain_label}  waypoints={len(path)}")

                    while not done:
                        world.tick()
                        tick += 1

                        if col_flag[0]:
                            done = True
                            break

                        ego_loc = ego.get_location()
                        while (wp_idx < len(path) - 1 and
                               ego_loc.distance(path[wp_idx].transform.location) < ADVANCE_DIST):
                            wp_idx += 1

                        if wp_idx >= len(path) - 1:
                            done = True
                            break

                        if tick % 10 == 0:
                            _update_spectator(world, ego)

                        # Constant-speed recording: same target through straights
                        # and junction connectors. Eliminates the train/deploy
                        # distribution mismatch where curvature labels recorded
                        # at slow junction speed don't match deploy-time dynamics.
                        target_speed = cfg.TARGET_SPEED_KMH

                        # near_junc is still used to gate perturbations away from
                        # junction connectors (a nudge mid-junction could throw
                        # the ego off the path entirely). Standard PERTURB uses
                        # CHAIN_JUNCTION_APPROACH_M (~5m) lookahead.
                        near_junc = path[wp_idx].is_junction
                        if not near_junc:
                            ahead_dist = 0.0
                            for _j in range(wp_idx + 1, len(path)):
                                ahead_dist += path[_j - 1].transform.location.distance(
                                              path[_j].transform.location)
                                if ahead_dist > cfg.CHAIN_JUNCTION_APPROACH_M:
                                    break
                                if path[_j].is_junction:
                                    near_junc = True
                                    break

                        # STRONG_PERTURB needs a longer look-ahead (>30m) because
                        # the recovery phase lasts ~3s × 30 km/h = ~25m and we
                        # don't want to enter a junction mid-recovery.
                        far_from_junc = not path[wp_idx].is_junction
                        if far_from_junc:
                            ahead_dist = 0.0
                            for _j in range(wp_idx + 1, len(path)):
                                ahead_dist += path[_j - 1].transform.location.distance(
                                              path[_j].transform.location)
                                if ahead_dist > cfg.STRONG_PERTURB_MIN_JUNC_DIST_M:
                                    break
                                if path[_j].is_junction:
                                    far_from_junc = False
                                    break

                        # --- Perturbation state machine ---
                        # Only trigger in non-junction segments.  Recovery is
                        # allowed everywhere — we don't cancel mid-recovery
                        # if a junction approaches, because that gives the
                        # model "drift → return to centreline" frames right
                        # before the junction entry, which is exactly what was
                        # missing on chain runs.
                        if perturb_state == 'normal':
                            # Tier 1: STRONG perturbation (rare, large magnitude,
                            # strict geometric gates — only on long open straights)
                            if (far_from_junc
                                    and _speed_ms(ego) > cfg.STRONG_PERTURB_MIN_SPEED_MS
                                    and odometry_dist - last_strong_perturb_dist > cfg.STRONG_PERTURB_COOLDOWN_M
                                    and random.random() < cfg.STRONG_PERTURB_PROB):
                                perturb_state            = 'nudge'
                                perturb_ticks_left       = cfg.STRONG_PERTURB_TICKS
                                perturb_sign             = 1 if n_perturbations % 2 == 0 else -1
                                perturb_mag              = random.choice(cfg.STRONG_PERTURB_STEER_MAGS)
                                is_strong_perturb        = True
                                last_strong_perturb_dist = odometry_dist
                                n_perturbations         += 1
                                ep_perturbations        += 1
                                ep_strong_perturbs      += 1
                            # Tier 2: standard PERTURB (small, frequent — UNCHANGED)
                            elif (not near_junc
                                    and _speed_ms(ego) > cfg.FILTER_SPEED_MS * 3
                                    and random.random() < cfg.PERTURB_PROB):
                                perturb_state      = 'nudge'
                                perturb_ticks_left = cfg.PERTURB_TICKS
                                perturb_sign       = 1 if n_perturbations % 2 == 0 else -1
                                perturb_mag        = random.choice(cfg.PERTURB_STEER_MAGS)
                                is_strong_perturb  = False
                                n_perturbations   += 1
                                ep_perturbations  += 1

                        if perturb_state == 'nudge':
                            control = pid.run_step(target_speed, path[wp_idx])
                            control.steer = float(
                                np.clip(perturb_mag * perturb_sign, -1.0, 1.0)
                            )
                            applied_state = 'nudge'
                            ego.apply_control(control)
                            perturb_ticks_left -= 1
                            if perturb_ticks_left <= 0:
                                perturb_state      = 'recover'
                                # Strong-tier needs longer recovery (3s vs 1.5s)
                                perturb_ticks_left = (cfg.STRONG_PERTURB_RECOVER_TICKS
                                                      if is_strong_perturb
                                                      else cfg.PERTURB_RECOVER_TICKS)
                                settle_ticks_left  = cfg.PERTURB_SETTLE_TICKS
                        elif perturb_state == 'recover':
                            control = pid.run_step(target_speed, path[wp_idx])
                            applied_state = 'recover'
                            ego.apply_control(control)
                            perturb_ticks_left -= 1
                            if perturb_ticks_left <= 0:
                                perturb_state = 'normal'
                        else:
                            control = pid.run_step(target_speed, path[wp_idx])
                            applied_state = 'normal'
                            ego.apply_control(control)

                        # Odometry update (uses ego_loc already obtained above)
                        step_dist      = prev_ego_loc.distance(ego_loc)
                        odometry_dist += step_dist
                        prev_ego_loc   = ego_loc

                        speed = _speed_ms(ego)
                        curv  = _pid_curvature(control, wheelbase, max_steer_rad)
                        scan  = lidar.get_scan()

                        if use_sparse:
                            frame_repr = scan_to_sparse(scan)
                        else:
                            frame_repr = scan_to_bev(scan)

                        # Tag with state at the PREVIOUS apply + settle window
                        # to drop residual nudge-driven angular momentum (see
                        # regular pass for full rationale).
                        is_nudge = (last_apply_state == 'nudge') or (settle_ticks_left > 0)
                        curv_odo_buf.append((odometry_dist, curv,       is_nudge))
                        repr_odo_buf.append((odometry_dist, frame_repr, is_nudge))
                        last_apply_state = applied_state
                        if settle_ticks_left > 0:
                            settle_ticks_left -= 1

                        # Prune entries more than K metres + slack behind current
                        odo_cutoff = odometry_dist - cfg.K_LOOKAHEAD * cfg.LABEL_DELTA_M - 2.0
                        while curv_odo_buf and curv_odo_buf[0][0] < odo_cutoff:
                            curv_odo_buf.popleft()
                        while repr_odo_buf and repr_odo_buf[0][0] < odo_cutoff:
                            repr_odo_buf.popleft()

                        if speed < cfg.FILTER_SPEED_MS:
                            continue

                        # Skip the current tick if we're mid-nudge.  Recovery
                        # and normal frames proceed to label assembly below,
                        # which itself rejects past/label samples taken during
                        # a nudge phase.
                        if perturb_state == 'nudge':
                            continue

                        # Meter-based label generation (Solution 2):
                        # LiDAR snapshot from K metres ago → labels at +1m … +Km ahead.
                        # Symmetric smoothing — see regular pass for rationale.
                        odo_past  = odometry_dist - cfg.K_LOOKAHEAD * cfg.LABEL_DELTA_M
                        tol       = cfg.LABEL_DELTA_M * 0.5
                        smooth_w  = cfg.LABEL_SMOOTH_WINDOW_M
                        past_entry = _nearest_odo_entry(repr_odo_buf, odo_past, tol)
                        if past_entry is not None and not past_entry[2]:
                            past_repr = past_entry[1]
                            labels_list = []
                            ok = True
                            for kk in range(1, cfg.K_LOOKAHEAD + 1):
                                c_val = _smooth_label_at(
                                    curv_odo_buf,
                                    odo_past + kk * cfg.LABEL_DELTA_M,
                                    half_window_m = smooth_w,
                                    max_gap_m     = tol,
                                )
                                if c_val is None:
                                    # no clean sample within max_gap_m of target → reject
                                    ok = False
                                    break
                                labels_list.append(c_val)
                            if ok:
                                labels = np.array(labels_list, dtype=np.float32)
                                if use_sparse:
                                    feats, coords = past_repr
                                    episode_frames.append(
                                        {'feats': feats, 'coords': coords,
                                         'labels': labels, 'episode_id': episode})
                                else:
                                    episode_frames.append(
                                        {'bev': past_repr, 'labels': labels,
                                         'episode_id': episode})

                    col_sensor.stop()
                    col_sensor.destroy()

                    if col_flag[0]:
                        print(f"      → collision — restarting episode")
                        rec_log.write(f'{episode},CHAIN,"{chain_label}",chain,'
                                      f'{len(path) * 2.0:.1f},0,{ep_perturbations},1,0,\n')
                        rec_log.flush()
                        lidar.stop();  lidar = None
                        ego.destroy(); ego   = None
                        world.tick()
                        continue   # chain_ep not incremented → same episode retried

                    print(f"      → {len(episode_frames)} frames recorded  "
                          f"({ep_perturbations} perturbations, {ep_strong_perturbs} strong)")
                    rec_log.write(f'{episode},CHAIN,"{chain_label}",chain,'
                                  f'{len(path) * 2.0:.1f},{len(episode_frames)},{ep_perturbations},0,0,\n')
                    rec_log.flush()
                    all_frames.extend(episode_frames)
                    episode  += 1
                    chain_ep += 1

                    lidar.stop();  lidar = None
                    ego.destroy(); ego   = None
                    world.tick()

                print()   # blank line between chains

    except KeyboardInterrupt:
        print("\nRecording interrupted by user.")

    finally:
        if lidar is not None:
            lidar.stop()
        if ego is not None:
            ego.destroy()
        settings = world.get_settings()
        settings.synchronous_mode = False
        world.apply_settings(settings)
        rec_log.close()

    # --- Save ---
    if use_sparse:
        save_path = cfg.DEMO_PATH.replace('demonstrations.pkl',
                                          'demonstrations_3d.pkl')
    else:
        save_path = cfg.DEMO_PATH

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(all_frames, f)

    print(f"\nSaved {len(all_frames)} frames → {save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sparse', action='store_true',
                        help='Record sparse 3-D data for FastLiDARNet3D backbone')
    args = parser.parse_args()
    record(use_sparse=args.sparse)
