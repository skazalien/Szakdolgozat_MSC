"""
drive_3d.py
-----------
Deploy a trained FastLiDARNet3D (3-D sparse backbone) to drive the ego
vehicle in CARLA.  Identical to drive.py except:

  1. Sparse tensor preprocessing replaces BEV projection.
  2. FastLiDARNet3D replaces FastLiDARNet.
  3. epistemic_variance is imported from model_3d.

Everything else (Stanley overlay, fusion, control, logging) is unchanged.

Usage
-----
    python drive_3d.py [--model PATH] [--fusion none|uniform|evidential]
                       [--corridor INT] [--lane fwd|opp]
"""

import argparse
import math
import os
import random
import sys
import time

import torch
import numpy as np

try:
    import spconv.pytorch as spconv
except ImportError:
    raise ImportError("Install spconv: pip install spconv-cu118  (match your CUDA version)")

_carla_root = os.environ.get('CARLA_ROOT', r'C:\carla')
sys.path.insert(0, os.path.join(_carla_root, 'PythonAPI', 'carla'))

import carla

import config as cfg
from corridor_selector import get_corridor_spawn_points
from lidar_sensor      import LidarSensor
from preprocess_3d     import scan_to_sparse, SPATIAL_SHAPE
from model_3d          import FastLiDARNet3D, epistemic_variance
from fusion            import EvidentialFusion
from corridor_chains   import CHAINS as _CHAINS, EXCLUDED as _EXCLUDED


# ---------------------------------------------------------------------------
# Helpers (identical to drive.py)
# ---------------------------------------------------------------------------

def _speed_ms(vehicle):
    v = vehicle.get_velocity()
    return math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)


def _get_wheelbase(vehicle):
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


def _curvature_to_steer(curvature, wheelbase, max_steer_rad):
    steer_angle = math.atan(wheelbase * curvature)
    return float(np.clip(steer_angle / max_steer_rad, -1.0, 1.0))


def _throttle_brake(current_ms, target_ms):
    kp = cfg.THROTTLE_KP
    error = target_ms - current_ms
    if error > 0:
        return float(np.clip(kp * error, 0.0, 1.0)), 0.0
    else:
        return 0.0, float(np.clip(-kp * error, 0.0, 1.0))


def _geometric_curvature(carla_map, vehicle, lookahead_m, sample_dx=1.0):
    # Signed curvature [1/m] of the road centerline `lookahead_m` ahead of the
    # vehicle in the VEHICLE'S travel direction (positive = right turn, matching
    # the steer/model convention).  Returns NaN when the road runs out.
    #
    # Implementation: sample three waypoint POSITIONS along the vehicle's
    # forward direction and compute curvature from the 2D cross product of
    # consecutive segments.  Picking the right waypoint is the hard part: at
    # junction ends wp.next() returns multiple branches and at lane-direction
    # reversals wp.previous() is the "forward" one.  We therefore combine both
    # next() and previous() candidates and pick by POSITION DISPLACEMENT vs
    # the vehicle's motion vector — the candidate whose displacement is most
    # aligned (sign=+1) or most anti-aligned (sign=-1) with the motion vector.
    loc = vehicle.get_location()
    wp  = carla_map.get_waypoint(loc, project_to_road=True,
                                  lane_type=carla.LaneType.Driving)
    if wp is None:
        return float('nan')

    veh_yaw = math.radians(vehicle.get_transform().rotation.yaw)
    mx, my  = math.cos(veh_yaw), math.sin(veh_yaw)

    def _step(from_wp, dist, sign):
        cands = (from_wp.next(dist) or []) + (from_wp.previous(dist) or [])
        if not cands:
            return None
        p0 = from_wp.transform.location
        best, best_score = None, 0.0  # require strictly positive displacement
        for c in cands:
            dx = c.transform.location.x - p0.x
            dy = c.transform.location.y - p0.y
            score = sign * (mx * dx + my * dy)
            if score > best_score:
                best_score, best = score, c
        return best

    wp_c = _step(wp, lookahead_m, sign=+1)
    if wp_c is None:
        return float('nan')
    nxt_w = _step(wp_c, sample_dx, sign=+1)
    prv_w = _step(wp_c, sample_dx, sign=-1)
    if nxt_w is None or prv_w is None:
        return float('nan')

    # Cross-product curvature in CARLA's left-handed XY (yaw=0 → +X forward,
    # yaw=90 → +Y).  For a path turning from +X toward +Y (right turn from the
    # driver's POV, yaw increasing), cross(a, b) = a.x*b.y - a.y*b.x is POSITIVE,
    # matching the steer/model convention (positive curvature = right turn).
    p_prv = prv_w.transform.location
    p_c   = wp_c.transform.location
    p_nxt = nxt_w.transform.location
    ax = p_c.x   - p_prv.x
    ay = p_c.y   - p_prv.y
    bx = p_nxt.x - p_c.x
    by = p_nxt.y - p_c.y
    la = math.hypot(ax, ay)
    lb = math.hypot(bx, by)
    if la < 1e-3 or lb < 1e-3:
        return float('nan')
    sin_dyaw = (ax * by - ay * bx) / (la * lb)
    sin_dyaw = max(-1.0, min(1.0, sin_dyaw))
    dyaw = math.asin(sin_dyaw)
    return dyaw / ((la + lb) / 2.0)


def _lateral_offset(vehicle, carla_map):
    loc = vehicle.get_location()
    wp  = carla_map.get_waypoint(loc, project_to_road=True,
                                  lane_type=carla.LaneType.Driving)
    if wp is None:
        return float('nan'), 0.0, None
    dx = loc.x - wp.transform.location.x
    dy = loc.y - wp.transform.location.y
    yaw_rad  = math.radians(wp.transform.rotation.yaw)
    right_x  = -math.sin(yaw_rad)
    right_y  =  math.cos(yaw_rad)
    lat_off  = dx * right_x + dy * right_y
    veh_yaw  = math.radians(vehicle.get_transform().rotation.yaw)
    heading_err = (veh_yaw - yaw_rad + math.pi) % (2 * math.pi) - math.pi
    return lat_off, heading_err, wp


def _stanley_steer_correction(lat_off, heading_err_rad, speed_ms, max_steer_rad):
    # Hard gate: K_STANLEY == 0 disables BOTH the crosstrack term AND the
    # heading-error term, so the run is genuinely free of HD-map assistance
    # (heading_err_rad comes from carla_map.get_waypoint, which is GT pose).
    if cfg.K_STANLEY == 0.0 or math.isnan(lat_off):
        return 0.0
    crosstrack     = math.atan2(cfg.K_STANLEY * lat_off,
                                max(speed_ms, cfg.K_STANLEY_SOFT))
    correction_rad = -(heading_err_rad + crosstrack)
    return float(np.clip(correction_rad / max_steer_rad, -1.0, 1.0))


def _road_info(vehicle, carla_map):
    wp = carla_map.get_waypoint(vehicle.get_location(), project_to_road=True,
                                 lane_type=carla.LaneType.Driving)
    if wp is None:
        return -1, 0, False
    return wp.road_id, wp.lane_id, wp.is_junction


def _mean_uncertainty(preds):
    """Mean epistemic STD across K heads — consistent with train_3d.py's
    `head_uncert = ep_var.sqrt().mean()` (std, not variance)."""
    vals = []
    for p in preds:
        nu    = p[0, 1]
        alpha = p[0, 2]
        beta  = p[0, 3]
        vals.append(epistemic_variance(nu, alpha, beta).item())
    return float(np.mean(np.sqrt(vals)))


def _head_disagreement(preds):
    """Std of gamma across K lookahead heads — rises when heads disagree."""
    gammas = [p[0, 0].item() for p in preds]
    mean_g = sum(gammas) / len(gammas)
    var_g  = sum((g - mean_g) ** 2 for g in gammas) / len(gammas)
    return float(var_g ** 0.5)


# ---------------------------------------------------------------------------
# Drive loop
# ---------------------------------------------------------------------------

def drive(model_path:        str   = None,
          fusion_method:     str   = cfg.FUSION_METHOD,
          corridor_id:       int   = None,
          lane:              str   = 'fwd',
          map_name:          str   = None,
          spawn_index:       int   = None,
          blackout:          bool  = False,
          blackout_period:   float = 30.0,
          blackout_duration: float = 5.0) -> None:

    if model_path is None:
        model_path = os.path.join(cfg.CHECKPOINT_DIR, 'fast_lidarnet_3d_best.pt')

    if map_name is not None and map_name != cfg.MAP:
        if map_name not in cfg.XODR_PATHS:
            raise ValueError(f"Unknown map '{map_name}'. Known: {list(cfg.XODR_PATHS)}")
        cfg.MAP                   = map_name
        cfg.XODR_PATH             = cfg.XODR_PATHS[map_name]
        cfg.CORRIDOR_CHAINS       = _CHAINS.get(map_name, [])
        cfg.EXCLUDED_CORRIDOR_IDS = _EXCLUDED.get(map_name, [])

    # --- Load 3-D sparse model ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = FastLiDARNet3D(k_lookahead=cfg.K_LOOKAHEAD).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device,
                                     weights_only=True))
    model.eval()
    print(f"Model  : {model_path}  [{device}]  (3-D sparse backbone)")
    print(f"Fusion : {fusion_method}")
    if blackout:
        print(f"Blackout: ON — {blackout_duration:.1f}s blackout every "
              f"{blackout_period:.1f}s (synthetic LiDAR OOD)")
    else:
        print(f"Blackout: OFF")

    fusion = EvidentialFusion(method=fusion_method)

    # --- Connect to CARLA (identical to drive.py) ---
    client = carla.Client(cfg.HOST, cfg.PORT)
    client.set_timeout(cfg.TIMEOUT)
    world  = client.get_world()

    if world.get_map().name.split('/')[-1] != cfg.MAP:
        print(f"Loading map {cfg.MAP} ...")
        world = client.load_world(cfg.MAP)
        time.sleep(2.0)
        world = client.get_world()

    carla_map = world.get_map()

    settings = world.get_settings()
    settings.synchronous_mode    = True
    settings.fixed_delta_seconds = cfg.DELTA_SECONDS
    settings.no_rendering_mode   = False
    world.apply_settings(settings)

    corridor_spawns = get_corridor_spawn_points(
        carla_map,
        xodr_path    = cfg.XODR_PATH,
        excluded_ids = cfg.EXCLUDED_CORRIDOR_IDS,
    )
    if not corridor_spawns:
        raise RuntimeError("No corridor spawn points found.")

    spawns_by_corridor = {}
    for entry in corridor_spawns:
        spawns_by_corridor.setdefault(entry[1], []).append(entry)

    available = list(spawns_by_corridor.keys())

    if corridor_id is not None:
        if corridor_id not in spawns_by_corridor:
            raise ValueError(f"Corridor {corridor_id} not found. Available: {sorted(available)}")
        chosen_corr = corridor_id
        print(f"Corridor : C{chosen_corr} (user-specified)")
    else:
        chosen_corr = random.choice(available)
        print(f"Corridor : C{chosen_corr} (random)")

    # Within-corridor spawn-point selection. Default (spawn_index=None) is
    # random across all spawn points along the corridor (legacy behavior).
    # An explicit integer picks deterministically by index — supports negative
    # indexing (e.g. -1 for the last spawn point). Useful for reproducible
    # triad/blackout comparisons where all three modes must start at the same
    # exact pose.
    corridor_spawns_list = spawns_by_corridor[chosen_corr]
    n_spawns             = len(corridor_spawns_list)

    if spawn_index is None:
        chosen_spawn = random.choice(corridor_spawns_list)
        print(f"Spawn  : random within corridor ({n_spawns} candidates)")
    else:
        if not (-n_spawns <= spawn_index < n_spawns):
            raise ValueError(
                f"spawn_index {spawn_index} out of range for corridor C{chosen_corr} "
                f"({n_spawns} spawn points; valid: 0..{n_spawns-1} or -{n_spawns}..-1)")
        chosen_spawn = corridor_spawns_list[spawn_index]
        normalized   = spawn_index if spawn_index >= 0 else spawn_index + n_spawns
        print(f"Spawn  : index {spawn_index} (normalized {normalized}/{n_spawns}, deterministic)")

    spawn_tf, chosen_corr, road_len, corr_kind, corr_roads = chosen_spawn
    corr_id = chosen_corr

    # --- Lane selection: fwd (default) or opp (opposing lane via get_left_lane) ---
    if lane == 'opp':
        wp_base = carla_map.get_waypoint(
            spawn_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving
        )
        opp_wp = wp_base.get_left_lane() if wp_base is not None else None
        if (opp_wp is not None
                and opp_wp.lane_type == carla.LaneType.Driving
                and opp_wp.lane_id > 0
                and str(opp_wp.road_id) in {str(r) for r in corr_roads}):
            spawn_tf = carla.Transform(
                carla.Location(x=opp_wp.transform.location.x,
                               y=opp_wp.transform.location.y,
                               z=spawn_tf.location.z + 0.1),
                opp_wp.transform.rotation,
            )
            print(f"Lane     : opp (user-specified)")
        else:
            print(f"Lane     : opp requested but no opposing lane found — falling back to fwd")

    # Snap spawn to the correct lane side and advance 10 m into the road.
    wp_snap    = carla_map.get_waypoint(
        spawn_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving
    )
    want_right = (lane == 'fwd')
    if wp_snap is not None:
        wrong_side = (want_right and wp_snap.lane_id >= 0) or \
                     (not want_right and wp_snap.lane_id <= 0)
        if wrong_side:
            corrected = wp_snap.get_right_lane() if want_right else wp_snap.get_left_lane()
            wp_snap = (corrected
                       if corrected is not None
                       and corrected.lane_type == carla.LaneType.Driving
                       and ((want_right and corrected.lane_id < 0)
                            or (not want_right and corrected.lane_id > 0))
                       else None)

    if wp_snap is not None:
        advanced    = wp_snap
        dist_walked = 0.0
        while dist_walked < 10.0:
            nexts = advanced.next(1.0)
            if not nexts:
                break
            nxt = nexts[0]
            if nxt.road_id != wp_snap.road_id or nxt.is_junction:
                break
            advanced    = nxt
            dist_walked += 1.0
        wp_snap  = advanced
        spawn_tf = carla.Transform(
            carla.Location(x=wp_snap.transform.location.x,
                           y=wp_snap.transform.location.y,
                           z=spawn_tf.location.z + 0.1),
            wp_snap.transform.rotation,
        )

    print(f"Spawn  : C{corr_id} ({corr_kind})  length={road_len:.0f} m  "
          f"lane={lane}  yaw={spawn_tf.rotation.yaw:.1f}°")

    bp = world.get_blueprint_library().find('vehicle.tesla.model3')
    bp.set_attribute('role_name', 'hero')
    ego = world.try_spawn_actor(bp, spawn_tf)
    if ego is None:
        raise RuntimeError("Could not spawn ego vehicle.")

    world.tick()

    # --- Smoothed spectator camera (follows ego) ---
    _CAM_ALPHA    = 0.08
    _CAM_BACK_M   = 10.0    # metres behind vehicle
    _CAM_HEIGHT_M = 6.0     # metres above vehicle
    _CAM_PITCH    = -15.0   # degrees

    _t0      = ego.get_transform()
    _y0      = math.radians(_t0.rotation.yaw)
    _cam_x   = _t0.location.x - _CAM_BACK_M * math.cos(_y0)
    _cam_y   = _t0.location.y - _CAM_BACK_M * math.sin(_y0)
    _cam_z   = _t0.location.z + _CAM_HEIGHT_M
    _cam_yaw = _t0.rotation.yaw

    def _update_spectator():
        nonlocal _cam_x, _cam_y, _cam_z, _cam_yaw
        t   = ego.get_transform()
        yaw = math.radians(t.rotation.yaw)

        tgt_x = t.location.x - _CAM_BACK_M * math.cos(yaw)
        tgt_y = t.location.y - _CAM_BACK_M * math.sin(yaw)
        tgt_z = t.location.z + _CAM_HEIGHT_M

        _cam_x += _CAM_ALPHA * (tgt_x - _cam_x)
        _cam_y += _CAM_ALPHA * (tgt_y - _cam_y)
        _cam_z += _CAM_ALPHA * (tgt_z - _cam_z)

        diff = ((t.rotation.yaw - _cam_yaw) + 180.0) % 360.0 - 180.0
        _cam_yaw += _CAM_ALPHA * diff

        world.get_spectator().set_transform(
            carla.Transform(
                carla.Location(x=_cam_x, y=_cam_y, z=_cam_z),
                carla.Rotation(pitch=_CAM_PITCH, yaw=_cam_yaw),
            )
        )

    _update_spectator()

    lidar = LidarSensor(world, ego)
    lidar.start()
    world.tick()

    wheelbase        = _get_wheelbase(ego)
    phys             = ego.get_physics_control()
    max_steer_rad    = math.radians(phys.wheels[0].max_steer_angle)
    target_ms_normal = cfg.TARGET_SPEED_KMH / 3.6

    print(f"Wheelbase    : {wheelbase:.2f} m")
    print(f"Max steer    : {math.degrees(max_steer_rad):.1f}°")
    print(f"Target speed : {cfg.TARGET_SPEED_KMH:.0f} km/h")

    log_subdir = os.path.join(cfg.LOG_DIR, cfg.MAP, fusion_method)
    os.makedirs(log_subdir, exist_ok=True)
    _idx = 0
    while True:
        log_path = os.path.join(log_subdir, f'log_{_idx:02d}.csv')
        if not os.path.exists(log_path):
            break
        _idx += 1
    log_file  = open(log_path, 'w', encoding='utf-8')
    log_file.write("dist_m,speed_kmh,mdl_curv,geom_curv,k_stanley,stanley_corr,"
                   "steer_model,steer,stanley_share,"
                   "throttle,brake,lat_off_m,uncert,disagreement,road_id,is_junction,n_pts,"
                   "blackout,x,y,z\n")
    print(f"Log    : {log_path}\n")

    odometry_dist = 0.0
    prev_location = ego.get_location()
    fusion.reset()
    tick = 0

    try:
        while True:
            world.tick()
            tick += 1

            _update_spectator()

            cur_loc        = ego.get_location()
            step           = cur_loc.distance(prev_location)
            odometry_dist += step
            prev_location  = cur_loc

            # ----------------------------------------------------------------
            # LiDAR → sparse tensor  (replaces scan_to_bev + unsqueeze)
            # ----------------------------------------------------------------
            scan  = lidar.get_scan()

            # Synthetic LiDAR blackout: zero out the scan in periodic windows
            # to probe whether epistemic uncertainty spikes on input-OOD
            # (paper Fig. 4: "with sensor failures, 50 m" demo).
            blackout_active = False
            if blackout:
                t_sec   = tick * cfg.DELTA_SECONDS
                phase_s = t_sec % blackout_period
                blackout_active = phase_s < blackout_duration
                if blackout_active:
                    scan = None

            n_pts = scan.shape[0] if scan is not None else 0

            feats, coords = scan_to_sparse(scan)          # numpy
            feats_t  = torch.from_numpy(feats).to(device)
            coords_t = torch.from_numpy(coords).to(device).int()

            # Prepend batch index 0 for single-sample inference
            batch_idx = torch.zeros(
                (coords_t.shape[0], 1), dtype=torch.int32, device=device)
            coords_4d = torch.cat([batch_idx, coords_t], dim=1)  # (M, 4)

            sparse_input = spconv.SparseConvTensor(
                feats_t, coords_4d, SPATIAL_SHAPE, batch_size=1)

            # ----------------------------------------------------------------
            # Inference + fusion (unchanged)
            # ----------------------------------------------------------------
            with torch.no_grad():
                preds = model(sparse_input)

            fusion.update(odometry_dist, preds)
            # Steer for "where I'll be in DRIVE_LOOKAHEAD_M metres", not
            # "where I am now" — compensates for physical response lag.
            curvature_model = fusion.query(odometry_dist + cfg.DRIVE_LOOKAHEAD_M)
            curvature_model *= cfg.CURVATURE_GAIN
            curvature_geom  = _geometric_curvature(carla_map, ego, cfg.DRIVE_LOOKAHEAD_M)
            uncert          = _mean_uncertainty(preds)
            disagreement    = _head_disagreement(preds)

            speed_ms                = _speed_ms(ego)
            lat_off, heading_err, _ = _lateral_offset(ego, carla_map)
            if not math.isnan(lat_off) and abs(lat_off) > cfg.LAT_DEADBAND_M:
                stanley_corr = _stanley_steer_correction(
                    lat_off, heading_err, speed_ms, max_steer_rad)
            else:
                stanley_corr = 0.0

            target_ms = target_ms_normal  # constant target — disagreement-based slowdown removed (label/deploy dynamics must match)

            steer_model     = _curvature_to_steer(curvature_model, wheelbase, max_steer_rad)
            steer           = float(np.clip(steer_model + stanley_corr, -1.0, 1.0))
            # Share of |stanley_corr| in the pre-clip command magnitude:
            # 0.0 → model dominates, 1.0 → Stanley dominates the steer decision.
            stanley_share   = abs(stanley_corr) / (abs(steer_model) + abs(stanley_corr) + 1e-9)
            throttle, brake = _throttle_brake(speed_ms, target_ms)

            ego.apply_control(carla.VehicleControl(
                throttle=float(throttle),
                steer=float(steer),
                brake=float(brake),
            ))

            speed_kmh = speed_ms * 3.6
            r_id, l_id, is_junc = _road_info(ego, carla_map)

            lat_off_val = lat_off if not math.isnan(lat_off) else float('nan')
            _loc = cur_loc
            csv_row = (f"{odometry_dist:.3f},{speed_kmh:.3f},"
                       f"{curvature_model:.6f},{curvature_geom:.6f},"
                       f"{cfg.K_STANLEY:.6f},{stanley_corr:.6f},"
                       f"{steer_model:.6f},{steer:.6f},{stanley_share:.6f},"
                       f"{throttle:.6f},{brake:.6f},"
                       f"{lat_off_val:.6f},{uncert:.6f},{disagreement:.6f},"
                       f"{r_id},{int(is_junc)},{n_pts},"
                       f"{int(blackout_active)},"
                       f"{_loc.x:.3f},{_loc.y:.3f},{_loc.z:.3f}")

            bk_tag      = ' [BLACKOUT]' if blackout_active else ''
            console_row = (f"{odometry_dist:8.1f}m  {speed_kmh:5.1f}km/h  "
                           f"mdl={curvature_model:+7.4f}  geom={curvature_geom:+7.4f}  "
                           f"corr={stanley_corr:+7.4f}  share={stanley_share:4.2f}  "
                           f"steer={steer:+6.3f}  lat={lat_off_val:+6.3f}m  "
                           f"unc={uncert:.4f}  dis={disagreement:.4f}  pts={n_pts}"
                           f"{bk_tag}")

            if tick % 20 == 0:
                print(f"\r{console_row}", flush=True)
            else:
                print(f"\r{console_row}", end='', flush=True)

            log_file.write(csv_row + '\n')

    except KeyboardInterrupt:
        print(f"\n\nStopped.  Total distance: {odometry_dist:.1f} m")

    finally:
        log_file.close()
        lidar.stop()
        ego.destroy()
        settings = world.get_settings()
        settings.synchronous_mode = False
        world.apply_settings(settings)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',    default=None)
    parser.add_argument('--fusion',   default=cfg.FUSION_METHOD,
                        choices=['none', 'uniform', 'evidential'])
    parser.add_argument('--corridor', type=int, default=None)
    parser.add_argument('--lane',     default='fwd', choices=['fwd', 'opp'])
    parser.add_argument('--spawn-index', type=int, default=None,
                        help='Within-corridor spawn-point index (deterministic). '
                             '0 = first, -1 = last. Default: random across the '
                             'corridor (legacy). Use a fixed index for reproducible '
                             'triad/blackout comparisons.')
    parser.add_argument('--map',      default=None, choices=list(cfg.XODR_PATHS),
                        help=f'Override cfg.MAP (default: {cfg.MAP}).')
    parser.add_argument('--blackout', action='store_true',
                        help='Periodically zero the LiDAR scan to probe OOD uncertainty.')
    parser.add_argument('--blackout-period',   type=float, default=30.0,
                        help='Seconds between blackout windows (default 30).')
    parser.add_argument('--blackout-duration', type=float, default=5.0,
                        help='Length of each blackout window in seconds (default 5).')
    args = parser.parse_args()
    drive(model_path=args.model, fusion_method=args.fusion,
          corridor_id=args.corridor, lane=args.lane,
          map_name=args.map,
          spawn_index=args.spawn_index,
          blackout=args.blackout,
          blackout_period=args.blackout_period,
          blackout_duration=args.blackout_duration)
