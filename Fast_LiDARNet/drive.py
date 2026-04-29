"""
drive.py
--------
Deploy a trained Fast-LiDARNet model to drive the ego vehicle in CARLA
along straight road segments using LiDAR + Hybrid Evidential Fusion.

Control conversion
------------------
    curvature  →  steering_angle = atan(wheelbase * curvature)
    normalised steer = steering_angle / max_steer_angle_rad

Throttle is managed by a simple proportional speed controller
targeting TARGET_SPEED_KMH.

Usage
-----
    python drive.py [--model PATH] [--fusion none|uniform|evidential]
"""

import argparse
import math
import os
import random
import sys
import time

import torch
import numpy as np

_carla_root = os.environ.get('CARLA_ROOT', r'C:\carla')
sys.path.insert(0, os.path.join(_carla_root, 'PythonAPI', 'carla'))

import carla

import config as cfg
from corridor_selector import get_corridor_spawn_points
from lidar_sensor import LidarSensor
from preprocess import scan_to_bev
from model import FastLiDARNet, epistemic_variance
from fusion import EvidentialFusion


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _speed_ms(vehicle: carla.Vehicle) -> float:
    v = vehicle.get_velocity()
    return math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)


def _get_wheelbase(vehicle: carla.Vehicle) -> float:
    """
    Read wheelbase from vehicle physics.
    CARLA wheel positions are in cm relative to vehicle centre.
    Front axle = highest X, rear axle = lowest X.
    """
    try:
        wheels  = vehicle.get_physics_control().wheels
        # positions are carla.Vector3D in centimetres
        front_x = max(w.position.x for w in wheels)
        rear_x  = min(w.position.x for w in wheels)
        wb_cm   = abs(front_x - rear_x)
        wb_m    = wb_cm / 100.0
        # Sanity check: realistic car wheelbase is 2–4 m
        if 2.0 <= wb_m <= 4.5:
            return wb_m
    except Exception:
        pass
    return 2.87   # Tesla Model 3 fallback


def _curvature_to_steer(curvature: float,
                         wheelbase: float,
                         max_steer_rad: float) -> float:
    steer_angle = math.atan(wheelbase * curvature)
    return float(np.clip(steer_angle / max_steer_rad, -1.0, 1.0))


def _throttle_brake(current_ms: float,
                     target_ms: float,
                     kp: float = 0.5) -> tuple:
    error = target_ms - current_ms
    if error > 0:
        return float(np.clip(kp * error, 0.0, 1.0)), 0.0
    else:
        return 0.0, float(np.clip(-kp * error, 0.0, 1.0))


def _lateral_offset(vehicle: carla.Vehicle, carla_map: carla.Map):
    """
    Return (lat_off, heading_err_rad, wp) where:
      lat_off        — signed lateral distance from lane centre (m); + = right
      heading_err_rad — vehicle yaw minus road yaw, normalised to (−π, π]
      wp             — nearest driving waypoint (or None)
    """
    loc = vehicle.get_location()
    wp  = carla_map.get_waypoint(loc, project_to_road=True,
                                  lane_type=carla.LaneType.Driving)
    if wp is None:
        return float('nan'), 0.0, None

    dx = loc.x - wp.transform.location.x
    dy = loc.y - wp.transform.location.y
    yaw_rad = math.radians(wp.transform.rotation.yaw)

    # Lateral offset: project onto road's right vector.
    # In CARLA/UE4 (left-handed, clockwise yaw, Y = South when X = East):
    #   right = (-sin θ, cos θ)  so that + = right of the vehicle's forward direction.
    right_x = -math.sin(yaw_rad)
    right_y =  math.cos(yaw_rad)
    lat_off  = dx * right_x + dy * right_y

    # Heading error: vehicle yaw minus road yaw, wrapped to (−π, π]
    veh_yaw_rad  = math.radians(vehicle.get_transform().rotation.yaw)
    heading_err  = veh_yaw_rad - yaw_rad
    heading_err  = (heading_err + math.pi) % (2 * math.pi) - math.pi

    return lat_off, heading_err, wp


def _stanley_steer_correction(lat_off: float,
                               heading_err_rad: float,
                               speed_ms: float,
                               max_steer_rad: float) -> float:
    """
    Stanley controller correction in normalised steer units (−1..1).

    δ = -(ψ_e + atan(K * e / max(v, K_soft)))

    where ψ_e = heading error, e = crosstrack error (lat_off), v = speed.
    The heading term damps oscillation: once the vehicle is pointing back
    toward centre the correction naturally reduces without overshoot.
    """
    if math.isnan(lat_off):
        return 0.0
    crosstrack = math.atan2(cfg.K_STANLEY * lat_off,
                            max(speed_ms, cfg.K_STANLEY_SOFT))
    correction_rad = -(heading_err_rad + crosstrack)
    return float(np.clip(correction_rad / max_steer_rad, -1.0, 1.0))


def _road_info(vehicle: carla.Vehicle, carla_map: carla.Map) -> tuple:
    """Return (road_id, lane_id, is_junction)."""
    wp = carla_map.get_waypoint(vehicle.get_location(), project_to_road=True,
                                 lane_type=carla.LaneType.Driving)
    if wp is None:
        return -1, 0, False
    return wp.road_id, wp.lane_id, wp.is_junction


def _mean_uncertainty(preds: list) -> float:
    """Average epistemic uncertainty across all K heads."""
    vals = []
    for p in preds:
        nu    = p[0, 1]
        alpha = p[0, 2]
        beta  = p[0, 3]
        vals.append(epistemic_variance(nu, alpha, beta).item())
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# Drive loop
# ---------------------------------------------------------------------------

def drive(model_path: str    = cfg.MODEL_PATH,
          fusion_method: str = cfg.FUSION_METHOD,
          corridor_id: int   = None,
          lane: str          = 'fwd') -> None:
    """
    lane : 'fwd' — forward lane (default, same as training)
           'opp' — opposing lane via get_left_lane()
    corridor_id : None = random selection; int = pin to that corridor ID.
    """

    # --- Load model ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = FastLiDARNet(k_lookahead=cfg.K_LOOKAHEAD).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device,
                                     weights_only=True))
    model.eval()
    print(f"Model  : {model_path}  [{device}]")
    print(f"Fusion : {fusion_method}")

    fusion = EvidentialFusion(method=fusion_method)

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

    settings = world.get_settings()
    settings.synchronous_mode    = True
    settings.fixed_delta_seconds = cfg.DELTA_SECONDS
    settings.no_rendering_mode   = False
    world.apply_settings(settings)

    corridor_spawns = get_corridor_spawn_points(carla_map)
    if not corridor_spawns:
        raise RuntimeError("No corridor spawn points found.")

    # Build per-corridor spawn lists
    spawns_by_corridor = {}
    for entry in corridor_spawns:
        spawns_by_corridor.setdefault(entry[1], []).append(entry)

    available = list(spawns_by_corridor.keys())

    # --- Corridor selection ---
    if corridor_id is not None:
        if corridor_id not in spawns_by_corridor:
            raise ValueError(
                f"Corridor {corridor_id} not found. Available: {sorted(available)}"
            )
        chosen_corr = corridor_id
        print(f"Corridor : C{chosen_corr} (user-specified)")
    else:
        chosen_corr = random.choice(available)
        print(f"Corridor : C{chosen_corr} (random from {sorted(available)})")

    spawn_tf, chosen_corr, road_len, corr_kind, corr_roads = \
        random.choice(spawns_by_corridor[chosen_corr])
    corr_id = chosen_corr

    # --- Lane selection: fwd (default) or opp (opposing lane via get_left_lane) ---
    if lane == 'opp':
        wp_base = carla_map.get_waypoint(
            spawn_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving
        )
        opp_wp = wp_base.get_left_lane() if wp_base is not None else None
        if (opp_wp is not None
                and opp_wp.lane_type == carla.LaneType.Driving
                and opp_wp.lane_id > 0          # must be <left> in XODR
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

    # Snap spawn to the correct lane side.
    # FWD → right-side lane (lane_id < 0, <right> in XODR).
    # OPP → left-side lane  (lane_id > 0, <left>  in XODR).
    # get_waypoint() alone can snap to either side, so we enforce the sign.
    wp_snap   = carla_map.get_waypoint(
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
        # Advance 10 m into the road so we're clear of any junction boundary
        # at the spawn end.  Walk forward along same road until 10 m consumed.
        advanced = wp_snap
        dist_walked = 0.0
        while dist_walked < 10.0:
            nexts = advanced.next(1.0)
            if not nexts:
                break
            nxt = nexts[0]
            if nxt.road_id != wp_snap.road_id or nxt.is_junction:
                break
            advanced = nxt
            dist_walked += 1.0
        wp_snap = advanced

        spawn_tf = carla.Transform(
            carla.Location(x=wp_snap.transform.location.x,
                           y=wp_snap.transform.location.y,
                           z=spawn_tf.location.z + 0.1),
            wp_snap.transform.rotation,
        )
    print(f"Spawn  : C{corr_id} ({corr_kind})  length={road_len:.0f} m  "
          f"lane={lane}  yaw={spawn_tf.rotation.yaw:.1f}°")

    # --- Spawn ego ---
    bp = world.get_blueprint_library().find('vehicle.tesla.model3')
    bp.set_attribute('role_name', 'hero')
    ego = world.try_spawn_actor(bp, spawn_tf)
    if ego is None:
        raise RuntimeError("Could not spawn ego vehicle — try a different spawn index.")

    world.tick()

    # Smooth chase-cam: exponential low-pass filter on position and yaw.
    # ALPHA controls lag: 0 = frozen, 1 = instant snap.  0.08 ≈ ~0.4 s lag at 20 Hz.
    _CAM_ALPHA    = 0.08
    _CAM_BACK_M   = 10.0   # metres behind vehicle
    _CAM_HEIGHT_M = 6.0    # metres above vehicle
    _CAM_PITCH    = -15.0  # degrees

    # Bootstrap from the vehicle's initial transform
    _t0  = ego.get_transform()
    _y0  = math.radians(_t0.rotation.yaw)
    _cam_x   = _t0.location.x - _CAM_BACK_M * math.cos(_y0)
    _cam_y   = _t0.location.y - _CAM_BACK_M * math.sin(_y0)
    _cam_z   = _t0.location.z + _CAM_HEIGHT_M
    _cam_yaw = _t0.rotation.yaw   # degrees

    def _update_spectator():
        nonlocal _cam_x, _cam_y, _cam_z, _cam_yaw
        t   = ego.get_transform()
        yaw = math.radians(t.rotation.yaw)

        # Target camera position
        tgt_x = t.location.x - _CAM_BACK_M * math.cos(yaw)
        tgt_y = t.location.y - _CAM_BACK_M * math.sin(yaw)
        tgt_z = t.location.z + _CAM_HEIGHT_M

        # Smooth position (lerp)
        _cam_x += _CAM_ALPHA * (tgt_x - _cam_x)
        _cam_y += _CAM_ALPHA * (tgt_y - _cam_y)
        _cam_z += _CAM_ALPHA * (tgt_z - _cam_z)

        # Smooth yaw — wrap-aware shortest-path interpolation
        diff = ((t.rotation.yaw - _cam_yaw) + 180.0) % 360.0 - 180.0
        _cam_yaw += _CAM_ALPHA * diff

        world.get_spectator().set_transform(
            carla.Transform(
                carla.Location(x=_cam_x, y=_cam_y, z=_cam_z),
                carla.Rotation(pitch=_CAM_PITCH, yaw=_cam_yaw),
            )
        )

    _update_spectator()

    # --- Attach LiDAR ---
    lidar = LidarSensor(world, ego)
    lidar.start()
    world.tick()

    # --- Vehicle parameters ---
    wheelbase     = _get_wheelbase(ego)
    phys          = ego.get_physics_control()
    max_steer_rad = math.radians(phys.wheels[0].max_steer_angle)
    target_ms = cfg.TARGET_SPEED_KMH / 3.6

    print(f"Wheelbase    : {wheelbase:.2f} m")
    print(f"Max steer    : {math.degrees(max_steer_rad):.1f}°")
    print(f"Target speed : {cfg.TARGET_SPEED_KMH:.0f} km/h  ({target_ms:.2f} m/s)")

    # --- Log file ---
    os.makedirs(cfg.LOG_DIR, exist_ok=True)
    # Auto-number: drive_log_00.csv, drive_log_01.csv, ...
    import glob as _glob
    existing  = _glob.glob(os.path.join(cfg.LOG_DIR, 'drive_log_*.csv'))
    log_index = len(existing)
    log_path  = os.path.join(cfg.LOG_DIR, f'drive_log_{log_index:02d}.csv')
    log_file  = open(log_path, 'w', encoding='utf-8')

    header = ("dist_m,speed_kmh,mdl_curv,stanley_corr,steer,"
              "throttle,brake,lat_off_m,heading_err,uncert,road_id,is_junction,n_pts\n")
    log_file.write(header)
    print(f"Log    : {log_path}\n")

    print(f"{'Dist':>8}  {'Speed':>7}  {'mdl_curv':>9}  {'corr':>8}  "
          f"{'steer':>7}  {'thr':>6}  {'brk':>5}  "
          f"{'lat_off':>8}  {'uncert':>7}  {'road':>5}  {'J':>1}  {'pts':>6}")
    print("-" * 100)

    odometry_dist = 0.0
    prev_location = ego.get_location()
    fusion.reset()
    tick          = 0

    try:
        while True:
            world.tick()
            tick += 1

            # --- Odometry ---
            cur_loc        = ego.get_location()
            step           = cur_loc.distance(prev_location)
            odometry_dist += step
            prev_location  = cur_loc

            # --- LiDAR → BEV ---
            scan  = lidar.get_scan()
            n_pts = scan.shape[0] if scan is not None else 0
            bev_np = scan_to_bev(scan)
            bev_t  = torch.from_numpy(bev_np).unsqueeze(0).to(device)

            # --- Inference ---
            with torch.no_grad():
                preds = model(bev_t)

            # --- Fusion ---
            fusion.update(odometry_dist, preds)
            curvature_model = fusion.query(odometry_dist)
            uncert          = _mean_uncertainty(preds)

            # --- Stanley lane-keeping overlay ---
            speed_ms                    = _speed_ms(ego)
            lat_off, heading_err, _     = _lateral_offset(ego, carla_map)
            if not math.isnan(lat_off) and abs(lat_off) > cfg.LAT_DEADBAND_M:
                stanley_corr = _stanley_steer_correction(
                    lat_off, heading_err, speed_ms, max_steer_rad)
            else:
                stanley_corr = 0.0

            # --- Control ---
            steer           = _curvature_to_steer(curvature_model, wheelbase, max_steer_rad)
            steer           = float(np.clip(steer + stanley_corr, -1.0, 1.0))
            throttle, brake = _throttle_brake(speed_ms, target_ms)

            ego.apply_control(carla.VehicleControl(
                throttle=float(throttle),
                steer=float(steer),
                brake=float(brake),
            ))

            # --- Diagnostics ---
            speed_kmh = speed_ms * 3.6
            r_id, l_id, is_junc = _road_info(ego, carla_map)
            junc_flag = 'J' if is_junc else ' '

            row = (f"{odometry_dist:8.1f}  {speed_kmh:6.1f}k  "
                   f"mdl={curvature_model:+7.4f}  corr={stanley_corr:+7.4f}  "
                   f"steer={steer:+6.3f}  "
                   f"{throttle:6.3f}  {brake:5.3f}  "
                   f"lat={lat_off:+7.3f}  hed={heading_err:+6.3f}  "
                   f"unc={uncert:6.4f}  "
                   f"rd={r_id}  {junc_flag}  pts={n_pts}")

            # Console: overwrite same line each tick, newline every 20
            if tick % 20 == 0:
                print(f"\r{row}", flush=True)
            else:
                print(f"\r{row}", end='', flush=True)

            # Log file: every tick
            lat_str = f"{lat_off:+.4f}" if not math.isnan(lat_off) else ""
            is_junc_int = 1 if is_junc else 0
            log_file.write(
                f"{odometry_dist:.2f},{speed_kmh:.2f},"
                f"{curvature_model:+.5f},{stanley_corr:+.5f},{steer:+.4f},"
                f"{throttle:.4f},{brake:.4f},{lat_str},{heading_err:+.4f},"
                f"{uncert:.5f},{r_id},{is_junc_int},{n_pts}\n"
            )

            # Console-only warnings (CSV stays clean — grep/filter post-hoc)
            if not math.isnan(lat_off) and abs(lat_off) > 1.5:
                print(f"\n  ⚠  lat={lat_off:+.2f} m  road={r_id}  dist={odometry_dist:.0f} m")
            if is_junc:
                print(f"\n  ⚠  JUNCTION entered  road={r_id}  dist={odometry_dist:.0f} m")

            # Smooth chase-cam — run every tick for continuous interpolation
            _update_spectator()

    except KeyboardInterrupt:
        print("\n\nStopped by user.")
        print(f"  Total distance : {odometry_dist:.1f} m")

    finally:
        log_file.close()
        print(f"  Log saved → {log_path}")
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
    parser.add_argument('--model',    default=cfg.MODEL_PATH,
                        help='Path to trained model weights (.pt)')
    parser.add_argument('--fusion',   default=cfg.FUSION_METHOD,
                        choices=['none', 'uniform', 'evidential'],
                        help='Fusion method')
    parser.add_argument('--corridor', type=int, default=None,
                        help='Pin to a specific corridor ID (default: random)')
    parser.add_argument('--lane',     default='fwd', choices=['fwd', 'opp'],
                        help='fwd = forward lane (default);  opp = opposing lane')
    args = parser.parse_args()
    drive(model_path=args.model, fusion_method=args.fusion,
          corridor_id=args.corridor, lane=args.lane)
