"""
visualize_roads.py
------------------
Draws all non-junction road segments in the CARLA world using debug geometry,
colour-coded by geometry type and length threshold.

Colour key
----------
    GREEN   — straight (line-only), length >= MIN_STRAIGHT_LENGTH_M  [straight training roads]
    BLUE    — curved (arc/spiral/etc), length >= MIN_ROAD_LENGTH_M   [curved training roads]
    CYAN    — straight (line-only), length <  MIN_STRAIGHT_LENGTH_M  [too short straight]
    ORANGE  — curved, length < MIN_ROAD_LENGTH_M                     [too short curved]
    WHITE   — floating road ID + length label above each road's midpoint

Each road's centreline is drawn as a chain of arrows spaced 2 m apart.
Spawn points on qualifying straight roads are drawn as larger green arrows.
Spawn points on qualifying curved roads are drawn as larger blue arrows.

Usage
-----
    python visualize_roads.py [--duration 120] [--spacing 2.0]
"""

import argparse
import math
import os
import sys
import time
import xml.etree.ElementTree as ET

_carla_root = os.environ.get('CARLA_ROOT', r'C:\carla')
sys.path.insert(0, os.path.join(_carla_root, 'PythonAPI', 'carla'))

import carla

import config as cfg
from straight_selector import get_straight_road_ids
from road_selector import get_road_ids
from corridor_selector import build_corridors


# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
C_STRAIGHT_LONG  = carla.Color(r=0,   g=220, b=0)      # green  — straight training
C_CURVED_LONG    = carla.Color(r=60,  g=80,  b=255)    # blue   — curved training
C_STRAIGHT_SHORT = carla.Color(r=0,   g=220, b=220)     # cyan   — straight, too short
C_CURVED_SHORT   = carla.Color(r=255, g=140, b=0)       # orange — curved, too short
C_LABEL          = carla.Color(r=255, g=255, b=255)     # white  — labels
C_SPAWN_STRAIGHT = carla.Color(r=0,   g=255, b=80)      # bright green — straight spawn
C_SPAWN_CURVED   = carla.Color(r=100, g=140, b=255)     # light blue   — curved spawn
C_LANE_FWD       = carla.Color(r=0,   g=220, b=0)       # green — lane_id < 0 (FWD)
C_LANE_OPP       = carla.Color(r=220, g=0,   b=0)       # red   — lane_id > 0 (OPP)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_all_road_geometry(xodr_path: str) -> dict:
    """
    Return a dict: road_id (str) -> {'length': float, 'geom_types': set, 'is_junction': bool}
    for every road in the .xodr file.
    """
    tree = ET.parse(xodr_path)
    root = tree.getroot()
    roads = {}
    for r in root.findall('road'):
        rid    = r.get('id')
        length = float(r.get('length', 0.0))
        is_junc = r.get('junction', '-1') != '-1'
        types = set()
        for g in r.findall('planView/geometry'):
            for child in g:
                types.add(child.tag)
        roads[rid] = {
            'length'   : length,
            'geom_types': types,
            'is_junction': is_junc,
        }
    return roads


def _draw_arrow(debug, a: carla.Location, b: carla.Location,
                color: carla.Color, life_time: float,
                thickness: float = 0.06, arrow_size: float = 0.12) -> None:
    debug.draw_arrow(a, b,
                     thickness=thickness, arrow_size=arrow_size,
                     color=color, life_time=life_time, persistent_lines=False)


def _road_midpoint_waypoint(carla_map: carla.Map, road_id: int,
                             spacing: float):
    """Return the waypoint nearest the midpoint of the road centreline."""
    wps = carla_map.generate_waypoints(spacing)
    road_wps = [w for w in wps
                if w.road_id == road_id
                and not w.is_junction
                and w.lane_type == carla.LaneType.Driving]
    if not road_wps:
        return None
    return road_wps[len(road_wps) // 2]


# ---------------------------------------------------------------------------
# Main visualisation
# ---------------------------------------------------------------------------

def visualize(duration: float = 120.0, spacing: float = 2.0) -> None:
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
    debug     = world.debug

    # --- Parse road info ---
    all_roads      = _parse_all_road_geometry(cfg.XODR_PATH)
    straight_long  = get_straight_road_ids(cfg.XODR_PATH, cfg.MIN_STRAIGHT_LENGTH_M)
    straight_ids   = set(straight_long.keys())
    road_long      = get_road_ids(cfg.XODR_PATH, cfg.MIN_ROAD_LENGTH_M)
    road_ids       = set(road_long.keys())          # includes straight + curved
    curved_ids     = road_ids - straight_ids        # curved-only qualifying roads

    # --- Generate all waypoints at *spacing* metre intervals ---
    print(f"Generating waypoints (spacing={spacing} m) ...")
    all_wps = carla_map.generate_waypoints(spacing)

    # Group driving-lane waypoints by road_id
    road_wps: dict[int, list] = {}
    for wp in all_wps:
        if wp.lane_type != carla.LaneType.Driving:
            continue
        road_wps.setdefault(wp.road_id, []).append(wp)

    # --- Draw road centrelines ---
    n_straight_long = n_straight_short = n_curved_long = n_curved_short = n_junc = 0

    print(f"Drawing roads for {duration:.0f} s ...")
    for road_id, wps in road_wps.items():
        rid_str  = str(road_id)
        info     = all_roads.get(rid_str)
        if info is None:
            continue

        if info['is_junction']:
            n_junc += 1
            continue

        types  = info['geom_types']
        length = info['length']

        is_line_only = (types == {'line'} or types == set())

        if is_line_only and rid_str in straight_ids:
            color = C_STRAIGHT_LONG
            n_straight_long += 1
            tag = 'STRAIGHT'
        elif is_line_only:
            color = C_STRAIGHT_SHORT
            n_straight_short += 1
            tag = 'line'
        elif rid_str in curved_ids:
            color = C_CURVED_LONG
            n_curved_long += 1
            tag = 'CURVED'
        else:
            color = C_CURVED_SHORT
            n_curved_short += 1
            tag = '/'.join(sorted(types))

        # Draw arrows along the centreline
        for wp in wps:
            loc    = wp.transform.location
            yaw    = math.radians(wp.transform.rotation.yaw)
            a      = carla.Location(x=loc.x, y=loc.y, z=loc.z + 0.3)
            b      = carla.Location(x=loc.x + spacing * 0.8 * math.cos(yaw),
                                    y=loc.y + spacing * 0.8 * math.sin(yaw),
                                    z=loc.z + 0.3)
            _draw_arrow(debug, a, b, color, life_time=duration)

        # Label at road midpoint (lane_id == -1 preferred for label placement)
        mid_wps = [w for w in wps if w.lane_id == -1]
        if not mid_wps:
            mid_wps = wps
        mid = mid_wps[len(mid_wps) // 2]
        label_loc = carla.Location(
            x=mid.transform.location.x,
            y=mid.transform.location.y,
            z=mid.transform.location.z + 2.5,
        )
        debug.draw_string(
            label_loc,
            f"[{rid_str}]  {length:.0f}m  {tag}",
            draw_shadow=True,
            color=C_LABEL,
            life_time=duration,
            persistent_lines=False,
        )

    # --- Draw spawn points on qualifying roads ---
    spawn_pts = carla_map.get_spawn_points()
    n_sp_straight = n_sp_curved = 0
    for sp in spawn_pts:
        wp = carla_map.get_waypoint(sp.location, project_to_road=True,
                                     lane_type=carla.LaneType.Driving)
        if wp is None:
            continue
        rid_str = str(wp.road_id)
        if rid_str in straight_ids:
            sp_color = C_SPAWN_STRAIGHT
            n_sp_straight += 1
        elif rid_str in curved_ids:
            sp_color = C_SPAWN_CURVED
            n_sp_curved += 1
        else:
            continue
        loc = sp.location
        yaw = math.radians(sp.rotation.yaw)
        a   = carla.Location(x=loc.x, y=loc.y, z=loc.z + 0.6)
        b   = carla.Location(x=loc.x + 1.5 * math.cos(yaw),
                             y=loc.y + 1.5 * math.sin(yaw),
                             z=loc.z + 0.6)
        debug.draw_arrow(a, b, thickness=0.12, arrow_size=0.25,
                         color=sp_color, life_time=duration,
                         persistent_lines=False)

    # --- Summary ---
    print(f"\n  GREEN  (straight training, >= {cfg.MIN_STRAIGHT_LENGTH_M:.0f} m)  : {n_straight_long:3d} roads")
    print(f"  BLUE   (curved  training, >= {cfg.MIN_ROAD_LENGTH_M:.0f} m)   : {n_curved_long:3d} roads")
    print(f"  CYAN   (straight, too short)                   : {n_straight_short:3d} roads")
    print(f"  ORANGE (curved,   too short)                   : {n_curved_short:3d} roads")
    print(f"  (junction connector roads skipped)             : {n_junc:3d} road_ids")
    print(f"  GREEN  spawn points on straight training roads : {n_sp_straight:3d}")
    print(f"  BLUE   spawn points on curved  training roads  : {n_sp_curved:3d}")
    print(f"\nMarkers visible for {duration:.0f} s.")


# ---------------------------------------------------------------------------
# Corridor visualisation  (--mode corridors)
# ---------------------------------------------------------------------------


def visualize_corridors(duration: float = 120.0, spacing: float = 2.0) -> None:
    """
    Draw each corridor as a distinct colour so you can see which roads
    are chained together.  Short / non-qualifying corridors are drawn in grey.
    Labels show: corridor ID, total length, kind (straight/curved).
    """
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
    debug     = world.debug

    corridors = build_corridors(cfg.XODR_PATH, cfg.MIN_CORRIDOR_LENGTH_M)

    # road_id -> corridor index for quick lookup
    road_to_idx = {}
    for c in corridors:
        for rid in c['roads']:
            road_to_idx[rid] = c['id']

    print(f"Generating waypoints (spacing={spacing} m) ...")
    all_wps = carla_map.generate_waypoints(spacing)

    # Group by road_id, driving lanes only
    road_wps: dict = {}
    for wp in all_wps:
        if wp.lane_type != carla.LaneType.Driving:
            continue
        road_wps.setdefault(wp.road_id, []).append(wp)

    C_GREY       = carla.Color(r=100, g=100, b=100)
    C_DESELECTED = carla.Color(r=160, g=30,  b=30)   # dark red — deselected

    print(f"Drawing corridors for {duration:.0f} s ...")
    for road_id, wps in road_wps.items():
        rid_str = str(road_id)
        idx     = road_to_idx.get(rid_str)

        if idx is None:
            # junction connector or unassigned — skip
            continue

        c = corridors[idx]
        for wp in wps:
            if c['excluded']:
                color = C_DESELECTED
            elif not c['qualifies']:
                color = C_GREY
            else:
                color = C_LANE_FWD if wp.lane_id < 0 else C_LANE_OPP

            loc = wp.transform.location
            yaw = math.radians(wp.transform.rotation.yaw)
            a   = carla.Location(x=loc.x, y=loc.y, z=loc.z + 0.3)
            b   = carla.Location(x=loc.x + spacing * 0.8 * math.cos(yaw),
                                 y=loc.y + spacing * 0.8 * math.sin(yaw),
                                 z=loc.z + 0.3)
            _draw_arrow(debug, a, b, color, life_time=duration)

    # Labels at the midpoint waypoint of each corridor's first road
    labelled = set()
    for road_id, wps in road_wps.items():
        rid_str = str(road_id)
        idx     = road_to_idx.get(rid_str)
        if idx is None or idx in labelled:
            continue
        c = corridors[idx]
        # Only label at first road in the chain
        if rid_str != c['roads'][0]:
            continue
        labelled.add(idx)

        mid_wps = [w for w in wps if w.lane_id == -1] or wps
        mid     = mid_wps[len(mid_wps) // 2]
        label_loc = carla.Location(
            x=mid.transform.location.x,
            y=mid.transform.location.y,
            z=mid.transform.location.z + 3.0,
        )
        if c['excluded']:
            qual = ' (deselected)'
        elif not c['qualifies']:
            qual = ' (short)'
        else:
            qual = ''
        debug.draw_string(
            label_loc,
            f"C{idx}  {c['total_length']:.0f}m  {c['kind']}{qual}",
            draw_shadow=True,
            color=C_LABEL,
            life_time=duration,
            persistent_lines=False,
        )

    qualifying  = [c for c in corridors if c['qualifies']]
    deselected  = [c for c in corridors if c['excluded']]
    short       = [c for c in corridors if not c['qualifies'] and not c['excluded']]
    print(f"\n  Qualifying corridors (>= {cfg.MIN_CORRIDOR_LENGTH_M:.0f} m) : {len(qualifying)}")
    for c in qualifying:
        print(f"    C{c['id']:>2}  {c['total_length']:7.1f} m  {c['kind']:8}  "
              f"{len(c['roads'])} road(s)")
    if deselected:
        print(f"  Deselected corridors (dark red)            : {len(deselected)}")
        for c in deselected:
            print(f"    C{c['id']:>2}  {c['total_length']:7.1f} m  {c['kind']:8}  "
                  f"{len(c['roads'])} road(s)")
    print(f"  Short corridors (grey)                     : {len(short)}")
    print(f"\nMarkers visible for {duration:.0f} s.")


# ---------------------------------------------------------------------------
# Lane-direction visualisation  (--mode lanes)
# ---------------------------------------------------------------------------

def visualize_lanes(duration: float = 120.0, spacing: float = 2.0) -> None:
    """
    Draw every non-junction driving lane coloured by lane_id sign:
        GREEN  — lane_id < 0  (FWD, same direction as road reference line)
        RED    — lane_id > 0  (OPP, opposite direction)
    Road ID labels are drawn in white above each road's midpoint.
    """
    client = carla.Client(cfg.HOST, cfg.PORT)
    client.set_timeout(cfg.TIMEOUT)
    world  = client.get_world()

    if world.get_map().name.split('/')[-1] != cfg.MAP:
        print(f"Loading map {cfg.MAP} ...")
        world = client.load_world(cfg.MAP)
        time.sleep(2.0)
        world = client.get_world()

    carla_map = world.get_map()
    debug     = world.debug

    all_roads = _parse_all_road_geometry(cfg.XODR_PATH)

    print(f"Generating waypoints (spacing={spacing} m) ...")
    all_wps = carla_map.generate_waypoints(spacing)

    road_wps: dict = {}
    for wp in all_wps:
        if wp.lane_type != carla.LaneType.Driving:
            continue
        if all_roads.get(str(wp.road_id), {}).get('is_junction', True):
            continue
        road_wps.setdefault(wp.road_id, []).append(wp)

    print(f"Drawing lane directions for {duration:.0f} s ...")
    n_fwd = n_opp = 0
    for road_id, wps in road_wps.items():
        for wp in wps:
            color = C_LANE_FWD if wp.lane_id < 0 else C_LANE_OPP
            if wp.lane_id < 0:
                n_fwd += 1
            else:
                n_opp += 1
            loc = wp.transform.location
            yaw = math.radians(wp.transform.rotation.yaw)
            a   = carla.Location(x=loc.x, y=loc.y, z=loc.z + 0.3)
            b   = carla.Location(x=loc.x + spacing * 0.8 * math.cos(yaw),
                                 y=loc.y + spacing * 0.8 * math.sin(yaw),
                                 z=loc.z + 0.3)
            _draw_arrow(debug, a, b, color, life_time=duration)

        # Road label at midpoint (prefer lane_id == -1)
        mid_wps = [w for w in wps if w.lane_id == -1] or wps
        mid = mid_wps[len(mid_wps) // 2]
        length = all_roads.get(str(road_id), {}).get('length', 0.0)
        debug.draw_string(
            carla.Location(x=mid.transform.location.x,
                           y=mid.transform.location.y,
                           z=mid.transform.location.z + 2.5),
            f"[{road_id}]  {length:.0f}m",
            draw_shadow=True,
            color=C_LABEL,
            life_time=duration,
            persistent_lines=False,
        )

    print(f"\n  GREEN (lane_id < 0, FWD) waypoints : {n_fwd}")
    print(f"  RED   (lane_id > 0, OPP) waypoints : {n_opp}")
    print(f"\nMarkers visible for {duration:.0f} s.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--duration', type=float, default=120.0,
                        help='How long (s) to keep markers visible')
    parser.add_argument('--spacing',  type=float, default=2.0,
                        help='Waypoint spacing in metres for centreline arrows')
    parser.add_argument('--mode', choices=['roads', 'corridors', 'lanes'], default='roads',
                        help='"roads" = per-road colour by geometry type  |  '
                             '"corridors" = chain grouping with distinct colours  |  '
                             '"lanes" = green (lane_id<0 FWD) / red (lane_id>0 OPP)')
    args = parser.parse_args()
    if args.mode == 'corridors':
        visualize_corridors(duration=args.duration, spacing=args.spacing)
    elif args.mode == 'lanes':
        visualize_lanes(duration=args.duration, spacing=args.spacing)
    else:
        visualize(duration=args.duration, spacing=args.spacing)
