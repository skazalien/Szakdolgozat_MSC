"""
road_selector.py
----------------
Identifies continuous, non-branching road segments in a CARLA map by parsing
the .xodr file.  Unlike straight_selector.py, any road geometry is accepted
(line, arc, spiral, paramPoly3) — the only requirements are:

  1. The road is NOT a junction connector road (junction attribute == "-1").
  2. Its total length is >= MIN_ROAD_LENGTH_M.

A road that satisfies these criteria is a single, uninterrupted lane segment
that can be driven from start to finish without any navigation decision.
Junctions at the ends are handled at drive/record time by stopping waypoint
walking when road_id changes or is_junction becomes True (same as record.py).

Usage
-----
    import carla
    from road_selector import get_road_ids, get_road_spawn_points

    client = carla.Client('localhost', 2000)
    world  = client.get_world()
    cmap   = world.get_map()

    road_spawns = get_road_spawn_points(cmap)
    # road_spawns: list[(spawn_transform, road_id, road_length_m, geom_types)]
"""

import os
import sys
import xml.etree.ElementTree as ET

import carla

sys.path.insert(0, os.path.join(os.environ.get('CARLA_ROOT', r'C:\carla'), 'PythonAPI', 'carla'))

import config as cfg


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_road_ids(xodr_path: str = cfg.XODR_PATH,
                 min_length_m: float = cfg.MIN_ROAD_LENGTH_M) -> dict:
    """
    Parse the .xodr file and return all continuous non-junction road IDs.

    Parameters
    ----------
    xodr_path : str
        Path to the .xodr file.
    min_length_m : float
        Minimum road length in metres.

    Returns
    -------
    dict  road_id (str) -> {'length': float, 'geom_types': set}
    """
    tree = ET.parse(xodr_path)
    root = tree.getroot()

    roads = {}
    for road_elem in root.findall('road'):
        if road_elem.get('junction', '-1') != '-1':
            continue                          # skip junction connector roads

        rid    = road_elem.get('id')
        length = float(road_elem.get('length', 0.0))

        if length < min_length_m:
            continue

        geom_types = set()
        for geom in road_elem.findall('planView/geometry'):
            for child in geom:
                geom_types.add(child.tag)

        roads[rid] = {'length': length, 'geom_types': geom_types}

    return roads


def get_road_spawn_points(
    carla_map: carla.Map,
    xodr_path: str = cfg.XODR_PATH,
    min_length_m: float = cfg.MIN_ROAD_LENGTH_M,
) -> list:
    """
    Return spawn points that lie on any continuous non-junction road segment.

    Each entry is a tuple:
        (carla.Transform, road_id: str, road_length_m: float, geom_types: set)

    Sorted by road_length_m descending.
    """
    road_info = get_road_ids(xodr_path, min_length_m)

    all_spawns = carla_map.get_spawn_points()
    result     = []

    for sp in all_spawns:
        wp = carla_map.get_waypoint(
            sp.location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if wp is None:
            continue
        rid = str(wp.road_id)
        if rid in road_info:
            info = road_info[rid]
            result.append((sp, rid, info['length'], info['geom_types']))

    result.sort(key=lambda t: t[2], reverse=True)
    return result


def print_roads(xodr_path: str = cfg.XODR_PATH,
                min_length_m: float = cfg.MIN_ROAD_LENGTH_M) -> None:
    """Pretty-print all qualifying road IDs, lengths, and geometry types."""
    roads = get_road_ids(xodr_path, min_length_m)
    print(f"Continuous roads (any geometry, length >= {min_length_m} m):")
    print(f"  {'road_id':>8}  {'length_m':>10}  geometry")
    print("  " + "-" * 38)
    for rid, info in sorted(roads.items(), key=lambda t: -t[1]['length']):
        types = '/'.join(sorted(info['geom_types'])) if info['geom_types'] else 'line'
        print(f"  {rid:>8}  {info['length']:10.1f}  {types}")
    print(f"\n  Total: {len(roads)} roads")


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print_roads()
