"""
straight_selector.py
--------------------
Identifies straight road segments in a CARLA map by parsing the .xodr file,
then returns the subset of spawn points whose waypoints fall on those roads.

A road is considered straight when:
  1. Every <geometry> element in its <planView> is of type <line />.
  2. Its total length is >= MIN_STRAIGHT_LENGTH_M.

Usage
-----
    import carla
    from straight_selector import get_straight_spawn_points

    client = carla.Client('localhost', 2000)
    world  = client.get_world()
    cmap   = world.get_map()

    straight_spawns = get_straight_spawn_points(cmap)
    # straight_spawns: list[(spawn_transform, road_id, road_length_m)]
"""

import math
import sys
import os
import xml.etree.ElementTree as ET

import carla

sys.path.insert(0, os.path.join(os.environ.get('CARLA_ROOT', r'C:\carla'), 'PythonAPI', 'carla'))

import config as cfg


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_straight_road_ids(xodr_path: str = cfg.XODR_PATH,
                           min_length_m: float = cfg.MIN_STRAIGHT_LENGTH_M) -> dict:
    """
    Parse the .xodr file and return a dict of straight road IDs.

    Parameters
    ----------
    xodr_path : str
        Path to the .xodr file.
    min_length_m : float
        Minimum road length in metres.

    Returns
    -------
    dict  road_id (str) -> road_length (float)
    """
    tree = ET.parse(xodr_path)
    root = tree.getroot()

    straight = {}
    for road_elem in root.findall('road'):
        if road_elem.get('junction', '-1') != '-1':
            continue                              # skip junction connector roads

        rid    = road_elem.get('id')
        length = float(road_elem.get('length', 0.0))

        if length < min_length_m:
            continue

        geom_types = set()
        for geom in road_elem.findall('planView/geometry'):
            for child in geom:
                geom_types.add(child.tag)

        if geom_types == {'line'} or geom_types == set():
            straight[rid] = length

    return straight


def get_straight_spawn_points(
    carla_map: carla.Map,
    xodr_path: str = cfg.XODR_PATH,
    min_length_m: float = cfg.MIN_STRAIGHT_LENGTH_M,
) -> list:
    """
    Return spawn points that lie on straight road segments.

    Each entry is a tuple:
        (carla.Transform, road_id: str, road_length_m: float)

    Parameters
    ----------
    carla_map : carla.Map
        Active CARLA map.
    xodr_path : str
        Path to the .xodr file.
    min_length_m : float
        Minimum road length threshold.

    Returns
    -------
    list of (carla.Transform, str, float)
        Sorted by road_length_m descending so longer straights come first.
    """
    straight_ids = get_straight_road_ids(xodr_path, min_length_m)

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
        if rid in straight_ids:
            result.append((sp, rid, straight_ids[rid]))

    # Longest roads first — more training distance per episode
    result.sort(key=lambda t: t[2], reverse=True)
    return result


def print_straight_roads(xodr_path: str = cfg.XODR_PATH,
                          min_length_m: float = cfg.MIN_STRAIGHT_LENGTH_M) -> None:
    """Pretty-print the straight road IDs and their lengths."""
    ids = get_straight_road_ids(xodr_path, min_length_m)
    print(f"Straight roads (line-only geometry, length >= {min_length_m} m):")
    print(f"  {'road_id':>8}  {'length_m':>10}")
    print("  " + "-" * 22)
    for rid, length in sorted(ids.items(), key=lambda t: -t[1]):
        print(f"  {rid:>8}  {length:10.1f}")
    print(f"\n  Total: {len(ids)} roads")


# ---------------------------------------------------------------------------
# Quick self-test (run directly: python straight_selector.py)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print_straight_roads()
