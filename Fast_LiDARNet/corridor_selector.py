"""
corridor_selector.py
--------------------
Chains connected non-junction road segments into "corridors" by following
OpenDRIVE successor links (right-side / forward-travel direction).

Definition
----------
A corridor is a maximal sequence of roads:
    road_A -> road_B -> road_C -> ...
where each road's <successor elementType="road"> points to the next road in
the chain.  The chain ends when:
  - the road has no road successor (successor is a junction or absent), OR
  - the successor road has already been assigned to another corridor.

Right-side lanes travel in the road reference-line direction (s-increasing),
which matches following successors.  Left-side lanes travel backwards and are
therefore covered by separate corridor chains built by following predecessors
— but since the user only needs right-side corridors, this file follows
successors exclusively.

Classification
--------------
    'straight' — every road in the chain has line-only geometry
    'curved'   — at least one road has arc / spiral / paramPoly3 geometry

Usage
-----
    from corridor_selector import build_corridors, get_corridor_spawn_points

    corridors = build_corridors()
    for c in corridors:
        print(c['id'], c['total_length'], c['kind'], c['roads'])

    spawns = get_corridor_spawn_points(carla_map)
    # spawns: list of (carla.Transform, corridor_id, total_length, kind, road_ids)
"""

import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.join(os.environ.get('CARLA_ROOT', r'C:\carla'), 'PythonAPI', 'carla'))

import carla
import config as cfg


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_road_links(xodr_path: str) -> dict:
    """
    Parse every non-junction road's link and geometry info.

    Returns
    -------
    dict  road_id (str) -> {
        'length'    : float,
        'geom_types': set of str,
        'pred_type' : str | None,   # 'road' | 'junction' | None
        'pred_id'   : str | None,
        'succ_type' : str | None,
        'succ_id'   : str | None,
    }
    """
    tree = ET.parse(xodr_path)
    root = tree.getroot()

    roads = {}
    for r in root.findall('road'):
        if r.get('junction', '-1') != '-1':
            continue  # junction connector roads — excluded

        rid    = r.get('id')
        length = float(r.get('length', 0.0))

        geom_types = set()
        for geom in r.findall('planView/geometry'):
            for child in geom:
                geom_types.add(child.tag)

        link = r.find('link')
        succ = link.find('successor')  if link is not None else None
        pred = link.find('predecessor') if link is not None else None

        roads[rid] = {
            'length'    : length,
            'geom_types': geom_types,
            'pred_type' : pred.get('elementType') if pred is not None else None,
            'pred_id'   : pred.get('elementId')   if pred is not None else None,
            'succ_type' : succ.get('elementType') if succ is not None else None,
            'succ_id'   : succ.get('elementId')   if succ is not None else None,
        }

    return roads


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_corridors(xodr_path: str        = cfg.XODR_PATH,
                    min_length_m: float   = cfg.MIN_CORRIDOR_LENGTH_M,
                    excluded_ids: list    = None) -> list:
    """
    Build and return all corridors sorted by total_length descending.

    Each corridor dict contains:
        'id'           : int   — 0-based index after length sort
        'roads'        : list[str]  — ordered road IDs (successor direction)
        'total_length' : float — sum of individual road lengths (metres)
        'geom_types'   : set[str]   — union of all geometry types in the chain
        'kind'         : str   — 'straight' | 'curved'
        'qualifies'    : bool  — total_length >= min_length_m AND not excluded
        'excluded'     : bool  — manually excluded via excluded_ids

    All corridors are returned (including short/excluded ones);
    use 'qualifies' to filter to usable corridors only.

    Parameters
    ----------
    excluded_ids : list[int] | None
        Corridor IDs to exclude.  Defaults to cfg.EXCLUDED_CORRIDOR_IDS.
    """
    if excluded_ids is None:
        excluded_ids = cfg.EXCLUDED_CORRIDOR_IDS
    roads = _parse_road_links(xodr_path)

    # Map: road_id -> successor road_id (road-to-road links only)
    succ_map = {
        rid: info['succ_id']
        for rid, info in roads.items()
        if info['succ_type'] == 'road' and info['succ_id'] in roads
    }

    # Roads that appear as a successor of another road — not chain entry points
    has_road_predecessor = set(succ_map.values())

    # Entry points: roads not pointed to by any road successor
    entry_roads = sorted(
        (rid for rid in roads if rid not in has_road_predecessor),
        key=lambda x: int(x),
    )

    visited = set()
    raw_chains = []

    for start in entry_roads:
        if start in visited:
            continue
        chain = []
        cur   = start
        while cur and cur in roads and cur not in visited:
            visited.add(cur)
            chain.append(cur)
            cur = succ_map.get(cur)
        if chain:
            raw_chains.append(chain)

    # Any road not yet visited (should be rare — bidirectional isolated roads)
    for rid in sorted(roads, key=int):
        if rid not in visited:
            raw_chains.append([rid])

    # Build corridor objects
    corridors = []
    for chain in raw_chains:
        total   = sum(roads[r]['length'] for r in chain)
        all_geo = set()
        for r in chain:
            all_geo |= roads[r]['geom_types']
        kind = 'straight' if all_geo <= {'line'} else 'curved'
        corridors.append({
            'id'          : 0,        # filled after sort
            'roads'       : chain,
            'total_length': total,
            'geom_types'  : all_geo,
            'kind'        : kind,
            'qualifies'   : False,    # set below after IDs are assigned
            'excluded'    : False,    # set below after IDs are assigned
        })

    corridors.sort(key=lambda c: -c['total_length'])
    excluded_set = set(excluded_ids)
    for i, c in enumerate(corridors):
        c['id']       = i
        c['excluded'] = i in excluded_set
        c['qualifies'] = c['total_length'] >= min_length_m and not c['excluded']

    return corridors


def build_lane_continuity(carla_map: carla.Map,
                          corridors: list) -> dict:
    """
    Pre-compute entry/exit waypoints for every Driving lane in the given
    corridors, using carla_map.get_topology().

    get_topology() returns (start_wp, end_wp) pairs where start_wp is the
    lane's first waypoint in travel direction and end_wp is the last —
    regardless of lane_id sign.

    Returns
    -------
    dict  (road_id_str, lane_id) -> (entry_wp, exit_wp)

    Usage in _build_chain_path
    --------------------------
    When multiple on_curr candidates share the same road_id but differ in
    lane_id, compare each candidate lane's entry_wp to the exit_wp of the
    current lane and pick the geographically nearest entry.
    """
    road_set = set()
    for c in corridors:
        road_set.update(str(r) for r in c['roads'])

    result = {}
    for entry_wp, exit_wp in carla_map.get_topology():
        if str(entry_wp.road_id) not in road_set:
            continue
        if entry_wp.lane_type != carla.LaneType.Driving:
            continue
        result[(str(entry_wp.road_id), entry_wp.lane_id)] = (entry_wp, exit_wp)

    return result


def get_corridor_spawn_points(
    carla_map: carla.Map,
    xodr_path: str   = cfg.XODR_PATH,
    min_length_m: float = cfg.MIN_CORRIDOR_LENGTH_M,
    excluded_ids: list  = None,
) -> list:
    """
    Return spawn points mapped to their corridor.

    Each entry:
        (carla.Transform, corridor_id, total_length, kind, road_ids_list)

    Only spawn points on qualifying corridors (long enough AND not excluded)
    are returned.  Sorted by corridor total_length descending.
    """
    corridors  = build_corridors(xodr_path, min_length_m, excluded_ids)
    road_to_corridor = {}
    for c in corridors:
        if not c['qualifies']:
            continue
        for rid in c['roads']:
            road_to_corridor[rid] = c

    result = []
    for sp in carla_map.get_spawn_points():
        wp = carla_map.get_waypoint(
            sp.location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if wp is None:
            continue

        # FWD pool must be right-side lanes only (lane_id < 0 in CARLA =
        # <right> in OpenDRIVE = travel in road's reference direction).
        # If the spawn projected onto the OPP side (lane_id >= 0), slide
        # across the centre to the adjacent FWD lane instead of discarding it.
        if wp.lane_id >= 0:
            fwd = wp.get_left_lane()   # OPP→centre→FWD crossing
            if (fwd is None
                    or fwd.lane_id >= 0
                    or fwd.lane_type != carla.LaneType.Driving):
                continue
            # Replace both waypoint and spawn transform with the FWD-lane position
            wp = fwd
            sp = carla.Transform(
                carla.Location(x=fwd.transform.location.x,
                               y=fwd.transform.location.y,
                               z=sp.location.z),
                fwd.transform.rotation,
            )

        rid = str(wp.road_id)
        if rid not in road_to_corridor:
            continue
        c = road_to_corridor[rid]
        result.append((sp, c['id'], c['total_length'], c['kind'], c['roads']))

    result.sort(key=lambda t: -t[2])
    return result


def print_corridors(xodr_path: str   = cfg.XODR_PATH,
                    min_length_m: float = cfg.MIN_CORRIDOR_LENGTH_M) -> None:
    """Pretty-print all corridors."""
    corridors  = build_corridors(xodr_path, min_length_m)
    qualifying = [c for c in corridors if c['qualifies']]
    excluded   = [c for c in corridors if c['excluded']]
    short      = [c for c in corridors if not c['qualifies'] and not c['excluded']]

    print(f"Corridors (successor-chain grouping, threshold={min_length_m:.0f} m)\n")
    print(f"  {'ID':>3}  {'length_m':>9}  {'kind':8}  status       roads")
    print("  " + "-" * 80)
    for c in qualifying:
        geom = '/'.join(sorted(c['geom_types'])) or 'line'
        print(f"  {c['id']:>3}  {c['total_length']:9.1f}  {c['kind']:8}  qualifying   "
              f"{c['roads']}  [{geom}]")
    for c in excluded:
        geom = '/'.join(sorted(c['geom_types'])) or 'line'
        print(f"  {c['id']:>3}  {c['total_length']:9.1f}  {c['kind']:8}  DESELECTED   "
              f"{c['roads']}  [{geom}]")
    for c in short:
        geom = '/'.join(sorted(c['geom_types'])) or 'line'
        print(f"  {c['id']:>3}  {c['total_length']:9.1f}  {c['kind']:8}  short        "
              f"{c['roads']}  [{geom}]")
    print(f"\n  Qualifying : {len(qualifying)}"
          f"  |  Deselected: {len(excluded)}"
          f"  |  Too short (< {min_length_m:.0f} m): {len(short)}")


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print_corridors()
