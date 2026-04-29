# corridor_chains.py
# ------------------
# Per-map corridor chain definitions.
# Each entry is an ordered list of corridor IDs to drive through in sequence.
# Optional start-lane tag: ([id, ...], 'fwd') or ([id, ...], 'opp').
# Plain list (no tag) defaults to 'fwd'.
#
# CHAINS is built from _CHAINS_INIT by automatically appending the reverse
# of every entry: ([a, b, c], 'opp') → ([c, b, a], 'fwd'), and vice-versa.
#
# Add a new map by inserting a key matching the MAP name in config.py.

# Per-map list of corridor IDs to exclude from the regular FWD/OPP pool.
# Excluded corridors can still be used as segments inside CHAINS.
EXCLUDED: dict[str, list[int]] = {
    'Town01': [],
    'Campus_Final': [15, 16, 17, 14, 7],
}


_FLIP = {'fwd': 'opp', 'opp': 'fwd'}


def _with_reverses(entries: list) -> list:
    result = []
    for entry in entries:
        ids, lane = entry[0], entry[1]
        keep = len(entry) > 2 and entry[2] == 'keep'
        only_original = len(entry) > 2 and entry[2] == 'only_original'
        result.append((ids, lane))
        if not only_original:
            result.append((list(reversed(ids)), lane if keep else _FLIP[lane]))
    return result


#TODO: második "same" argumentum, hogy ugyanazon a sávon kezdjen
_CHAINS_INIT: dict[str, list] = {
    'Town01': [
        ( [11, 14, 20 ], 'opp', 'keep'),
        ( [20, 6], 'opp'),
        ( [15, 21], 'fwd'),
        ( [22, 10, 21], 'fwd'),
        ( [17, 19, 5], 'fwd', 'keep'),
        ( [25, 17], 'opp', 'only_original'),
        ( [17, 25, 0, 24], 'opp', 'only_original'),
        ( [3, 12], 'fwd', 'keep'),
        ( [2, 16], 'fwd', 'keep'),
        ( [18, 8, 2], 'opp', 'only_original'),
        ( [8, 18, 24, 0], 'fwd', 'only_original'),
        ( [7, 9, 23], 'fwd'),
        ( [3, 11], 'opp'),
        ( [7, 13, 11], 'opp', 'only_original'),
        ( [6, 17], 'opp', 'only_original'), 
    ],

    'Campus_Final': [
        ([3, 10, 5, 15],           'fwd', 'only_original'),
        ([5, 15, 2, 3, 9 ],           'fwd', 'only_original'),
        ([9, 4, 10, 2],           'fwd', 'only_original'),
        ([2, 16, 5, 4, 17, 8],           'fwd', 'only_original'),
        ([8, 14, 3],           'fwd', 'only_original'),
        #SINGLE-LANE CHAINS (for testing lane-keeping and/or amplified noise on straights):
        ([11, 8, 17, 9],           'fwd', 'only_original'),
        ([6, 8],           'fwd', 'only_original'),
        ([13, 17, 8],           'opp', 'only_original'),
        ([1, 5],           'opp', 'only_original'),
        ([0, 16],           'opp', 'only_original')


    ],

}

CHAINS: dict[str, list] = {
    map_name: _with_reverses(entries)
    for map_name, entries in _CHAINS_INIT.items()
}
