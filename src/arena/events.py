"""
arena.events — extract chirp and trigger events from raw CCF csv files.

Two event types — chirps and triggers — both keyed to release tiles.
Tile information comes directly from data columns — no spatial computation:
  * chirps decode via `chirp_loc`  (1-indexed sequential: 1, 2, 3, ...)
  * triggers decode via `trigger`  (Arduino bitmask:    1, 2, 4, 8, ...)

Both index into the session's `rel_tile_location_name` to get tile names.
The two encodings give the same tile for the same release position:
  chirp_loc=2  -> rel_tile_location_name[1]  -> tile name
  trigger=2    -> log2(2)=1 -> rel_tile_location_name[1] -> tile name

Output schema (DataFrame, one row per event):
  chirps:   frame_no, relative_time, tile_name, tile_no, bout_id
  triggers: frame_no, relative_time, tile_name, tile_no

Note: trigger column may be a plain number (older sessions) or a string like
"1_0.4" (newer sessions, where 0.4 is chirp volume). Volume is discarded —
only the bitmask is used.
"""

import numpy as np
import pandas as pd

from arena import config
from arena.io import get_release_tiles


# =============================================================================
# 1. Internal helpers
# =============================================================================
def _decode_trigger_value(val):
    """
    Parse a `trigger` column value into an Arduino bitmask (int).

    Handles both formats:
      * float / int (older): bitmask only
      * string '1_0.4' (newer): split on '_', take first part as int.
        Suffix (volume etc.) is discarded.

    Returns
    -------
    int | None
        Bitmask, or None if val is NaN.
    """
    if pd.isna(val):
        return None
    if isinstance(val, str):
        first = val.split('_', 1)[0]
        return int(float(first))
    return int(val)


def _bitmask_to_index(bitmask):
    """
    Arduino bitmask -> 0-indexed release-tile position.
    1->0, 2->1, 4->2, 8->3, 16->4, 32->5, 64->6, 128->7.
    """
    return int(np.log2(bitmask))


def _read_raw(filepath):
    raw = pd.read_csv(filepath, low_memory=False)
    return raw.sort_values('relative_time').reset_index(drop=True)


def _apply_window(df, t_start, t_end):
    if t_start is not None:
        df = df[df['relative_time'] >= t_start]
    if t_end is not None:
        df = df[df['relative_time'] <= t_end]
    return df


def _resolve_tile(release_tiles, idx):
    """0-indexed position into release_tiles list -> (name, number)."""
    if release_tiles and 0 <= idx < len(release_tiles):
        name = release_tiles[idx]
        return name, config.tile_name_to_number.get(name)
    return None, None


# =============================================================================
# 2. Per-session readers
# =============================================================================
def get_chirps(filepath, t_start=None, t_end=None, verbose=False):
    """
    Extract chirp events from a raw CCF csv.

    A chirp is any frame with `chirped == 1`. The tile is decoded from
    `chirp_loc` (1-indexed) by looking up rel_tile_location_name.

    Rows where chirped==1 but chirp_loc is NaN are dropped — by convention
    every chirp should have a chirp_loc. If verbose=True, a count of dropped
    rows is printed.

    Parameters
    ----------
    filepath : str | Path
        Path to a raw ccf_all_params CSV.
    t_start, t_end : float | None
        Optional time window clip (inclusive).
    verbose : bool
        Print warnings about anomalies (e.g. missing chirp_loc).

    Returns
    -------
    pd.DataFrame
        Columns: frame_no, relative_time, tile_name, tile_no, bout_id.
        Empty df with correct schema if no chirps.
    """
    config.require_arena()
    raw = _read_raw(filepath)
    chirps = raw[raw['chirped'] == 1].copy()
    chirps = _apply_window(chirps, t_start, t_end)

    cols = ['frame_no', 'relative_time', 'tile_name', 'tile_no', 'bout_id']
    if len(chirps) == 0:
        return pd.DataFrame({c: pd.Series(dtype='object') for c in cols})

    # Drop chirp rows missing chirp_loc (anomaly — every chirp should have one)
    if 'chirp_loc' in chirps.columns:
        has_loc = chirps['chirp_loc'].notna()
        n_dropped = int((~has_loc).sum())
        if n_dropped and verbose:
            print(f"  warning: {n_dropped}/{len(chirps)} chirp rows missing "
                  f"chirp_loc; dropped")
        chirps = chirps[has_loc]
    elif verbose:
        print(f"  warning: no chirp_loc column; tile_name will be None")

    if len(chirps) == 0:
        return pd.DataFrame({c: pd.Series(dtype='object') for c in cols})

    release_tiles = get_release_tiles(filepath)

    if 'chirp_loc' in chirps.columns:
        # 1-indexed in the data -> 0-indexed for list lookup
        zero_idx = chirps['chirp_loc'].astype(int).values - 1
        tile_pairs = [_resolve_tile(release_tiles, i) for i in zero_idx]
        tile_names = [p[0] for p in tile_pairs]
        tile_nos   = [p[1] for p in tile_pairs]
    else:
        tile_names = [None] * len(chirps)
        tile_nos   = [None] * len(chirps)

    bout_id = (chirps['chirp_bouts'].astype('Int64').values
               if 'chirp_bouts' in chirps.columns
               else pd.array([pd.NA] * len(chirps), dtype='Int64'))

    return pd.DataFrame({
        'frame_no':       chirps['frame_no'].astype(int).values,
        'relative_time':  chirps['relative_time'].values,
        'tile_name':      tile_names,
        'tile_no':        tile_nos,
        'bout_id':        bout_id,
    }).reset_index(drop=True)


def get_triggers(filepath, t_start=None, t_end=None):
    """
    Extract trigger events from a raw CCF csv.

    A trigger is any frame with `triggered == 1`. The tile is decoded from
    `trigger` (Arduino bitmask) by looking up rel_tile_location_name.

    Parameters
    ----------
    filepath : str | Path
        Path to a raw ccf_all_params CSV.
    t_start, t_end : float | None
        Optional time window clip (inclusive).

    Returns
    -------
    pd.DataFrame
        Columns: frame_no, relative_time, tile_name, tile_no.
        Empty df with correct schema if no triggers.
    """
    config.require_arena()
    raw = _read_raw(filepath)
    triggers = raw[raw['triggered'] == 1].copy()
    triggers = _apply_window(triggers, t_start, t_end)

    cols = ['frame_no', 'relative_time', 'tile_name', 'tile_no']
    if len(triggers) == 0:
        return pd.DataFrame({c: pd.Series(dtype='object') for c in cols})

    release_tiles = get_release_tiles(filepath)

    tile_names, tile_nos = [], []
    for v in triggers['trigger'].values:
        bitmask = _decode_trigger_value(v)
        if bitmask is None:
            tile_names.append(None); tile_nos.append(None); continue
        idx = _bitmask_to_index(bitmask)
        name, num = _resolve_tile(release_tiles, idx)
        tile_names.append(name); tile_nos.append(num)

    return pd.DataFrame({
        'frame_no':       triggers['frame_no'].astype(int).values,
        'relative_time':  triggers['relative_time'].values,
        'tile_name':      tile_names,
        'tile_no':        tile_nos,
    }).reset_index(drop=True)


# =============================================================================
# 3. Per-session caches (loops over all sessions)
# =============================================================================
def _window_for(key, hunt_data):
    if hunt_data is None or key not in hunt_data:
        return None, None
    df = hunt_data[key]
    return float(df['relative_time'].min()), float(df['relative_time'].max())


def build_chirp_cache(ccf_files, hunt_data=None, verbose=False):
    """
    Run get_chirps for every session in `ccf_files`.

    If hunt_data is provided, each session's chirps are clipped to the
    [min, max] of the processed df's `relative_time` column — guaranteeing
    chirp_cache and hunt_data stay in sync regardless of trim flags.

    Parameters
    ----------
    ccf_files : dict[(session, animal) -> Path]
        From arena.io.find_ccf_files.
    hunt_data : dict[(session, animal) -> pd.DataFrame] | None
        From arena.preprocess.load_label_trim_process. If None, no clipping.
    verbose : bool
        Print per-session anomaly warnings.

    Returns
    -------
    dict[(session, animal) -> pd.DataFrame]
        DataFrames with the chirp schema.
    """
    cache = {}
    for key, filepath in ccf_files.items():
        t_start, t_end = _window_for(key, hunt_data)
        if verbose:
            print(f"  chirps: {key[1]}/{key[0][-8:]}", end='  ')
        df = get_chirps(filepath, t_start=t_start, t_end=t_end, verbose=verbose)
        if verbose:
            print(f"-> {len(df)} chirps")
        cache[key] = df

    n_total = sum(len(df) for df in cache.values())
    print(f"build_chirp_cache: {len(cache)} sessions, {n_total} chirps total")
    return cache


def build_trigger_cache(ccf_files, hunt_data=None, verbose=False):
    """
    Run get_triggers for every session in `ccf_files`.

    See build_chirp_cache for parameter semantics.

    Returns
    -------
    dict[(session, animal) -> pd.DataFrame]
        DataFrames with the trigger schema.
    """
    cache = {}
    for key, filepath in ccf_files.items():
        t_start, t_end = _window_for(key, hunt_data)
        df = get_triggers(filepath, t_start=t_start, t_end=t_end)
        if verbose:
            print(f"  triggers: {key[1]}/{key[0][-8:]}  -> {len(df)} triggers")
        cache[key] = df

    n_total = sum(len(df) for df in cache.values())
    print(f"build_trigger_cache: {len(cache)} sessions, {n_total} triggers total")
    return cache
