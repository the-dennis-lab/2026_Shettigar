"""
arena.preprocess — turn raw CCF csv files into the `hunt_data` dict every
analysis module expects.

Three functions:

  process_ccf_dataframe(df)
      Position correction (DLC offset onto CCF zaber coords), median filter,
      speed/distance derivation. Filters by dlc_node==1.

  find_stable_start(filepath)
      Identifies the post-tracking-gap session start by finding the biggest
      dlc_node==0 gap in the first SCAN_WINDOW seconds.

  load_label_trim_process(ccf_files, ...)
      Orchestrates the full per-session pipeline:
        1. Read CSV
        2. (optionally) Add HS-cam grooming/rearing labels
        3. (optionally) Trim FROM stable_start (skip startup tracking loss)
        4. (optionally) Trim TO max_time seconds (fixed-length clip)
        5. Run process_ccf_dataframe
      Returns {(session, animal): processed DataFrame}.

Trimming is opt-in. Defaults give you the full raw session.

  trim_stable_start  trim_to_max_time   result
  ───────────────────────────────────────────────────────────────────────
  False (default)    False (default)    full raw session
  True               False              skip startup loss, keep rest
  False              True               raw start, clip first max_time s
  True               True               skip startup loss AND clip to max_time

Where the clip starts:
  * trim_stable_start=True  -> from the per-session stable_start time
  * trim_stable_start=False -> from the session's first frame

max_time defaults to config.MAX_TIME (40 min). Override with max_time=N.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.ndimage import median_filter

from arena import config
from arena.io import load_hs_labels, add_pose_labels, hs_session_folder


# =============================================================================
# 1. CCF processing — position, speed, distance
# =============================================================================
def process_ccf_dataframe(df,
                            center_x=948, center_y=948,
                            conversion_factor=37.18,
                            force_dlc_node_1=True,
                            median_filter_size=3):
    """
    Process a raw CCF dataframe: filter by dlc_node, compute animal position
    in zaber coords, derive speed/distance.

    Parameters
    ----------
    df : pd.DataFrame
        Raw CCF dataframe with columns: dlc_node, dlc_x, dlc_y, ccf_zaber_x,
        ccf_zaber_y, relative_time.
    center_x, center_y : float
        Camera frame center in DLC pixel coordinates. Default 948 px.
    conversion_factor : float
        DLC-pixels-to-zaber-units multiplier. Default 37.18.
    force_dlc_node_1 : bool
        If True (default), returns empty df + status if no dlc_node==1 rows
        exist. If False, processes anyway (uses all rows).
    median_filter_size : int
        Median filter window for animal_x/y smoothing. Default 3 frames.

    Returns
    -------
    processed : pd.DataFrame
        Sorted by relative_time, with new columns:
            animal_x, animal_y                         (zaber units)
            corrected_delta_x, corrected_delta_y        (zaber units / frame)
            corrected_delta_dist                        (zaber units / frame)
            corrected_dist_travelled                    (zaber, cumulative)
            corrected_speed                             (zaber/sec)
            corrected_speed_m_s                         (m/sec)
            corrected_dist_travelled_m                  (m, cumulative)
        Empty df on failure.
    status : str
        'ok' on success, error message otherwise.
    """
    if 'dlc_node' in df.columns and (df['dlc_node'] == 1).any():
        processed = df[df['dlc_node'] == 1].copy()
    elif force_dlc_node_1:
        return pd.DataFrame(), "dlc_node==1 not found"
    else:
        processed = df.copy()

    processed = processed.sort_values('relative_time').reset_index(drop=True)

    # Animal position in zaber arena coords = ccf_zaber - (dlc_offset * conv)
    x_offset = processed['dlc_x'] - center_x
    y_offset = processed['dlc_y'] - center_y
    processed['animal_x'] = processed['ccf_zaber_x'] - (x_offset * conversion_factor)
    processed['animal_y'] = processed['ccf_zaber_y'] - (y_offset * conversion_factor)

    # Smooth out single-frame jitter
    processed['animal_x'] = median_filter(processed['animal_x'], size=median_filter_size)
    processed['animal_y'] = median_filter(processed['animal_y'], size=median_filter_size)

    # Per-frame motion
    processed['corrected_delta_x'] = processed['animal_x'].diff()
    processed['corrected_delta_y'] = processed['animal_y'].diff()
    processed['corrected_delta_dist'] = np.sqrt(
        processed['corrected_delta_x']**2 + processed['corrected_delta_y']**2
    )
    processed['corrected_dist_travelled'] = processed['corrected_delta_dist'].fillna(0).cumsum()

    # Speed
    time_diff = processed['relative_time'].diff()
    processed['corrected_speed'] = (processed['corrected_delta_dist'] / time_diff).fillna(0)

    # Convenience: SI units (m, m/s)
    mm_per_m = 1000.0
    processed['corrected_speed_m_s']        = (processed['corrected_speed']
                                                 / config.ZABER_PER_MM / mm_per_m)
    processed['corrected_dist_travelled_m'] = (processed['corrected_dist_travelled']
                                                 / config.ZABER_PER_MM / mm_per_m)

    return processed, "ok"


# =============================================================================
# 2. Stable-start detection
# =============================================================================
def find_stable_start(filepath, scan_window=None):
    """
    Find the timestamp at which the biggest dlc_node==0 gap ends, within the
    first `scan_window` seconds of a session. Used to skip the initial
    tracking-loss period at session start.

    Parameters
    ----------
    filepath : str | Path
        Path to a raw ccf_all_params CSV.
    scan_window : float | None
        How many seconds from session start to scan. None -> config.SCAN_WINDOW.

    Returns
    -------
    float
        Timestamp (seconds, in the file's relative_time units) at which the
        biggest gap ends. If no gap is found, returns the session start time.
    """
    if scan_window is None:
        scan_window = config.SCAN_WINDOW

    df = pd.read_csv(filepath, low_memory=False)
    df = df.sort_values('relative_time').reset_index(drop=True)
    t_start = df['relative_time'].min()
    scan_df = df[df['relative_time'] <= t_start + scan_window]

    is_tracked = (scan_df['dlc_node'] == 1).values
    times = scan_df['relative_time'].values

    gaps = []
    gap_start_idx = None
    for i in range(len(is_tracked)):
        if not is_tracked[i]:
            if gap_start_idx is None:
                gap_start_idx = i
        else:
            if gap_start_idx is not None:
                gaps.append({
                    'end_time':   times[i],
                    'duration_s': times[i] - times[gap_start_idx],
                })
                gap_start_idx = None
    # Open gap at end of scan window — close it at the last sample
    if gap_start_idx is not None:
        gaps.append({
            'end_time':   times[-1],
            'duration_s': times[-1] - times[gap_start_idx],
        })

    if not gaps:
        return float(t_start)
    biggest = max(gaps, key=lambda g: g['duration_s'])
    return float(biggest['end_time'])


# =============================================================================
# 3. Full pipeline: load + (optional) label + (optional) trim + process
# =============================================================================
def load_label_trim_process(ccf_files,
                              trim_stable_start=False,
                              trim_to_max_time=False,
                              max_time=None,
                              stable_starts=None,
                              hs_base=None,
                              add_labels=True,
                              short_session_threshold=0.9,
                              verbose=False):
    """
    Run the full per-session pipeline for every entry in `ccf_files`.

    Default behavior (no flags) returns the FULL RAW session post-processing.
    Trimming is opt-in.

    Parameters
    ----------
    ccf_files : dict[(session, animal) -> Path]
        From arena.io.find_ccf_files.
    trim_stable_start : bool
        If True, drop everything before the per-session stable_start time
        (the end of the biggest dlc_node==0 gap in the first SCAN_WINDOW
        seconds). Default False.
    trim_to_max_time : bool
        If True, clip the session to `max_time` seconds long. The clip starts
        from stable_start (if trim_stable_start=True) or from the session's
        first frame (otherwise). Default False.
    max_time : float | None
        Length of the max-time clip in seconds. None -> config.MAX_TIME.
        Only used when trim_to_max_time=True.
    stable_starts : dict | None
        {(session, animal): t_stable_seconds}. If None and
        trim_stable_start=True, computed on the fly per session.
    hs_base : str | Path | None
        Root of HS-cam tree. None -> config.HS_BASE.
    add_labels : bool
        Load HS-cam grooming/rearing labels. Default True. Set False to skip
        label loading entirely (faster if you don't need pose data).
    short_session_threshold : float
        When trim_to_max_time=True, sessions with actual_duration <
        threshold * max_time are flagged in the printed summary (kept anyway).
    verbose : bool
        Print one line per session as it processes.

    Returns
    -------
    dict[(session, animal) -> pd.DataFrame]
        Processed data, ready for downstream analysis modules.
    """
    if max_time is None:
        max_time = config.MAX_TIME
    if hs_base is None:
        hs_base = config.HS_BASE
    hs_base = Path(hs_base)

    if stable_starts is None:
        stable_starts = {}

    processed_data = {}
    short_sessions = []
    _label_cache = {}              # per-call cache, keyed by HS folder string
    stats = {'labeled': 0, 'no_hs': 0, 'no_label_request': 0, 'error': 0}

    for (session, animal), filepath in ccf_files.items():
        # ---- Step 1: Read CSV ----
        try:
            df = pd.read_csv(filepath, low_memory=False)
            df = df.sort_values('relative_time').reset_index(drop=True)
        except Exception as e:
            print(f"  ERROR  read failed for {filepath}: {e}")
            stats['error'] += 1
            continue

        # ---- Step 2: HS labels (optional) ----
        if add_labels:
            folder = hs_session_folder(session, animal, hs_base)
            cache_key = str(folder)

            if cache_key not in _label_cache:
                if not folder.exists():
                    if verbose:
                        print(f"  NO HS  {animal}/{folder.name}  (folder missing)")
                    _label_cache[cache_key] = None
                else:
                    try:
                        result = load_hs_labels(folder)
                        if result[0] is None:
                            if verbose:
                                print(f"  NO HS  {animal}/{folder.name}: missing {result[3]}")
                            _label_cache[cache_key] = None
                        else:
                            _label_cache[cache_key] = result[:3]
                    except Exception as e:
                        if verbose:
                            print(f"  ERROR  {animal}/{folder.name}: {e}")
                        _label_cache[cache_key] = None

            cached = _label_cache[cache_key]
            if cached is not None:
                hs_arr, g_labels, r_labels = cached
                df = add_pose_labels(df, hs_arr, g_labels, r_labels)
                stats['labeled'] += 1
            else:
                stats['no_hs'] += 1
        else:
            stats['no_label_request'] += 1

        # ---- Step 3: Resolve trim window ----
        # window_start = stable_start (if requested) or session start
        # window_end   = window_start + max_time (if requested) or session end
        session_start = float(df['relative_time'].min())
        session_end   = float(df['relative_time'].max())

        if trim_stable_start:
            t_start = stable_starts.get((session, animal))
            if t_start is None:
                # auto-compute
                try:
                    t_start = find_stable_start(filepath)
                    stable_starts[(session, animal)] = t_start  # cache for caller
                except Exception as e:
                    if verbose:
                        print(f"  WARN   {animal}/{session}: stable_start failed ({e}); using session start")
                    t_start = session_start
        else:
            t_start = session_start

        if trim_to_max_time:
            t_end = t_start + max_time
        else:
            t_end = session_end

        # ---- Step 4: Apply window ----
        if trim_stable_start or trim_to_max_time:
            df_trimmed = df[(df['relative_time'] >= t_start) &
                              (df['relative_time'] <= t_end)].copy()
        else:
            df_trimmed = df

        if len(df_trimmed) == 0:
            if verbose:
                print(f"  EMPTY  {animal}/{session} after trim")
            continue

        # Flag short sessions (only meaningful when clipping to max_time)
        if trim_to_max_time:
            actual_duration = (df_trimmed['relative_time'].max() -
                                df_trimmed['relative_time'].min())
            if actual_duration < max_time * short_session_threshold:
                short_sessions.append((session, animal, actual_duration / 60))

        # ---- Step 5: Process (dlc_node filter, position, speed) ----
        processed_df, status = process_ccf_dataframe(df_trimmed, force_dlc_node_1=True)
        if processed_df.empty:
            if verbose:
                print(f"  SKIP   {animal}/{session}: process status={status!r}")
            continue

        processed_data[(session, animal)] = processed_df

        if verbose:
            n_g = (processed_df['grooming'] == 1).sum() if 'grooming' in processed_df.columns else 0
            n_r = (processed_df['rearing'] == 1).sum()  if 'rearing'  in processed_df.columns else 0
            dur_min = (processed_df['relative_time'].max() -
                        processed_df['relative_time'].min()) / 60
            print(f"  OK     {animal}/{session[-8:]}: "
                  f"{len(processed_df):>5d} frames, {dur_min:5.1f} min, "
                  f"groom={n_g}, rear={n_r}")

    # ---- Summary ----
    if short_sessions:
        print(f"\n  ⚠ {len(short_sessions)} sessions shorter than "
              f"{max_time/60:.0f} min (kept anyway):")
        for s, a, dur in short_sessions:
            print(f"    {a} | {s} | {dur:.1f} min")

    print(f"\n  Summary: {len(processed_data)} processed | "
          f"{stats['labeled']} HS-labeled | {stats['no_hs']} without HS | "
          f"{stats['no_label_request']} label-load skipped | "
          f"{stats['error']} errors")
    if trim_stable_start:
        print(f"  Trim:    stable_start applied")
    if trim_to_max_time:
        print(f"  Clip:    max_time = {max_time}s ({max_time/60:.0f} min)")
    if not (trim_stable_start or trim_to_max_time):
        print(f"  Trim:    none (full raw sessions)")

    return processed_data
