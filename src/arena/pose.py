"""
arena.pose — label-based bout detection for grooming and rearing.

TRIMMED COPY. Only what plots_manuscript_hscam_pose_6i.ipynb reaches is kept;
the untrimmed module lives in ns_sandbox (commit in ../ARENA_VERSION.txt).
Removed here: apply_groom_filter and its two private helpers, and
GROOM_MIN_KEEP_DURATION -- a grooming filter the notebook never calls.

Operates on the `grooming` / `rearing` columns that arena.io.add_pose_labels
attaches during preprocessing. Only sessions loaded with add_labels=True have
them.

The HS-aware merging trick
--------------------------
A grooming bout does not end just because DLC dropped a frame. The animal may
have groomed continuously for 5 s while DLC has a 10-frame gap in the middle
(a typical tracking dropout). Without help that bout would split in two.

When a frame_no jump exceeds `frame_jump_tolerance`, the detector checks the
underlying HS-cam labels through the hs_index mapping. If the HS frames inside
the gap are continuously positive for the behaviour, the bout extends across
it as one; otherwise it breaks normally. This is why the raw HS arrays are
loaded a second time here, on top of the per-frame columns preprocess already
attached -- the columns alone cannot say what happened during a gap.

Functions
---------
detect_pose_bouts_hs_aware(df, label_column, hs_data=None, ...)
    Per-session detector. Returns (bouts_df, n_excluded). Pass the hs_data
    triple (hs_index_array, grooming_labels, rearing_labels) to enable
    HS-aware merging; pass None for plain DLC-only detection.

assign_chirps_to_pose_bouts(chirp_times, pose_df)
    Per bout, counts chirps inside [chirp_start_time, chirp_end_time] -- the
    bout extended by POSE_CHIRP_EXTEND frames on both sides, so a chirp firing
    1-2 frames before or after a rear still counts toward it.

build_hs_label_cache(hunt_data, hs_base=None, verbose=False)
    Loads the HS label triple once per session. Pass the result to
    detect_rear_groom_bouts to avoid loading twice.

detect_rear_groom_bouts(hunt_data, chirp_cache, hs_label_cache=None, ...)
    Runs the detector on every session that has HS labels. Grooming first;
    rearing with grooming frames excluded, so the two are mutually exclusive
    and grooming wins on overlap. Returns (fb_groom, fb_rear, sessions_with_hs).
"""

import numpy as np
import pandas as pd

from arena import config
from arena.io import load_hs_labels, hs_session_folder


# =============================================================================
# Module-level constants — knobs specific to pose-bout detection
# =============================================================================
POSE_MIN_FRAMES         = 2     # min n_labeled_frames to keep a bout
POSE_FRAME_JUMP_TOL     = 4     # frame_no jump triggering HS-aware merge check
POSE_GAP_MERGE          = 1     # short label==0 gap allowed inside a bout
POSE_CHIRP_EXTEND       = 2     # frames past end_time -> chirp_end_time buffer


# =============================================================================
# 1. Internal helper — check HS-cam label continuity across a CCF gap
# =============================================================================
def _hs_labels_continuous(frame_nos, gap_start_idx, gap_end_idx,
                            hs_index_array, behavior_labels):
    """
    Return True iff the HS-cam behavior labels are continuously positive
    across the CCF gap from frame_nos[gap_start_idx] to frame_nos[gap_end_idx].

    Algorithm:
      * Convert ccf frame numbers to zaber indices (frame_no - 1)
      * Look up the HS frame index for each end via hs_index_array
      * If both ends have valid HS indices and the after > before, slice
        behavior_labels[hs_before-1 : hs_after-1] and check .all()
    """
    n_hs = len(behavior_labels)
    z_before = int(frame_nos[gap_start_idx]) - 1
    z_after  = int(frame_nos[gap_end_idx])  - 1
    if z_before < 0 or z_before >= len(hs_index_array): return False
    if z_after  < 0 or z_after  >= len(hs_index_array): return False

    hs_before = hs_index_array[z_before]
    hs_after  = hs_index_array[z_after]
    if hs_before == -1 or hs_after == -1: return False
    if hs_after <= hs_before:              return False

    start_idx = max(0, hs_before - 1)
    end_idx   = min(n_hs, hs_after - 1)
    if end_idx <= start_idx: return False

    return bool(behavior_labels[start_idx:end_idx].all())


# =============================================================================
# 2. Per-session detector
# =============================================================================
def detect_pose_bouts_hs_aware(df, label_column,
                                 hs_data=None,
                                 *,
                                 exclude_if_column=None,
                                 min_frames=POSE_MIN_FRAMES,
                                 frame_jump_tolerance=POSE_FRAME_JUMP_TOL,
                                 gap_merge=POSE_GAP_MERGE,
                                 chirp_extend_frames=POSE_CHIRP_EXTEND,
                                 time_column='relative_time',
                                 speed_column='corrected_speed_m_s',
                                 x_column='animal_x',
                                 y_column='animal_y',
                                 frame_column='frame_no'):
    """
    Detect bouts from a binary label column with optional HS-aware merging
    across DLC tracking gaps.

    Parameters
    ----------
    df : pd.DataFrame
        Processed session df with the named columns and a binary
        `label_column` (`'grooming'` or `'rearing'`, values 0/1/NaN).
    label_column : str
        Column to detect bouts on. Frames where this is 1 are labeled.
    hs_data : tuple | None
        (hs_index_array, grooming_labels, rearing_labels) from
        arena.io.load_hs_labels. If None, no HS-aware merging is done — bouts
        break at any frame_no jump > frame_jump_tolerance.
    exclude_if_column : str | None
        If given, frames where both label_column AND this column are 1 are
        treated as label==0. Used to make grooming/rearing mutually
        exclusive (pass exclude_if_column='grooming' when detecting rearing
        to make grooming "win" on overlap).
    min_frames : int
        Minimum n_labeled_frames in a bout (after merging). Bouts with fewer
        are dropped.
    frame_jump_tolerance : int
        DLC frame_no jumps > this trigger an HS-aware merge attempt; without
        HS data they always break the bout.
    gap_merge : int
        How many short label==0 frames to tolerate inside a bout before
        breaking it. Default 1.
    chirp_extend_frames : int
        Frames added before start_time AND after end_time when computing
        chirp_start_time / chirp_end_time. Lets a chirp firing 1-2 frames
        before or after a bout still count toward it. The extended window
        is what assign_chirps_to_pose_bouts uses.
    *_column : str
        Column name overrides (rarely needed).

    Returns
    -------
    bouts_df : pd.DataFrame
        Columns: start_time, end_time, duration, chirp_start_time,
                 chirp_end_time, n_frames, n_labeled_frames, label_frac,
                 mean_speed, frac_stationary, mean_x, mean_y, drift_m,
                 start_frame, end_frame.
        chirp_*_time columns flank [start_time, end_time] by
        chirp_extend_frames frames on each side. Empty df if no bouts.
    n_excluded : int
        Frames excluded due to exclude_if_column. 0 if not using exclusion.
    """
    df_reset = df.reset_index(drop=True)
    if label_column not in df_reset.columns:
        return pd.DataFrame(), 0

    labels = df_reset[label_column].values.copy().astype(float)

    n_excluded = 0
    if exclude_if_column and exclude_if_column in df_reset.columns:
        ex_vals = df_reset[exclude_if_column].values
        conflict = (labels == 1) & (ex_vals == 1)
        n_excluded = int(np.nansum(conflict))
        labels[conflict] = 0

    times  = df_reset[time_column].values
    frames = df_reset[frame_column].values
    n = len(df_reset)
    if n == 0:
        return pd.DataFrame(), n_excluded

    speeds = (df_reset[speed_column].values if speed_column in df_reset.columns
              else np.zeros(n))
    x_vals = (df_reset[x_column].values if x_column in df_reset.columns
              else np.zeros(n))
    y_vals = (df_reset[y_column].values if y_column in df_reset.columns
              else np.zeros(n))

    has_hs = hs_data is not None
    if has_hs:
        hs_index_array, grooming_labels, rearing_labels = hs_data
        if label_column == 'grooming':
            behavior_labels = grooming_labels
        elif label_column == 'rearing':
            behavior_labels = rearing_labels
        else:
            # Unknown label column for HS-aware merge; degrade to no-HS mode
            has_hs = False
            behavior_labels = None
    else:
        hs_index_array = behavior_labels = None

    # --- Step 1: walk forward, accumulating bouts with HS-aware merging ---
    raw_bouts = []
    i = 0
    while i < n:
        if labels[i] != 1:
            i += 1
            continue

        bout_indices = [i]
        j = i + 1

        while j < n:
            frame_gap = frames[j] - frames[bout_indices[-1]]

            if frame_gap > frame_jump_tolerance:
                # Big gap. Try to merge across it via HS continuity.
                if has_hs and labels[j] == 1 and _hs_labels_continuous(
                        frames, bout_indices[-1], j,
                        hs_index_array, behavior_labels):
                    bout_indices.append(j)
                    j += 1
                    continue
                break

            if labels[j] == 1:
                bout_indices.append(j)
                j += 1
            else:
                # Try to look ahead a few frames for the next labeled frame
                merged = False
                for look in range(1, gap_merge + 2):
                    if j + look >= n:
                        break
                    if frames[j + look] - frames[bout_indices[-1]] > frame_jump_tolerance:
                        # Forward jump too big — only merge if HS-continuous
                        if has_hs and labels[j + look] == 1 and _hs_labels_continuous(
                                frames, bout_indices[-1], j + look,
                                hs_index_array, behavior_labels):
                            for k in range(j, j + look + 1):
                                if k < n:
                                    bout_indices.append(k)
                            j = j + look + 1
                            merged = True
                            break
                        break
                    if labels[j + look] == 1:
                        # Short label==0 gap; absorb into bout
                        for k in range(j, j + look + 1):
                            if k < n:
                                bout_indices.append(k)
                        j = j + look + 1
                        merged = True
                        break
                if not merged:
                    break

        raw_bouts.append(bout_indices)
        i = j

    # --- Step 2: filter by minimum labeled-frame count, build output rows ---
    rows = []
    for bout_indices in raw_bouts:
        n_labeled = sum(1 for idx in bout_indices if labels[idx] == 1)
        if n_labeled < min_frames:
            continue

        bt = times[bout_indices]
        bs = speeds[bout_indices]
        bx = x_vals[bout_indices]
        by = y_vals[bout_indices]
        bf = frames[bout_indices]

        first_idx = bout_indices[0]
        last_idx  = bout_indices[-1]
        ext_end_idx   = min(last_idx + chirp_extend_frames, n - 1)
        ext_start_idx = max(first_idx - chirp_extend_frames, 0)

        rows.append({
            'start_time':       float(bt[0]),
            'end_time':         float(bt[-1]),
            'duration':         float(bt[-1] - bt[0]),
            'chirp_start_time': float(times[ext_start_idx]),
            'chirp_end_time':   float(times[ext_end_idx]),
            'n_frames':         len(bout_indices),
            'n_labeled_frames': int(n_labeled),
            'label_frac':       float(n_labeled / len(bout_indices)),
            'mean_speed':       float(np.nanmean(bs)),
            'frac_stationary':  float((bs <= 0.001).sum() / len(bout_indices)),
            'mean_x':           float(np.nanmean(bx)),
            'mean_y':           float(np.nanmean(by)),
            'drift_m':          float(np.sqrt((bx[-1] - bx[0])**2 +
                                                (by[-1] - by[0])**2)
                                       * config.ZABER_TO_MM / 1000),
            'start_frame':      int(bf[0]),
            'end_frame':        int(bf[-1]),
        })

    if not rows:
        return pd.DataFrame(), n_excluded
    return pd.DataFrame(rows).reset_index(drop=True), n_excluded


# =============================================================================
# 3. Chirp assignment to pose bouts
# =============================================================================
def assign_chirps_to_pose_bouts(chirp_times, pose_df):
    """
    For each pose bout, count chirps inside [chirp_start_time, chirp_end_time].

    Both ends are extended past the actual bout endpoints by
    `chirp_extend_frames` frames (default 2), so a chirp firing 1-2 frames
    before/after the bout still counts toward it. This correction matters
    for high-frame-rate video where a chirp can land 1 frame outside the
    detected rear due to label timing jitter.

    Backward compatibility: if pose_df lacks a `chirp_start_time` column
    (older detector output), `start_time` is used instead.

    Parameters
    ----------
    chirp_times : np.ndarray
        Chirp timestamps for the session (e.g. chirp_cache[(sess,ani)]
        ['relative_time'].values).
    pose_df : pd.DataFrame
        Output of detect_pose_bouts_hs_aware.

    Returns
    -------
    np.ndarray
        Length len(pose_df), int. Counts paired by row index.
    """
    if len(pose_df) == 0:
        return np.array([], dtype=int)
    if chirp_times is None or len(chirp_times) == 0:
        return np.zeros(len(pose_df), dtype=int)

    if 'chirp_start_time' in pose_df.columns:
        starts = pose_df['chirp_start_time'].values
    else:
        starts = pose_df['start_time'].values
    ends = pose_df['chirp_end_time'].values
    counts = np.zeros(len(pose_df), dtype=int)
    for i in range(len(pose_df)):
        counts[i] = int(((chirp_times >= starts[i]) &
                          (chirp_times <= ends[i])).sum())
    return counts


# =============================================================================
# 4. HS label cache builder (option B from the design discussion)
# =============================================================================
def build_hs_label_cache(hunt_data, hs_base=None, verbose=False):
    """
    Load HS-cam labels for every session in hunt_data once.

    Parameters
    ----------
    hunt_data : dict[(sess, ani) -> pd.DataFrame]
    hs_base : str | Path | None
        Root of HS-cam tree. None -> config.HS_BASE.
    verbose : bool
        Print per-session load result.

    Returns
    -------
    dict[(sess, ani) -> tuple | None]
        Each value is (hs_index_array, grooming_labels, rearing_labels) for
        sessions that have HS-cam data, or None for sessions that don't.
    """
    if hs_base is None:
        hs_base = config.HS_BASE

    cache = {}
    n_loaded = n_missing = 0
    for key in hunt_data.keys():
        sess, ani = key
        folder = hs_session_folder(sess, ani, hs_base)
        if not folder.exists():
            cache[key] = None
            n_missing += 1
            if verbose:
                print(f"  no HS  {ani}/{sess[-8:]}: folder missing")
            continue
        try:
            result = load_hs_labels(folder)
            if result[0] is None:
                cache[key] = None
                n_missing += 1
                if verbose:
                    print(f"  no HS  {ani}/{sess[-8:]}: missing {result[3]}")
            else:
                cache[key] = result[:3]
                n_loaded += 1
                if verbose:
                    print(f"  ok     {ani}/{sess[-8:]}: HS labels loaded")
        except Exception as e:
            cache[key] = None
            n_missing += 1
            if verbose:
                print(f"  error  {ani}/{sess[-8:]}: {e}")

    print(f"build_hs_label_cache: {n_loaded}/{len(hunt_data)} sessions have HS labels")
    return cache


# =============================================================================
# 5. Per-session pipeline — groom + rear bouts across all sessions
# =============================================================================
def detect_rear_groom_bouts(hunt_data, chirp_cache,
                              hs_label_cache=None,
                              *,
                              hs_base=None,
                              min_frames=POSE_MIN_FRAMES,
                              frame_jump_tolerance=POSE_FRAME_JUMP_TOL,
                              gap_merge=POSE_GAP_MERGE,
                              chirp_extend_frames=POSE_CHIRP_EXTEND,
                              verbose=False):
    """
    Run pose-bout detection on every session in hunt_data that has HS labels.

    Two passes per session:
      * grooming  — detect_pose_bouts_hs_aware on label_column='grooming'
      * rearing   — detect_pose_bouts_hs_aware on label_column='rearing',
                     with exclude_if_column='grooming' so grooming wins on
                     any frame where both fired.

    Per-bout chirp counts are added (n_chirps column) by looking up
    chirp_cache. session and animal columns are added for cross-session work.

    Parameters
    ----------
    hunt_data : dict[(sess, ani) -> pd.DataFrame]
    chirp_cache : dict[(sess, ani) -> pd.DataFrame] | None
        From arena.events.build_chirp_cache. If None, n_chirps is set to 0
        for every bout.
    hs_label_cache : dict | None
        From build_hs_label_cache. If None, builds it on the fly.
    hs_base : str | Path | None
        Only used if hs_label_cache is None. Default config.HS_BASE.
    min_frames, frame_jump_tolerance, gap_merge, chirp_extend_frames
        Forwarded to detect_pose_bouts_hs_aware.
    verbose : bool
        Print per-session bout counts.

    Returns
    -------
    fb_groom : pd.DataFrame
        Concatenated grooming bouts across all sessions, with session and
        animal columns added. Plus n_chirps column.
    fb_rear : pd.DataFrame
        Same shape, for rearing.
    sessions_with_hs : set[(sess, ani)]
        Keys of sessions that had HS labels.
    """
    if hs_label_cache is None:
        hs_label_cache = build_hs_label_cache(hunt_data, hs_base=hs_base,
                                                verbose=False)

    groom_dfs = []
    rear_dfs  = []
    sessions_with_hs = set()

    for key, df in hunt_data.items():
        if 'rearing' not in df.columns or df['rearing'].isna().all():
            # add_labels=False or HS-cam wasn't loaded for this session
            continue
        sessions_with_hs.add(key)

        hs_data = hs_label_cache.get(key)
        sess, ani = key

        gb, _ = detect_pose_bouts_hs_aware(
            df, 'grooming', hs_data,
            min_frames=min_frames,
            frame_jump_tolerance=frame_jump_tolerance,
            gap_merge=gap_merge,
            chirp_extend_frames=chirp_extend_frames,
        )
        rb, _ = detect_pose_bouts_hs_aware(
            df, 'rearing', hs_data,
            exclude_if_column='grooming',
            min_frames=min_frames,
            frame_jump_tolerance=frame_jump_tolerance,
            gap_merge=gap_merge,
            chirp_extend_frames=chirp_extend_frames,
        )

        # Chirp counts per bout
        if chirp_cache is not None and key in chirp_cache:
            ct = chirp_cache[key]['relative_time'].values
        else:
            ct = np.array([])

        if not gb.empty:
            gb['n_chirps'] = assign_chirps_to_pose_bouts(ct, gb)
            gb['session'] = sess
            gb['animal']  = ani
            groom_dfs.append(gb)
        if not rb.empty:
            rb['n_chirps'] = assign_chirps_to_pose_bouts(ct, rb)
            rb['session'] = sess
            rb['animal']  = ani
            rear_dfs.append(rb)

        if verbose:
            print(f"  {ani}/{sess[-8:]}: groom={len(gb)}, rear={len(rb)}")

    fb_groom = (pd.concat(groom_dfs, ignore_index=True)
                if groom_dfs else _empty_pose_df())
    fb_rear  = (pd.concat(rear_dfs, ignore_index=True)
                if rear_dfs  else _empty_pose_df())
    print(f"detect_rear_groom_bouts: {len(sessions_with_hs)} HS sessions, "
          f"{len(fb_groom)} groom bouts, {len(fb_rear)} rear bouts")
    return fb_groom, fb_rear, sessions_with_hs


def _empty_pose_df():
    """Empty schema for groom/rear bout dataframes (with session/animal cols)."""
    cols = ['start_time','end_time','duration','chirp_start_time','chirp_end_time',
            'n_frames','n_labeled_frames','label_frac','mean_speed',
            'frac_stationary','mean_x','mean_y','drift_m',
            'start_frame','end_frame','n_chirps','session','animal']
    return pd.DataFrame({c: pd.Series(dtype='object') for c in cols})
