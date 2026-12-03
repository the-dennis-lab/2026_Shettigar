"""hscam_pose.pipeline — load sessions through arena, cached; session lookups.

The notebook's §0.5 (run_pipeline_lite, chirp-cache patch), §0.9 (cached loader) and
§0.13 (lookups), plus sess_hours from §0.4.  The cache folder and flags are the
notebook's choices: its CONFIG cell passes them in with configure().
"""
import pickle, hashlib, time

import numpy as np
import pandas as pd

from arena import config, io, preprocess, events, visits, pose
from .state import BUNDLES

# ---- settings, set from the notebook by configure() ------------------------
_SETTINGS    = ('CACHE_DIR', 'USE_CACHE', 'FORCE_RELOAD')
CACHE_DIR    = None               # folder holding the pickled bundles
USE_CACHE    = True
FORCE_RELOAD = False              # True = ignore the cache and re-run the pipeline once

def configure(**settings):
    """Set this module's settings from the notebook's CONFIG cell."""
    unknown = sorted(set(settings) - set(_SETTINGS))
    if unknown:
        raise TypeError(f"unknown setting(s) {unknown}; allowed: {sorted(_SETTINGS)}")
    globals().update(settings)


# ============================================================================
# run_pipeline_lite — everything the event assignment needs, NOTHING it doesn't.
# (identical to run_full_pipeline up to pose; the ivi block is removed)
# ============================================================================
def run_pipeline_lite(ccf_files, *, require_triggers=True, verbose=False):
    hd  = preprocess.load_label_trim_process(ccf_files, add_labels=True, verbose=verbose)
    cc  = events.build_chirp_cache(ccf_files, hunt_data=hd)
    tc  = events.build_trigger_cache(ccf_files, hunt_data=hd)
    rt  = visits.build_release_tiles_map(ccf_files, priority='first')
    hsc = pose.build_hs_label_cache(hd, verbose=verbose)
    fg, fr, sess_hs = pose.detect_rear_groom_bouts(hd, cc, hs_label_cache=hsc, verbose=verbose)
    sess_w_trig = {k for k, v in tc.items() if len(v) > 0}
    keys_complete = (set(hd.keys()) & sess_hs & sess_w_trig) if require_triggers else (set(hd.keys()) & sess_hs)
    return dict(hunt_data=hd, chirp_cache=cc, trigger_cache=tc, rt_map=rt,
                fb_groom=fg, fb_rear=fr, sessions_with_hs=sess_hs, keys_complete=keys_complete)

def summary_lite(b, name):
    fr, fg = b.get('fb_rear'), b.get('fb_groom')
    print(f"[{name:14}] complete keys: {len(b['keys_complete']):3d} | sessions w/ HS: {len(b['sessions_with_hs']):3d}"
          f" | rears: {0 if fr is None else len(fr):5d} | grooms: {0 if fg is None else len(fg):4d}")


# ============================================================================
# patch_chirp_cache_from_chirped — recover chirps for sessions whose source CCF
# had an empty `chirp_loc`, WITHOUT overwriting the source's rear + sound rule.
#
# The rear -> RC decision belongs to pose.py: a rear's [start,end] is padded by
# POSE_CHIRP_EXTEND (=2) frames into [chirp_start_time, chirp_end_time], and
# n_chirps = # RAW chirp times inside that padded window
# (pose.assign_chirps_to_pose_bouts). The OLD notebook version broke this twice:
# it counted chirp-bout MIDPOINTS (not raw chirps) against the UNPADDED span.
#
# Fix: (1) recover raw per-chirp TIMES from the `chirped` column, and
#      (2) recount every rear with the SOURCE function, so the +-2 frame window
#          is honoured and no definition is duplicated in the notebook.
# ============================================================================
def _extract_chirp_times(df, col='chirped'):
    """Raw chirp TIMES: the relative_time of every frame where `col` > 0.

    Returns a chirp_cache-shaped frame with one row per CHIRPING FRAME (raw),
    NOT one row per bout. `assign_chirps_to_pose_bouts` expects raw chirp times.
    """
    if col not in df.columns:
        return pd.DataFrame(columns=['relative_time'])
    on = (df[col].fillna(0) > 0).values
    if not on.any():
        return pd.DataFrame(columns=['relative_time'])
    t = df['relative_time'].values.astype(float)[on]
    return pd.DataFrame({'relative_time': t})


def patch_chirp_cache_from_chirped(bundle, keys=None, verbose=True):
    """For (session, animal) keys with 0 chirps in chirp_loc, rebuild the chirp
    cache from the `chirped` column (RAW chirp times) and recount n_chirps on
    every rear via the SOURCE rule (pose.assign_chirps_to_pose_bouts, +-2 frame
    padded window). Mutates bundle['chirp_cache'] and bundle['fb_rear'] in place;
    returns the patched keys.
    """
    hd = bundle['hunt_data']
    cc = bundle['chirp_cache']
    fr = bundle['fb_rear']
    if keys is None:
        keys = bundle['keys_complete']

    silent_keys = [k for k in keys if len(cc.get(k, [])) == 0]
    if verbose:
        print(f"Patching {len(silent_keys)} silent sessions (0 chirps in chirp_loc)...\n")

    for k in silent_keys:
        if k not in hd:
            continue
        new = _extract_chirp_times(hd[k], col='chirped')
        if len(new) == 0 and 'chirp_bouts' in hd[k].columns:
            new = _extract_chirp_times(hd[k], col='chirp_bouts')
        cc[k] = new
        if verbose:
            print(f"  {k[1]}/{k[0]}: extracted {len(new)} raw chirp frames")

    # recount with the SOURCE function so the +-2 frame padded window is used
    patched = 0
    if fr is not None and len(fr):
        for k in silent_keys:
            s, a = k
            ck = cc.get(k, pd.DataFrame())
            ct = ck['relative_time'].values if len(ck) else np.array([])
            mask = (fr['session'] == s) & (fr['animal'] == a)
            sub = fr[mask]
            if len(sub) == 0:
                continue
            counts = pose.assign_chirps_to_pose_bouts(ct, sub)  # +-2 frame padded
            fr.loc[sub.index, 'n_chirps'] = counts
            patched += int((counts > 0).sum())
    if verbose:
        print(f"\n{patched} rear bouts now have >=1 chirp "
              f"(source rule: +-{pose.POSE_CHIRP_EXTEND} frame padded window, raw chirps)")
    return silent_keys


# ============================================================================
# Cached cohort loader — wraps run_pipeline_lite + patch_chirp_cache_from_chirped
# ============================================================================

def load_cohort(name, sessions, require_triggers):
    key = hashlib.md5(repr((sorted(sessions), bool(require_triggers))).encode()).hexdigest()[:12]
    f   = CACHE_DIR / f'{name}_{key}.pkl'
    if USE_CACHE and f.exists() and not FORCE_RELOAD:
        t0 = time.time(); b = pickle.load(open(f, 'rb'))
        print(f"[{name:14}] CACHED  {f.name}  ({f.stat().st_size/1e6:.0f} MB, {time.time()-t0:.1f}s)")
        return b
    t0 = time.time()
    want = set(sessions)
    ccf  = io.find_ccf_files(base_directory=config.FOLDERNAME,
                             session_list=sorted({s for s, a in want}),
                             animal_list=sorted({a for s, a in want}))
    b = run_pipeline_lite({k: v for k, v in ccf.items() if k in want},
                          require_triggers=require_triggers)
    patch_chirp_cache_from_chirped(b, keys=b['keys_complete'])
    summary_lite(b, name)
    print(f"[{name:14}] BUILT in {time.time()-t0:.0f}s")
    if USE_CACHE:
        try:
            pickle.dump(b, open(f, 'wb'), protocol=4)
            print(f"[{name:14}] cached -> {f.name} ({f.stat().st_size/1e6:.0f} MB)")
        except Exception as e:
            print(f"[{name:14}] !! cache write failed ({e}) — continuing uncached")
    return b


# ---- session lookups: triggers / chirps / duration ----
def trig_lookup(coh, s, a):
    tc = BUNDLES[coh]['trigger_cache'].get((s, a))
    return sorted(float(t) for t in tc['relative_time'].values) if tc is not None and len(tc) else []


def dur_lookup(coh, s, a):
    rt = BUNDLES[coh]['hunt_data'][(s, a)]['relative_time'].values
    return float(rt.max()) - float(rt.min())


def sess_hours(coh, s, a):
    """Session duration in hours from the hunt_data relative_time span."""
    hd = BUNDLES[coh]['hunt_data'].get((s, a))
    if hd is None: return np.nan
    rt = hd['relative_time'].values.astype(float)
    return (float(np.nanmax(rt)) - float(np.nanmin(rt))) / 3600.0
