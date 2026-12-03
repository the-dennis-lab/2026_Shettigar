"""hscam_pose.bouts — chirp bouts, visits, the merging labeller, per-session processing.

The notebook's §0.6 (canonical definition functions), §0.7 (hs_sessions), §0.11
(merging labeller + build_merged) and §0.12 (process_all), moved here unchanged.

The thresholds come from hscam_pose.params; the loaded data (BUNDLES, SESS,
REL_BY_ANIMAL, TILEXY) from hscam_pose.state.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .params import (CHIRP_RADIUS_MM, CHIRP_GAP_S, REAR_CLAIM_TAU_S, MIN_VISIT_S,
                     INCLUDE_SILENT_REARS, ZMM, PR2, GROOM_MIN_S, VISIT_BY)
from .state import BUNDLES, SESS, REL_BY_ANIMAL, TILEXY

# ---- settings, set from the notebook by configure() ------------------------
#   Only process_all(save_rasters=True) reads these, to name its files.
_SETTINGS = ('out_dir', 'TODAY')
out_dir   = None
TODAY     = None

def configure(**settings):
    """Set this module's settings from the notebook's CONFIG cell."""
    unknown = sorted(set(settings) - set(_SETTINGS))
    if unknown:
        raise TypeError(f"unknown setting(s) {unknown}; allowed: {sorted(_SETTINGS)}")
    globals().update(settings)


# ============================================================================
# §3  Canonical definition functions — used by EVERY section below
# ============================================================================

def cluster_chirp_bouts(chirp_times, hd,
                        radius_mm=CHIRP_RADIUS_MM, max_gap_s=CHIRP_GAP_S):
    """Rule A2 — merge chirps into bouts by TIME **and** POSITION (both must hold).

        (a) t[m] - t[m-1] <= max_gap_s        (no silence)
        (b) ||p(t[m]) - p(t[i])|| <= radius   (hasn't moved off the anchor)

    Applied to the LEFTOVER chirps only (those no rear claimed).
    Returns [(t_start, t_mid, t_end, n_chirps, x, y), ...]
    """
    t = np.sort(np.asarray(chirp_times, dtype=float))
    if len(t) == 0 or hd is None or len(hd) == 0:
        return []
    rt = hd['relative_time'].values.astype(float)
    ax = hd['animal_x'].values.astype(float)
    ay = hd['animal_y'].values.astype(float)
    idx = np.clip(np.searchsorted(rt, t), 0, len(rt) - 1)
    cx, cy = ax[idx], ay[idx]
    r2 = (radius_mm * ZMM) ** 2
    bouts, i = [], 0
    while i < len(t):
        ax0, ay0 = cx[i], cy[i]
        j = i + 1
        while j < len(t):
            if (t[j] - t[j - 1]) > max_gap_s:
                break
            if (cx[j] - ax0) ** 2 + (cy[j] - ay0) ** 2 > r2:
                break
            j += 1
        sl = slice(i, j)
        bouts.append((float(t[i]), float(np.median(t[sl])), float(t[j - 1]),
                      int(j - i), float(np.mean(cx[sl])), float(np.mean(cy[sl]))))
        i = j
    return bouts


def detect_visits(hd, tiles):
    """Rule B — maximal intervals within PROX_RADIUS of a tile, >= MIN_VISIT_S.
    Returns [(tile, t0, t1), ...] sorted by t0.  (Chirps are NOT considered here.)"""
    if hd is None or not tiles:
        return []
    t = hd['relative_time'].values.astype(float)
    x = hd['animal_x'].values.astype(float)
    y = hd['animal_y'].values.astype(float)
    out = []
    for tl in tiles:
        if tl not in TILEXY:
            continue
        tx, ty = TILEXY[tl]
        inside = ((x - tx) ** 2 + (y - ty) ** 2) <= PR2
        if not inside.any():
            continue
        d = np.diff(inside.astype(int))
        st = np.where(d == 1)[0] + 1
        en = np.where(d == -1)[0] + 1
        if inside[0]:
            st = np.r_[0, st]
        if inside[-1]:
            en = np.r_[en, len(inside) - 1]
        for i0, i1 in zip(st, en):
            if t[i1] - t[i0] >= MIN_VISIT_S:
                out.append((tl, float(t[i0]), float(t[i1])))
    return sorted(out, key=lambda v: v[1])


def chirp_times_of(cc):
    """ALL raw chirp times for a session."""
    if cc is None or len(cc) == 0:
        return np.array([])
    if 'relative_time' in cc.columns:
        return np.sort(cc['relative_time'].values.astype(float))
    if 'start_time' in cc.columns:
        return np.sort(cc['start_time'].values.astype(float))
    return np.array([])


def rear_spans_of(bundle, s, a):
    """ALL rear bouts for a session (silent ones included), sorted."""
    FR = bundle.get('fb_rear')
    if FR is None or not len(FR):
        return []
    fr = FR[(FR['session'] == s) & (FR['animal'] == a)]
    return sorted((float(r0), float(r1))
                  for r0, r1 in zip(fr['start_time'], fr['end_time']))


def release_tiles_of(bundle, s, a):
    """Release tiles for a session. Exploration has none -> reuse that animal's
    HUNTING release tiles so the same physical locations are compared."""
    rt = bundle.get('rt_map', {}).get((s, a))
    if rt:
        return {str(t) for t in rt if str(t) in TILEXY}
    return REL_BY_ANIMAL.get(a, set())


# ---- Rule A: every chirp belongs to exactly ONE bout ------------------------
def assign_chirps(bundle, s, a, hd, tau=REAR_CLAIM_TAU_S):
    """A1: rears claim chirps inside their span.  A2: the rest cluster into bouts.

    NOTE: 'claiming' fixes only BOUT MEMBERSHIP. The chirp still happened, and it
    still counts for anything defined by LOCATION (see qualify_visits).

    Returns (RC, R, cb_left, ct, claimed, stats)
      RC      [(r0, r1, n_claimed), ...]   rear bouts with >= 1 chirp
      R       [(r0, r1, 0), ...]           silent rear bouts
      cb_left chirp bouts built from the LEFTOVER chirps
      ct      ALL raw chirp times          (used to qualify visits)
      claimed bool mask over ct
    """
    ct = chirp_times_of(bundle['chirp_cache'].get((s, a)))
    rears = rear_spans_of(bundle, s, a)

    claimed = np.zeros(len(ct), dtype=bool)
    RC, R = [], []
    for (r0, r1) in rears:
        m = (ct >= r0 - tau) & (ct <= r1 + tau)
        n = int(m.sum())
        if n > 0:
            claimed |= m
            RC.append((r0, r1, n))
        else:
            R.append((r0, r1, 0))

    cb_left = cluster_chirp_bouts(ct[~claimed], hd)
    stats = dict(n_chirps=int(len(ct)), n_claimed=int(claimed.sum()),
                 n_left=int((~claimed).sum()), n_rears=len(rears),
                 n_RC=len(RC), n_R=len(R), n_bouts=len(cb_left))
    return RC, R, cb_left, ct, claimed, stats


def qualify_visits(visits, ct):
    """Rule B — a visit is a TILE CHECK iff >= 1 RAW chirp is inside its span.
    Bout membership is irrelevant: a rear + sound qualifies it, a bout-chirp
    qualifies it."""
    if len(ct) == 0:
        return []
    return [v for v in visits if np.any((ct >= v[1]) & (ct <= v[2]))]


def build_event_stream(bundle, cohort, s, a):
    """THE canonical event stream: time-ordered [(state, t_start, t_end), ...].

    Emitted labels: RC, V_rel, V_other, C_in, C_out, T  (+ R if enabled).
    TRANSITION states are STATES_TRANS — C_in is emitted but never chained.

    An RC on a release tile lies INSIDE the V_rel span, so the stream reads
    V_rel -> RC -> V_rel.  That is intended.
    """
    hd = bundle['hunt_data'].get((s, a))
    if hd is None or len(hd) == 0:
        return None
    rel   = release_tiles_of(bundle, s, a)
    other = [t for t in TILEXY if t not in rel]

    RC, R, cb_left, ct, claimed, stats = assign_chirps(bundle, s, a, hd)

    # Rule B — qualify by RAW chirps (rear + sounds count too)
    V_rel   = qualify_visits(detect_visits(hd, rel),   ct)
    V_other = qualify_visits(detect_visits(hd, other), ct)

    inside = lambda tm, sp: any(v0 <= tm <= v1 for _, v0, v1 in sp)

    # Rule C — label each LEFTOVER chirp bout by WHERE it happened
    ev, n_cin, n_cout, n_abs = [], 0, 0, 0
    for b in cb_left:
        tm = b[1]
        if inside(tm, V_rel):
            ev.append(('C_in', b[0], b[2])); n_cin += 1
        elif inside(tm, V_other):
            n_abs += 1                        # absorbed into that V_other
        else:
            ev.append(('C_out', b[0], b[2])); n_cout += 1

    ev += [('RC', r0, r1) for (r0, r1, _n) in RC]      # regardless of location
    if INCLUDE_SILENT_REARS:
        ev += [('R', r0, r1) for (r0, r1, _n) in R]
    ev += [('V_rel',   v[1], v[2]) for v in V_rel]
    ev += [('V_other', v[1], v[2]) for v in V_other]
    tc = bundle['trigger_cache'].get((s, a))
    if tc is not None and len(tc):
        ev += [('T', float(t), float(t)) for t in tc['relative_time'].values]
    ev.sort(key=lambda e: e[1])

    # how many RC bouts happened ON a release tile? (they split V_rel->V_rel)
    n_rc_on_rel = sum(1 for (r0, r1, _n) in RC
                      if any(v[1] <= 0.5*(r0+r1) <= v[2] for v in V_rel))

    t0, t1 = float(hd['relative_time'].min()), float(hd['relative_time'].max())
    return dict(events=ev, dur_h=(t1 - t0) / 3600.0,
                n_chirp_bouts=len(cb_left),
                n_C_in=n_cin, n_C_out=n_cout, n_absorbed_V_other=n_abs,
                n_V_rel=len(V_rel), n_V_other=len(V_other), n_RC_on_rel=n_rc_on_rel,
                rel_tiles=rel, visits_rel=V_rel, visits_other=V_other, **stats)


# Sessions with head-scan/pose labels = >=1 rear_chirp or grooming_eating bout.
def hs_sessions(MERGE, cohorts=('early_hunting','hunting')):
    """Sessions WITH head-scan / pose labels = at least one rear_chirp or
       grooming_eating bout.  These are the only sessions eligible for bout
       processing; sessions with no pose labels are excluded everywhere."""
    m = MERGE[(MERGE.cohort.isin(cohorts)) &
              (MERGE.label.isin(['rear_chirp', 'grooming_eating']))]
    return set(map(tuple, m[['cohort', 'animal', 'session']].drop_duplicates().values.tolist()))


# ============================================================================
# §NEW-1  merging labeller + consolidation
# ============================================================================

def _overlap(a0,a1,b0,b1): return (a0<=b1) and (b0<=a1)

def _expand(lo, hi, events):
    used, rem, ch = [], list(events), True
    while ch:
        ch, keep = False, []
        for (e0,e1) in rem:
            if _overlap(lo,hi,e0,e1): lo,hi=min(lo,e0),max(hi,e1); used.append((e0,e1)); ch=True
            else: keep.append((e0,e1))
        rem = keep
    return lo, hi, used

def groom_spans_of(bundle, s, a):
    FG=bundle.get('fb_groom')
    if FG is None or not len(FG): return []
    fg=FG[(FG.session==s)&(FG.animal==a)]
    return sorted((float(g0),float(g1)) for g0,g1 in zip(fg.start_time,fg.end_time))

def label_chirp_bouts(chirp_bouts, rears, grooms, rel_visits, groom_min_s=GROOM_MIN_S, visit_by=VISIT_BY):
    rows=[]
    for bi,b in enumerate(chirp_bouts):
        c0,tmid,c1=float(b[0]),float(b[1]),float(b[2]); n=int(b[3]) if len(b)>3 else 0
        x=float(b[4]) if len(b)>4 else np.nan; y=float(b[5]) if len(b)>5 else np.nan
        g_over=[g for g in grooms if _overlap(c0,c1,g[0],g[1])]
        g_long=[g for g in g_over if (g[1]-g[0])>=groom_min_s]
        r_over=[r for r in rears if _overlap(c0,c1,r[0],r[1])]
        v_in=([v for v in rel_visits if _overlap(c0,c1,v[1],v[2])] if visit_by=='overlap'
              else [v for v in rel_visits if v[1]<=tmid<=v[2]])
        m0,m1=c0,c1; mg=mr=[]
        if g_long: label='grooming_eating'; m0,m1,mg=_expand(c0,c1,g_long)
        elif r_over: label='rear_chirp'; m0,m1,mr=_expand(c0,c1,rears)
        elif v_in: label='visit_chirp'
        else: label='chirp_outside_release'
        rt=any(_overlap(m0,m1,r[0],r[1]) for r in rears)
        lt=any(_overlap(m0,m1,g[0],g[1]) for g in grooms if (g[1]-g[0])>=groom_min_s)
        rows.append(dict(bout_idx=bi,label=label,t_start=m0,t_end=m1,duration=m1-m0,
            chirp_start=c0,chirp_mid=tmid,chirp_end=c1,chirp_duration=c1-c0,n_chirps=n,x_mm=x,y_mm=y,
            was_extended=bool((m0<c0)or(m1>c1)),n_merged_grooms=len(mg),n_merged_rears=len(mr),
            overlaps_rear=bool(r_over),contested=bool(rt and lt),in_release_visit=bool(v_in),
            visit_tile=(v_in[0][0] if v_in else None)))
    spans=[(r['t_start'],r['t_end']) for r in rows]
    for i,r in enumerate(rows):
        r['merge_collision']=any(j!=i and _overlap(r['t_start'],r['t_end'],o0,o1) for j,(o0,o1) in enumerate(spans))
    return rows

def consolidate_bouts(rows, rears, grooms, groom_min_s=GROOM_MIN_S):
    from collections import defaultdict
    by=defaultdict(list)
    for r in rows: by[r['label']].append(r)
    out=[]
    for label,g in by.items():
        g=sorted(g,key=lambda r:r['t_start']); cur=None
        for r in g:
            if cur is None: cur=dict(label=label,t_start=r['t_start'],t_end=r['t_end'],n_chirps=r['n_chirps'],n_src=1,src=[int(r['bout_idx'])])
            elif r['t_start']<=cur['t_end']:
                cur['t_end']=max(cur['t_end'],r['t_end']); cur['n_chirps']+=r['n_chirps']; cur['n_src']+=1; cur['src'].append(int(r['bout_idx']))
            else: out.append(cur); cur=dict(label=label,t_start=r['t_start'],t_end=r['t_end'],n_chirps=r['n_chirps'],n_src=1,src=[int(r['bout_idx'])])
        if cur: out.append(cur)
    out.sort(key=lambda r:r['t_start'])
    for i,r in enumerate(out):
        r['bout_id']=i; r['duration']=r['t_end']-r['t_start']; r['t_mid']=0.5*(r['t_start']+r['t_end'])
        r['n_rears']=sum(1 for a0,b0 in rears if _overlap(r['t_start'],r['t_end'],a0,b0))
        r['n_grooms']=sum(1 for a0,b0 in grooms if _overlap(r['t_start'],r['t_end'],a0,b0))
        r['contested']=bool(r['n_rears']>0 and any(_overlap(r['t_start'],r['t_end'],a0,b0) and (b0-a0)>=groom_min_s for a0,b0 in grooms))
        r['source_bout_idxs']=';'.join(map(str,r['src'])); r['n_source_chirp_bouts']=r['n_src']
    for i,r in enumerate(out):
        r['cross_type_overlap']=any(j!=i and r['label']!=o['label'] and _overlap(r['t_start'],r['t_end'],o['t_start'],o['t_end']) for j,o in enumerate(out))
    return out


# ============================================================================
# §NEW-2  build_merged — intact visit track + cluster + merge/assign + consolidate
# ============================================================================
_CCOLS=['cohort','animal','session','bout_id','label','t_start','t_end','duration','t_mid',
        'n_chirps','n_source_chirp_bouts','source_bout_idxs','n_rears','n_grooms','contested','cross_type_overlap']
_VCOLS=['cohort','animal','session','visit_id','tile','t_start','t_end','duration','n_raw_chirps',
        'n_grooming_eating','n_rear_chirp','n_visit_chirp','n_chirp_outside']

def build_merged(bundle, cohort, s, a):
    hd=bundle['hunt_data'].get((s,a))
    if hd is None or len(hd)==0: return None
    ct=chirp_times_of(bundle['chirp_cache'].get((s,a)))
    rel=release_tiles_of(bundle,s,a)
    V_rel=qualify_visits(detect_visits(hd,rel), ct)          # STEP 1 intact visit track
    cb=cluster_chirp_bouts(ct,hd)                           # STEP 2 all chirps -> bouts
    cb_mm=[(b[0],b[1],b[2],b[3],b[4]/ZMM,b[5]/ZMM) for b in cb]
    rears=rear_spans_of(bundle,s,a); grooms=groom_spans_of(bundle,s,a)
    rows=label_chirp_bouts(cb_mm,rears,grooms,V_rel)        # STEP 3 merge + assign
    cons=consolidate_bouts(rows,rears,grooms)
    for r in rows: r['cohort']=cohort; r['animal']=a; r['session']=s
    for r in cons: r['cohort']=cohort; r['animal']=a; r['session']=s
    LABdf=pd.DataFrame(rows); CONS=pd.DataFrame(cons)
    if len(CONS): CONS=CONS[_CCOLS]
    vrows=[]
    for vi,(tile,v0,v1) in enumerate(V_rel):
        ins=CONS[(CONS.t_mid>=v0)&(CONS.t_mid<=v1)] if len(CONS) else CONS
        c=lambda L:int((ins.label==L).sum()) if len(ins) else 0
        vrows.append(dict(cohort=cohort,animal=a,session=s,visit_id=vi,tile=tile,t_start=v0,t_end=v1,duration=v1-v0,
            n_raw_chirps=int(((ct>=v0)&(ct<=v1)).sum()),n_grooming_eating=c('grooming_eating'),
            n_rear_chirp=c('rear_chirp'),n_visit_chirp=c('visit_chirp'),n_chirp_outside=c('chirp_outside_release')))
    VIS=pd.DataFrame(vrows)
    if len(VIS): VIS=VIS[_VCOLS]
    meta=dict(n_chirps=int(len(ct)),n_chirp_bouts=len(cb),n_rears=len(rears),n_grooms=len(grooms),
              n_V_rel=len(V_rel),n_consolidated=len(CONS))
    return LABdf,CONS,VIS,meta


# ============================================================================
# §NEW-4  process ALL sessions — diagnostic + rasters (no CSVs)
# ============================================================================
SAVE_RASTERS = False    # needs 6g cell 19 (raster_ethogram/raster_clustering/accounting_bar),
                        # which is intentionally not carried over — no final figure uses it.

def process_all(save_rasters=SAVE_RASTERS):
    merged, visits, diag = [], [], []
    for (coh, s, a) in SESS:
        out = build_merged(BUNDLES[coh], coh, s, a)
        if out is None:
            diag.append(dict(cohort=coh,animal=a,session=s,n_raw=0,n_clustered=0,n_consolidated=0,n_unassigned=0,ok=False,note='no data'))
            continue
        LAB, CONS, VIS, META = out
        ct = np.sort(chirp_times_of(BUNDLES[coh]['chirp_cache'].get((s,a))))
        n_raw=len(ct); n_lab=int(LAB['n_chirps'].sum()) if len(LAB) else 0; n_cons=int(CONS['n_chirps'].sum()) if len(CONS) else 0
        # every raw chirp inside exactly one (disjoint, time-sorted) chirp-bout window?
        if len(LAB) and n_raw:
            cs=LAB['chirp_start'].values; ce=LAB['chirp_end'].values
            idx=np.clip(np.searchsorted(cs, ct, side='right')-1, 0, len(ce)-1)
            covered=(ct>=cs[idx]) & (ct<=ce[idx])
            n_unassigned=int((~covered).sum())
        else:
            n_unassigned=n_raw
        ok=bool(n_raw==n_lab==n_cons and n_unassigned==0)
        diag.append(dict(cohort=coh,animal=a,session=s,n_raw=n_raw,n_clustered=n_lab,
                         n_consolidated=n_cons,n_unassigned=n_unassigned,ok=ok,note=''))
        if len(CONS): merged.append(CONS)
        if len(VIS):  visits.append(VIS)
        if save_rasters and len(CONS):
            tag=f"{coh}_{a}_{s}".replace(':','')
            try:
                f=raster_ethogram(BUNDLES[coh],s,a,CONS,VIS,LAB,f'{coh} · {a} {s} — ethogram (merging design)')
                f.savefig(out_dir/f"ethogram_{tag}_{TODAY}.png",dpi=130,bbox_inches='tight'); plt.close(f)
                f=raster_clustering(BUNDLES[coh],s,a,LAB,f'{coh} · {a} {s} — chirps clustered into bouts')
                f.savefig(out_dir/f"clustering_{tag}_{TODAY}.png",dpi=130,bbox_inches='tight'); plt.close(f)
                if ok:   # accounting bar asserts completeness; only draw for clean sessions
                    f,_=accounting_bar(CONS,n_raw,f'{coh} · {a} {s} — where did all {n_raw} chirps go?')
                    f.savefig(out_dir/f"accounting_{tag}_{TODAY}.png",dpi=130,bbox_inches='tight'); plt.close(f)
            except Exception as e:
                plt.close('all'); print(f"  [raster skipped for {coh} {a} {s}: {e}]")
    MERGE_ALL=pd.concat(merged,ignore_index=True) if merged else pd.DataFrame()
    VIS_ALL=pd.concat(visits,ignore_index=True) if visits else pd.DataFrame()
    DIAG_DF=pd.DataFrame(diag)
    return MERGE_ALL, VIS_ALL, DIAG_DF

