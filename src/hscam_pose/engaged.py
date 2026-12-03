"""hscam_pose.engaged — v2 engaged-bout construction  (the notebook's §0.14).

build_engaged_v2_session chains rears and tile checks into engaged bouts for one
session; build_all_engaged_v2 runs it over every session with pose labels.
"""
import numpy as np, pandas as pd

from .bouts import hs_sessions


def build_engaged_v2_session(rears, visits, grooms, triggers, P=None):
    p = dict(RR=20.0, RV=60.0, allow_rear_only=True, unique_consec_tile=True,
             end_on_visit=True, TOL=1e-6)                       # <-- new flag
    if P: p.update(P)
    RR, RV, ARO, UCT, EOV, TOL = p['RR'], p['RV'], p['allow_rear_only'], p['unique_consec_tile'], p['end_on_visit'], p['TOL']
    trig = sorted(float(t) for t in triggers)
    def _ov_trig(g0, g1): return any(g0 - TOL <= t <= g1 + TOL for t in trig)
    ng = sorted([(float(g0), float(g1)) for g0, g1 in grooms if not _ov_trig(g0, g1)])
    ev = [dict(k='R', t0=float(t0), t1=float(t1)) for t0, t1 in rears]
    for t0, t1, tile in visits:
        t0, t1 = float(t0), float(t1)
        tin = [t for t in trig if t0 - TOL <= t <= t1 + TOL]
        has_g = (not tin) and any(g0 < t1 - TOL and g1 > t0 + TOL for g0, g1 in ng)
        ev.append(dict(k='V', t0=t0, t1=t1, tile=str(tile), has_trig=bool(tin),
                       trig_t=(max(tin) if tin else None), has_groom=bool(has_g)))
    ev.sort(key=lambda e: e['t0']); n = len(ev)
    def groom_in_gap(a, b): return any(g1 > a + TOL and g0 < b - TOL for g0, g1 in ng)
    def _bad_tile(t): return (t is None) or (str(t) in ('', 'nan', 'None'))
    bouts = []; cursor = -1e18; i = 0
    while i < n:
        if ev[i]['t0'] <= cursor: i += 1; continue
        chain = [ev[i]]; T = ev[i]; ended_trigger = False; resume = None
        cur_tile = ev[i]['tile'] if ev[i]['k'] == 'V' else None
        while True:
            if T['k'] == 'V' and T['has_trig']:  ended_trigger = True; resume = T['t1']; break
            if T['k'] == 'V' and T['has_groom']: resume = T['t1']; break
            nr = nv = None
            for e in ev:
                if e['t0'] <= T['t1'] + TOL: continue
                if e['k'] == 'R' and nr is None: nr = e
                if e['k'] == 'V' and nv is None: nv = e
                if nr is not None and nv is not None: break
            r_ok = nr is not None and (nr['t0'] - T['t1']) <= RR
            v_ok = nv is not None and (nv['t0'] - T['t1']) <= RV
            if r_ok and v_ok:   cand = nr if nr['t0'] <= nv['t0'] else nv
            elif r_ok:          cand = nr
            elif v_ok:          cand = nv
            else:               resume = T['t1']; break
            if groom_in_gap(T['t1'], cand['t0']):
                ge = [g1 for g0, g1 in ng if g1 > T['t1'] + TOL and g0 < cand['t0'] - TOL]
                resume = max(ge) if ge else T['t1']; break
            if (UCT and cand['k'] == 'V' and not _bad_tile(cur_tile)
                    and not _bad_tile(cand['tile']) and cand['tile'] == cur_tile):
                resume = T['t1']; break
            chain.append(cand); T = cand
            if cand['k'] == 'V': cur_tile = cand['tile']

        # --- NEW: a bout must END on a visit — trim trailing rear(s) after the last visit.
        #     (a trigger-ended bout already ends on its catch-visit, so leave those.)
        #     `cursor` still uses `resume` (the original terminal), so the trimmed
        #     rears are consumed, not re-seeded — output only is trimmed.
        chain_out = chain
        if EOV and not ended_trigger:
            while len(chain_out) > 1 and chain_out[-1]['k'] == 'R':
                chain_out = chain_out[:-1]
        Tend = chain_out[-1]
        # ----------------------------------------------------------------------------
        has_visit = any(e['k'] == 'V' for e in chain_out)
        if len(chain_out) >= 2 and (ARO or has_visit):
            t_start = chain_out[0]['t0']
            t_end = Tend['trig_t'] if (ended_trigger and Tend.get('trig_t') is not None) else Tend['t1']
            tiles = [e['tile'] for e in chain_out if e['k'] == 'V']
            bouts.append(dict(t_start=t_start, t_end=t_end, duration=t_end - t_start,
                              n_rears=sum(e['k'] == 'R' for e in chain_out),
                              n_visits=sum(e['k'] == 'V' for e in chain_out),
                              n_tiles=len(set(tiles)), tiles=';'.join(tiles),
                              start_kind=chain_out[0]['k'], end_kind=Tend['k'],
                              ends_in_trigger=ended_trigger,
                              trigger_times=[Tend['trig_t']] if (ended_trigger and Tend.get('trig_t') is not None) else []))
        cursor = resume if resume is not None else T['t1']       # unchanged: original terminal
        while i < n and ev[i]['t0'] <= cursor: i += 1
    return sorted(bouts, key=lambda b: b['t_start'])
def build_all_engaged_v2(MERGE, VIS, trig_lookup, cohorts=('early_hunting', 'hunting'), P=None, sessions=None):
    hs = sessions if sessions is not None else hs_sessions(MERGE, cohorts)
    out = []; M = MERGE[MERGE.cohort.isin(cohorts)]
    for (coh, a, s), g in M.groupby(['cohort', 'animal', 'session']):
        if (coh, a, s) not in hs: continue
        rears  = [(r.t_start, r.t_end) for r in g[g.label == 'rear_chirp'].itertuples()]
        grooms = [(r.t_start, r.t_end) for r in g[g.label == 'grooming_eating'].itertuples()]
        vv = VIS[(VIS.cohort == coh) & (VIS.animal == a) & (VIS.session.astype(str) == str(s))] if len(VIS) else VIS.iloc[:0]
        visits = [(v.t_start, v.t_end, getattr(v, 'tile', '')) for v in vv.itertuples()]
        for b in build_engaged_v2_session(rears, visits, grooms, list(trig_lookup(coh, s, a) or []), P):
            b.update(cohort=coh, animal=a, session=str(s)); out.append(b)
    cols = ['cohort', 'animal', 'session', 't_start', 't_end', 'duration', 'n_rears', 'n_visits',
            'n_tiles', 'tiles', 'start_kind', 'end_kind', 'ends_in_trigger', 'trigger_times']
    return pd.DataFrame(out, columns=cols) if out else pd.DataFrame(columns=cols)
