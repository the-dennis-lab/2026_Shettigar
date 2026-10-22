#!/usr/bin/env python
r"""
organize_data.py — collect everything the 6i notebook needs into one data tree.

WHAT THE NOTEBOOK ACTUALLY READS
--------------------------------
Three independent things, from three places.  Read arena/config.py + arena/io.py
and this is the whole story:

  1. CCF csvs      config.FOLDERNAME = "Z:/data/processed_data/"
                   io.find_ccf_files rglobs it for '*ccf_all_params*.csv',
                   skips 'master_*', and matches the SESSION and ANIMAL strings
                   as substrings OF THE FILENAME.  Returns {(session, animal): Path}.
                   One csv per session.  This file carries the params too --
                   "ccf_all_params" is one thing, not two.

  2. HS-cam pose   config.HS_BASE = "Z:/data/new_format"
                   io.hs_session_folder(session, animal, HS_BASE)
                     ->  HS_BASE/<animal>/<animal>_<YYYY-MM-DD-HH-MM-SS>/
                   and io.load_hs_labels reads exactly three files from it:
                       *hs_index*          (csv: zaber_index -> hs_index)
                       *scores_Grooming*   (.mat, JAABA postprocessed)
                       *scores_Rearing*    (.mat, JAABA postprocessed)
                   NOT beside the CCF.  A different tree entirely.

  3. arena geometry  config.DEFAULT_ARENA_CSV -> zaber_ccf.csv

DESTINATION LAYOUT
------------------
Chosen so the SAME arena functions can read it back with nothing but two paths
changed.  hs/ is not free-form: hs_session_folder builds <animal>/<animal>_<date>
itself, so that structure is mandatory.

    <dest>/
        zaber_ccf.csv
        ccf/<animal>/<original filename>.csv      (find_ccf_files rglobs; nesting is free)
        hs/<animal>/<animal>_<Y-m-d-H-M-S>/       (hs_session_folder; structure is FIXED)
            *hs_index* , *scores_Grooming* , *scores_Rearing*
        _manifest.csv  _survey.csv  _manifest_meta.json

Then in the notebook's §0.1:
        config.FOLDERNAME = str(DATA_DIR / 'ccf')
        config.HS_BASE    = DATA_DIR / 'hs'
(6i already does this when <dest> exists.)

USAGE — three steps, nothing is written until --go
--------------------------------------------------
  python organize_data.py survey --notebook plots_manuscript_hscam_pose_6i.ipynb
  python organize_data.py copy   --notebook ... --dest "Z:\papers\2026_Shettigar\data"
  python organize_data.py copy   --notebook ... --dest "..." --go
  python organize_data.py verify --dest "..." --selftest

`verify --selftest` is the one that matters: it points io.find_ccf_files and
io.hs_session_folder AT THE COPY and checks every session still resolves, which
is the only real proof the tree is usable.

The session list is read FROM THE NOTEBOOK, never duplicated here, so the two
cannot drift.  Point --notebook at src/hscam/sessions.py later if you move them.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

HS_FILES = ['*hs_index*', '*scores_Grooming*', '*scores_Rearing*']
SKIP_NAMES = {'thumbs.db', 'desktop.ini', '.ds_store'}


# ---------------------------------------------------------------------------
# session list — parsed out of the notebook, not executed
# ---------------------------------------------------------------------------
def load_sessions(path: Path):
    """{cohort: [(session, animal), ...]} from a .ipynb or a .py."""
    if path.suffix == '.ipynb':
        nb = json.loads(path.read_text(encoding='utf-8'))
        blobs = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    else:
        blobs = [path.read_text(encoding='utf-8')]
    out = {}
    for src in blobs:
        if 'SESSIONS_RAW' not in src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            for tgt in node.targets:
                if (isinstance(tgt, ast.Subscript)
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == 'SESSIONS_RAW'):
                    try:
                        key = ast.literal_eval(tgt.slice)
                        val = ast.literal_eval(node.value)
                    except ValueError:
                        continue
                    out[key] = [tuple(x) for x in val]
    if not out:
        sys.exit(f"ERROR: no SESSIONS_RAW assignments found in {path}")
    return out


def import_arena(arena_src, arena_ccf):
    if arena_src:
        sys.path.insert(0, str(arena_src))
    try:
        from arena import config, io as aio                      # noqa: N813
    except ImportError as e:
        sys.exit(f"ERROR: cannot import arena ({e})\n"
                 f"       pass --arena-src <ns_sandbox/src> or set ARENA_SRC")
    if arena_ccf:
        config.load_arena(str(arena_ccf), verbose=False)
    return config, aio


def sha256(path: Path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(chunk), b''):
            h.update(blk)
    return h.hexdigest()


def human(n):
    n = float(n)
    for u in ('B', 'KB', 'MB', 'GB', 'TB'):
        if n < 1024 or u == 'TB':
            return f"{n:.0f}{u}" if u == 'B' else f"{n:.1f}{u}"
        n /= 1024


def hs_folder_name(session, animal):
    """Mirror io._session_to_folder_name — the destination MUST match it."""
    return f"{animal}_{session.replace('T', '-').replace('_', '-')}"


# ---------------------------------------------------------------------------
def resolve(config, aio, wanted, verbose=True):
    """-> (ccf{key:Path}, hs{key:{label:Path|None}}, hs_dirs{key:Path})"""
    ccf = aio.find_ccf_files(base_directory=config.FOLDERNAME,
                             session_list=sorted({s for s, _ in wanted}),
                             animal_list=sorted({a for _, a in wanted}),
                             verbose=verbose)
    ccf = {k: Path(v) for k, v in ccf.items() if k in wanted}

    hs, hs_dirs = {}, {}
    for (s, a) in sorted(wanted):
        folder = Path(aio.hs_session_folder(s, a, config.HS_BASE))
        hs_dirs[(s, a)] = folder
        got = {}
        for pat in HS_FILES:
            hits = sorted(folder.glob(pat)) if folder.exists() else []
            got[pat] = hits[0] if hits else None
        hs[(s, a)] = got
    return ccf, hs, hs_dirs


def plan_copies(ccf, hs, hs_dirs, dest: Path, all_hs_files: bool):
    """[(src, dst, label, animal, session)]"""
    plan = []
    for (s, a), src in sorted(ccf.items()):
        plan.append((src, dest / 'ccf' / a / src.name, 'ccf', a, s))
    for (s, a), got in sorted(hs.items()):
        out = dest / 'hs' / a / hs_folder_name(s, a)
        if all_hs_files and hs_dirs[(s, a)].exists():
            for f in sorted(hs_dirs[(s, a)].iterdir()):
                if f.is_file() and f.name.lower() not in SKIP_NAMES:
                    plan.append((f, out / f.name, 'hs', a, s))
        else:
            for pat, src in got.items():
                if src is not None:
                    plan.append((src, out / src.name, 'hs', a, s))
    return plan


def report_resolution(wanted, ccf, hs, hs_dirs, cohort_of):
    miss_ccf = sorted(wanted - set(ccf))
    print(f"CCF resolved : {len(ccf)}/{len(wanted)}")
    for s, a in miss_ccf:
        print(f"   NO CCF   {a:<5s} {s}   [{cohort_of[(s, a)]}]")
    complete = [k for k, g in hs.items() if all(v is not None for v in g.values())]
    nofolder = [k for k in hs if not hs_dirs[k].exists()]
    partial = [k for k, g in hs.items()
               if hs_dirs[k].exists() and any(v is None for v in g.values())]
    print(f"HS  complete : {len(complete)}/{len(wanted)}   "
          f"(no folder: {len(nofolder)}, partial: {len(partial)})")
    for s, a in sorted(nofolder):
        print(f"   NO HS DIR  {a:<5s} {s}  -> {hs_dirs[(s, a)]}")
    for s, a in sorted(partial):
        gone = [p.strip('*') for p, v in hs[(s, a)].items() if v is None]
        print(f"   HS PARTIAL {a:<5s} {s}  missing {gone}")
    if not complete:
        print("   !! no session has complete HS labels — check --arena-src / HS_BASE")
    print("\n   a session with no HS files loads, but carries NO POSE: it will be\n"
          "   excluded by hs_sessions() and produce no rear/groom bouts.\n")
    return miss_ccf, complete, nofolder, partial


# ---------------------------------------------------------------------------
def cmd_survey(args):
    sessions = load_sessions(Path(args.notebook))
    wanted = {tuple(x) for v in sessions.values() for x in v}
    cohort_of = {tuple(x): c for c, v in sessions.items() for x in v}
    print(f"sessions from {args.notebook}")
    for c, v in sessions.items():
        print(f"   {c:<16s} {len(v)} sessions, {len({a for _, a in v})} animals")
    print(f"   total {len(wanted)} unique (session, animal)\n")

    config, aio = import_arena(args.arena_src, args.arena_ccf)
    print(f"config.FOLDERNAME = {config.FOLDERNAME}")
    print(f"config.HS_BASE    = {config.HS_BASE}\n")
    ccf, hs, hs_dirs = resolve(config, aio, wanted)
    report_resolution(wanted, ccf, hs, hs_dirs, cohort_of)

    rows = []
    for (s, a) in sorted(wanted):
        c = ccf.get((s, a))
        rows.append(dict(cohort=cohort_of[(s, a)], animal=a, session=s, kind='ccf',
                         present=bool(c), bytes=c.stat().st_size if c else -1,
                         path=str(c) if c else ''))
        for pat, f in hs[(s, a)].items():
            rows.append(dict(cohort=cohort_of[(s, a)], animal=a, session=s,
                             kind=pat.strip('*'), present=bool(f),
                             bytes=f.stat().st_size if f else -1,
                             path=str(f) if f else str(hs_dirs[(s, a)])))
    dest = Path(args.dest) if args.dest else Path.cwd()
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / '_survey.csv'
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    tot = sum(r['bytes'] for r in rows if r['bytes'] > 0)
    by = {}
    for r in rows:
        if r['bytes'] > 0:
            by[r['kind']] = by.get(r['kind'], 0) + r['bytes']
    print(f"{sum(1 for r in rows if r['present'])}/{len(rows)} expected files present")
    for k, v in sorted(by.items(), key=lambda x: -x[1]):
        print(f"   {k:<18s} {human(v):>9s}")
    print(f"\ntotal to copy ~ {human(tot)}")
    print(f"wrote {out}")
    if args.all_hs_files:
        extra = sum(f.stat().st_size for k in wanted if hs_dirs[k].exists()
                    for f in hs_dirs[k].iterdir() if f.is_file())
        print(f"(--all-hs-files would copy the whole HS folders: {human(extra)})")


def cmd_copy(args):
    sessions = load_sessions(Path(args.notebook))
    wanted = {tuple(x) for v in sessions.values() for x in v}
    cohort_of = {tuple(x): c for c, v in sessions.items() for x in v}
    config, aio = import_arena(args.arena_src, args.arena_ccf)
    ccf, hs, hs_dirs = resolve(config, aio, wanted)
    miss_ccf, complete, nofolder, partial = report_resolution(
        wanted, ccf, hs, hs_dirs, cohort_of)

    dest = Path(args.dest)
    plan = plan_copies(ccf, hs, hs_dirs, dest, args.all_hs_files)
    arena_csv = Path(args.arena_ccf) if args.arena_ccf else Path(config.DEFAULT_ARENA_CSV)
    if arena_csv.exists():
        plan.insert(0, (arena_csv, dest / 'zaber_ccf.csv', 'arena', '-', '-'))
    else:
        print(f"!! arena csv not found at {arena_csv} — pass --arena-ccf")

    if not plan:
        sys.exit("nothing to copy")
    total = sum(p[0].stat().st_size for p in plan)
    by = {}
    for _s, _d, lab, _a, _ss in plan:
        by[lab] = by.get(lab, 0) + 1
    print(f"files to copy : {len(plan)}   " + "  ".join(f"{k}={v}" for k, v in sorted(by.items())))
    print(f"total size    : {human(total)}")
    print(f"destination   : {dest}")

    if not args.go:
        print("\n--- DRY RUN (nothing written).  Add --go to copy. ---")
        for src, dst, lab, _a, _s in plan[:args.show]:
            print(f"   [{lab:<5s}] {human(src.stat().st_size):>9s}  {src}\n"
                  f"            -> {dst}")
        if len(plan) > args.show:
            print(f"   ... and {len(plan)-args.show} more")
        return

    rows, copied, skipped, failed = [], 0, 0, 0
    for n, (src, dst, lab, a, s) in enumerate(plan, 1):
        try:
            size = src.stat().st_size
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_size == size and not args.force:
                rows.append(dict(animal=a, session=s, label=lab, bytes=size,
                                 sha256=sha256(dst) if args.hash else '',
                                 src=str(src), dst=str(dst), status='already-present'))
                skipped += 1
                continue
            shutil.copy2(src, dst)
            if dst.stat().st_size != size:
                raise OSError(f"size mismatch: {dst.stat().st_size} != {size}")
            digest = sha256(dst) if args.hash else ''
            if args.hash and digest != sha256(src):
                raise OSError("sha256 mismatch after copy")
            rows.append(dict(animal=a, session=s, label=lab, bytes=size, sha256=digest,
                             src=str(src), dst=str(dst), status='copied'))
            copied += 1
        except Exception as e:                                   # noqa: BLE001
            failed += 1
            rows.append(dict(animal=a, session=s, label=lab, bytes=-1, sha256='',
                             src=str(src), dst=str(dst), status=f'FAILED: {e}'))
            print(f"   FAILED {src}  ({e})")
        if n % 10 == 0 or n == len(plan):
            print(f"   {n}/{len(plan)}  copied={copied} skipped={skipped} failed={failed}")

    man = dest / '_manifest.csv'
    with open(man, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['animal', 'session', 'label', 'bytes',
                                           'sha256', 'src', 'dst', 'status'])
        w.writeheader(); w.writerows(rows)
    (dest / '_manifest_meta.json').write_text(json.dumps(dict(
        written=datetime.now().isoformat(timespec='seconds'),
        notebook=str(Path(args.notebook).resolve()),
        src_foldername=str(config.FOLDERNAME), src_hs_base=str(config.HS_BASE),
        sessions_requested=len(wanted), ccf_resolved=len(ccf),
        hs_complete=len(complete),
        missing_ccf=[f"{a}/{s}" for s, a in miss_ccf],
        missing_hs=[f"{a}/{s}" for s, a in sorted(nofolder)],
        partial_hs=[f"{a}/{s}" for s, a in sorted(partial)],
        files=len(rows), copied=copied, skipped=skipped, failed=failed), indent=2),
        encoding='utf-8')
    print(f"\ncopied={copied}  already-present={skipped}  failed={failed}")
    print(f"manifest -> {man}")
    print(f"\nNEXT:  python organize_data.py verify --dest \"{dest}\" --selftest "
          f"--arena-src \"{args.arena_src}\"")


def cmd_verify(args):
    dest = Path(args.dest)
    man = dest / '_manifest.csv'
    if not man.exists():
        sys.exit(f"no manifest at {man} — run `copy --go` first")
    rows = list(csv.DictReader(open(man, encoding='utf-8')))
    ok = bad = gone = unhashed = 0
    for r in rows:
        p = Path(r['dst'])
        if not p.exists():
            print(f"   MISSING  {p}"); gone += 1; continue
        if not r['sha256']:
            unhashed += 1; continue
        if sha256(p) == r['sha256']:
            ok += 1
        else:
            print(f"   CHANGED  {p}"); bad += 1
    print(f"{len(rows)} manifest rows: ok={ok} changed={bad} missing={gone} "
          f"unhashed={unhashed}")

    rc = 1 if (bad or gone) else 0
    if args.selftest:
        if not args.notebook:
            sys.exit("--selftest needs --notebook")
        print("\n--- SELFTEST: can the arena functions read the COPY? ---")
        config, aio = import_arena(args.arena_src, dest / 'zaber_ccf.csv')
        config.FOLDERNAME = str(dest / 'ccf')
        config.HS_BASE = dest / 'hs'
        sessions = load_sessions(Path(args.notebook))
        wanted = {tuple(x) for v in sessions.values() for x in v}
        ccf, hs, hs_dirs = resolve(config, aio, wanted, verbose=False)
        comp = [k for k, g in hs.items() if all(v is not None for v in g.values())]
        print(f"   find_ccf_files on the copy  : {len(ccf)}/{len(wanted)}")
        print(f"   complete HS folders in copy : {len(comp)}/{len(wanted)}")
        for s, a in sorted(wanted - set(ccf)):
            print(f"      CCF MISSING IN COPY  {a}/{s}")
        if len(ccf) < len(wanted):
            rc = 1
        else:
            print("   OK — the copied tree resolves every requested session.")
            print(f"\n   point the notebook at it:  set HSCAM_ROOT to {dest.resolve().parent}")
    sys.exit(rc)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p, nb=True):
        if nb:
            p.add_argument('--notebook', required=True,
                           help='6i .ipynb (or a .py) defining SESSIONS_RAW')
        p.add_argument('--arena-src', default=os.environ.get('ARENA_SRC'),
                       help='path to ns_sandbox/src (or set ARENA_SRC)')
        p.add_argument('--arena-ccf', default=os.environ.get('ARENA_CCF'),
                       help='zaber_ccf.csv (default: config.DEFAULT_ARENA_CSV)')
        p.add_argument('--all-hs-files', action='store_true',
                       help='copy every file in each HS folder, not just the three read')

    s = sub.add_parser('survey', help='resolve every session and report what exists')
    common(s); s.add_argument('--dest', default=None)
    s.set_defaults(func=cmd_survey)

    c = sub.add_parser('copy', help='copy into the data tree')
    common(c)
    c.add_argument('--dest', required=True)
    c.add_argument('--go', action='store_true', help='actually copy (default: dry run)')
    c.add_argument('--force', action='store_true')
    c.add_argument('--hash', action='store_true', default=True)
    c.add_argument('--no-hash', dest='hash', action='store_false')
    c.add_argument('--show', type=int, default=20)
    c.set_defaults(func=cmd_copy)

    v = sub.add_parser('verify', help='re-hash, and optionally re-resolve against the copy')
    v.add_argument('--dest', required=True)
    v.add_argument('--selftest', action='store_true',
                   help='point find_ccf_files / hs_session_folder at the copy')
    v.add_argument('--notebook')
    v.add_argument('--arena-src', default=os.environ.get('ARENA_SRC'))
    v.set_defaults(func=cmd_verify)

    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
