"""hscam_pose.paths — find the data tree, load the arena, make the output folder.

The notebook's §0.1, moved here unchanged apart from being wrapped in setup().

    TWO ROOTS, configured separately, because they live in different places.

      REPO_ROOT   this git repo: notebooks/ and src/.  The notebook finds it
                  by walking up from its own folder and passes it in.
      DATA_DIR    the shared data tree: zaber_ccf.csv + ccf/ + hs/.
                  Its drive letter / mount name differs
                  between machines, so it is deliberately NOT hard-coded.
      OUT_ROOT    figures, written to <OUT_ROOT>/<YYYYMMDD>/.

    One-time setup per machine: copy local_paths.template.py in the repo root to
    local_paths.py and edit the two paths.  local_paths.py is gitignored, so nobody's
    drive letter is ever committed.  $HSCAM_DATA / $HSCAM_OUT override.

    ARENA.  src/arena is the vendored arena package; its provenance is recorded in
    src/ARENA_VERSION.txt.  $ARENA_SRC overrides, for working against a live checkout.
"""
import os, sys
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace


def setup(repo_root, verbose=True):
    """Resolve the paths, import and load arena, point it at the data tree and create
    today's output folder.

    Returns a namespace with REPO_ROOT, DATA_DIR, OUT_ROOT, ARENA_CCF, ARENA_SRC,
    CCF_ROOT, HS_ROOT, TODAY and out_dir.
    """
    REPO_ROOT = Path(repo_root)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))            # so `import local_paths` finds it
    try:
        import local_paths as _lp
    except ModuleNotFoundError:
        _lp = None

    def _resolve(env, attr, default=None):
        v = os.environ.get(env) or getattr(_lp, attr, None) or default
        if v is None:
            raise RuntimeError(
                f"{attr} is not configured.\n"
                f"  Copy {REPO_ROOT / 'local_paths.template.py'}\n"
                f"    to {REPO_ROOT / 'local_paths.py'}   and set {attr},\n"
                f"  or set the {env} environment variable.")
        return Path(v)

    DATA_DIR  = _resolve('HSCAM_DATA', 'DATA_DIR')
    OUT_ROOT  = _resolve('HSCAM_OUT',  'OUT_ROOT', REPO_ROOT / 'outputs')
    ARENA_CCF = DATA_DIR / 'zaber_ccf.csv'

    # ---- arena: the vendored copy inside this repo ------------------------------
    ARENA_SRC = Path(os.environ.get('ARENA_SRC') or REPO_ROOT / 'src')
    if not (ARENA_SRC / 'arena').is_dir():
        raise RuntimeError(
            f"no `arena` package under {ARENA_SRC}.\n"
            f"  Expected the vendored copy at {REPO_ROOT / 'src' / 'arena'}, "
            f"or set $ARENA_SRC.")
    if str(ARENA_SRC) not in sys.path:
        sys.path.insert(0, str(ARENA_SRC))

    from arena import config

    if not ARENA_CCF.exists():
        raise FileNotFoundError(
            f"{ARENA_CCF} not found, so DATA_DIR ({DATA_DIR}) is not the data tree.\n"
            f"  Check DATA_DIR in {REPO_ROOT / 'local_paths.py'}.")
    config.load_arena(str(ARENA_CCF), verbose=False)

    # ---- point arena at the data tree ------------------------------------------
    #   Two separate trees, per arena/config.py:
    #     config.FOLDERNAME  CCF csvs      io.find_ccf_files rglobs for *ccf_all_params*.csv
    #     config.HS_BASE     HS-cam labels io.hs_session_folder -> <animal>/<animal>_<Y-m-d-H-M-S>/
    #   The data tree holds <data>/ccf and <data>/hs in exactly those shapes, so
    #   nothing but these two assignments is needed.
    CCF_ROOT = DATA_DIR / 'ccf'
    HS_ROOT  = DATA_DIR / 'hs'
    if not (CCF_ROOT.is_dir() and HS_ROOT.is_dir()):
        raise FileNotFoundError(
            f"expected both {CCF_ROOT} and {HS_ROOT} to exist.\n"
            f"  Point DATA_DIR at the data tree.")
    config.FOLDERNAME = str(CCF_ROOT)
    config.HS_BASE    = HS_ROOT

    # ---- output ----------------------------------------------------------------
    TODAY   = datetime.now().strftime('%Y%m%d')
    out_dir = Path(OUT_ROOT) / TODAY
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"[paths] repo        : {REPO_ROOT}")
        print(f"[paths] arena src   : {ARENA_SRC}"
              f"{'  <- vendored in repo' if ARENA_SRC == REPO_ROOT / 'src' else '  <- $ARENA_SRC override'}")
        print(f"[paths] data        : {DATA_DIR}")
        print(f"[paths] arena ccf   : {ARENA_CCF}")
        print(f"[paths] ccf root    : {config.FOLDERNAME}")
        print(f"[paths] hs  root    : {config.HS_BASE}")
        print(f"[paths] figures     : {out_dir}")

    return SimpleNamespace(REPO_ROOT=REPO_ROOT, DATA_DIR=DATA_DIR, OUT_ROOT=OUT_ROOT,
                           ARENA_CCF=ARENA_CCF, ARENA_SRC=ARENA_SRC, CCF_ROOT=CCF_ROOT,
                           HS_ROOT=HS_ROOT, TODAY=TODAY, out_dir=out_dir)
