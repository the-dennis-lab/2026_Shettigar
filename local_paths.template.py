# ===========================================================================
#  local_paths.py — the paths that differ between machines.  NOT in git.
#
#  SETUP, once per machine: copy this file to `local_paths.py` in the same
#  folder (the repo root) and edit the two paths below.  That is the whole
#  configuration — nothing else in the repo contains a path.
#
#  Why this file exists.  The code lives in this git repo, which can be cloned
#  to any folder on any machine.  The data and the figures live on shared
#  storage, which is mounted under a different drive letter or name on every
#  machine.  Hard-coding either one into the notebooks would break the other,
#  and committing one person's drive letter would break everyone else's clone.
#  So: the repo locates itself automatically, and asks this file where the data
#  is.  Because `local_paths.py` is gitignored, each machine keeps its own and
#  no path ever gets committed.
#
#  The HSCAM_DATA and HSCAM_OUT environment variables, if set, override this.
# ===========================================================================

# ---- the data tree ---------------------------------------------------------
#   Expected to contain zaber_ccf.csv, ccf/, hs/ and the small input CSVs.
#   Built by scripts/organize_data.py — see the Data section of README.md.
#   Windows: use a raw string, r'Z:\...', so the backslashes are literal.
DATA_DIR = r'Z:\papers\2026_Shettigar\data'

# ---- where figures are written ---------------------------------------------
#   Each run writes <OUT_ROOT>/<YYYYMMDD>/...  Point this at a local folder
#   instead if you would rather not write to the share.
OUT_ROOT = r'Z:\papers\2026_Shettigar\outputs'
