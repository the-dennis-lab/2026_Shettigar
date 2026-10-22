"""
arena.config — cross-cutting constants and arena geometry loader.

TRIMMED COPY. Only what plots_manuscript_hscam_pose_6i.ipynb reaches is kept;
the untrimmed module lives in ns_sandbox (commit in ../ARENA_VERSION.txt).
Removed here: the colour helpers (animal_palette, batch_palette,
animal_to_batch, COHORT_COLORS, GROUP_COLORS) — the notebook has its own
palette in §0.2 — plus DUMP_BASE and the centre/periphery geometry
(ARENA_CENTER_X/Y, RADIUS_INNER, corner_tiles, edge_tiles), which nothing in
this analysis uses.

Edit this file when:
  * data paths change (FOLDERNAME, HS_BASE)
  * session timing windows change (MAX_TIME, SCAN_WINDOW)
  * arena geometry changes (proximity_radius, ZABER_PER_MM)

NOT in this file — notebook-local, because they change per analysis:
  * session lists, animal lists, cohort definitions
  * figure colours and output paths

NOT in this file — lives in the relevant module instead:
  * pose-bout knobs (POSE_MIN_FRAMES, POSE_CHIRP_EXTEND, ...) -> arena.pose
  * trim/load behaviour (trim flags, max_time override)       -> arena.preprocess

PATHS AND THIS REPO.  FOLDERNAME and HS_BASE below still hold the original
Z:/data/... defaults. Notebook §0.1 overwrites both at runtime to point at
<repo>/data/ccf and <repo>/data/hs, so this file is never edited for the repo
copy and re-trimming cannot clobber your paths.

Usage in a notebook:
    from arena import config
    config.load_arena('<repo>/data/zaber_ccf.csv')   # once, before anything else
"""

from pathlib import Path
import pandas as pd

# =============================================================================
# 1. PATHS
# =============================================================================
# Raw CCF csv root — find_ccf_files walks this for *ccf_all_params*.csv files.
FOLDERNAME = "Z:/data/processed_data/"

# HS-cam labels root. Per-session folders live at HS_BASE / <animal> / <folder>.
HS_BASE = Path("Z:/data/new_format")

# Default arena CSV. load_arena() reads this if no path is passed.
DEFAULT_ARENA_CSV = Path(__file__).resolve().parent.parent.parent / "data" / "zaber_ccf.csv"


# =============================================================================
# 2. SESSION TIMING (defaults — can be overridden per-call in preprocess.py)
# =============================================================================
MAX_TIME    = 40 * 60   # seconds — default trim window after stable_start
SCAN_WINDOW = 5 * 60    # seconds — first-N-min window for find_stable_start


# =============================================================================
# 3. ARENA GEOMETRY (zaber units; 1 mm = ZABER_PER_MM zaber units)
# =============================================================================
ZABER_PER_MM     = 142
ZABER_TO_MM      = 1.0 / ZABER_PER_MM     # convenience inverse

# "On-tile" proximity radius. ~50 mm — used by visit detection.
proximity_radius = 7200                    # zaber units

# Minimum visit duration for tile-visit detection (seconds).
MIN_VISIT_DURATION = 0.5

# Tracking-gap policy. Per-frame dt across a frame_no jump > MAX_GAP_FRAMES
# is not credited to dwell, and visits/bouts break across such gaps.
# In this trimmed copy nothing reads it except the load_arena() summary print;
# it is kept so that summary stays truthful about the loaded configuration.
MAX_GAP_FRAMES = 4


# =============================================================================
# 4. ARENA LOADER (call once per notebook, before using other modules)
# =============================================================================
# These are populated by load_arena(). Until then, accessing any of them
# raises RuntimeError with an instructive message.
zaber_ccf          = None    # DataFrame of tile coordinates
all_tile_names     = None    # list of tile names in CSV order
tile_name_to_number = None   # dict {tile_name -> 1-indexed sequential number}


def load_arena(csv_path=None, verbose=True):
    """
    Load the arena tile CSV and populate module-level globals.

    Call once per notebook session, before importing other arena modules.
    Subsequent calls reload (use this if you switch rigs mid-session).

    Parameters
    ----------
    csv_path : str | Path | None
        Path to a zaber_ccf-style CSV. Must contain at least the columns
        'name', 'ls' (x), 'ax3' (y). If None, uses DEFAULT_ARENA_CSV.
    verbose : bool
        Print a one-line summary on success.

    Returns
    -------
    pandas.DataFrame
        The loaded zaber_ccf (also assigned to module-level globals).
    """
    global zaber_ccf, all_tile_names, tile_name_to_number

    path = Path(csv_path) if csv_path is not None else DEFAULT_ARENA_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"Arena CSV not found at {path}. Pass csv_path explicitly to "
            f"config.load_arena(), or fix DEFAULT_ARENA_CSV in arena/config.py."
        )

    df = pd.read_csv(path)
    required = {'name', 'ls', 'ax3'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Arena CSV at {path} is missing required columns: {sorted(missing)}. "
            f"Got columns: {list(df.columns)}"
        )

    zaber_ccf = df
    all_tile_names = df['name'].tolist()
    tile_name_to_number = {name: idx + 1 for idx, name in enumerate(all_tile_names)}

    if verbose:
        print(f"arena.config: loaded {len(df)} tiles from {path}")
        print(f"  proximity_radius = {proximity_radius} zaber "
              f"({proximity_radius * ZABER_TO_MM:.1f} mm)")
        print(f"  MAX_TIME = {MAX_TIME}s ({MAX_TIME/60:.0f} min)   "
              f"MAX_GAP_FRAMES = {MAX_GAP_FRAMES}")

    return df


def require_arena():
    """
    Internal helper: other arena modules call this at the top of any function
    that uses zaber_ccf to give a clear error if load_arena() hasn't been called.
    """
    if zaber_ccf is None:
        raise RuntimeError(
            "Arena not loaded. Call `arena.config.load_arena()` at the top of "
            "your notebook before using other arena modules."
        )
    return zaber_ccf
