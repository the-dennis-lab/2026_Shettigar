"""
arena.io — file discovery and label loading.

Pure I/O. No transformation, no analysis. Three functions:

  find_ccf_files(base_dir, sessions, animals)
      Walk base_dir for *ccf_all_params*.csv files, match against the given
      session and animal lists. Returns {(session, animal): Path}.

  load_hs_labels(session_folder)
      Read HS-cam grooming/rearing labels from a per-session folder.
      Returns (hs_index_array, grooming_labels, rearing_labels, missing_files).

  add_pose_labels(df, hs_index_array, grooming_labels, rearing_labels)
      Align HS-cam labels onto a CCF dataframe by frame number, adding
      'grooming' and 'rearing' columns (0/1/NaN).

Folder layout assumed by load_hs_labels:
    <HS_BASE>/<animal>/<animal>_<YYYY-MM-DD-HH-MM-SS>/
        ├── *hs_index*.csv
        ├── *scores_Grooming*.mat
        └── *scores_Rearing*.mat
"""

from pathlib import Path
import ast
import numpy as np
import pandas as pd
import scipy.io as sio


# =============================================================================
# 1. CCF file discovery
# =============================================================================
def find_ccf_files(base_directory, session_list, animal_list, verbose=True):
    """
    Walk `base_directory` for ccf_all_params CSV files matching any
    (session, animal) pair from the given lists.

    Skips files starting with 'master_' (those are aggregate exports).
    First match wins per (session, animal) — duplicates are ignored.

    Parameters
    ----------
    base_directory : str | Path
        Root to walk recursively.
    session_list : list[str]
        Session ID strings to match (substring match against filenames),
        e.g. '2023-08-28T09_35_32'.
    animal_list : list[str]
        Animal IDs to match (substring), e.g. 'b12'.
    verbose : bool
        Print a one-line summary.

    Returns
    -------
    dict[tuple[str, str], Path]
        {(session, animal): csv_path}
    """
    base_path = Path(base_directory)
    if not base_path.exists():
        raise FileNotFoundError(f"base_directory does not exist: {base_path}")

    ccf_files = {}
    for csv_file in base_path.rglob('*ccf_all_params*.csv'):
        if csv_file.name.startswith('master_'):
            continue
        filename = csv_file.name
        matched_session = next((s for s in session_list if s in filename), None)
        if matched_session is None:
            continue
        matched_animal = next((a for a in animal_list if a in filename), None)
        if matched_animal is None:
            continue
        key = (matched_session, matched_animal)
        if key not in ccf_files:
            ccf_files[key] = csv_file

    if verbose:
        n_sess = len({s for s, a in ccf_files.keys()})
        n_anis = len({a for s, a in ccf_files.keys()})
        print(f"find_ccf_files: {len(ccf_files)} files for "
              f"{n_sess} sessions, {n_anis} animals")
    return ccf_files


# =============================================================================
# 2. HS-cam folder helpers (private)
# =============================================================================
def _session_to_folder_name(session_str, animal):
    """'2023-08-28T09_35_32' + 'b12' -> 'b12_2023-08-28-09-35-32'."""
    folder_date = session_str.replace('T', '-').replace('_', '-')
    return f"{animal}_{folder_date}"


def _find_file_in_folder(folder_path, pattern):
    """Glob `pattern` in `folder_path`, return the first match or None."""
    matches = list(folder_path.glob(pattern))
    return matches[0] if matches else None


def hs_session_folder(session, animal, hs_base):
    """
    Resolve the per-session HS-cam folder.

    Parameters
    ----------
    session : str
        Session ID, e.g. '2023-08-28T09_35_32'.
    animal : str
        Animal ID, e.g. 'b12'.
    hs_base : str | Path
        Root of the HS-cam tree (typically config.HS_BASE).

    Returns
    -------
    Path
        The expected folder path. Note: this does NOT verify it exists —
        check with `.exists()` if you need to.
    """
    folder_name = _session_to_folder_name(session, animal)
    return Path(hs_base) / animal / folder_name


# =============================================================================
# 3. HS-cam label loading
# =============================================================================
def load_hs_labels(session_folder):
    """
    Load HS-cam labels from a per-session folder.

    Reads three files:
      * `*hs_index*.csv`         — maps zaber frame index to HS frame index
      * `*scores_Grooming*.mat`  — JAABA-style postprocessed grooming labels
      * `*scores_Rearing*.mat`   — JAABA-style postprocessed rearing labels

    Parameters
    ----------
    session_folder : str | Path
        Folder containing the three files above.

    Returns
    -------
    hs_index_array : np.ndarray | None
        1-D array of length max_zaber + 1, where hs_index_array[zaber_idx]
        gives the HS frame index, or -1 if missing. None if any file missing.
    grooming_labels : np.ndarray | None
        1-D 0/1 array of length n_hs (grooming present at each HS frame).
    rearing_labels : np.ndarray | None
        1-D 0/1 array of length n_hs (rearing present at each HS frame).
    missing : list[str]
        Names of missing files (empty if all three found).
    """
    session_folder = Path(session_folder)
    hs_index_file = _find_file_in_folder(session_folder, '*hs_index*')
    grooming_file = _find_file_in_folder(session_folder, '*scores_Grooming*')
    rearing_file = _find_file_in_folder(session_folder, '*scores_Rearing*')

    if not all([hs_index_file, grooming_file, rearing_file]):
        missing = []
        if not hs_index_file: missing.append('hs_index')
        if not grooming_file: missing.append('scores_Grooming')
        if not rearing_file: missing.append('scores_Rearing')
        return None, None, None, missing

    # Build a sparse zaber->hs lookup. Most zaber frames have no HS frame,
    # so we fill -1 by default and overwrite the ones that do.
    hs_df = pd.read_csv(hs_index_file)
    if 'zaber_index' not in hs_df.columns or 'hs_index' not in hs_df.columns:
        return None, None, None, ['hs_index_columns_malformed']

    max_zaber = int(hs_df['zaber_index'].max())
    hs_index_array = np.full(max_zaber + 1, -1, dtype=np.int64)
    hs_index_array[hs_df['zaber_index'].values] = hs_df['hs_index'].values

    g_data = sio.loadmat(str(grooming_file))
    r_data = sio.loadmat(str(rearing_file))
    grooming_labels = g_data['allScores'][0, 0]['postprocessed'][0, 0].flatten()
    rearing_labels  = r_data['allScores'][0, 0]['postprocessed'][0, 0].flatten()

    return hs_index_array, grooming_labels, rearing_labels, []


# =============================================================================
# 4. Apply HS labels to a CCF dataframe
# =============================================================================
def add_pose_labels(df, hs_index_array, grooming_labels, rearing_labels):
    """
    Add 'grooming' and 'rearing' columns (0/1/NaN) to a RAW CCF DataFrame.

    Each ccf row is mapped to a slice [hs_start, hs_end) of the HS-frame
    label array. The label is 1 if any HS frame in that slice was labeled
    positive for the behavior; 0 otherwise; NaN if the row's frame_no falls
    outside the hs_index_array (i.e. no HS frames were captured for it).

    Parameters
    ----------
    df : pd.DataFrame
        Must have 'frame_no' column. NOT modified — a copy is returned.
    hs_index_array : np.ndarray
        From load_hs_labels.
    grooming_labels : np.ndarray
    rearing_labels : np.ndarray

    Returns
    -------
    pd.DataFrame
        Copy of `df` with two new columns: 'grooming' and 'rearing'.
    """
    df = df.copy()
    n_hs = len(grooming_labels)
    frame_nos = df['frame_no'].values
    n_rows = len(df)
    grooming_col = np.full(n_rows, np.nan)
    rearing_col  = np.full(n_rows, np.nan)

    for i in range(n_rows):
        zaber_idx = int(frame_nos[i]) - 1
        if zaber_idx < 0 or zaber_idx >= len(hs_index_array):
            continue
        hs_start = hs_index_array[zaber_idx]
        if hs_start == -1:
            continue

        # Find the next ccf row with a valid HS index, to bound the slice end.
        hs_end = hs_start + 1
        if i + 1 < n_rows:
            next_zaber = int(frame_nos[i + 1]) - 1
            if 0 <= next_zaber < len(hs_index_array):
                next_hs = hs_index_array[next_zaber]
                if next_hs > hs_start:
                    hs_end = next_hs

        start_idx = max(0, hs_start - 1)
        end_idx = min(n_hs, hs_end - 1)
        if start_idx >= end_idx:
            # Degenerate slice — fall back to a single-frame slice
            start_idx = max(0, hs_start - 1)
            end_idx = min(n_hs, start_idx + 1)

        grooming_col[i] = 1 if grooming_labels[start_idx:end_idx].any() else 0
        rearing_col[i]  = 1 if rearing_labels [start_idx:end_idx].any() else 0

    df['grooming'] = grooming_col
    df['rearing']  = rearing_col
    return df


# =============================================================================
# 5. Read session-level config from raw CSV
# =============================================================================
def get_release_tiles(filepath):
    """
    Read the configured release-tile names from a raw CCF csv.

    Parses the `rel_tile_location_name` column. The column has a single
    non-null value per session: a Python-list-string of release-tile names
    in the order they correspond to Arduino bitmasks (index 0 = bit 1,
    index 1 = bit 2, index 2 = bit 4, …).

    Returns
    -------
    list[str]
        Release-tile names in order. Empty list if column missing or empty.
    """
    raw = pd.read_csv(filepath, low_memory=False)
    if 'rel_tile_location_name' not in raw.columns:
        return []
    nonnull = raw['rel_tile_location_name'].dropna()
    if len(nonnull) == 0:
        return []
    try:
        return list(ast.literal_eval(nonnull.iloc[0]))
    except (ValueError, SyntaxError):
        return []
