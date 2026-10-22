# 2026_Shettigar — manuscript figure code

Analysis and figure code for the manuscript. Five notebooks, one vendored support
package, and the scripts that assemble the data tree. Every figure in the paper comes
from running one of the notebooks top to bottom.

**The data is not in this repository.** The code lives here; the data and the figures live
on the lab share. You tell the repo where that share is in **one file, one line** —
`DATA_DIR` in `local_paths.py`. Nothing to build, nothing else to edit. See
[Configuration](#configuration).

---

## Environment

Five third-party packages. Nothing exotic, nothing compiled, no GPU.

| package | why |
|---|---|
| `numpy` | everywhere |
| `pandas` | every table |
| `scipy` | `stats` (Mann–Whitney, Wilcoxon, Kruskal, paired *t*, normal CDF) and `ndimage.median_filter` |
| `matplotlib` | every figure |
| `statsmodels` | one mixed model (`mixedlm`) in §1.5 of the pose notebook |
| `jupyterlab` | to run the notebooks |

Everything else the notebooks import is the Python standard library — `os`, `sys`,
`pathlib`, `datetime`, `pickle`, `hashlib`, `collections`, `ast`, `decimal`, `time`,
`warnings`. The `arena` package is vendored into `src/` here and is **not installed**:
the first cell of the pose notebook puts `src/` on `sys.path` itself.

### conda

```bash
conda env create -f environment.yml
conda activate shettigar2026
```

### pip

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

Python 3.11 or newer. `statsmodels` is the one soft dependency — it is imported inside a
`try/except`, so without it the pose notebook still runs and prints
`[mixed model skipped]`, but the mixed-model *p*-value reported in the manuscript comes
from it.

---

## Configuration

There are two roots, and they are handled differently.

**The repo root is found, not configured.** Each notebook walks up from its own folder
looking for the directory that holds `notebooks/` and `environment.yml`. So a fresh clone
needs no editing, wherever you put it.

**The data root is configured, once per machine.** The data sits on shared storage that is
mounted under a different drive letter or name on every machine, so no path to it can be
committed. Copy the template and edit two lines:

```bash
cp local_paths.template.py local_paths.py     # copy local_paths.template.py local_paths.py   on Windows
```

```python
# local_paths.py
DATA_DIR = r'Z:\papers\2026_Shettigar\data'
OUT_ROOT = r'Z:\papers\2026_Shettigar\outputs'
```

`local_paths.py` is gitignored, so each machine keeps its own and nobody's drive letter
ever reaches the repo. `OUT_ROOT` can point anywhere you like — a local folder works fine
if you would rather not write figures to the share.

That is the entire configuration. Nothing else in the repo contains a path. If you prefer
environment variables, `HSCAM_DATA` and `HSCAM_OUT` override the file, and `HSCAM_REPO`
overrides the automatic repo-root search.

Get it wrong and the first cell stops immediately and tells you which name is unset and
which file to fix — no notebook silently reads the wrong data.

---

## Layout

```
<this repo, cloned anywhere>          <shared storage>
├── README.md                         └── 2026_Shettigar/
├── environment.yml   conda spec          ├── data/          <- DATA_DIR
├── requirements.txt  pip spec            │   ├── zaber_ccf.csv
├── local_paths.template.py               │   ├── figure1H_1I_dataset.csv
├── local_paths.py    <- you make it      │   ├── hunting_learning_releases_1d.csv
├── notebooks/        run these           │   ├── sound_calibration.csv
├── src/                                  │   ├── ccf/
│   ├── arena/        vendored package     │   └── hs/
│   └── ARENA_VERSION.txt  provenance     └── outputs/       <- OUT_ROOT
├── scripts/          organize_data.py     └── <YYYYMMDD>/...
├── docs/             plan, module notes
└── _pipeline_cache/  gitignored, generated
```

`_pipeline_cache/` lands inside the clone, which means on local disk rather than on the
share — which is where you want it, since the pose notebook reads it on every run.

`src/arena` is a **frozen snapshot** of the upstream package, trimmed to the symbols the
pose notebook actually reaches: 6 modules, ~1,800 lines, down from 11 modules and ~2,750.
It is a namespace package (no `__init__.py`) by design. The commit it was taken from is
recorded in `ARENA_VERSION.txt`, so changes belong upstream followed by a fresh snapshot —
edit it in place and that record stops being true. `docs/src_README.md` explains what each
module does and in what order the notebook calls them.

---

## The notebooks

| notebook | figures | needs from `DATA_DIR` |
|---|---|---|
| `plots_manuscript_hscam_pose_6i.ipynb` | F1–F10 (main) | the full `ccf/` + `hs/` tree, `zaber_ccf.csv`; also `src/arena` |
| `plots_manuscript_Figure1H_1I_learning_1a.ipynb` | 1H, 1I | `figure1H_1I_dataset.csv` |
| `plots_manuscript_final_figures_hunting_learning_1d.ipynb` | hunting-learning curve | `hunting_learning_releases_1d.csv` |
| `plots_manuscript_arena_covered_figure1_1a.ipynb` | 1A arena coverage | `ccf/trajectory_1f_data/` (4 files), `zaber_ccf.csv` |
| `plots_manuscript_supplement_speaker_calibration.ipynb` | speaker calibration | `sound_calibration.csv` |

Each is self-contained and run top to bottom; none imports another. Figures land in
`<OUT_ROOT>/<YYYYMMDD>/` as both EPS and PNG. Only the pose notebook touches `arena`.

The pose notebook is organised in three parts: **Part 0** (§0.1–§0.15) sets up paths,
parameters, the figure toolkit and the processing pipeline, and must run first; **Part 1**
(§1.1–§1.12) is the manuscript figures; **Part 2** (§2.1–§2.9) is additional analyses and
controls, each self-contained and deletable. §0.2 is the only cell meant to be edited.

It caches its processed pipeline output to `_pipeline_cache/`, keyed on the session list.
The key does **not** include file contents, so if a source file changes under a session
that is already cached, set `FORCE_RELOAD = True` in §0.2 for one run.

---

## Data

**You do not build the data. You point at it.** The tree already exists on the lab share;
set `DATA_DIR` in `local_paths.py` to wherever your machine mounts it and every notebook
reads from there. That is the only thing to do.

Nothing under `data/` is tracked — `ccf/` and `hs/` alone are ~482 MB across 145 files,
past what GitHub should hold, and the small input tables are excluded with them so the
rule stays simple: **code here, data on the share.** For reference, this is what
`DATA_DIR` should contain:

```
data/
├── zaber_ccf.csv                               arena tile geometry
├── figure1H_1I_dataset.csv                     150 rows, 10 animals
├── hunting_learning_releases_1d.csv            218 rows, 13 animals
├── sound_calibration.csv                       168 rows — 8 tiles x 7 steps x 3 repeats
├── ccf/
│   ├── <animal>/<timestamp>_<animal>_ccf_all_params_file.csv
│   └── trajectory_1f_data/                     4 p20 sessions, for figure 1A
└── hs/
    └── <animal>/<animal>_<YYYY-MM-DD-HH-MM-SS>/
            *hs_index*  *scores_Grooming*  *scores_Rearing*
```

The analysis set is 36 sessions across 6 animals (`b12 b13 b25 b28 p16 p18`), in two
cohorts, naive and experienced.

The `hs/` folder names are **not** free-form — `arena.io.hs_session_folder` reconstructs
them from the session timestamp, so they must match that pattern exactly. The nesting
under `ccf/` is free, because `arena.io.find_ccf_files` rglobs for `*ccf_all_params*.csv`
and matches on the filename. This matters only if you are moving or rebuilding the tree;
reading it requires nothing of you.

### How the tree was built

`scripts/organize_data.py` assembled it from the acquisition drives: it reads the session
list out of the pose notebook with `ast` (it never executes the notebook), resolves each
session's CCF and pose files through `arena`'s own loaders, copies them into the `ccf/`
and `hs/` shapes above, and records a sha256 per file in `_manifest.csv`. It is kept here
as the record of that step, not as something you need to run — `data/` already exists.

If you ever do need to rebuild or extend it, `copy` is a dry run until `--go`, and
`verify --selftest` re-points `arena`'s loaders at the result and confirms they resolve
every session:

```bash
python scripts/organize_data.py survey --notebook notebooks/plots_manuscript_hscam_pose_6i.ipynb
python scripts/organize_data.py copy   --notebook notebooks/plots_manuscript_hscam_pose_6i.ipynb --dest <DATA_DIR>
python scripts/organize_data.py copy   --notebook notebooks/plots_manuscript_hscam_pose_6i.ipynb --dest <DATA_DIR> --go
python scripts/organize_data.py verify --dest <DATA_DIR> --selftest
```

---

## Reproducing a figure from scratch

```bash
git clone <this repo> && cd 2026_Shettigar
conda env create -f environment.yml && conda activate shettigar2026
cp local_paths.template.py local_paths.py && $EDITOR local_paths.py   # point DATA_DIR at the share
jupyter lab
# open a notebook, Run All
```
