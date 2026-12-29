# 2026_Shettigar

Figure code for the manuscript. The data is not in this repository.

## Setup

```bash
conda env create -f environment.yml
conda activate shettigar2026
```

or `pip install -r requirements.txt` (Python 3.9+).

### Data

Run `notebooks/00_download_data.ipynb` once. It checks the installed packages, downloads the
data from Figshare into `data/` in this repo and writes `local_paths.py`. Figures are then saved to `data/outputs/`.

Dataset: https://figshare.com/articles/dataset/Shettigar_2026_i_et_al_i_dataset/35223019 (doi 10.6084/m9.figshare.35223019)

If the data is already somewhere else (for example the lab share), skip that notebook,
copy `local_paths.template.py` to `local_paths.py` and set the two paths:

```python
DATA_DIR = r'Z:\papers\2026_Shettigar\data'            # where the data is
OUT_ROOT = r'Z:\papers\2026_Shettigar\data\outputs'    # where figures are written
```

`local_paths.py` and `data/` are not tracked by git.

## Notebooks

Open a notebook in `notebooks/` and run all cells. Figures are saved to
`<OUT_ROOT>/<YYYYMMDD>/` as EPS and PNG.

| notebook | figures | reads from `DATA_DIR` |
|---|---|---|
| `Figure_1_associated_supplementary` | arena coverage, learning curves, naive vs experienced | `zaber_ccf.csv`, `ccf/trajectory_1f_data/`, `figure1_hunting_learning_releases.csv`, `figure1H_1I_dataset.csv`, `ccf/` |
| `Figure_2_manipulations` | manipulations | `manipulations_dataset/` |
| `Figure_2_3_4_associated_supplementary` | pose-based panels: rears, sounds, tile checks, engaged bouts | `zaber_ccf.csv`, `ccf/`, `hs/` |
| `supplementary_figure_methods_speaker_calibration` | speaker calibration | `sound_calibration.csv` |

To run `Figure_2_3_4_associated_supplementary` on other sessions, edit §0.2 (animals,
cohorts) and **§0.4 (session lists)**. Processed sessions are cached in `_pipeline_cache/`
(not tracked). If a data file changes but the session list does not, set
`FORCE_RELOAD = True` in **§0.2 for one run**.

## Code

```
notebooks/          00_download_data and the four figure notebooks
src/arena/          loading and preprocessing of session files (frozen copy, see src/ARENA_VERSION.txt)
src/hscam_pose/     processing for Figure_2_3_4_associated_supplementary
    paths.py        data paths, output folder
    params.py       analysis parameters
    state.py        loaded data shared between modules
    pipeline.py     session loading and cache
    bouts.py        sound bouts, visits, labelling
    engaged.py      engaged bouts
    plotting.py     figure helpers
```

## Data

```
data/
├── zaber_ccf.csv                        tile positions
├── figure1H_1I_dataset.csv
├── figure1_hunting_learning_releases.csv
├── sound_calibration.csv
├── ccf/<animal>/<timestamp>_<animal>_ccf_all_params_file.csv
├── ccf/trajectory_1f_data/
├── hs/<animal>/<animal>_<YYYY-MM-DD-HH-MM-SS>/
└── manipulations_dataset/
    ├── sessions.csv
    └── ccf/<animal>/
```
