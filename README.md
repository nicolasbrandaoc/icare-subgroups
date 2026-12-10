# EEG-based AI for neurological prognostication after cardiac arrest: performance across subgroups and hospitals

Analysis code for the study evaluating whether an EEG-based artificial intelligence model
(team BEEGees, George B. Moody PhysioNet Challenge 2023) maintains its performance across
sex, age, initial rhythm, location of arrest, target temperature and hospital, compared with
a clinical-only model, in the public I-CARE database (v2.1).

## Data
The I-CARE database is publicly available at PhysioNet: https://physionet.org/content/i-care/2.1/
No data are included in this repository. Download the training set to `$ICARE_DIR/data/training/`.
For each patient we used the clinical file and the two most recent EEG hours up to 72 h after ROSC.

## Setup
- `ICARE_DIR` (default `~/icare`) is the working directory; results are written to `$ICARE_DIR/results/`.
- Two Python environments were used:
  - analysis: Python 3.11, `requirements-analysis.txt`
  - BEEGees model: Python 3.10 + CUDA 11.7, `requirements-beegees.txt`
- Third-party code (cloned into `$ICARE_DIR/code/`):
  - Official example: https://github.com/physionetchallenges/python-example-2023
  - BEEGees: https://github.com/felixkrones/physionet_challenge_2023 (commit `8dd8a69`)

## BEEGees patches
From `$ICARE_DIR/code` (with this repository cloned at `$REPO`):

    git clone https://github.com/felixkrones/physionet_challenge_2023.git beegees
    cd beegees && git checkout 8dd8a69 && git apply $REPO/patches/01_beegees_bugfixes.patch && cd ..
    cp -r beegees beegees_eeg && cd beegees_eeg && patch -p1 < $REPO/patches/02_beegees_eeg_only.patch

- `01_beegees_bugfixes.patch`: replaces `load_recording_data` with the official example version
  (header gain format) and fixes an empty-mask check (`patient_mask.sum() == 0`).
- `02_beegees_eeg_only.patch`: sets all clinical variables to zero (EEG-only model).
- DenseNet-121 ImageNet weights (`densenet121-a639ec97.pth`) must be placed in the BEEGees folder.

## Analysis scripts (`analysis/`)
All models use the same 5-fold cross-validation stratified by hospital and outcome (seed 42).

| Script | Purpose |
|---|---|
| `cv_example.py` | Defines the folds and fits the official example model |
| `cv_variants.py` | Clinical-only, simple EEG and combined random forests |
| `cv_runner.py <repo> <python> <name>` | Out-of-fold predictions for a Challenge model (BEEGees, BEEGees EEG-only) |
| `compare.py` | Merges predictions and overall performance |
| `subgroups.py`, `contrasts.py`, `quick3.py` | Subgroup AUROC, paired differences and interaction tests |
| `calib_sex.py`, `calib_hosp.py` | Error rates and calibration by sex; calibration and recalibration by hospital |
| `eeg_only.py`, `finais.py` | EEG-only model results; sensitivity-cohort subgroups and interaction CIs |
| `lr_comparator.py` | Logistic regression comparator (primary clinical comparator): overall, subgroup, hospital and sex-specific results |
| `review_checks.py` | Sensitivity analysis without time to ROSC and missing data by sex |

## License
Our code: MIT (see `LICENSE`). Patches modify BSD-2-licensed code (see `NOTICE`).
