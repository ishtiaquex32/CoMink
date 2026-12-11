# CoMink: Component-Aware Minkowski Signatures for 3D Medical Imaging

This repository contains the MCT-LTDiag implementation of CoMink for binary classification of liver tumors using multiphase CT. CoMink combines global and dominant-component morphological descriptors across intensity filtrations. The extracted features are used with an XGBoost classifier.

## Repository contents

```text
.
├── comink_mct_ltdiag.py   # Feature extraction and classification
├── requirements.txt      # Python dependencies
├── run_experiments.sh    # Five-seed experiment runner
├── .gitignore            # Excludes local data and generated files
└── README.md
```

This release covers the standalone MCT-LTDiag experiment and its component-count and filtration ablations. It does not contain the MRI experiments, deep learning baselines, late fusion, or the raw CT intensity preprocessing pipeline.

## Installation

A Linux environment with Python 3.10 or 3.11 is recommended. Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Feature extraction is CPU-based and parallelized across patients using Joblib. XGBoost uses CUDA by default; a CPU-only run can be selected with `COMINK_DEVICE=cpu`. CUDA execution requires a compatible NVIDIA GPU and driver. CPU and GPU results may differ numerically.

The dependency list specifies installation requirements, not the exact package versions used for the reported experiments. For reproducibility, use the original experimental environment when available and record it with `python -m pip freeze`.

## Dataset and input preparation

Obtain the MCT-LTDiag dataset from its original distributor and follow the applicable data-use conditions. Patient data are not distributed with this repository.

The binary classification task distinguishes metastatic from non-metastatic liver tumors:

| Label | Tumor types |
| --- | --- |
| 1 | Colorectal liver metastasis (CRLM), breast cancer liver metastasis (BCLM) |
| 0 | Hepatocellular carcinoma (HCC), intrahepatic cholangiocarcinoma (ICC), hepatic hemangioma (HH) |

The four CT channels must be ordered NC, AP, PVP, and DP (non-contrast, arterial, portal venous, and delayed phases).

By default, the script expects the following local structure:

```text
CoMink/
├── comink_mct_ltdiag.py
├── data/
│   └── MCT-LTDiag/
│       ├── meta_info_patient.csv
│       ├── <patient_id>.tar
│       └── ...
├── preprocessed_mct_96_2/
│   ├── <patient_id>.npz
│   └── ...
├── preprocessed_mct_tumor_masks_96_2/  # Created automatically
└── results/                         # Created automatically
```

The metadata CSV must include the columns `ID` and `type`. Each patient's identifier must match the corresponding TAR and NPZ filenames. Preserve the original metadata row order to reproduce the stratified splits.

Each original TAR archive must contain the NIfTI masks `liver_mask_pvp.nii.gz` and `mask_pvp.nii.gz`. Each preprocessed NPZ file must contain:

| Key | Shape | Description |
| --- | --- | --- |
| `img` | `(4, X, Y, Z)` or `(X, Y, Z, 4)` | Four preprocessed CT channels; loaded as float32 |
| `mask` | `(X, Y, Z)` | Binary liver mask on the same spatial grid |

Spatial dimensions may vary by patient; the script does not resize these volumes to a fixed cube. The NPZ files must already be prepared using the spatial convention of a 10 mm native liver bounding-box margin, 1.5 mm isotropic resampling, and a final tight crop around the resampled liver. The script reconstructs this liver grid, verifies the reconstructed liver mask against the saved NPZ mask, and maps the tumor mask to the same grid using nearest-neighbor interpolation. It does not intersect the resulting tumor mask with the liver mask. Cached tumor masks are reused after shape and nonemptiness checks; regenerate them if the preprocessing changes.

**Preprocessing requirement:** The feature extractor expects an intensity grid of `[-6, 6]` and does not perform CT intensity normalization itself. Use the same preprocessed intensities and normalization as in the corresponding experiment. The exact raw-volume preprocessing script and environment used to generate those caches must be supplied separately for full raw-data reproducibility. Do not use raw HU values in place of the intended preprocessed intensities without checking the experiment configuration.

## Running CoMink

Set paths to the local dataset if they differ from the defaults:

```bash
export MCT_ROOT=/path/to/MCT-LTDiag
export MCT_PREPROCESSED_ROOT=/path/to/preprocessed_mct_96_2
export MCT_TUMOR_MASK_ROOT=/path/to/tumor_mask_cache
export COMINK_RESULTS_DIR=results
```

Run the main complementary-filtration configuration with two dominant components:

```bash
COMINK_FILTRATION=both COMINK_TOP_K=2 COMINK_SEED=42 \
COMINK_N_JOBS=8 COMINK_DEVICE=cuda python comink_mct_ltdiag.py
```

For CPU-only execution:

```bash
COMINK_FILTRATION=both COMINK_TOP_K=2 COMINK_SEED=42 \
COMINK_N_JOBS=4 COMINK_DEVICE=cpu python comink_mct_ltdiag.py
```

The script retains the supplied superlevel-only experiment as its default. Explicitly select `COMINK_FILTRATION=both` to run the full CoMink configuration.

### Configuration

All paths and runtime options below can be set through environment variables.

| Variable | Default | Description |
| --- | --- | --- |
| `MCT_ROOT` | `data/MCT-LTDiag` | Directory containing patient TAR archives |
| `MCT_METADATA` | `$MCT_ROOT/meta_info_patient.csv` | Metadata CSV path |
| `MCT_PREPROCESSED_ROOT` | `preprocessed_mct_96_2` | Directory containing NPZ volumes |
| `MCT_TUMOR_MASK_ROOT` | `preprocessed_mct_tumor_masks_96_2` | Tumor mask cache |
| `COMINK_RESULTS_DIR` | `results` | Output directory |
| `COMINK_FILTRATION` | `superlevel` | `both`, `sublevel`, or `superlevel` |
| `COMINK_TOP_K` | `2` | Number of dominant components; `0` gives Global MF |
| `COMINK_SEED` | `42` | Split and XGBoost random seed |
| `COMINK_N_JOBS` | min(52, available CPU count) | Parallel workers / XGBoost threads |
| `COMINK_DEVICE` | `cuda` | XGBoost device (`cpu` or `cuda`) |

Choose the worker count according to available memory and allocated CPUs.

### Multiple seeds and ablations

The supplied runner executes five seeds (39, 42, 43, 44, 51) by default; adjust `COMINK_SEEDS` if needed to match the exact seeds used in the reported table.

```bash
COMINK_N_JOBS=8 COMINK_DEVICE=cuda bash run_experiments.sh
```

Global MF and component-count ablations:

```bash
for k in 0 1 2 3; do
    COMINK_TOP_K=$k COMINK_FILTRATION=both bash run_experiments.sh
done
```

Filtration ablations:

```bash
for filtration in sublevel superlevel both; do
    COMINK_TOP_K=2 COMINK_FILTRATION=$filtration bash run_experiments.sh
done
```

## Feature extraction

The implementation uses 50 uniformly spaced thresholds over `[-6, 6]` for each filtration direction. Sublevel sets use a strict inequality, and superlevel sets use a non-strict inequality with reversed threshold ordering. Both are restricted to the tumor mask.

Connected components are identified with six-neighbor connectivity and ranked by voxel count. Components with fewer than 27 voxels are excluded from local feature extraction, but all foreground voxels contribute to the global block. Missing local blocks are zero-filled.

Each block contains four mesh-based measurements: volume, surface area, a curvature descriptor, and surface Euler characteristic. Marching cubes uses isovalue 0.5 and step size 2. Measurements are computed in mesh voxel coordinates. The numerical estimator is retained from the supplied experiment; the curvature descriptor is not a validated estimator of signed integrated mean curvature (the original edge-to-face indexing and angle expression are retained). The Euler characteristic refers to the reconstructed surface. Exact continuous Minkowski identities need not hold for these numerical measurements.

For `F` filtration directions, `T` thresholds, `K` dominant components, and `M` image channels, the number of features is `4 F T (K + 1) M` before feature selection.

| Configuration (four channels) | Features per channel | Features per patient |
| --- | ---: | ---: |
| Global MF (both, K=0) | 400 | 1,600 |
| CoMink (both, K=1) | 800 | 3,200 |
| CoMink (both, K=2) | 1,200 | 4,800 |
| CoMink (both, K=3) | 1,600 | 6,400 |
| CoMink (one direction, K=2) | 600 | 2,400 |

## Classification and evaluation

- Stratified splitting uses 20% of cases for testing, followed by 12.5% of the remaining cases for validation (approximately 70% training, 10% validation, and 20% testing).
- Feature selection uses nonzero XGBoost importance from the training set only. The final XGBoost model is fitted on the selected training features.
- The classification threshold is selected exclusively on the validation set from 901 candidates between 0.05 and 0.95. Candidates satisfying sensitivity and specificity of at least 0.88 are ranked by balanced accuracy, accuracy, and proximity to 0.5. If none satisfy both constraints, the minimum of sensitivity and specificity is maximized, followed by balanced accuracy and accuracy.
- The held-out test set is used for final evaluation with the selected features, trained classifier, and fixed threshold. AUC is computed from positive-class probabilities.

All classifier hyperparameters are defined in `comink_mct_ltdiag.py`.

## Outputs

Each run uses the name `comink_mct_ltdiag_<filtration>_k<K>_seed<seed>`. Outputs are saved to `COMINK_RESULTS_DIR`:

| File pattern | Contents |
| --- | --- |
| `<run>_metrics.csv` | Test metrics, selected threshold, confusion matrix counts, and run settings |
| `<run>_split_manifest.csv` | Patient IDs, labels, and split assignments |
| `X_<split>_<run>.npy` | Unselected feature matrices |
| `y_<split>_<run>.npy` | Binary labels |
| `ids_<split>_<run>.npy` | Patient IDs in feature-matrix order |
| `<run>_feature_names.csv` | Ordered feature names |
| `<run>_selected_indices.npy` | Selected feature indices |
| `<run>_selected_features.csv` | Selected feature names and importance |
| `<run>_test_prob.npy`, `<run>_test_pred.npy` | Test probabilities and predicted labels |
| `<run>_test_predictions.csv` | Patient-level test predictions |

The split identifiers are `train`, `val`, and `test`. Metrics are stored on the 0–1 scale, not as percentages. Re-running an identical configuration in the same output directory replaces the corresponding files. Keep patient-level outputs local unless sharing is permitted by the dataset terms.

## Citation and license

If you use CoMink, please cite the associated paper once its bibliographic information is available. No paper DOI, author list, or software license is specified in this release. Dataset access and reuse are governed by the original dataset's terms.

This implementation is intended for research use, not clinical diagnosis.
