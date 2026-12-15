# CoMink: Component-Aware Minkowski Signatures for 3D Medical Imaging

Official implementation for **CoMink: Component-Aware Minkowski Signatures for 3D Medical Imaging** (submitted to MIDL 2027).

CoMink extends global 3D Minkowski functionals by explicitly characterizing the geometry of the top-$K$ dominant connected components across complementary sublevel and superlevel intensity filtrations. It provides a compact, interpretable representation that outperforms explicit and 3D deep learning baselines standalone and consistently improves 3D neural networks via probability-level late fusion.

## Repository Structure

```text
CoMink/
├── configs/                  # Dataset-specific YAML configurations
│   ├── ucsf_pdgm.yaml        # Brain MRI (Grade IV vs. Grades II-III)
│   ├── breastdm.yaml         # Breast DCE-MRI (Malignant vs. Benign)
│   └── mct_ltdiag.yaml       # Multiphase Liver CT (Metastatic vs. Non-metastatic)
├── comink/
│   ├── features/             # CoMink / Global MF, TDA (Betti curves), Radiomics
│   ├── models/               # Two-stage XGBoost & 3D DL backbones (R3D-18, X3D-M, Swin3D-T, 3D ViT)
│   ├── data/                 # Unified preprocessing & PyTorch 3D volume loader
│   └── utils/                # Config loading, seeding, balanced thresholding, metrics
├── scripts/
│   ├── demo.py               # Synthetic 3D verification demo (no dataset required)
│   ├── preprocess.py         # Dataset preprocessing to unified .npz + manifest.csv
│   ├── run_explicit.py       # CoMink, Global MF, TDA, Radiomics, and ablations
│   ├── run_dl.py             # R3D-18, X3D-M, Swin3D-T, 3D ViT
│   └── run_fusion.py         # Probability-level late fusion with R3D-18
├── requirements.txt
└── LICENSE
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify the CoMink extractor on synthetic 3D volumes without downloading any dataset:

```bash
python scripts/demo.py
```

## Datasets

All three benchmarks are publicly available. Download them from their official sources and update `raw_dir` (and `metadata_csv` where applicable) in `configs/<dataset>.yaml`:

- **UCSF-PDGM** (Brain MRI): Preoperative Diffuse Glioma MRI dataset (TCIA) — channels `T1`, `T1c`, `T2`, `FLAIR` with whole-tumor mask `{1, 2, 4}`.
- **BreastDM** (Breast DCE-MRI): `seg3D/{train,val,test}/{images,labels}` — channels `PRE` (`VIBRANT`), `POST2` (`VIBRANT+C2`), `SUB2`.
- **MCT-LTDiag** (Multiphase Liver CT): Patient `.tar` archives and `meta_info_patient.csv` — phases `NC`, `ART`, `PVP`, `DELAY` with liver and tumor masks.

## Reproducing Paper Results

Replace `configs/breastdm.yaml` with `configs/ucsf_pdgm.yaml` or `configs/mct_ltdiag.yaml` to run on any dataset.

### 1. Preprocessing

Converts raw volumes into a unified `.npz` format (`img`, `mask`, `spacing`, `channels`) and generates `manifest.csv`:

```bash
python scripts/preprocess.py --config configs/breastdm.yaml --n-jobs 16
```

### 2. Standalone Explicit Representations (Table 1)

```bash
python scripts/run_explicit.py --config configs/breastdm.yaml --method comink
python scripts/run_explicit.py --config configs/breastdm.yaml --method global_mf
python scripts/run_explicit.py --config configs/breastdm.yaml --method tda
python scripts/run_explicit.py --config configs/breastdm.yaml --method radiomics
```

### 3. 3D Deep Learning Baselines (Table 1)

```bash
python scripts/run_dl.py --config configs/breastdm.yaml --model r3d18
python scripts/run_dl.py --config configs/breastdm.yaml --model x3d_m
python scripts/run_dl.py --config configs/breastdm.yaml --model swin3d_t
python scripts/run_dl.py --config configs/breastdm.yaml --model vit_unetr
```

### 4. Probability-Level Late Fusion (Table 2)

After running `r3d18` and an explicit representation, fuse their predicted probabilities ($p_{\text{fused}} = (1 - \alpha) p_v + \alpha p_f$):

```bash
python scripts/run_fusion.py --config configs/breastdm.yaml --dl-dir r3d18 --feat-dir comink_k2_both
python scripts/run_fusion.py --config configs/breastdm.yaml --dl-dir r3d18 --feat-dir global_mf
python scripts/run_fusion.py --config configs/breastdm.yaml --dl-dir r3d18 --feat-dir tda
python scripts/run_fusion.py --config configs/breastdm.yaml --dl-dir r3d18 --feat-dir radiomics
```

### 5. Ablation Studies (Tables 3 & 4)

Component count ablation ($K \in \{0, 1, 2, 3\}$):

```bash
for k in 0 1 2 3; do
  python scripts/run_explicit.py --config configs/breastdm.yaml --method comink --top-k $k
done
```

Filtration direction ablation (`sublevel`, `superlevel`, `both`):

```bash
for flt in sublevel superlevel both; do
  python scripts/run_explicit.py --config configs/breastdm.yaml --method comink --filtration $flt
done
```

All scripts evaluate over the five random seeds configured in `configs/*.yaml` (`[39, 42, 43, 44, 51]`) and save per-seed probabilities and mean $\pm$ std metrics to `results/<dataset>/`.

## Citation

```bibtex
@inproceedings{comink2027midl,
  title     = {CoMink: Component-Aware Minkowski Signatures for 3D Medical Imaging},
  author    = {Ahmed, Ishtiaque and Anaab, Judith and Coskunuzer, Baris},
  booktitle = {Submitted to Medical Imaging with Deep Learning (MIDL)},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE).
