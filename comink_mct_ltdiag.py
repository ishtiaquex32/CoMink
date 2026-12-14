import os
import tarfile
import tempfile
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from nibabel.processing import resample_from_to
from scipy import ndimage
from scipy.ndimage import zoom
from skimage.measure import marching_cubes
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from xgboost import XGBClassifier

MCT_ROOT = Path(os.environ.get("MCT_ROOT", "data/MCT-LTDiag"))
CSV_PATH = Path(os.environ.get("MCT_METADATA", str(MCT_ROOT / "meta_info_patient.csv")))
PREPROCESSED_ROOT = Path(os.environ.get("MCT_PREPROCESSED_ROOT", "preprocessed_mct_96_2"))
PREPROCESSED_TUMOR_MASK_ROOT = Path(os.environ.get("MCT_TUMOR_MASK_ROOT", "preprocessed_mct_tumor_masks_96_2"))
RESULTS_DIR = Path(os.environ.get("COMINK_RESULTS_DIR", "results"))

PHASE_NAMES = ("NC", "AP", "PVP", "DP")
LIVER_MASK_NAME = "liver_mask_pvp.nii.gz"
TUMOR_MASK_NAME = "mask_pvp.nii.gz"
ISO_SPACING_MM = 1.5
LIVER_MARGIN_MM = 10.0
LO, HI = -6.0, 6.0

N_THRESHOLDS = 50
RANDOM_STATE = int(os.environ.get("COMINK_SEED", "42"))
N_JOBS = int(os.environ.get("COMINK_N_JOBS", str(min(52, os.cpu_count() or 1))))
TOP_K = int(os.environ.get("COMINK_TOP_K", "2"))
CONNECTIVITY = 1
MIN_VOXELS = 27
STRICT_SUBLEVEL = True
MC_STEP_SIZE = 2

FILTRATION_MODE = os.environ.get("COMINK_FILTRATION", "both").lower()
FILTRATION_OPTIONS = {
    "both": ("sublevel", "superlevel"),
    "sublevel": ("sublevel",),
    "superlevel": ("superlevel",),
}
if FILTRATION_MODE not in FILTRATION_OPTIONS:
    raise ValueError("COMINK_FILTRATION must be both, sublevel, or superlevel.")
FILTRATIONS = FILTRATION_OPTIONS[FILTRATION_MODE]
if TOP_K < 0 or N_JOBS < 1:
    raise ValueError("COMINK_TOP_K must be nonnegative and COMINK_N_JOBS must be positive.")

MIN_SENSITIVITY = 0.88
MIN_SPECIFICITY = 0.88

SEL_N_ESTIMATORS = 600
SEL_MAX_DEPTH = 6
SEL_LEARNING_RATE = 0.07
SEL_SUBSAMPLE = 0.8
SEL_COLSAMPLE_BYTREE = 0.4
SEL_MIN_CHILD_WEIGHT = 5
SEL_GAMMA = 0.1
SEL_REG_ALPHA = 0.1
SEL_REG_LAMBDA = 5.0
FINAL_N_ESTIMATORS = 300
FINAL_MAX_DEPTH = 6
FINAL_LEARNING_RATE = 0.07
FINAL_SUBSAMPLE = 0.8
FINAL_COLSAMPLE_BYTREE = 0.3
FINAL_MIN_CHILD_WEIGHT = 5
FINAL_GAMMA = 0.1
FINAL_REG_ALPHA = 0.1
FINAL_REG_LAMBDA = 5.0
TREE_METHOD = 'hist'
XGB_DEVICE = os.environ.get("COMINK_DEVICE", "cuda")
RUN_NAME = f"comink_mct_ltdiag_{FILTRATION_MODE}_k{TOP_K}_seed{RANDOM_STATE}"
OUTPUT_PREFIX = RESULTS_DIR / RUN_NAME
POSITIVE_CLASSES = {"CRLM", "BCLM"}
NEGATIVE_CLASSES = {"HCC", "ICC", "HH"}
CONNECTIVITY_STRUCTURE = ndimage.generate_binary_structure(3, CONNECTIVITY)


def load_metadata():
    df = pd.read_csv(CSV_PATH, sep=None, engine='python')
    df['ID'] = df['ID'].astype(str).str.strip()
    df['type'] = df['type'].astype(str).str.strip().str.upper()
    unknown = sorted(set(df['type']) - (NEGATIVE_CLASSES | POSITIVE_CLASSES))
    if unknown:
        raise ValueError(f'Unexpected tumor types: {unknown}')
    df['label'] = df['type'].isin(POSITIVE_CLASSES).astype(np.int64)
    df['tar_path'] = df['ID'].map(lambda x: os.path.join(MCT_ROOT, f'{x}.tar'))
    missing_npz = [pid for pid in df['ID'] if not (Path(PREPROCESSED_ROOT) / f'{pid}.npz').is_file()]
    missing_tar = df.loc[~df['tar_path'].map(os.path.isfile), 'ID'].tolist()
    if missing_npz:
        raise FileNotFoundError(f'Missing NPZ files for {len(missing_npz)} patients; examples: {missing_npz[:10]}')
    if missing_tar:
        raise FileNotFoundError(f'Missing .tar files for {len(missing_tar)} patients; examples: {missing_tar[:10]}')
    print('Tumor counts:\n', df['type'].value_counts().sort_index())
    print('Binary counts:\n', df['label'].value_counts().sort_index())
    return df


def load_preprocessed_patient(pid):
    path = Path(PREPROCESSED_ROOT) / f'{pid}.npz'
    with np.load(path, allow_pickle=False) as data:
        if 'img' not in data or 'mask' not in data:
            raise KeyError(f"{pid}: expected NPZ keys 'img' and 'mask'; found {data.files}")
        img = np.asarray(data['img'], dtype=np.float32)
        liver_mask = np.asarray(data['mask'], dtype=bool)
    img = np.squeeze(img)
    liver_mask = np.squeeze(liver_mask)
    if img.ndim != 4:
        raise ValueError(f'{pid}: img must be 4-D, got {img.shape}')
    if img.shape[0] == 4:
        pass
    elif img.shape[-1] == 4:
        img = np.transpose(img, (3, 0, 1, 2))
    else:
        raise ValueError(f'{pid}: expected 4 channels, got {img.shape}')
    if liver_mask.ndim != 3:
        raise ValueError(f'{pid}: liver mask must be 3-D, got {liver_mask.shape}')
    if img.shape[1:] != liver_mask.shape:
        raise ValueError(f'{pid}: img spatial shape {img.shape[1:]} != liver mask shape {liver_mask.shape}')
    if not np.isfinite(img).all():
        raise ValueError(f'{pid}: img contains non-finite values')
    if not liver_mask.any():
        raise ValueError(f'{pid}: liver mask is empty')
    return (img, liver_mask)


def read_case_with_tumor(tar_path):
    with tarfile.open(tar_path, 'r') as tar:
        members = [m for m in tar.getmembers() if m.isfile()]

        def find(filename, folder=None, exclude_prefix=None):
            hits = []
            for m in members:
                p = m.name.replace('\\', '/').lower()
                base = os.path.basename(p)
                if base != filename.lower():
                    continue
                if folder and f'{folder}/' not in p:
                    continue
                if exclude_prefix and base.startswith(exclude_prefix.lower()):
                    continue
                hits.append(m)
            if not hits:
                raise FileNotFoundError(f'{filename} not found in {tar_path}')
            return min(hits, key=lambda m: len(m.name))

        def load(m):
            fobj = tar.extractfile(m)
            if fobj is None:
                raise RuntimeError(f'Could not extract {m.name} from {tar_path}')
            data = fobj.read()
            with tempfile.NamedTemporaryFile(suffix='.nii.gz') as tmp:
                tmp.write(data)
                tmp.flush()
                img = nib.load(tmp.name)
                vol = np.squeeze(img.get_fdata(dtype=np.float32))
                affine = img.affine.copy()
            if vol.ndim != 3:
                raise ValueError(f'{tar_path}/{m.name}: expected 3D, got {vol.shape}')
            return nib.Nifti1Image(vol, affine)
        liver_img = load(find(LIVER_MASK_NAME))
        tumor_member = find(TUMOR_MASK_NAME, exclude_prefix='liver_')
        tumor_img = load(tumor_member)
        ref = (liver_img.shape, liver_img.affine)
        if tumor_img.shape != ref[0] or not np.allclose(tumor_img.affine, ref[1], atol=0.001):
            tumor_img = resample_from_to(tumor_img, ref, order=0, mode='constant', cval=0)
        zooms = tuple((float(z) for z in np.sqrt((liver_img.affine[:3, :3] ** 2).sum(0))))
    return (liver_img, tumor_img, zooms)


def preprocess_tumor_mask(row):
    pid = row['ID']
    out = Path(PREPROCESSED_TUMOR_MASK_ROOT) / f'{pid}.npy'
    _, saved_liver_mask = load_preprocessed_patient(pid)
    if out.exists():
        tumor_mask = np.load(out).astype(bool)
        if tumor_mask.shape != saved_liver_mask.shape:
            raise ValueError(f'{pid}: cached tumor mask shape {tumor_mask.shape} != NPZ liver-mask shape {saved_liver_mask.shape}')
        if not tumor_mask.any():
            raise ValueError(f'{pid}: cached tumor mask is empty')
        return
    liver_img, tumor_img, zooms = read_case_with_tumor(row['tar_path'])
    liver = np.asarray(liver_img.dataobj, np.float32)
    tumor = np.asarray(tumor_img.dataobj, np.float32)
    if liver.shape != tumor.shape:
        raise ValueError(f'{pid}: liver/tumor native shape mismatch after alignment: {liver.shape} vs {tumor.shape}')
    mask0 = liver > 0
    tumor0 = tumor > 0
    if not mask0.any():
        raise ValueError(f'{pid}: empty native liver mask')
    if not tumor0.any():
        raise ValueError(f'{pid}: empty native tumor mask')
    zooms_arr = np.asarray(zooms, dtype=float)
    idx = np.argwhere(mask0)
    margin = np.ceil(LIVER_MARGIN_MM / zooms_arr).astype(int)
    lo_i = np.maximum(idx.min(0) - margin, 0)
    hi_i = np.minimum(idx.max(0) + margin + 1, mask0.shape)
    native_crop = tuple((slice(int(a), int(b)) for a, b in zip(lo_i, hi_i)))
    factors = tuple(zooms_arr / ISO_SPACING_MM)
    liver_iso = zoom(mask0[native_crop].astype(np.float32), factors, order=1, mode='nearest', prefilter=False) > 0.5
    tumor_iso = zoom(tumor0[native_crop].astype(np.uint8), factors, order=0, mode='nearest', prefilter=False).astype(bool)
    if not liver_iso.any():
        raise ValueError(f'{pid}: liver vanished after isotropic resampling')
    if not tumor_iso.any():
        raise ValueError(f'{pid}: tumor vanished after isotropic resampling')
    idx = np.argwhere(liver_iso)
    lo2 = idx.min(0)
    hi2 = idx.max(0) + 1
    final_crop = tuple((slice(int(a), int(b)) for a, b in zip(lo2, hi2)))
    reconstructed_liver = liver_iso[final_crop]
    tumor_final = tumor_iso[final_crop]
    if reconstructed_liver.shape != saved_liver_mask.shape:
        raise ValueError(f'{pid}: reconstructed liver shape {reconstructed_liver.shape} != saved NPZ liver shape {saved_liver_mask.shape}')
    if not np.array_equal(reconstructed_liver, saved_liver_mask):
        mismatch = np.count_nonzero(reconstructed_liver != saved_liver_mask)
        raise ValueError(f'{pid}: reconstructed liver mask does NOT exactly match NPZ mask ({mismatch} mismatched voxels). Do not use tumor mask until preprocessing conventions match.')
    if not tumor_final.any():
        raise ValueError(f'{pid}: tumor became empty after mapping to the NPZ liver-bbox grid')
    overlap_voxels = int(np.count_nonzero(tumor_final & saved_liver_mask))
    tumor_voxels = int(np.count_nonzero(tumor_final))
    overlap_fraction = overlap_voxels / tumor_voxels if tumor_voxels else 0.0
    if overlap_fraction < 0.05:
        print(f'WARNING {pid}: tumor/liver overlap is very low: {overlap_voxels}/{tumor_voxels} ({overlap_fraction:.3%}). The liver segmentation may exclude tumor tissue.')
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, tumor_final.astype(np.uint8))


def preprocess_tumor_masks(df):
    rows = df[['ID', 'tar_path']].to_dict('records')
    Parallel(n_jobs=N_JOBS, backend='loky', batch_size=1, pre_dispatch=N_JOBS)((delayed(preprocess_tumor_mask)(row) for row in tqdm(rows, desc='Preparing tumor masks')))


def load_tumor_mask(pid, expected_shape):
    path = Path(PREPROCESSED_TUMOR_MASK_ROOT) / f'{pid}.npy'
    mask = np.load(path).astype(bool)
    if mask.shape != expected_shape:
        raise ValueError(f'{pid}: tumor mask shape {mask.shape} != expected {expected_shape}')
    if not mask.any():
        raise ValueError(f'{pid}: tumor mask is empty')
    return mask


def crop_to_active(binary):
    binary = np.asarray(binary, dtype=bool)
    if not binary.any():
        return None
    coords = np.nonzero(binary)
    slc = tuple((slice(int(c.min()), int(c.max()) + 1) for c in coords))
    return binary[slc]
    

def minkowski(binary):
    binary = crop_to_active(binary)

    if binary is None:
        return np.zeros(4, np.float32)

    try:
        v, f, _, _ = marching_cubes(
            np.pad(binary.astype(np.uint8), 1),
            level=0.5,
            step_size=MC_STEP_SIZE,
            allow_degenerate=False,
            method="lewiner"
        )
    except Exception:
        return np.zeros(4, np.float32)

    tri = v[f]

    cross = np.cross(
        tri[:, 1] - tri[:, 0],
        tri[:, 2] - tri[:, 0]
    )

    norm = np.linalg.norm(
        cross,
        axis=1
    )

    signed_volume = np.sum(
        tri[:, 0]
        * np.cross(
            tri[:, 1],
            tri[:, 2]
        )
    ) / 6.0

    volume = abs(
        signed_volume
    )

    area = float(
        np.sum(
            0.5 * norm
        )
    )

    directed_edges = np.concatenate(
        [
            f[:, [0, 1]],
            f[:, [1, 2]],
            f[:, [2, 0]]
        ],
        axis=0
    )

    edges = np.sort(
        directed_edges,
        axis=1
    )

    face_ids = np.tile(
        np.arange(len(f)),
        3
    )

    unique_edges, inverse, counts = np.unique(
        edges,
        axis=0,
        return_inverse=True,
        return_counts=True
    )

    euler = (
        len(v)
        - len(unique_edges)
        + len(f)
    )

    normals = cross / np.maximum(
        norm[:, None],
        1e-12
    )

    order = np.argsort(
        inverse,
        kind="stable"
    )

    starts = np.cumsum(
        np.r_[
            0,
            counts[:-1]
        ]
    )

    valid = counts == 2

    curvature = 0.0

    if np.any(valid):
        starts = starts[
            valid
        ]

        i1 = order[
            starts
        ]

        i2 = order[
            starts + 1
        ]

        n1 = normals[
            face_ids[i1]
        ]

        n2 = normals[
            face_ids[i2]
        ]

        ev = directed_edges[
            i1
        ]

        edge_vec = (
            v[ev[:, 1]]
            - v[ev[:, 0]]
        )

        edge_len = np.linalg.norm(
            edge_vec,
            axis=1
        )

        tangent = (
            edge_vec
            / np.maximum(
                edge_len[:, None],
                1e-12
            )
        )

        sin_angle = np.sum(
            np.cross(
                n1,
                n2
            )
            * tangent,
            axis=1
        )

        cos_angle = np.clip(
            np.sum(
                n1 * n2,
                axis=1
            ),
            -1.0,
            1.0
        )

        signed_angle = np.arctan2(
            sin_angle,
            cos_angle
        )

        if signed_volume != 0:
            signed_angle *= np.sign(
                signed_volume
            )

        curvature = float(
            0.5
            * np.sum(
                edge_len
                * signed_angle
            )
        )

    return np.array(
        [
            volume,
            area,
            curvature,
            euler
        ],
        np.float32
    )


def top_k_components_cropped(binary):
    if np.count_nonzero(binary) < MIN_VOXELS:
        return []
    cropped = crop_to_active(binary)
    if cropped is None:
        return []
    labels, num = ndimage.label(cropped, structure=CONNECTIVITY_STRUCTURE)
    if num == 0:
        return []
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    ids = np.flatnonzero(counts >= MIN_VOXELS)
    ids = ids[ids != 0]
    if ids.size == 0:
        return []
    ids = ids[np.argsort(counts[ids])[::-1][:TOP_K]]
    objects = ndimage.find_objects(labels, max_label=num)
    components = []
    for component_id in ids:
        slc = objects[int(component_id) - 1]
        if slc is None:
            continue
        component = labels[slc] == int(component_id)
        components.append(component)
    return components


def extract_comink_features(volume, tumor_mask):
    volume = np.asarray(volume, np.float32)
    tumor_mask = np.asarray(tumor_mask, bool)
    if volume.shape != tumor_mask.shape:
        raise ValueError(f'Volume/mask mismatch: {volume.shape} vs {tumor_mask.shape}')
    roles = 1 + TOP_K
    thresholds = np.linspace(LO, HI, N_THRESHOLDS, dtype=np.float32)
    blocks = []

    def fill(binary, row):
        restricted = binary & tumor_mask
        row[0] = minkowski(restricted)
        for rank, component in enumerate(top_k_components_cropped(restricted), start=1):
            row[rank] = minkowski(component)
    if 'sublevel' in FILTRATIONS:
        sub = np.zeros((N_THRESHOLDS, roles, 4), np.float32)
        for ti, threshold in enumerate(thresholds):
            sb = volume < threshold if STRICT_SUBLEVEL else volume <= threshold
            fill(sb, sub[ti])
        blocks.append(sub.ravel())
    if 'superlevel' in FILTRATIONS:
        sup = np.zeros((N_THRESHOLDS, roles, 4), np.float32)
        for ti, threshold in enumerate(thresholds):
            sp = volume >= threshold if STRICT_SUBLEVEL else volume > threshold
            fill(sp, sup[N_THRESHOLDS - 1 - ti])
        blocks.append(sup.ravel())
    if not blocks:
        raise ValueError("FILTRATIONS must contain 'sublevel' and/or 'superlevel'.")
    return np.concatenate(blocks).astype(np.float32)


def patient_features(row):
    img, liver_mask = load_preprocessed_patient(row['ID'])
    tumor_mask = load_tumor_mask(row['ID'], liver_mask.shape)
    coords = np.nonzero(tumor_mask)
    tumor_slc = tuple((slice(int(c.min()), int(c.max()) + 1) for c in coords))
    img = img[(slice(None),) + tumor_slc]
    tumor_mask = tumor_mask[tumor_slc]
    x = np.concatenate([extract_comink_features(img[c], tumor_mask) for c in range(4)]).astype(np.float32)
    return (x, int(row['label']), row['ID'], row['type'])


def build_features(df, name):
    rows = df[['ID', 'type', 'label']].to_dict('records')
    results = Parallel(n_jobs=N_JOBS, backend='loky', batch_size=1, pre_dispatch=N_JOBS)((delayed(patient_features)(row) for row in tqdm(rows, desc=name)))
    X = np.asarray([r[0] for r in results], np.float32)
    y = np.asarray([r[1] for r in results], np.int64)
    ids = np.asarray([r[2] for r in results])
    types = np.asarray([r[3] for r in results])
    print(f'{name}: X={X.shape}, class0={(y == 0).sum()}, class1={(y == 1).sum()}')
    return (X, y, ids, types)


def find_balanced_threshold(y_true, y_prob, min_sensitivity=MIN_SENSITIVITY, min_specificity=MIN_SPECIFICITY):
    results = []
    for threshold in np.linspace(0.05, 0.95, 901):
        pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        balanced_accuracy = (sensitivity + specificity) / 2
        results.append({
            'threshold': threshold,
            'accuracy': accuracy,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'balanced_accuracy': balanced_accuracy,
        })
    valid = [r for r in results if r['sensitivity'] >= min_sensitivity and r['specificity'] >= min_specificity]
    if valid:
        best = max(valid, key=lambda r: (r['balanced_accuracy'], r['accuracy'], -abs(r['threshold'] - 0.5)))
    else:
        best = max(results, key=lambda r: (min(r['sensitivity'], r['specificity']), r['balanced_accuracy'], r['accuracy']))
    return (best, results)


def make_feature_names():
    names = []
    roles = ['global_tumor'] + [f'local{i}_tumor' for i in range(1, TOP_K + 1)]
    funcs = ['volume', 'surface_area', 'curvature_descriptor', 'surface_euler']
    thresholds = np.linspace(LO, HI, N_THRESHOLDS, dtype=np.float32)
    for phase in PHASE_NAMES:
        for filt in FILTRATIONS:
            grid = thresholds[::-1] if filt == 'superlevel' else thresholds
            for ti, threshold in enumerate(grid):
                for role in roles:
                    for func in funcs:
                        names.append(f'{phase}_{filt}_t{ti:02d}_{threshold:.4f}_{role}_{func}')
    return names


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f'CoMink: seed={RANDOM_STATE}, K={TOP_K}, filtration={FILTRATION_MODE}, device={XGB_DEVICE}')
    df = load_metadata()
    print(f'NPZ root: {PREPROCESSED_ROOT}')
    print('Preparing tumor masks on the preprocessed image grid...')
    preprocess_tumor_masks(df)
    train_val, test_df = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE, stratify=df['label'])
    train_df, val_df = train_test_split(train_val, test_size=0.125, random_state=RANDOM_STATE, stratify=train_val['label'])
    print(f'Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}')
    pd.concat([train_df.assign(split='train'), val_df.assign(split='val'), test_df.assign(split='test')])[['ID', 'type', 'label', 'split']].to_csv(f'{OUTPUT_PREFIX}_split_manifest.csv', index=False)
    X_train, y_train, ids_train, types_train = build_features(train_df, 'Train')
    X_val, y_val, ids_val, types_val = build_features(val_df, 'Val')
    X_test, y_test, ids_test, types_test = build_features(test_df, 'Test')
    expected = 4 * len(FILTRATIONS) * N_THRESHOLDS * (1 + TOP_K) * 4
    print('Expected features per patient:', expected)
    print(f'Filtrations: {FILTRATIONS} | phases=4 | thresholds={N_THRESHOLDS} | roles={1 + TOP_K} | MFs=4')
    for split, X, y, ids in (('train', X_train, y_train, ids_train), ('val', X_val, y_val, ids_val), ('test', X_test, y_test, ids_test)):
        if X.shape[1] != expected:
            raise RuntimeError(f'{split}: expected {expected}, got {X.shape[1]}')
        np.save(RESULTS_DIR / f'X_{split}_{RUN_NAME}.npy', X)
        np.save(RESULTS_DIR / f'y_{split}_{RUN_NAME}.npy', y)
        np.save(RESULTS_DIR / f'ids_{split}_{RUN_NAME}.npy', ids)
    names = np.asarray(make_feature_names(), str)
    pd.DataFrame({'index': np.arange(len(names)), 'feature': names}).to_csv(f'{OUTPUT_PREFIX}_feature_names.csv', index=False)
    selector_params = dict(
        n_estimators=SEL_N_ESTIMATORS,
        max_depth=SEL_MAX_DEPTH,
        learning_rate=SEL_LEARNING_RATE,
        subsample=SEL_SUBSAMPLE,
        colsample_bytree=SEL_COLSAMPLE_BYTREE,
        min_child_weight=SEL_MIN_CHILD_WEIGHT,
        gamma=SEL_GAMMA,
        reg_alpha=SEL_REG_ALPHA,
        reg_lambda=SEL_REG_LAMBDA,
        objective='binary:logistic',
        eval_metric='auc',
        tree_method=TREE_METHOD,
        device=XGB_DEVICE,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )
    selector = XGBClassifier(**selector_params)
    selector.fit(X_train, y_train)
    importance = selector.feature_importances_
    selected_idx = np.flatnonzero(importance > 0)
    if selected_idx.size == 0:
        raise RuntimeError('No nonzero-importance features found.')
    print(f'Nonzero/selected features: {len(selected_idx)}/{len(importance)}')
    Xtr = X_train[:, selected_idx]
    Xv = X_val[:, selected_idx]
    Xt = X_test[:, selected_idx]
    np.save(f'{OUTPUT_PREFIX}_selected_indices.npy', selected_idx)
    pd.DataFrame({'index': selected_idx, 'feature': names[selected_idx], 'importance': importance[selected_idx]}).to_csv(f'{OUTPUT_PREFIX}_selected_features.csv', index=False)
    final_params = dict(
        n_estimators=FINAL_N_ESTIMATORS,
        max_depth=FINAL_MAX_DEPTH,
        learning_rate=FINAL_LEARNING_RATE,
        subsample=FINAL_SUBSAMPLE,
        colsample_bytree=FINAL_COLSAMPLE_BYTREE,
        min_child_weight=FINAL_MIN_CHILD_WEIGHT,
        gamma=FINAL_GAMMA,
        reg_alpha=FINAL_REG_ALPHA,
        reg_lambda=FINAL_REG_LAMBDA,
        objective='binary:logistic',
        eval_metric='auc',
        tree_method=TREE_METHOD,
        device=XGB_DEVICE,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )
    model = XGBClassifier(**final_params)
    model.fit(Xtr, y_train, eval_set=[(Xv, y_val)], verbose=False)
    val_prob = model.predict_proba(Xv)[:, 1]
    best, _ = find_balanced_threshold(y_val, val_prob)
    threshold = best['threshold']
    print('\nBalanced validation threshold')
    print(f'Threshold         : {threshold:.6f}')
    print(f"Accuracy          : {best['accuracy']:.6f}")
    print(f"Sensitivity       : {best['sensitivity']:.6f}")
    print(f"Specificity       : {best['specificity']:.6f}")
    print(f"Balanced Accuracy : {best['balanced_accuracy']:.6f}")
    test_prob = model.predict_proba(Xt)[:, 1]
    pred = (test_prob >= threshold).astype(int)
    auc = roc_auc_score(y_test, test_prob)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, zero_division=0)
    prec = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    bal = (sens + spec) / 2
    print('\n================================================')
    print(' MCT-LTDiag: Tumor-restricted CoMink')
    print(' Class 1: CRLM+BCLM | Class 0: HCC+ICC+HH')
    print('================================================')
    print(f'AUC               : {auc:.6f}')
    print(f'Accuracy          : {acc:.6f}')
    print(f'Balanced Accuracy : {bal:.6f}')
    print(f'F1 Score          : {f1:.6f}')
    print(f'Sensitivity       : {sens:.6f}')
    print(f'Specificity       : {spec:.6f}')
    print(f'Precision         : {prec:.6f}')
    print(f'Recall            : {rec:.6f}')
    print(f'Threshold         : {threshold:.6f}')
    print(f'TN={tn}, FP={fp}, FN={fn}, TP={tp}')
    print('================================================')
    roles = ['global_tumor'] + [f'local{i}_tumor' for i in range(1, TOP_K + 1)]
    funcs = ['volume', 'surface_area', 'curvature_descriptor', 'surface_euler']
    pc = {p: 0 for p in PHASE_NAMES}
    fc = {f: 0 for f in FILTRATIONS}
    rc = {r: 0 for r in roles}
    mc = {m: 0 for m in funcs}
    per_t = (1 + TOP_K) * 4
    per_f = N_THRESHOLDS * per_t
    per_p = len(FILTRATIONS) * per_f
    for idx in selected_idx:
        pi = idx // per_p
        rem = idx % per_p
        fi = rem // per_f
        rem %= per_f
        ri = rem % per_t // 4
        mi = rem % 4
        pc[PHASE_NAMES[pi]] += 1
        fc[FILTRATIONS[fi]] += 1
        rc[roles[ri]] += 1
        mc[funcs[mi]] += 1
    print('\nSelected features per phase:')
    for k, v in pc.items():
        print(f'{k:7s}: {v}')
    print('\nSelected features per filtration:')
    for k, v in fc.items():
        print(f'{k:10s}: {v}')
    print('\nSelected features per role:')
    for k, v in rc.items():
        print(f'{k:14s}: {v}')
    print('\nSelected features per Minkowski functional:')
    for k, v in mc.items():
        print(f'{k:18s}: {v}')
    np.save(f'{OUTPUT_PREFIX}_test_prob.npy', test_prob)
    np.save(f'{OUTPUT_PREFIX}_test_pred.npy', pred)
    pd.DataFrame({'ID': ids_test, 'type': types_test, 'label': y_test, 'probability': test_prob, 'prediction': pred}).to_csv(f'{OUTPUT_PREFIX}_test_predictions.csv', index=False)
    pd.DataFrame([dict(
        seed=RANDOM_STATE,
        filtration=FILTRATION_MODE,
        top_k=TOP_K,
        n_thresholds=N_THRESHOLDS,
        min_voxels=MIN_VOXELS,
        mc_step_size=MC_STEP_SIZE,
        threshold_lo=LO,
        threshold_hi=HI,
        device=XGB_DEVICE,
        features=expected,
        selected_features=len(selected_idx),
        auc=auc,
        accuracy=acc,
        balanced_accuracy=bal,
        f1=f1,
        sensitivity=sens,
        specificity=spec,
        precision=prec,
        recall=rec,
        threshold=threshold,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )]).to_csv(f'{OUTPUT_PREFIX}_metrics.csv', index=False)


if __name__ == "__main__":
    main()
