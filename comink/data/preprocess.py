import glob
import hashlib
import os
import re
import tarfile
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def _save_npz(out_path, img, mask, spacing, channels):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        img=np.asarray(img, dtype=np.float16),
        mask=np.asarray(mask, dtype=bool),
        spacing=np.float32(spacing),
        channels=np.asarray(channels),
    )
    tmp.replace(out_path)


def _stratified_splits(df, seed):
    train_val, test_df = train_test_split(df, test_size=0.20, random_state=seed, stratify=df["label"])
    train_df, val_df = train_test_split(train_val, test_size=0.125, random_state=seed, stratify=train_val["label"])
    return pd.concat([
        train_df.assign(split="train"),
        val_df.assign(split="val"),
        test_df.assign(split="test"),
    ]).reset_index(drop=True)


# ---------- UCSF-PDGM ----------
FOLLOWUP_PAIRS = (
    ("0433", "0315", "FU007d"),
    ("0431", "0278", "FU001d"),
    ("0396", "0175", "FU175d"),
    ("0429", "0138", "FU003d"),
    ("0409", "0181", "FU001d"),
    ("0391", "0289", "FU016d"),
)

FOLLOWUP_TO_PATIENT = {}
SCAN_ALIASES = {}
for _base, _fu, _sfx in FOLLOWUP_PAIRS:
    _patient = f"UCSF-PDGM-{_base}"
    _old = f"UCSF-PDGM-{_fu}"
    _new = f"{_patient}_{_sfx}"
    FOLLOWUP_TO_PATIENT[_old] = _patient
    FOLLOWUP_TO_PATIENT[_new] = _patient
    SCAN_ALIASES[_old] = _new
    SCAN_ALIASES[_new] = _old


def _normalize_ucsf_id(pid):
    raw = str(pid).strip()
    if "_FU" in raw.upper():
        head, tail = raw.split("_", 1)
        return f"{_normalize_ucsf_id(head)}_{tail}"
    token = raw.split("-")[-1]
    try:
        return f"UCSF-PDGM-{int(float(token)):04d}"
    except (TypeError, ValueError):
        return f"UCSF-PDGM-{token.zfill(4)}"


def _resolve_ucsf_folder(raw_dir, pid):
    for cand in (pid, SCAN_ALIASES.get(pid)):
        if cand:
            folder = os.path.join(raw_dir, f"{cand}_nifti")
            if os.path.isdir(folder):
                return folder
    return None


def _load_aligned_nifti(path, ref_img, is_label=False):
    img = nib.load(path)
    if img.shape != ref_img.shape or not np.allclose(img.affine, ref_img.affine, atol=1e-4):
        img = resample_from_to(img, ref_img, order=0 if is_label else 1)
    data = np.asarray(img.dataobj)
    return np.rint(data).astype(np.uint8) if is_label else data.astype(np.float32)


def _preprocess_ucsf_patient(pid, raw_dir, out_dir, channels, pcfg):
    out_path = Path(out_dir) / f"{pid}.npz"
    if out_path.is_file():
        return pid, True

    folder = _resolve_ucsf_folder(raw_dir, pid)
    if folder is None:
        return pid, False

    mod_files = {}
    for mod in channels:
        hits = sorted(glob.glob(os.path.join(folder, f"*_{mod}_bias.nii.gz"))) if pcfg["prefer_bias_corrected"] else []
        if not hits:
            hits = sorted(glob.glob(os.path.join(folder, f"*_{mod}.nii.gz")))
        if not hits:
            return pid, False
        mod_files[mod] = hits[0]

    ref_img = nib.load(mod_files["T1c"])
    tumor_hits = sorted(glob.glob(os.path.join(folder, "*_tumor_segmentation.nii.gz")))
    if not tumor_hits:
        return pid, False

    tumor_labels = _load_aligned_nifti(tumor_hits[0], ref_img, is_label=True)
    wt_mask = np.isin(tumor_labels, pcfg["tumor_labels"])
    if not wt_mask.any():
        return pid, False

    brain_hits = sorted(glob.glob(os.path.join(folder, "*_brain_parenchyma_segmentation.nii.gz"))) or sorted(
        glob.glob(os.path.join(folder, "*_brain_segmentation.nii.gz"))
    )
    if brain_hits:
        brain_mask = (_load_aligned_nifti(brain_hits[0], ref_img, is_label=True) > 0) | wt_mask
    else:
        brain_mask = (_load_aligned_nifti(mod_files["T1c"], ref_img) > 0) | wt_mask

    norm_mask = brain_mask & (~wt_mask)
    ref_mask = norm_mask if int(norm_mask.sum()) >= 1000 else brain_mask
    z_min, z_max = pcfg["z_window"]
    pad = int(pcfg["bbox_padding"])

    coords = np.argwhere(wt_mask)
    lo = np.maximum(coords.min(0) - pad, 0)
    hi = np.minimum(coords.max(0) + pad + 1, wt_mask.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    roi_wt = wt_mask[sl]

    vols = []
    for mod in channels:
        vol = np.maximum(np.nan_to_num(_load_aligned_nifti(mod_files[mod], ref_img), 0.0), 0.0)
        p_lo, p_hi = np.percentile(vol[brain_mask], pcfg["clip_percentiles"])
        if p_hi > p_lo:
            vol = np.clip(vol, p_lo, p_hi)
        mu, sigma = float(vol[ref_mask].mean()), float(vol[ref_mask].std())
        sigma = sigma if np.isfinite(sigma) and sigma >= 1e-6 else 1.0
        z_roi = np.clip((vol[sl] - mu) / sigma, z_min, z_max)
        scaled = np.zeros_like(z_roi, dtype=np.float32)
        scaled[roi_wt] = (z_roi[roi_wt] - z_min) / (z_max - z_min)
        vols.append(scaled)

    _save_npz(out_path, np.stack(vols, axis=0), roi_wt, 1.0, channels)
    return pid, True


def preprocess_ucsf(cfg, n_jobs):
    df = pd.read_csv(cfg["metadata_csv"])
    df = df[df["WHO CNS Grade"].isin([2, 3, 4])].copy()
    df["label"] = (df["WHO CNS Grade"] == 4).astype(int)
    df["ID"] = df["ID"].map(_normalize_ucsf_id)
    df["patient_id"] = df["ID"].map(lambda x: FOLLOWUP_TO_PATIENT.get(x, x))
    df = df.drop_duplicates("ID").reset_index(drop=True)

    out_dir = Path(cfg["preprocessed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    res = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_preprocess_ucsf_patient)(pid, cfg["raw_dir"], out_dir, cfg["channels"], cfg["preprocessing"])
        for pid in tqdm(df["ID"].tolist(), desc="UCSF-PDGM")
    )
    ok_ids = {pid for pid, ok in res if ok}
    df = df[df["ID"].isin(ok_ids)].reset_index(drop=True)

    patients = df.groupby("patient_id", as_index=False)["label"].first()
    patients = _stratified_splits(patients, cfg["split_seed"])
    df = df.merge(patients[["patient_id", "split"]], on="patient_id", how="left")
    df[["ID", "patient_id", "WHO CNS Grade", "label", "split"]].to_csv(out_dir / "manifest.csv", index=False)


# ---------- BreastDM ----------
_BREADM_FILES = {"PRE": "VIBRANT.npy", "POST2": "VIBRANT+C2.npy", "SUB2": "SUB2.npy"}
_BREADM_RE = re.compile(r"BreaDM-(Be|Ma)-(\d+)", re.I)


def _canonical_3d(arr):
    arr = np.squeeze(np.asarray(arr))
    return np.moveaxis(arr, int(np.argmin(arr.shape)), -1)


def _preprocess_breastdm_patient(row, out_dir, channels, pcfg):
    out_path = Path(out_dir) / f"{row['ID']}.npz"
    if out_path.is_file():
        return row["ID"], True

    images = [_canonical_3d(np.load(row[f"path_{ch}"])).astype(np.float32) for ch in channels]
    masks = [_canonical_3d(np.load(row[f"mask_{ch}"])) > 0 for ch in channels]
    src = np.asarray(pcfg["src_spacing_mm"], dtype=float)
    tgt = float(pcfg["target_spacing_mm"])
    union = np.logical_or.reduce(masks)

    margin = np.ceil(pcfg["crop_margin_mm"] / src).astype(int)
    idx = np.argwhere(union)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, union.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))

    images = [np.nan_to_num(im[sl], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32) for im in images]
    masks = [m[sl] for m in masks]

    factors = tuple(src / tgt)
    if not np.allclose(factors, 1.0):
        images = [ndi.zoom(im, factors, order=1, mode="nearest", prefilter=False).astype(np.float32) for im in images]
        masks = [ndi.zoom(m.astype(np.float32), factors, order=0, mode="nearest", prefilter=False) > 0.5 for m in masks]
    if pcfg["smooth_sigma_vox"] > 0:
        images = [ndi.gaussian_filter(im, pcfg["smooth_sigma_vox"], mode="nearest").astype(np.float32) for im in images]

    pre_i = channels.index("PRE")
    pre, pre_m = images[pre_i], masks[pre_i]
    dist = ndi.distance_transform_edt(~pre_m, sampling=(tgt,) * 3)
    ring = (dist > pcfg["ring_inner_mm"]) & (dist <= pcfg["ring_outer_mm"]) & np.isfinite(pre)
    if int((ring & (np.abs(pre) > 1e-8)).sum()) >= pcfg["min_ring_voxels"]:
        ring = ring & (np.abs(pre) > 1e-8)
    elif int(ring.sum()) < pcfg["min_ring_voxels"]:
        ring = (~pre_m) & np.isfinite(pre)

    vals = pre[ring].astype(np.float64)
    center = float(np.median(vals))
    scale = max(1.4826 * float(np.median(np.abs(vals - center))), pcfg["min_scale"])
    norm_imgs = np.stack([((im - center) / scale).astype(np.float32) for im in images], axis=0)
    _save_npz(out_path, norm_imgs, np.stack(masks, axis=0), tgt, channels)
    return row["ID"], True


def preprocess_breastdm(cfg, n_jobs):
    seg_dir = Path(cfg["raw_dir"]) / "seg3D"
    channels = cfg["channels"]
    rows = []
    for split in ("train", "val", "test"):
        img_root, lbl_root = seg_dir / split / "images", seg_dir / split / "labels"
        if not img_root.is_dir():
            continue
        for pdir in sorted(p for p in img_root.iterdir() if p.is_dir()):
            m = _BREADM_RE.search(pdir.name)
            if not m:
                continue
            row = {"ID": pdir.name, "split": split, "label": 1 if m.group(1).lower() == "ma" else 0}
            ok = True
            for ch in channels:
                fname = _BREADM_FILES[ch]
                ip = pdir / fname
                mp = (lbl_root / pdir.name / fname) if (lbl_root / pdir.name).is_dir() else (lbl_root / f"{pdir.name}.npy")
                if not (ip.is_file() and mp.is_file()):
                    ok = False
                    break
                row[f"path_{ch}"], row[f"mask_{ch}"] = str(ip), str(mp)
            if ok:
                rows.append(row)

    if cfg["preprocessing"].get("deduplicate_splits", True):
        seen_id, seen_hash, kept = set(), set(), []
        for r in rows:
            h = hashlib.sha256()
            for ch in channels:
                h.update(Path(r[f"path_{ch}"]).read_bytes())
            digest = h.hexdigest()
            if r["ID"] not in seen_id and digest not in seen_hash:
                seen_id.add(r["ID"])
                seen_hash.add(digest)
                kept.append(r)
        rows = kept

    out_dir = Path(cfg["preprocessed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_preprocess_breastdm_patient)(r, out_dir, channels, cfg["preprocessing"])
        for r in tqdm(rows, desc="BreastDM")
    )
    pd.DataFrame(rows)[["ID", "split", "label"]].to_csv(out_dir / "manifest.csv", index=False)


# ---------- MCT-LTDiag ----------
_MCT_PHASES = ("nc.nii.gz", "art.nii.gz", "pvp.nii.gz", "delay.nii.gz")
_MCT_CLASS1 = {"CRLM", "BCLM"}


def _preprocess_mct_patient(row, out_dir, channels, pcfg):
    out_path = Path(out_dir) / f"{row['ID']}.npz"
    if out_path.is_file():
        return row["ID"], True

    hu_lo, hu_hi = pcfg["hu_window"]
    clip_lo, clip_hi = pcfg["clip_range"]
    iso = float(pcfg["iso_spacing_mm"])

    with tarfile.open(row["tar_path"], "r") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]

        def _find(fname, folder=None, exclude=None):
            hits = [
                m for m in members
                if os.path.basename(m.name.replace("\\", "/").lower()) == fname
                and (folder is None or f"{folder}/" in m.name.replace("\\", "/").lower())
                and (exclude is None or not os.path.basename(m.name.lower()).startswith(exclude))
            ]
            return min(hits, key=lambda m: len(m.name))

        def _load(m):
            with tempfile.NamedTemporaryFile(suffix=".nii.gz") as tmp:
                tmp.write(tar.extractfile(m).read())
                tmp.flush()
                im = nib.load(tmp.name)
                return nib.Nifti1Image(np.squeeze(im.get_fdata(dtype=np.float32)), im.affine.copy())

        liver_img = _load(_find("liver_mask_pvp.nii.gz"))
        tumor_img = _load(_find("mask_pvp.nii.gz", exclude="liver_"))
        ref = (liver_img.shape, liver_img.affine)
        if tumor_img.shape != ref[0] or not np.allclose(tumor_img.affine, ref[1], atol=1e-3):
            tumor_img = resample_from_to(tumor_img, ref, order=0, mode="constant", cval=0)

        phase_vols = []
        for p in _MCT_PHASES:
            im = _load(_find(p, folder="nifti"))
            if im.shape != ref[0] or not np.allclose(im.affine, ref[1], atol=1e-3):
                im = resample_from_to(im, ref, order=1, mode="constant", cval=hu_lo)
            phase_vols.append(np.asarray(im.dataobj, np.float32))

        liver0 = np.asarray(liver_img.dataobj, np.float32) > 0
        tumor0 = np.asarray(tumor_img.dataobj, np.float32) > 0
        zooms = np.asarray([float(z) for z in np.sqrt((liver_img.affine[:3, :3] ** 2).sum(0))], dtype=float)

    idx = np.argwhere(liver0)
    margin = np.ceil(pcfg["liver_margin_mm"] / zooms).astype(int)
    sl = tuple(
        slice(int(a), int(b))
        for a, b in zip(np.maximum(idx.min(0) - margin, 0), np.minimum(idx.max(0) + margin + 1, liver0.shape))
    )
    factors = tuple(zooms / iso)
    liver_iso = ndi.zoom(liver0[sl].astype(np.float32), factors, order=1, mode="nearest", prefilter=False) > 0.5
    tumor_iso = ndi.zoom(tumor0[sl].astype(np.uint8), factors, order=0, mode="nearest", prefilter=False).astype(bool)

    stat_mask = ndi.binary_erosion(liver_iso, iterations=pcfg["erode_vox"]) if pcfg["erode_vox"] > 0 else liver_iso
    if int(stat_mask.sum()) < 1000:
        stat_mask = liver_iso

    out_vols = []
    for v in phase_vols:
        v = np.clip(np.nan_to_num(v[sl], nan=hu_lo, posinf=hu_hi, neginf=hu_lo), hu_lo, hu_hi)
        v = ndi.zoom(v, factors, order=1, mode="nearest", prefilter=False).astype(np.float32)
        if pcfg["smooth_sigma_vox"] > 0:
            v = ndi.gaussian_filter(v, pcfg["smooth_sigma_vox"], mode="nearest")
        vals = v[stat_mask]
        med = float(np.median(vals))
        if pcfg["norm_mode"] == "zscore":
            mad = max(1.4826 * float(np.median(np.abs(vals - med))), 1.0)
            v = (v - med) / mad
        elif pcfg["norm_mode"] == "subtract":
            v = v - med
        v = np.clip(v, clip_lo, clip_hi)
        v[~liver_iso] = 0.0
        out_vols.append(v)

    idx2 = np.argwhere(liver_iso)
    sl2 = tuple(slice(int(a), int(b)) for a, b in zip(idx2.min(0), idx2.max(0) + 1))
    _save_npz(out_path, np.stack([v[sl2] for v in out_vols], axis=0), tumor_iso[sl2], iso, channels)
    return row["ID"], True


def preprocess_mct(cfg, n_jobs):
    df = pd.read_csv(cfg["metadata_csv"], sep=None, engine="python")
    df["ID"] = df["ID"].astype(str).str.strip()
    df["type"] = df["type"].astype(str).str.strip().str.upper()
    df["label"] = df["type"].isin(_MCT_CLASS1).astype(int)
    df["tar_path"] = df["ID"].map(lambda x: os.path.join(cfg["raw_dir"], f"{x}.tar"))

    out_dir = Path(cfg["preprocessed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_preprocess_mct_patient)(r, out_dir, cfg["channels"], cfg["preprocessing"])
        for r in tqdm(df[["ID", "tar_path"]].to_dict("records"), desc="MCT-LTDiag")
    )
    df = _stratified_splits(df, cfg["split_seed"])
    df[["ID", "split", "label"]].to_csv(out_dir / "manifest.csv", index=False)


def preprocess_dataset(cfg, n_jobs=8):
    name = cfg["dataset"].lower()
    if name == "ucsf_pdgm":
        preprocess_ucsf(cfg, n_jobs)
    elif name == "breastdm":
        preprocess_breastdm(cfg, n_jobs)
    elif name == "mct_ltdiag":
        preprocess_mct(cfg, n_jobs)
    else:
        raise ValueError(f"Unsupported dataset: {name}")
