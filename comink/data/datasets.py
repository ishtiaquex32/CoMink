import random
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import zoom


def load_manifest(preprocessed_dir):
    root = Path(preprocessed_dir)
    df = pd.read_csv(root / "manifest.csv")
    df["split"] = df["split"].astype(str).str.lower()
    missing = [pid for pid in df["ID"] if not (root / f"{pid}.npz").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} NPZ files in {root}, e.g. {missing[:5]}")
    return df.reset_index(drop=True)


def load_patient_npz(preprocessed_dir, pid, channels):
    with np.load(Path(preprocessed_dir) / f"{pid}.npz", allow_pickle=False) as d:
        img = np.asarray(d["img"], dtype=np.float32)
        mask = np.asarray(d["mask"], dtype=bool)
        spacing = float(np.asarray(d["spacing"]).ravel()[0]) if "spacing" in d else 1.0
        if "channels" in d:
            stored = tuple(str(x) for x in np.asarray(d["channels"]).ravel())
            idx = [stored.index(ch) for ch in channels]
            img = img[idx]
            if mask.ndim == 4:
                mask = mask[idx]
    return img, mask, spacing


def _resize3d(x, shape):
    if tuple(x.shape) == tuple(shape):
        return x
    factors = tuple(shape[i] / x.shape[i] for i in range(3))
    return zoom(x, factors, order=1, mode="nearest", prefilter=False).astype(np.float32)


def extract_tumor_roi(img, mask, model_shape=(64, 64, 64), margin_vox=4):
    union = np.logical_or.reduce(mask, axis=0) if mask.ndim == 4 else mask
    coords = np.argwhere(union)
    lo = np.maximum(coords.min(0) - margin_vox, 0)
    hi = np.minimum(coords.max(0) + margin_vox + 1, union.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    img = img[(slice(None),) + sl] * union[sl][None].astype(np.float32)
    img = np.stack([_resize3d(v, model_shape) for v in img], axis=0)
    return np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def make_tumor_dataset(df, preprocessed_dir, channels, model_shape=(64, 64, 64), margin_vox=4, augment=False):
    import torch
    from torch.utils.data import Dataset

    class TumorVolumeDataset(Dataset):
        def __init__(self):
            self.df = df.reset_index(drop=True)

        def __len__(self):
            return len(self.df)

        def __getitem__(self, i):
            row = self.df.iloc[i]
            img, mask, _ = load_patient_npz(preprocessed_dir, row["ID"], channels)
            x = extract_tumor_roi(img, mask, model_shape=model_shape, margin_vox=margin_vox)
            if augment:
                for axis in (1, 2, 3):
                    if random.random() < 0.5:
                        x = np.flip(x, axis).copy()
            return torch.from_numpy(x), torch.tensor(int(row["label"]), dtype=torch.long), str(row["ID"])

    return TumorVolumeDataset()
