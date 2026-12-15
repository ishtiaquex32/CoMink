import numpy as np


def _betti_curves_channel(vol, mask, n_thresholds=50, min_lifetime_frac=0.02, crop_pad=1):
    import gudhi as gd

    idx = np.argwhere(mask)
    lo_i = np.maximum(idx.min(0) - crop_pad, 0)
    hi_i = np.minimum(idx.max(0) + crop_pad + 1, mask.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo_i, hi_i))
    vol, mask = np.asarray(vol[sl], np.float32), np.asarray(mask[sl], bool)

    vals = vol[mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.zeros(3 * n_thresholds, dtype=np.float32)

    lo, hi = float(vals.min()), float(vals.max())
    if hi <= lo:
        return np.zeros(3 * n_thresholds, dtype=np.float32)

    thresholds = np.linspace(lo, hi, n_thresholds, dtype=np.float32)
    min_life = min_lifetime_frac * (hi - lo)
    sentinel = hi + max(hi - lo, 1.0)
    filt = np.where(mask, vol, sentinel).astype(np.float32)

    cc = gd.CubicalComplex(top_dimensional_cells=filt)
    cc.compute_persistence()

    curves = [np.zeros(n_thresholds, dtype=np.float32) for _ in range(3)]
    for dim, (birth, death) in cc.persistence():
        if dim > 2:
            continue
        if death == float("inf"):
            death = float(thresholds[-1])
        if death - birth < min_life:
            continue
        curves[dim][(thresholds >= birth) & (thresholds < death)] += 1

    return np.concatenate([c / c.max() if c.max() > 0 else c for c in curves]).astype(np.float32)


def extract_tda_patient(img, masks, cfg):
    feats = []
    for c in range(img.shape[0]):
        m = masks[c] if masks.ndim == 4 else masks
        feats.append(
            _betti_curves_channel(
                img[c],
                m,
                n_thresholds=cfg["n_thresholds"],
                min_lifetime_frac=cfg["min_lifetime_frac"],
                crop_pad=cfg["crop_pad"],
            )
        )
    return np.concatenate(feats).astype(np.float32)


def tda_feature_names(channels, n_thresholds):
    return np.asarray(
        [f"{ch}_beta{b}_t{t:02d}" for ch in channels for b in range(3) for t in range(n_thresholds)],
        dtype=str,
    )
