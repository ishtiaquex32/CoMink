import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes


def _crop_active(binary, pad=0):
    binary = np.asarray(binary, dtype=bool)
    if not binary.any():
        return None
    coords = np.nonzero(binary)
    sl = tuple(
        slice(max(int(c.min()) - pad, 0), min(int(c.max()) + pad + 1, binary.shape[d]))
        for d, c in enumerate(coords)
    )
    return binary[sl]


def minkowski_3d(binary, spacing=1.0, step_size=1):
    """Compute [volume, surface_area, mean_curvature, euler_characteristic]."""
    binary = _crop_active(binary, pad=1)
    if binary is None:
        return np.zeros(4, dtype=np.float32)

    try:
        v, f, _, _ = marching_cubes(
            np.pad(binary.astype(np.uint8), 1),
            level=0.5,
            spacing=(float(spacing),) * 3,
            step_size=int(step_size),
            allow_degenerate=False,
            method="lewiner",
        )
    except Exception:
        return np.zeros(4, dtype=np.float32)

    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(cross, axis=1)

    signed_volume = np.sum(tri[:, 0] * np.cross(tri[:, 1], tri[:, 2])) / 6.0
    volume = abs(signed_volume)
    area = float(np.sum(0.5 * norm))

    directed_edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    edges = np.sort(directed_edges, axis=1)
    face_ids = np.tile(np.arange(len(f)), 3)

    unique_edges, inverse, counts = np.unique(
        edges, axis=0, return_inverse=True, return_counts=True
    )
    euler = len(v) - len(unique_edges) + len(f)

    normals = cross / np.maximum(norm[:, None], 1e-12)
    order = np.argsort(inverse, kind="stable")
    starts = np.cumsum(np.r_[0, counts[:-1]])
    valid = counts == 2

    curvature = 0.0
    if np.any(valid):
        starts = starts[valid]
        i1, i2 = order[starts], order[starts + 1]
        n1, n2 = normals[face_ids[i1]], normals[face_ids[i2]]

        ev = directed_edges[i1]
        edge_vec = v[ev[:, 1]] - v[ev[:, 0]]
        edge_len = np.linalg.norm(edge_vec, axis=1)
        tangent = edge_vec / np.maximum(edge_len[:, None], 1e-12)

        sin_angle = np.sum(np.cross(n1, n2) * tangent, axis=1)
        cos_angle = np.clip(np.sum(n1 * n2, axis=1), -1.0, 1.0)
        signed_angle = np.arctan2(sin_angle, cos_angle)
        if signed_volume != 0:
            signed_angle *= np.sign(signed_volume)
        curvature = float(0.5 * np.sum(edge_len * signed_angle))

    return np.array([volume, area, curvature, euler], dtype=np.float32)


def _top_k_components(binary, top_k, structure, min_voxels):
    if top_k <= 0 or np.count_nonzero(binary) < min_voxels:
        return []
    cropped = _crop_active(binary, pad=0)
    if cropped is None:
        return []

    labels, num = ndi.label(cropped, structure=structure)
    if num == 0:
        return []

    counts = np.bincount(labels.ravel())
    counts[0] = 0
    ids = np.flatnonzero(counts >= min_voxels)
    ids = ids[ids != 0]
    if ids.size == 0:
        return []

    ids = ids[np.argsort(counts[ids])[::-1][:top_k]]
    objects = ndi.find_objects(labels, max_label=num)
    return [labels[objects[int(cid) - 1]] == int(cid) for cid in ids if objects[int(cid) - 1] is not None]


def extract_comink_channel(
    volume,
    mask,
    spacing=1.0,
    n_thresholds=50,
    intensity_range=(0.0, 1.0),
    use_minmax=False,
    top_k=2,
    connectivity=1,
    min_voxels=27,
    strict_sublevel=True,
    filtrations=("sublevel", "superlevel"),
    mc_step_size=1,
):
    vol = np.asarray(volume, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    roles = 1 + int(top_k)

    if use_minmax:
        lo, hi = float(vol.min()), float(vol.max())
        vol = np.zeros_like(vol) if hi <= lo else (vol - lo) / (hi - lo)
        thresholds = np.linspace(0.0, 1.0, n_thresholds, dtype=np.float32)
    else:
        lo, hi = float(intensity_range[0]), float(intensity_range[1])
        vol = np.clip(vol, lo, hi)
        thresholds = np.linspace(lo, hi, n_thresholds, dtype=np.float32)

    structure = ndi.generate_binary_structure(3, int(connectivity))
    blocks = []

    for flt in filtrations:
        ts = thresholds if flt == "sublevel" else thresholds[::-1]
        arr = np.zeros((n_thresholds, roles, 4), dtype=np.float32)
        for ti, t in enumerate(ts):
            if flt == "sublevel":
                excursion = (vol < t if strict_sublevel else vol <= t) & mask
            else:
                excursion = (vol >= t if strict_sublevel else vol > t) & mask
            if not excursion.any():
                continue
            arr[ti, 0] = minkowski_3d(excursion, spacing=spacing, step_size=mc_step_size)
            for rank, comp in enumerate(_top_k_components(excursion, top_k, structure, min_voxels), start=1):
                arr[ti, rank] = minkowski_3d(comp, spacing=spacing, step_size=mc_step_size)
        blocks.append(arr.ravel())

    return np.concatenate(blocks).astype(np.float32)


def extract_comink_patient(img, masks, spacing, cfg):
    feats = []
    for c in range(img.shape[0]):
        m = masks[c] if masks.ndim == 4 else masks
        coords = np.nonzero(m)
        sl = tuple(slice(int(x.min()), int(x.max()) + 1) for x in coords)
        feats.append(
            extract_comink_channel(
                img[c][sl],
                m[sl],
                spacing=spacing,
                n_thresholds=cfg["n_thresholds"],
                intensity_range=tuple(cfg["intensity_range"]),
                use_minmax=cfg["use_minmax"],
                top_k=cfg["top_k"],
                connectivity=cfg["connectivity"],
                min_voxels=cfg["min_voxels"],
                strict_sublevel=cfg["strict_sublevel"],
                filtrations=tuple(cfg["filtrations"]),
                mc_step_size=cfg["mc_step_size"],
            )
        )
    return np.concatenate(feats).astype(np.float32)


def comink_feature_names(channels, cfg):
    roles = ["global"] + [f"comp{i}" for i in range(1, int(cfg["top_k"]) + 1)]
    funcs = ("volume", "surface_area", "mean_curvature", "euler")
    lo, hi = (0.0, 1.0) if cfg["use_minmax"] else tuple(cfg["intensity_range"])
    thresholds = np.linspace(lo, hi, cfg["n_thresholds"])
    names = []
    for ch in channels:
        for flt in cfg["filtrations"]:
            ts = thresholds if flt == "sublevel" else thresholds[::-1]
            for ti, t in enumerate(ts):
                for r in roles:
                    for fn in funcs:
                        names.append(f"{ch}_{flt}_t{ti:02d}_{t:.4f}_{r}_{fn}")
    return np.asarray(names, dtype=str)
