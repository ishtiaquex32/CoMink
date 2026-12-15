#!/usr/bin/env python3
"""Minimal synthetic 3D demo to verify CoMink extraction without external datasets."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from comink.features import comink_feature_names, extract_comink_patient


def make_synthetic_volume(shape=(32, 32, 32), seed=0):
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    c = np.array(shape) / 2.0
    mask = ((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) <= (shape[0] * 0.35) ** 2

    ch0 = rng.uniform(0.0, 1.0, size=shape).astype(np.float32) * mask
    ch1 = np.clip(ch0 + 0.25 * mask, 0.0, 1.0).astype(np.float32)
    return np.stack([ch0, ch1], axis=0), mask


def main():
    img, mask = make_synthetic_volume()
    cfg = {
        "n_thresholds": 10,
        "intensity_range": [0.0, 1.0],
        "use_minmax": False,
        "top_k": 2,
        "connectivity": 1,
        "min_voxels": 10,
        "strict_sublevel": True,
        "filtrations": ["sublevel", "superlevel"],
        "mc_step_size": 1,
    }
    feat = extract_comink_patient(img, mask, spacing=1.0, cfg=cfg)
    names = comink_feature_names(["CH0", "CH1"], cfg)
    assert len(feat) == len(names)
    print(f"CoMink demo succeeded: extracted {len(feat)} features ({np.count_nonzero(feat)} nonzero).")


if __name__ == "__main__":
    main()
