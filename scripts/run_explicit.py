#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from tqdm import tqdm

from comink.data import load_manifest, load_patient_npz
from comink.features import (
    comink_feature_names,
    extract_comink_patient,
    extract_radiomics_patient,
    extract_tda_patient,
    tda_feature_names,
)
from comink.models import fit_two_stage_xgb
from comink.utils import (
    aggregate_seed_metrics,
    compute_metrics,
    find_balanced_threshold,
    load_config,
)


def _extract_matrix(df, method, cfg, n_jobs):
    root, channels = cfg["preprocessed_dir"], cfg["channels"]
    rows = df.to_dict("records")

    if method in ("comink", "global_mf"):
        comink_cfg = dict(cfg["comink"])
        if method == "global_mf":
            comink_cfg["top_k"] = 0

        def _worker(r):
            img, mask, sp = load_patient_npz(root, r["ID"], channels)
            return extract_comink_patient(img, mask, sp, comink_cfg)

        feats = Parallel(n_jobs=n_jobs, backend="loky", batch_size=1)(
            delayed(_worker)(r) for r in tqdm(rows, desc=method)
        )
        return np.asarray(feats, dtype=np.float32), comink_feature_names(channels, comink_cfg)

    if method == "tda":
        def _worker(r):
            img, mask, _ = load_patient_npz(root, r["ID"], channels)
            return extract_tda_patient(img, mask, cfg["tda"])

        feats = Parallel(n_jobs=n_jobs, backend="loky", batch_size=1)(
            delayed(_worker)(r) for r in tqdm(rows, desc="tda")
        )
        return np.asarray(feats, dtype=np.float32), tda_feature_names(channels, cfg["tda"]["n_thresholds"])

    if method == "radiomics":
        def _worker(r):
            img, mask, sp = load_patient_npz(root, r["ID"], channels)
            return extract_radiomics_patient(img, mask, sp, channels, cfg["radiomics"])

        dicts = Parallel(n_jobs=n_jobs, backend="loky", batch_size=1)(
            delayed(_worker)(r) for r in tqdm(rows, desc="radiomics")
        )
        frame = pd.DataFrame(dicts)
        names = np.asarray(sorted(frame.columns), dtype=str)
        return frame[names].to_numpy(dtype=np.float32), names

    raise ValueError(f"Unknown method: {method}")


def main():
    ap = argparse.ArgumentParser(description="Run explicit feature extraction and classification.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", choices=("comink", "global_mf", "tda", "radiomics"), default="comink")
    ap.add_argument("--top-k", type=int, default=None, help="Override CoMink top_k (e.g., 0, 1, 2, 3).")
    ap.add_argument("--filtration", choices=("both", "sublevel", "superlevel"), default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--n-jobs", type=int, default=min(16, os.cpu_count() or 1))
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.top_k is not None:
        cfg["comink"]["top_k"] = args.top_k
    if args.filtration is not None:
        cfg["comink"]["filtrations"] = ["sublevel", "superlevel"] if args.filtration == "both" else [args.filtration]

    tag = args.method
    if args.method == "comink":
        flt_tag = "both" if len(cfg["comink"]["filtrations"]) == 2 else cfg["comink"]["filtrations"][0]
        tag = f"comink_k{cfg['comink']['top_k']}_{flt_tag}"

    out_dir = Path(cfg["results_dir"]) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_manifest(cfg["preprocessed_dir"])
    X, names = _extract_matrix(df, args.method, cfg, args.n_jobs)
    y = df["label"].to_numpy(dtype=np.int64)
    splits = df["split"].to_numpy()

    tr, va, te = splits == "train", splits == "val", splits == "test"
    X_tr, y_tr = X[tr], y[tr]
    X_va, y_va = X[va], y[va]
    X_te, y_te = X[te], y[te]

    if args.method == "radiomics":
        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(X_tr)
        X_va = imp.transform(X_va)
        X_te = imp.transform(X_te)

    seeds = args.seeds or cfg["seeds"]
    per_seed = []
    for seed in seeds:
        _, sel_idx, val_prob, test_prob = fit_two_stage_xgb(
            X_tr, y_tr, X_va, y_va, X_te, cfg["xgboost"], seed=seed, n_jobs=args.n_jobs
        )
        thr = find_balanced_threshold(
            y_va, val_prob, cfg["threshold"]["min_sensitivity"], cfg["threshold"]["min_specificity"]
        )["threshold"]
        metrics = compute_metrics(y_te, test_prob, thr)
        metrics["seed"] = seed
        metrics["selected_features"] = int(len(sel_idx))
        per_seed.append(metrics)

        np.save(out_dir / f"val_prob_seed{seed}.npy", val_prob)
        np.save(out_dir / f"test_prob_seed{seed}.npy", test_prob)

    summary = {"dataset": cfg["dataset"], "method": tag, "seeds": seeds, "summary": aggregate_seed_metrics(per_seed), "per_seed": per_seed}
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[{cfg['dataset']} | {tag}] ({len(seeds)} seeds)")
    for k in ("auc", "accuracy", "f1", "sensitivity", "specificity"):
        s = summary["summary"][k]
        print(f"  {k:12s}: {s['mean']:.1f} ± {s['std']:.1f}")


if __name__ == "__main__":
    main()
