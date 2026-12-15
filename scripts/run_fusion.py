#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from comink.data import load_manifest
from comink.utils import (
    aggregate_seed_metrics,
    choose_fusion_alpha,
    compute_metrics,
    find_balanced_threshold,
    load_config,
)


def main():
    ap = argparse.ArgumentParser(description="Probability-level late fusion between R3D-18 and explicit features.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--dl-dir", default="r3d18", help="Subfolder under results_dir for DL probabilities.")
    ap.add_argument("--feat-dir", default="comink_k2_both", help="Subfolder under results_dir for explicit probabilities.")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    res_root = Path(cfg["results_dir"])
    dl_path = res_root / args.dl_dir
    feat_path = res_root / args.feat_dir
    out_dir = res_root / f"fusion_{args.dl_dir}_{args.feat_dir}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_manifest(cfg["preprocessed_dir"])
    y_va = df.loc[df["split"] == "val", "label"].to_numpy(dtype=np.int64)
    y_te = df.loc[df["split"] == "test", "label"].to_numpy(dtype=np.int64)

    seeds = args.seeds or cfg["seeds"]
    per_seed = []

    for seed in seeds:
        p_dl_va = np.load(dl_path / f"val_prob_seed{seed}.npy")
        p_dl_te = np.load(dl_path / f"test_prob_seed{seed}.npy")
        p_ft_va = np.load(feat_path / f"val_prob_seed{seed}.npy")
        p_ft_te = np.load(feat_path / f"test_prob_seed{seed}.npy")

        alpha, val_auc = choose_fusion_alpha(y_va, p_ft_va, p_dl_va)
        p_fused_va = alpha * p_ft_va + (1.0 - alpha) * p_dl_va
        p_fused_te = alpha * p_ft_te + (1.0 - alpha) * p_dl_te

        thr = find_balanced_threshold(
            y_va, p_fused_va, cfg["threshold"]["min_sensitivity"], cfg["threshold"]["min_specificity"],
            grid=np.linspace(0.05, 0.95, 901),
        )["threshold"]
        metrics = compute_metrics(y_te, p_fused_te, thr)
        metrics["seed"] = seed
        metrics["alpha_feat"] = alpha
        metrics["val_auc"] = val_auc
        per_seed.append(metrics)

        np.save(out_dir / f"fused_test_prob_seed{seed}.npy", p_fused_te)

    summary = {
        "dataset": cfg["dataset"],
        "dl_model": args.dl_dir,
        "feature_model": args.feat_dir,
        "seeds": seeds,
        "summary": aggregate_seed_metrics(per_seed),
        "per_seed": per_seed,
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[{cfg['dataset']} | {args.dl_dir} + {args.feat_dir}] ({len(seeds)} seeds)")
    for k in ("auc", "accuracy", "f1", "sensitivity", "specificity"):
        s = summary["summary"][k]
        print(f"  {k:12s}: {s['mean']:.1f} ± {s['std']:.1f}")


if __name__ == "__main__":
    main()
