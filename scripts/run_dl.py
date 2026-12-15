#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from comink.data import load_manifest, make_tumor_dataset
from comink.models import build_backbone, evaluate_dl, train_dl_model
from comink.utils import (
    aggregate_seed_metrics,
    compute_metrics,
    find_balanced_threshold,
    load_config,
    seed_everything,
)


def main():
    ap = argparse.ArgumentParser(description="Train and evaluate 3D deep learning baselines.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", choices=("r3d18", "x3d_m", "swin3d_t", "vit_unetr"), default="r3d18")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    dl_cfg = cfg["dl"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["results_dir"]) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_manifest(cfg["preprocessed_dir"])
    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)

    ds_kwargs = dict(
        preprocessed_dir=cfg["preprocessed_dir"],
        channels=cfg["channels"],
        model_shape=tuple(dl_cfg["model_shape"]),
        margin_vox=dl_cfg["tumor_margin_vox"],
    )
    loader_kwargs = dict(
        batch_size=dl_cfg["batch_size"],
        num_workers=dl_cfg["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    seeds = args.seeds or cfg["seeds"]
    per_seed = []

    for seed in seeds:
        seed_everything(seed)
        tr_loader = DataLoader(make_tumor_dataset(tr_df, augment=True, **ds_kwargs), shuffle=True, **loader_kwargs)
        va_loader = DataLoader(make_tumor_dataset(va_df, augment=False, **ds_kwargs), shuffle=False, **loader_kwargs)
        te_loader = DataLoader(make_tumor_dataset(te_df, augment=False, **ds_kwargs), shuffle=False, **loader_kwargs)

        model = build_backbone(
            args.model, in_channels=len(cfg["channels"]), img_size=tuple(dl_cfg["model_shape"])
        ).to(device)
        ckpt = out_dir / f"{args.model}_seed{seed}.pth"
        model, criterion = train_dl_model(
            model, tr_loader, va_loader, tr_df["label"].to_numpy(), dl_cfg, device, ckpt
        )

        y_va, val_prob, _, _ = evaluate_dl(model, va_loader, device, criterion)
        y_te, test_prob, _, _ = evaluate_dl(model, te_loader, device)

        thr = find_balanced_threshold(
            y_va, val_prob, cfg["threshold"]["min_sensitivity"], cfg["threshold"]["min_specificity"],
            grid=np.linspace(0.05, 0.95, 901),
        )["threshold"]
        metrics = compute_metrics(y_te, test_prob, thr)
        metrics["seed"] = seed
        per_seed.append(metrics)

        np.save(out_dir / f"val_prob_seed{seed}.npy", val_prob)
        np.save(out_dir / f"test_prob_seed{seed}.npy", test_prob)

    summary = {"dataset": cfg["dataset"], "model": args.model, "seeds": seeds, "summary": aggregate_seed_metrics(per_seed), "per_seed": per_seed}
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[{cfg['dataset']} | {args.model}] ({len(seeds)} seeds)")
    for k in ("auc", "accuracy", "f1", "sensitivity", "specificity"):
        s = summary["summary"][k]
        print(f"  {k:12s}: {s['mean']:.1f} ± {s['std']:.1f}")


if __name__ == "__main__":
    main()
