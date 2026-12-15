#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comink.data import preprocess_dataset
from comink.utils import load_config


def main():
    ap = argparse.ArgumentParser(description="Preprocess a 3D medical imaging dataset.")
    ap.add_argument("--config", required=True, help="Path to dataset YAML config.")
    ap.add_argument("--n-jobs", type=int, default=min(16, os.cpu_count() or 1))
    args = ap.parse_args()

    cfg = load_config(args.config)
    preprocess_dataset(cfg, n_jobs=args.n_jobs)
    print(f"Saved preprocessed dataset to {cfg['preprocessed_dir']}")


if __name__ == "__main__":
    main()
