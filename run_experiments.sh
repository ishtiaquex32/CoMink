#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export COMINK_FILTRATION="${COMINK_FILTRATION:-both}"
export COMINK_TOP_K="${COMINK_TOP_K:-2}"
export COMINK_DEVICE="${COMINK_DEVICE:-cuda}"
export COMINK_N_JOBS="${COMINK_N_JOBS:-8}"

read -r -a seeds <<< "${COMINK_SEEDS:-39 42 43 44 51}"
for seed in "${seeds[@]}"; do
    COMINK_SEED="$seed" python comink_mct_ltdiag.py
done
