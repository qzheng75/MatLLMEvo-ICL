#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

source /net/csefiles/coc-fung-cluster/lingyu/miniconda3/etc/profile.d/conda.sh
conda activate matllmsearch

# Expose a single GPU and use it as cuda:0 inside the process.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

COMMON_ARGS=(
  --compound Na3AlCl6
  --model openai/gpt-5.4-nano-2026-03-17
  --population-size 50
  --max-iter 20
  --parent-size 2
  --reproduction-size 25
  --data-path "${PROJECT_ROOT}/data/band_gap_processed_5000.csv"
  --ppd-path "${PROJECT_ROOT}/data/2023-02-07-ppd-mp.pkl.gz"
  --mlip mattersim
  --mlip-load-path MatterSim-v1.0.0-5M
  --device cuda:3
)

cd "${SCRIPT_DIR}"

python evo-only/run_csp_evo_only.py \
  "${COMMON_ARGS[@]}" \
  --save-label Na3AlCl6_evo_only_mattersim_1m

python ref+evo/run_csp_ref_plus_evo.py \
  "${COMMON_ARGS[@]}" \
  --save-label Na3AlCl6_ref_plus_evo_mattersim_1m
