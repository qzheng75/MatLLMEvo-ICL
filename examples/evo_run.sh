#!/bin/bash
# Source the conda.sh script to enable 'conda' command
source /net/csefiles/coc-fung-cluster/lingyu/miniconda3/etc/profile.d/conda.sh

conda activate matllmsearch
export CUDA_VISIBLE_DEVICES=4,5,6,7


# export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# python evo-only/run_csp_evo_only.py \
#   --compound KZnF3 \
#   --model openai/gpt-5.4-nano-2026-03-17 \
#   --population-size 50 \
#   --max-iter 20 \
#   --parent-size 2 \
#   --reproduction-size 25 \
#   --save-label KZnF3_evo_only \
#   --data-path ../data/band_gap_processed_5000.csv

# conda activate matllmsearch
# export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# python ref+evo/run_csp_ref_plus_evo.py \
#   --compound KZnF3 \
#   --model openai/gpt-5.4-nano-2026-03-17 \
#   --population-size 50 \
#   --max-iter 20 \
#   --parent-size 2 \
#   --reproduction-size 25 \
#   --save-label KZnF3_ref_plus_evo \
#   --data-path ../data/band_gap_processed_5000.csv


export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python evo-only/run_csp_evo_only.py \
  --compound Na3AlCl6 \
  --model openai/gpt-5.4-nano-2026-03-17 \
  --population-size 50 \
  --max-iter 20 \
  --parent-size 2 \
  --reproduction-size 25 \
  --save-label Na3AlCl6_evo_only \
  --data-path ../data/band_gap_processed_5000.csv

conda activate matllmsearch
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python ref+evo/run_csp_ref_plus_evo.py \
  --compound Na3AlCl6 \
  --model openai/gpt-5.4-nano-2026-03-17 \
  --population-size 50 \
  --max-iter 20 \
  --parent-size 2 \
  --reproduction-size 25 \
  --save-label Na3AlCl6_ref_plus_evo \
  --data-path ../data/band_gap_processed_5000.csv