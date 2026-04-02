#!/bin/bash
# Source the conda.sh script to enable 'conda' command
source /net/csefiles/coc-fung-cluster/lingyu/miniconda3/etc/profile.d/conda.sh

conda activate matllmsearch
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python memory-icl/select_csp_memory.py \
  --compound Na3AlCl6 \
  --trajectory-path evo-only/logs/Na3AlCl6_evo_only \
  --output-dir memory-icl/artifacts \
  --save-label na3alcl6_top3_worst3 \
  --top-k 5 \
  --worst-k 5

python memory-icl/render_csp_memory_prompt.py \
  --compound Na3AlCl6 \
  --mode zero-shot \
  --memory-json memory-icl/artifacts/na3alcl6_top3_worst3/memory_examples.json \
  --output-dir memory-icl/prompts \
  --save-label na3alcl6_zero_preview

python memory-icl/run_csp_memory_augmented.py \
  --compound Na3AlCl6 \
  --mode zero-shot \
  --model openai/gpt-5-mini \
  --trajectory-path evo-only/logs/Na3AlCl6_evo_only \
  --top-k 5 \
  --worst-k 5 \
  --population-size 10 \
  --save-label na3alcl6_memory_zero