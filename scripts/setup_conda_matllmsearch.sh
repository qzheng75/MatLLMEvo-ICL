#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-matllmsearch}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
INSTALL_VLLM="${INSTALL_VLLM:-1}"
INSTALL_WEAVE="${INSTALL_WEAVE:-0}"
INSTALL_PPD_DATA="${INSTALL_PPD_DATA:-1}"
INSTALL_SEED_DATA="${INSTALL_SEED_DATA:-1}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Install Miniconda or Anaconda first."
  exit 1
fi

eval "$(conda shell.bash hook)"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Creating conda env: $ENV_NAME"
  conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" -y
else
  echo "Conda env already exists: $ENV_NAME"
fi

conda activate "$ENV_NAME"

echo "Installing conda runtime libs for C/C++ extension compatibility"
conda install -y -c conda-forge libstdcxx-ng libgcc-ng sqlite

mkdir -p "$CONDA_PREFIX/etc/conda/activate.d" "$CONDA_PREFIX/etc/conda/deactivate.d"

cat > "$CONDA_PREFIX/etc/conda/activate.d/matllmsearch-libs.sh" <<'EOF'
#!/usr/bin/env bash
export _MATLLMSEARCH_OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
EOF

cat > "$CONDA_PREFIX/etc/conda/deactivate.d/matllmsearch-libs.sh" <<'EOF'
#!/usr/bin/env bash
export LD_LIBRARY_PATH="${_MATLLMSEARCH_OLD_LD_LIBRARY_PATH:-}"
unset _MATLLMSEARCH_OLD_LD_LIBRARY_PATH
EOF

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "Upgrading pip/setuptools/wheel"
python -m pip install --upgrade pip setuptools wheel

echo "Installing core Python dependencies"
python -m pip install -r requirements.txt
python -m pip install ase accelerate sentencepiece gdown

if [[ "$INSTALL_WEAVE" == "1" ]]; then
  echo "Installing optional tracing dependency (weave)"
  python -m pip install weave
else
  echo "Skipping weave install (INSTALL_WEAVE=0)."
fi

if [[ "$INSTALL_VLLM" == "1" ]]; then
  echo "Installing vLLM for local-model inference"
  python -m pip install vllm
else
  echo "Skipping vLLM install (INSTALL_VLLM=0)."
  echo "API-model workflows will still work with the patched optional import."
fi

mkdir -p config data logs

if [[ ! -f config/models.yaml ]]; then
  cp config/models.template.yaml config/models.yaml
  echo "Created config/models.yaml from template"
fi

if [[ ! -f config/credentials.yaml ]]; then
  cp config/credentials.template.yaml config/credentials.yaml
  echo "Created config/credentials.yaml from template"
fi

if [[ "$INSTALL_PPD_DATA" == "1" && ! -s data/2023-02-07-ppd-mp.pkl.gz ]]; then
  echo "Downloading phase-diagram data"
  python - <<'PY'
from pathlib import Path
from urllib.request import Request, urlopen

url = "https://api.figshare.com/v2/file/download/48241624"
out = Path("data/2023-02-07-ppd-mp.pkl.gz")

req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urlopen(req) as resp:
    data = resp.read()

out.write_bytes(data)
print(f"saved {out} ({out.stat().st_size} bytes)")
PY
fi

if [[ "$INSTALL_PPD_DATA" == "1" ]]; then
  if [[ ! -s data/2023-02-07-ppd-mp.pkl.gz ]]; then
    echo "Phase-diagram file download failed or is empty: data/2023-02-07-ppd-mp.pkl.gz"
    exit 1
  fi
fi

if [[ "$INSTALL_SEED_DATA" == "1" && ! -f data/band_gap_processed_5000.csv ]]; then
  echo "Downloading seed structure CSV"
  if ! gdown --fuzzy "https://drive.google.com/file/d/14e5p3EoKzOHqw7hKy8oDsaGPK6gwhnLV/view?usp=sharing" -O data/band_gap_processed_5000.csv; then
    echo "Seed CSV download failed. You can download it manually later."
  fi
fi

echo "Running import sanity check"
python - <<'PY'
import importlib

mods = [
    "torch",
    "numpy",
    "pandas",
    "pymatgen",
    "chgnet",
    "ase",
    "transformers",
    "litellm",
    "openai",
    "yaml",
]

for name in mods:
    importlib.import_module(name)
    print(f"ok: {name}")

for optional in ["vllm", "weave"]:
    try:
        importlib.import_module(optional)
        print(f"ok: {optional}")
    except Exception as exc:
        print(f"warn: {optional} unavailable -> {exc}")

from src.modes import run_csg, run_csp, run_analyze  # noqa: F401
print("ok: MatLLMSearch imports")
PY

cat <<EOF

Environment setup finished.

Next steps:
1. Activate the environment:
   conda activate $ENV_NAME
2. Edit config/credentials.yaml and add your API keys.
3. Review config/models.yaml and confirm the model entries you want to use.
4. Quick smoke test:
   python cli.py --help
5. Example API-based run:
   python cli.py analyze --generate --model openai/gpt-5-mini --max-iter 1 --population-size 2 --reproduction-size 1 --parent-size 2 --output smoke_test.json

Notes:
- INSTALL_VLLM=1 is recommended only on Linux with a compatible NVIDIA/CUDA setup.
- If you only use API models, rerun with INSTALL_VLLM=0 to skip local-model dependencies.
- CHGNet can run on CPU, but evaluation will be much slower than on CUDA.

EOF
