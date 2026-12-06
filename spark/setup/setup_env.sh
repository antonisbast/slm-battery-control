#!/usr/bin/env bash
# DGX Spark environment (aarch64, Python 3.12, torch cu130). Check afterwards with verify_gpu.py.
#
#   ./setup_env.sh                      # venv at ~/venvs/eclipse
#   VENV=/some/other/path ./setup_env.sh
#
# --no-deps: CityLearn 2.6.0b2 declares stale pins; requirements-spark-gpu.txt is an exact pip freeze.
set -euo pipefail
VENV="${VENV:-$HOME/venvs/eclipse}"
HERE="$(cd "$(dirname "$0")" && pwd)"

python3 -m venv "$VENV"
. "$VENV/bin/activate"
pip install -q --upgrade pip wheel setuptools
pip install -q --no-deps -r "$HERE/requirements-spark-gpu.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu130
python - <<'PY'
import citylearn, torch
print("citylearn", citylearn.__version__, "| torch", torch.__version__,
      "| cuda available", torch.cuda.is_available())
PY
