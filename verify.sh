#!/usr/bin/env bash
set -euo pipefail

# Offline, zero-network CI verification runner for Second Look (second-look).
# Runs pytest plus deterministic secret/path zero-leak scans across workspace and git history.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export NO_NETWORK=1

PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"
PYTEST_BIN="${SCRIPT_DIR}/.venv/bin/pytest"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: .venv not found at ${PYTHON_BIN}. Run: uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev]'" >&2
  exit 1
fi

echo "[1/3] Running offline pytest suite..."
"${PYTEST_BIN}" -v "$@"

echo "[2/3] Running zero-leak workspace & git history check..."
if [[ -x "${SCRIPT_DIR}/.venv/bin/second-look" ]]; then
  "${SCRIPT_DIR}/.venv/bin/second-look" verify --root "${SCRIPT_DIR}" --skip-pytest
else
  "${PYTHON_BIN}" -m patient_harness.cli verify --root "${SCRIPT_DIR}" --skip-pytest
fi
if [[ -x "${SCRIPT_DIR}/.venv/bin/harness" ]]; then
  "${SCRIPT_DIR}/.venv/bin/harness" verify --root "${SCRIPT_DIR}" --skip-pytest
fi

echo "[3/3] Checking YAML config parseability..."
"${PYTHON_BIN}" - <<'PY'
from pathlib import Path
import yaml

for cfg in sorted(Path("config").glob("*.yaml")):
    data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and data, f"Empty or invalid YAML config: {cfg}"
print("All YAML configs parsed cleanly.")
PY

echo "verify.sh PASS: offline tests, zero-leak scan, and configs verified."
