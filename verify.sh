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

echo "[1/5] Running offline pytest suite..."
if [[ -x "${PYTEST_BIN}" ]]; then
  "${PYTEST_BIN}" -v "$@"
else
  "${PYTHON_BIN}" -m pytest -v "$@"
fi

echo "[2/5] Running zero-leak workspace & git history check..."
if [[ -x "${SCRIPT_DIR}/.venv/bin/second-look" ]]; then
  "${SCRIPT_DIR}/.venv/bin/second-look" verify --root "${SCRIPT_DIR}" --skip-pytest
else
  "${PYTHON_BIN}" -m patient_harness.cli verify --root "${SCRIPT_DIR}" --skip-pytest
fi

echo "[3/5] Checking YAML, JSON, and TOML config parseability..."
"${PYTHON_BIN}" - <<'PY'
import json
from pathlib import Path
import tomllib
import yaml

for cfg in sorted(Path("config").glob("*.yaml")):
    data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and data, f"Empty or invalid YAML config: {cfg}"

cal_path = Path("config/calibration_thresholds.json")
if cal_path.is_file():
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    assert isinstance(cal, dict) and cal, f"Empty or invalid JSON config: {cal_path}"

for cfg in sorted(Path("benchmarks/oncology_verifiers/configs").glob("*.toml")):
    data = tomllib.loads(cfg.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and data, f"Empty or invalid TOML config: {cfg}"
print("All YAML, JSON, and TOML configs parsed cleanly.")
PY

echo "[4/5] Running negative-control mutation suite (M01-M12)..."
"${PYTHON_BIN}" tests/run_mutations.py

OV_DIR="${SCRIPT_DIR}/benchmarks/oncology_verifiers"
if [[ -x "${OV_DIR}/.venv/bin/python" && -x "${OV_DIR}/.venv/bin/pytest" ]]; then
  echo "[5/5] Running oncology_verifiers type-annotation check & offline pytest suite..."
  (
    cd "${OV_DIR}"
    .venv/bin/python scripts/check_annotations.py src scripts tests
    .venv/bin/pytest -q
  )
else
  echo "WARNING: [5/5] Skipping oncology_verifiers suite (benchmarks/oncology_verifiers/.venv not present)." >&2
fi

echo "verify.sh PASS: offline tests, zero-leak scan, configs, and mutations verified."
