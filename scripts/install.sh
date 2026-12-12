#!/bin/sh
# PocketTitan installer for macOS on Apple Silicon. Run from the repository folder:
#   sh scripts/install.sh
# It checks the machine, creates .venv, installs the package with MLX, then runs the doctor.
# Nothing is downloaded besides Python packages; no model is downloaded.
set -e
cd "$(dirname "$0")/.."

fail() { printf 'STOP: %s\n' "$1"; exit 1; }
ok() { printf 'ok   %s\n' "$1"; }

[ "$(uname -s)" = "Darwin" ] || fail "this script is for macOS; on a Windows PC with NVIDIA use scripts/install.ps1"
[ "$(uname -m)" = "arm64" ] || fail "an Apple Silicon Mac (M1 or newer) is needed; Intel Macs are not supported"
ok "Apple Silicon, $(sysctl -n hw.memsize | awk '{printf "%.0f GB", $1/1073741824}') of memory"

PY=""
for c in python3.13 python3.12 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then PY="$c"; break; fi
done
[ -n "$PY" ] || fail "Python 3.12 or newer not found: install it from https://www.python.org/downloads/ or with 'brew install python@3.12'"
ok "Python: $PY ($("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])'))"

[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip --quiet
# Build from current sources only. A previous build/lib can still contain removed modules.
.venv/bin/python - <<'PYTHON'
import shutil, subprocess, sys, tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(name, tmp)
    shutil.copytree("pockettitan", Path(tmp) / "pockettitan", ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", ".[mlx]"], cwd=tmp, check=True)
PYTHON
ok "installed"

model=${POCKETTITAN_MODEL:-"$HOME/models/Qwen4-35B-A3B-GSQ"}
if [ -f "$model/config.json" ]; then
  .venv/bin/pockettitan doctor --model "$model" --disk-test
else
  (unset POCKETTITAN_MODEL; .venv/bin/pockettitan doctor)
  if [ -n "${POCKETTITAN_MODEL:-}" ]; then
    printf "Check POCKETTITAN_MODEL or run unset POCKETTITAN_MODEL to use the default folder.\n"
  fi
  printf '\nNo model found at %s. No model was downloaded.\n' "$model"
  printf 'For Qwen4-35B, follow docs/MAC_QUICKSTART.md section 2 (40 GB free required).\n'
  printf 'Already have a model elsewhere? Use pockettitan --model PATH after activation.\n'
fi
printf '\nTo chat after setup, run:\n  source .venv/bin/activate\n  pockettitan\n'
printf 'Web tools are automatic in interactive GSQ chat. Use pockettitan --offline to disable tools.\n'
