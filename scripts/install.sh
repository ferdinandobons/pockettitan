#!/bin/sh
# PocketTitan installer for macOS on Apple Silicon. Run from the repository folder:
#   sh scripts/install.sh
# It checks the machine, creates .venv, installs the package with MLX, then runs the doctor.
# Model downloads require interactive confirmation or explicit --download-model approval.
set -e
cd "$(dirname "$0")/.."

fail() { printf 'STOP: %s\n' "$1"; exit 1; }
ok() { printf 'ok   %s\n' "$1"; }

[ "$(uname -s)" = "Darwin" ] || fail "this script is for macOS; on a Windows PC with NVIDIA use scripts/install.ps1"
[ "$(uname -m)" = "arm64" ] || fail "an Apple Silicon Mac (M1 or newer) is needed; Intel Macs are not supported"
ok "Apple Silicon, $(sysctl -n hw.memsize | awk '{printf "%.0f GB", $1/1073741824}') of memory"

[ "$#" -le 1 ] || fail "Use sh scripts/install.sh [model|--download-model]"
case "${1:-}" in
  model) [ -x .venv/bin/pockettitan ] || fail "Run sh scripts/install.sh first."
         exec .venv/bin/python scripts/setup_model.py ;;
  ""|--download-model) ;;
  *) fail "Use sh scripts/install.sh [model|--download-model]" ;;
esac
PY=""
for c in python3.13 python3.12 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then PY="$c"; break; fi
done
[ -n "$PY" ] || fail "Python 3.12 or newer not found: install it from https://www.python.org/downloads/ or with 'brew install python@3.12'"
ok "Python: $PY ($("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])'))"

[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip --version >/dev/null 2>&1 || .venv/bin/python -m ensurepip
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

.venv/bin/python scripts/install_command.py
.venv/bin/python scripts/setup_model.py "$@"
