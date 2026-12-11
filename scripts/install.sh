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
ok "Apple Silicon, $(sysctl -n hw.memsize | awk '{printf "%.0f GB", $1/1e9}') of memory"

PY=""
for c in python3.13 python3.12 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then PY="$c"; break; fi
done
[ -n "$PY" ] || fail "Python 3.12 or newer not found: install it from https://www.python.org/downloads/ or with 'brew install python@3.12'"
ok "Python: $PY ($("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])'))"

[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip --quiet
.venv/bin/python -m pip install ".[mlx]"
ok "installed"

.venv/bin/pockettitan doctor --disk-test
printf '\nNext: download a model (see README, "Pick a model"), then:\n'
printf '  source .venv/bin/activate\n  pockettitan pack --model models/MODEL\n  pockettitan chat --model models/MODEL\n'
