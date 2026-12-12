#!/usr/bin/env bash
# Rebuild the prebuilt Numba kernels in numba_cache/ for the hosted (Streamlit Cloud) app.
#
# Run on an x86_64 Linux machine with conda (e.g. baldr):   bash numba_cache/build_cache.sh
# Then commit numba_cache/ and push. Needed only after changing the pinned python, pyfock or
# numba versions in environment.yml, or after changing which PyFock routines the GUI calls.
# Takes roughly an hour; set WORK to choose the scratch folder.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-$HOME/pyfock_gui_cache_build}
ENV_DIR=$WORK/env
RAW=$WORK/raw_cache
CONDA_BASE=${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/anaconda3")}

[ "$(uname -sm)" = "Linux x86_64" ] || { echo "Run this on x86_64 Linux (the hosted app's platform)." >&2; exit 1; }
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"

mkdir -p "$WORK"
rm -rf "$ENV_DIR" "$RAW"
echo "Creating the app environment from environment.yml in $ENV_DIR"
# Same packages as environment.yml: conda part from conda-forge only (the default channels make
# conda's classic solver crawl), then the pip part with pip.
CONDA_DEPS=$(awk '/^dependencies:/{d=1} /^ *- pip:/{exit} d && /^  - /{sub(/#.*/, ""); print $2}' "$REPO/environment.yml")
PIP_DEPS=$(awk 'f && /^ *- /{sub(/#.*/, ""); print $2} /^ *- pip:/{f=1}' "$REPO/environment.yml")
# shellcheck disable=SC2086
conda create -y -q -p "$ENV_DIR" --override-channels -c conda-forge $CONDA_DEPS
# shellcheck disable=SC2086
"$ENV_DIR/bin/python" -m pip install -q $PIP_DEPS

echo "Compiling every kernel the GUI uses (log: $WORK/warmup.log)"
export NUMBA_CACHE_DIR=$RAW NUMBA_CPU_NAME=generic STREAMLIT_LOGGER_LEVEL=error
"$ENV_DIR/bin/python" "$REPO/numba_cache/warmup_app.py" > "$WORK/warmup.log" 2>&1 || true
grep -E "^\[[0-9:]+\] (ok|FAIL|warm-up)" "$WORK/warmup.log" | tail -n 5

"$ENV_DIR/bin/python" "$REPO/numba_cache/pack_cache.py" "$RAW"
