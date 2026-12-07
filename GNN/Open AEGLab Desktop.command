#!/bin/sh
# Open the Python-native engineering desktop on this Mac.
set -eu
repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo_dir"
app_python="$repo_dir/.venv/bin/python"
if [ ! -x "$app_python" ]; then
    echo "Install GNN/requirements.txt in .venv. See GNN/AEGLAB_DESKTOP.md." >&2
    exit 1
fi
if [ -z "${AEGLAB_ANDES_PYTHON:-}" ] && [ -x "$repo_dir/.venv-andes/bin/python" ]; then
    export AEGLAB_ANDES_PYTHON="$repo_dir/.venv-andes/bin/python"
fi
if [ -z "${AEGLAB_ANDES_PYCODE:-}" ] && [ -d "$repo_dir/.venv-andes/pycode" ]; then
    export AEGLAB_ANDES_PYCODE="$repo_dir/.venv-andes/pycode"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec "$app_python" -m GNN.aeg_tk "$@"
