#!/bin/sh
# Open the local engineering workspace independently of an editor.
set -eu
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$project_dir"
app_python="$project_dir/.venv/bin/python"
if [ ! -x "$app_python" ]; then
    echo "Create the app environment in .venv and install GNN/requirements.txt. See GNN/AEGLAB.md." >&2
    exit 1
fi
if [ -z "${AEGLAB_ANDES_PYTHON:-}" ] && [ -x "$project_dir/.venv-andes/bin/python" ]; then
    export AEGLAB_ANDES_PYTHON="$project_dir/.venv-andes/bin/python"
fi
if [ -z "${AEGLAB_ANDES_PYCODE:-}" ] && [ -d "$project_dir/.venv-andes/pycode" ]; then
    export AEGLAB_ANDES_PYCODE="$project_dir/.venv-andes/pycode"
fi
export GNN_ENABLE_CASE_UPLOAD=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec "$app_python" GNN/aeg_launcher.py "$@"
