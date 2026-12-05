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
port=${AEGLAB_PORT:-8540}
case "$port" in *[!0-9]*|'') echo "AEGLAB_PORT must be a local TCP port number." >&2; exit 1;; esac
url="http://127.0.0.1:$port"
printf 'AEGLab on this Mac: %s/AEGLab\n' "$url"
if curl -fsS --max-time 2 "$url/_stcore/health" 2>/dev/null | grep -qx ok; then
    exec open "$url/AEGLab"
fi
if [ -z "${AEGLAB_ANDES_PYTHON:-}" ] && [ -x "$project_dir/.venv-andes/bin/python" ]; then
    export AEGLAB_ANDES_PYTHON="$project_dir/.venv-andes/bin/python"
fi
if [ -z "${AEGLAB_ANDES_PYCODE:-}" ] && [ -d "$project_dir/.venv-andes/pycode" ]; then
    export AEGLAB_ANDES_PYCODE="$project_dir/.venv-andes/pycode"
fi
export GNN_ENABLE_CASE_UPLOAD=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
(
    attempt=0
    while [ "$attempt" -lt 30 ]; do
        if curl -fsS --max-time 2 "$url/_stcore/health" 2>/dev/null | grep -qx ok; then
            open "$url/AEGLab"
            exit
        fi
        attempt=$((attempt + 1))
        sleep 1
    done
) &
exec "$app_python" -m streamlit run GNN/app_streamlit_gnn_powergrid.py --server.address=127.0.0.1 \
    --server.port="$port" --server.headless=true --server.fileWatcherType=none --browser.gatherUsageStats=false
