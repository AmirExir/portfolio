"""AEGLab entry point with one study desktop and stable URLs for existing projects."""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from GNN.aeg_routing import run_application

run_application()
