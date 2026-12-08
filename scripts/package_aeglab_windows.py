"""Package the committed Windows AEGLab source, public cases and trained checkpoints."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    ":(glob)GNN/*.py", ":(glob)GNN/*.cmd", ":(glob)GNN/*.md", ":(glob)GNN/requirements*.txt",
    "GNN/demo", "GNN/equipment_component", "GNN/pages", "GNN/tests",
    "GNN/edge_scenarios.csv", "GNN/bus_scenarios.csv", "assets/data/gnn-study.json",
    "assets/data/gnn-oneline.json", "assets/data/gnn-rts24-sweep.json",
)


def build_archive(output: Path, revision: str = "HEAD") -> str:
    """Archive a committed revision without including local cases or virtual environments."""
    ref = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
                                  cwd=ROOT, text=True).strip()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        archive = Path(scratch, "AEGLab-Windows.zip")
        subprocess.run(["git", "archive", "--format=zip", "--prefix=AEGLab/", "-o", str(archive.resolve()),
                        ref, "--", *FILES], cwd=ROOT, check=True)
        with ZipFile(archive) as package:
            if package.comment.decode("ascii") != ref or package.testzip() is not None:
                raise ValueError("The archive failed its source revision or integrity check.")
            for name in ("Set up AEGLab.cmd", "Open AEGLab Desktop.cmd", "Open AEGLab Browser.cmd"):
                content = package.read(f"AEGLab/GNN/{name}")
                if b"\r\n" not in content or b"\n" in content.replace(b"\r\n", b""):
                    raise ValueError(f"Windows command file has incorrect line endings: {name}")
        archive.replace(output)
    return ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    print(f"{args.output} · {build_archive(args.output, args.revision)}")
