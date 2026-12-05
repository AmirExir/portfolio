"""Publish complete output files without replacing existing studies or evaluations."""
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterator


@contextmanager
def new_output(path: Path) -> Iterator[Path]:
    """Yield a temporary sibling and publish atomically to a new destination."""
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as opened:
        temporary = Path(opened.name)
    try:
        yield temporary
        # Creating a hard link fails if a concurrent writer won the destination.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
