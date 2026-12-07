"""Find a current AEGLab on this Mac or start another without replacing active servers."""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import gettempdir
import time


ENTRY = Path("GNN/app_streamlit_gnn_powergrid.py")
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Route:
    """Loopback port and the owning PID when reusing a healthy server."""
    port: int
    pid: int | None = None


def runtime_mtime(root: Path) -> float:
    """Latest application Python module or bundled runtime asset used by this checkout."""
    folder = root / "GNN"
    paths = [p for p in (*folder.glob("*.py"), *(folder / "pages").glob("*.py"))
             if p.name != Path(__file__).name]
    paths.extend(path for path in (folder / "equipment_component").glob("*") if path.suffix in {".html", ".js", ".css"})
    assets = {".cir", ".con", ".csv", ".dyr", ".flt", ".idv", ".gmodel", ".gz", ".inf", ".json", ".m", ".npz", ".olx", ".out", ".pt", ".raw"}
    for area in ("demo", "runs/reference"):
        paths.extend(p for p in (folder / area).rglob("*")
                     if (p.suffix.lower() in assets or p.name.endswith(".py.txt")) and p.is_file())
    return max(p.stat().st_mtime for p in paths)


def _listeners(start: int, end: int) -> dict[int, set[int]]:
    args = ["/usr/sbin/lsof", "-nP", "-a", f"-iTCP:{start}-{end}", "-sTCP:LISTEN", "-Fpn"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=8)
    if result.returncode not in (0, 1):
        raise RuntimeError("Could not identify local TCP listeners.")
    owners: dict[int, set[int]] = {}
    pid = None
    for line in result.stdout.splitlines():
        if line.startswith("p"):
            pid = int(line[1:])
        elif pid is not None and line.startswith("n"):
            host, _, port = line[1:].rpartition(":")
            if host in ("*", "127.0.0.1", "[::]", "0.0.0.0") and port.isdigit():
                owners.setdefault(int(port), set()).add(pid)
    return owners


def _current(pid: int, root: Path, newest: float) -> bool:
    import psutil

    try:
        process = psutil.Process(pid)
        if process.create_time() < newest:
            return False
        args = process.cmdline()
        if args[1:4] == ["-m", "streamlit", "run"]:
            index = 4
        elif len(args) > 2 and Path(args[0]).name == "streamlit" and args[1] == "run":
            index = 2
        elif len(args) > 3 and Path(args[1]).name == "streamlit" and args[2] == "run":
            index = 3
        else:
            return False
        return index < len(args) and (Path(process.cwd()) / args[index]).resolve() == (root / ENTRY).resolve()
    except (psutil.Error, OSError, ValueError):
        return False


def _healthy(port: int) -> bool:
    http = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        http.request("GET", "/_stcore/health")
        response = http.getresponse()
        return response.status == 200 and response.read(4).strip() == b"ok"
    except (OSError, HTTPException):
        return False
    finally:
        http.close()


def _free(port: int) -> bool:
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def select_route(root: Path, start: int) -> Route:
    """Prefer a current session over a gap in the next 32 ports, then choose a free port."""
    if not 1 <= start <= 65535:
        raise ValueError("AEGLAB_PORT must be between 1 and 65535.")
    newest = runtime_mtime(root)
    for first in range(start, 65536, 32):
        last = min(first + 31, 65535)
        listeners = _listeners(first, last)
        for port, pids in sorted(listeners.items()):
            if len(pids) == 1:
                pid = next(iter(pids))
                if _current(pid, root, newest) and _healthy(port):
                    return Route(port, pid)
        for port in range(first, last + 1):
            if port not in listeners and _free(port):
                return Route(port)
    raise RuntimeError("No available local TCP port at or above AEGLAB_PORT.")


def launch(root: Path, start: int) -> int:
    """Serialize double-clicks, validate ownership before opening the browser, and retain the server."""
    import fcntl

    lock_id = sha256(os.fsencode(root.resolve())).hexdigest()[:16]
    lock_path = Path(gettempdir()) / f"aeglab-{os.getuid()}-{lock_id}.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        child = None
        while True:
            route = select_route(root, start)
            if route.pid is not None:
                break
            child = subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", str(ENTRY), "--server.address=127.0.0.1",
                 f"--server.port={route.port}", "--server.headless=true", "--server.fileWatcherType=none",
                 "--browser.gatherUsageStats=false"], cwd=root)
            for _ in range(60):
                if child.poll() is not None:
                    break
                if _healthy(route.port) and _listeners(route.port, route.port).get(route.port) == {child.pid}:
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError(f"AEGLab has not reported ready on port {route.port}. The process is still running.")
            if child.poll() is None:
                break
            if _free(route.port):
                raise RuntimeError(f"Streamlit exited with status {child.returncode} before becoming ready.")
            # A competing process won the bind after our free-port probe.
            child = None
        url = f"http://127.0.0.1:{route.port}/AEGLab"
        print(f"AEGLab on this Mac: {url}", flush=True)
        subprocess.run(["/usr/bin/open", url], check=True)
    return child.wait() if child is not None else 0


def main() -> int:
    """Run the Finder launcher or inspect its current routing decision without opening a window."""
    parser = ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    try:
        port_text = os.environ.get("AEGLAB_PORT", "8540")
        if not port_text.isascii() or not port_text.isdecimal() or len(port_text) > 5:
            raise ValueError("AEGLAB_PORT must be between 1 and 65535.")
        start = int(port_text)
        if args.probe:
            route = select_route(ROOT, start)
            print("reuse" if route.pid is not None else "new", route.port)
            return 0
        return launch(ROOT, start)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"AEGLab launcher: {exc}")


if __name__ == "__main__":
    sys.exit(main())
