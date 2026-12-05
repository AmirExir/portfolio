"""Export a native OLR read-only through the installed ASPEN OneLiner Windows API."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from xml.etree import ElementTree as ET


def export_olr(api: ModuleType, source: Path, destination: Path) -> None:
    """Use an initialized vendor API in a dedicated process and publish one new full-network OLX."""
    source = source.resolve(strict=True)
    destination = destination.absolute()
    if source.suffix.lower() != ".olr" or destination.suffix.lower() != ".olx":
        raise ValueError("Select an input .olr case and a new .olx destination.")
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    with TemporaryDirectory(dir=destination.parent) as directory:
        exported = Path(directory, "network.olx")
        result = api.LoadDataFile(str(source), 1, prt=False)
        if result == api.OLXAPI_FAILURE:
            raise RuntimeError(f"OneLiner could not open the case read-only: {api.ErrorString()}")
        try:
            if result != api.OLXAPI_OK:
                raise RuntimeError(f"OneLiner reported case-read anomalies (code {result}). Review its TTY log.")
            command = ET.Element("EXPORTNETWORK", FORMAT="XML", DATATYPE="3", SCOPE="0", OUTPUTPATHNAME=str(exported))
            if api.Run1LPFCommand(ET.tostring(command, encoding="unicode")) != api.OLXAPI_OK:
                raise RuntimeError(f"OneLiner OLX export failed: {api.ErrorString()}")
            if not exported.is_file() or not exported.stat().st_size:
                raise RuntimeError("OneLiner completed without writing an OLX export.")
            with exported.open("rb") as handle:
                events = ET.iterparse(handle, events=("start", "end"))
                if next(events)[1].tag != "ASPENOLXDB":
                    raise ValueError("OneLiner returned an unexpected export format.")
                for event, element in events:
                    if event == "end":
                        element.clear()
        finally:
            if api.CloseDataFile() != api.OLXAPI_OK:
                raise RuntimeError(f"OneLiner could not close the input case: {api.ErrorString()}")
        # NTFS publishes the completed same-volume file atomically and refuses an existing destination.
        os.link(exported, destination)


def main() -> None:
    """Run using the Python and vendor OlxAPI modules configured on the OneLiner workstation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--aspen-dir", help="Optional installed OneLiner folder containing olxapi.dll.")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("This export needs ASPEN OneLiner on Windows. An exported OLX can be inspected on Mac or Linux.")
    try:
        import OlxAPI
    except ImportError as exc:
        parser.error(f"Configure the Python environment from your OneLiner installation. {exc}")
    try:
        OlxAPI.InitOlxAPI(args.aspen_dir or "", prt=False)
        export_olr(OlxAPI, args.source, args.destination)
    except (OSError, ValueError, RuntimeError, ET.ParseError, OlxAPI.OlxAPIException) as exc:
        parser.exit(1, f"ASPEN export failed. {exc}\n")
    print(f"Exported OneLiner network and relay records to {args.destination}")


if __name__ == "__main__":
    main()
