"""Study file identities, PSS/E dynamics records and PSCAD workspace references."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path, PureWindowsPath
import re
import struct

from lxml import etree

from .aeg_pscad_file import ProjectDocument, open_project

PSSE_ROLES = {".raw": "Power-flow case", ".rawx": "Power-flow case", ".sav": "Native saved case",
              ".dyr": "Dynamics records", ".dll": "User-model library", ".snp": "Dynamics snapshot",
              ".seq": "Sequence network data", ".idv": "Dynamic event definition", ".py": "PSS®E event source text"}
PSCAD_ROLES = {".pswx": "Workspace", ".pscx": "Case project", ".pslx": "Library project",
               ".inf": "EMT channel index", ".out": "EMT channel block", ".psout": "Native channel output"}
PSCAD_EXTERNAL_ROLES = {".dll": "External model DLL", ".lib": "External library", ".obj": "Object file",
                        ".o": "Object file", ".f": "Fortran source", ".f90": "Fortran source",
                        ".c": "C source", ".cpp": "C++ source", ".h": "Header", ".m": "Model source"}
SET_LIMIT = 32 * 1024**2


def checked_files(primary: str, entries: list[tuple[str, bytes]]) -> dict[str, bytes]:
    """Accept an unambiguous selection of local filenames, preserving upload order."""
    if not entries or len(entries) > 32 or sum(len(b) for _, b in entries) > SET_LIMIT:
        raise ValueError("Select up to 32 files and 32 MiB in total.")
    files = {}
    seen = set()
    for name, data in entries:
        if (not name or name in {".", ".."} or len(name) > 255 or any(ord(c) < 32 for c in name)
                or any(c in name for c in "/\\:") or not isinstance(data, bytes) or not data):
            raise ValueError("Use nonempty files with plain, unique filenames.")
        if name.casefold() in seen:
            raise ValueError(f"Repeated filename {name}. Select each file once.")
        seen.add(name.casefold())
        files[name] = data
    if primary not in files:
        raise ValueError("Select a primary file.")
    return files


def dyr_inventory(data: bytes) -> list[dict]:
    """Identify slash-terminated model declarations without interpreting model-specific parameters."""
    if len(data) > 8 * 1024**2:
        raise ValueError("The DYR inspection limit is 8 MiB.")
    try:
        source = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        source = data.decode("latin1")
    # Keep delimiters inside quoted strings and ignore PSS/E @! comment lines.
    source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("@!"))

    header = re.compile(r"""\s*(\d+)\s*[,\s]+['"]([^'"]+)['"][,\s]+(?:'([^']+)'|"([^"]+)"|([^,\s/]+))""")
    start = 0
    quote = ""
    rows = []
    for index, char in enumerate(source):
        if quote:
            if char == quote:
                quote = ""
        elif char in ("'", '"'):
            quote = char
        elif char == "/":
            record = source[start:index].strip()
            start = index + 1
            if not record:
                continue
            parsed = header.match(record)
            if parsed:
                first_id = next(x.strip() for x in parsed.groups()[2:] if x is not None)
                row = dict(record=len(rows) + 1, bus=int(parsed[1]), model=parsed[2].strip(), id_field=first_id)
                if row["model"].upper() == "USRMDL":
                    custom = re.match(r"""[,\s]+['"]([^'"]+)['"]""", record[parsed.end():])
                    if custom:
                        row["user_model"] = custom[1].strip()
                rows.append(row)
            else:
                event = re.fullmatch(r"""(\w+)[,\s]+['"]Toggle['"][,\s]+([^,\s]+)[,\s]+([^,\s]+)""", record, re.I)
                if event:
                    rows.append(dict(record=len(rows) + 1, bus=None, model="Toggle", id_field=event[2],
                                     device_class=event[1], event_time_field=event[3]))
                else:
                    rows.append(dict(record=len(rows) + 1, bus=None, model="Unparsed record", id_field=None))
    if source[start:].strip() or not rows:
        raise ValueError("Expected nonempty, slash-terminated PSS®E dynamics records.")
    return rows


def dll_machine(data: bytes) -> str:
    """Identify a Windows DLL's PE machine header without loading executable code."""
    if len(data) < 64 or data[:2] != b"MZ":
        raise ValueError("Expected a Windows PE DLL.")
    offset = struct.unpack_from("<I", data, 60)[0]
    if offset < 64 or offset + 24 > len(data) or data[offset:offset + 4] != b"PE\0\0":
        raise ValueError("Invalid Windows PE header.")
    if not struct.unpack_from("<H", data, offset + 22)[0] & 0x2000:
        raise ValueError("The PE file is not marked as a DLL.")
    machine = struct.unpack_from("<H", data, offset + 4)[0]
    return {0x14c: "x86", 0x8664: "x86-64", 0xaa64: "ARM64"}.get(machine, f"machine 0x{machine:04X}")


def workspace_references(data: bytes) -> tuple[list[dict], list[str]]:
    """Read declared PSCAD project references as data. Never resolve host filesystem paths."""
    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True, huge_tree=False)
    try:
        root = etree.fromstring(data, parser=parser)
    except etree.XMLSyntaxError as exc:
        raise ValueError("Invalid PSCAD workspace XML.") from exc
    if root.tag != "workspace" or root.getroottree().docinfo.doctype or root.find("projects") is None:
        raise ValueError("Expected a PSCAD workspace XML with a projects section.")
    refs = []
    keys = set()
    names = set()
    for node in root.findall("projects/project"):
        path = node.get("filepath", "")
        key = PureWindowsPath(path).name
        namespace = node.get("name", "")
        role = node.get("type", "project")
        if (not key or not namespace or role not in {"library", "project"} or key.casefold() in keys
                or namespace.casefold() in names or Path(key).suffix.lower() != (".pslx" if role == "library" else ".pscx")):
            raise ValueError("The PSWX contains an ambiguous or unsupported project reference.")
        refs.append(dict(namespace=namespace, path=path, filename=key, role=role))
        keys.add(key.casefold())
        names.add(namespace.casefold())
    return refs, [r.get("name", "") for r in root.findall("simulations/simulation")]


@dataclass
class ModelSet:
    """A session's originals, source identities and inspected metadata; executable uploads retain only metadata."""
    filename: str
    family: str
    records: list[dict]
    data: dict[str, bytes]
    models: list[dict] = field(default_factory=list)
    projects: dict[str, ProjectDocument] = field(default_factory=dict)
    references: list[dict] = field(default_factory=list)
    simulation_sets: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def edits(self) -> dict:
        """Expose working changes from every open project when replacing a file set."""
        return {(name, *k): v for name, doc in self.projects.items() for k, v in doc.edits.items()}

    def names(self, suffix: str) -> list[str]:
        """List source filenames of one exact extension in selection order."""
        return [r["filename"] for r in self.records if Path(r["filename"]).suffix.lower() == suffix]

    def manifest(self) -> dict:
        """Return portable identification metadata without study file contents."""
        return {"schema": "aeglab-study-files-v1", "primary": self.filename, "family": self.family, "files": self.records,
                "workspace_projects": self.references, "simulation_sets": self.simulation_sets}

    @property
    def identity(self) -> str:
        """Fingerprint the ordered, named set, including the primary choice."""
        h = sha256(self.filename.encode())
        for row in self.records:
            h.update(b"\0" + row["filename"].encode() + b"\0" + bytes.fromhex(row["sha256"]))
        return h.hexdigest()


def open_model_set(primary: str, files: dict[str, bytes]) -> ModelSet:
    """Validate the family and inspect its members as one atomic file selection."""
    checked_files(primary, list(files.items()))
    suffix = Path(primary).suffix.lower()
    if suffix not in PSSE_ROLES | PSCAD_ROLES:
        raise ValueError("Select a PSS®E or PSCAD study file.")
    psse = suffix in PSSE_ROLES
    roles = PSSE_ROLES if psse else PSCAD_ROLES | PSCAD_EXTERNAL_ROLES
    result = ModelSet(primary, "PSS®E" if psse else "PSCAD", [], {})
    for name, data in files.items():
        ext = Path(name).suffix.lower()
        if ext in {".idv", ".py"} and len(data) > 64 * 1024:
            raise ValueError("Choose a dynamic event file up to 64 KiB.")
        if ext not in roles:
            raise ValueError(f"{name} is outside the selected {result.family} file family.")
        if ext in {".raw", ".rawx", ".dyr", ".pswx", ".pscx", ".pslx"} and len(data) > 8 * 1024**2:
            raise ValueError(f"{name} exceeds the 8 MiB reader limit.")
        row = dict(filename=name, role=roles[ext], bytes=len(data), sha256=sha256(data).hexdigest())
        if ext == ".dll":
            row["machine"] = dll_machine(data)
        elif psse or ext not in PSCAD_EXTERNAL_ROLES:
            result.data[name] = data
        if ext == ".dyr":
            result.models.extend(dict(file=name, **r) for r in dyr_inventory(data))
        elif ext in {".pscx", ".pslx"}:
            result.projects[name] = open_project(name, data)
        elif ext == ".pswx":
            result.references, result.simulation_sets = workspace_references(data)
        result.records.append(row)
    if psse and sum(len(result.names(x)) for x in (".raw", ".rawx", ".sav")) > 1:
        raise ValueError("Select one PSS®E power-flow base per working study.")
    if len(result.names(".idv")) + len(result.names(".py")) > 1:
        raise ValueError("Attach one dynamic event per study. Choose a single IDV or PY file.")
    events = result.names(".idv") + result.names(".py")
    raw_names = result.names(".raw")
    if events and raw_names and not (result.names(".dll") or result.names(".snp")):
        from .aeg_dynamic_event import read_psse_event
        from .raw_interchange import _source_records
        try:
            info, rows = _source_records(result.data[raw_names[0]])
        except ValueError as exc:
            result.note = f"The attached event requires a compatible RAW before it can be interpreted. {exc}"
        else:
            name = events[0]
            read_psse_event(name, result.data[name], info["base_mva"], {int(row[0]) for row in rows["bus"]})
    if len(result.names(".pswx")) > 1:
        raise ValueError("Select one PSCAD workspace per working study.")
    available = {name.casefold(): name for name in result.projects}
    for ref in result.references:
        member = available.get(ref["filename"].casefold())
        ref["attached"] = member
        if member and result.projects[member].name.casefold() != ref["namespace"].casefold():
            raise ValueError(f"Namespace mismatch for {member} in the workspace.")
    return result
