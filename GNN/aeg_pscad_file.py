"""Open PSCAD XML projects as data and edit numeric component parameters in derived copies."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import hashlib
import math
import re

from lxml import etree
from mhi.xml.pscad import ProjectFile

MAX_PROJECT_BYTES = 8 * 1024**2
NUMERIC_LITERAL = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
NUMBER = re.compile(rf"(\s*)({NUMERIC_LITERAL})(\s*\[[^\[\]\r\n]+\]\s*|\s*)")
Key = tuple[str, int, str]


@dataclass
class ProjectDocument:
    """Immutable source and session-local numeric overrides keyed by canvas, instance and parameter."""

    filename: str
    source: bytes
    name: str
    version: str
    sheets: dict[str, list[dict]]
    edits: dict[Key, str] = field(default_factory=dict)

    @property
    def digest(self) -> str:
        """Fingerprint of the file before any edits."""
        return hashlib.sha256(self.source).hexdigest()

    def change(self, sheet: str, instance: int, parameter: str, magnitude: str) -> None:
        """Update one finite literal and preserve its original unit and surrounding spaces."""
        rows = [item for item in self.sheets.get(sheet, []) if item["id"] == instance]
        if len(rows) != 1 or parameter not in rows[0]["parameters"]:
            raise ValueError("Select a unique component and an existing parameter.")
        source = rows[0]["parameters"][parameter]
        token = NUMBER.fullmatch(source)
        value = magnitude.strip()
        if not token or len(value) > 64 or not re.fullmatch(NUMERIC_LITERAL, value) or not math.isfinite(float(value)):
            raise ValueError("Enter a finite numeric magnitude. The original unit is preserved.")
        key = (sheet, instance, parameter)
        if float(value) == float(token[2]):
            self.edits.pop(key, None)
        else:
            self.edits[key] = token[1] + value + token[3]


def _read_project(path: Path) -> tuple[Any, dict[str, list[dict]]]:
    """Read local schematic definitions and original drawing coordinates with the PSCAD vendor API."""
    project = ProjectFile(path)
    sheets = {}
    for name, definition in project.definition.items():
        canvas = getattr(definition, "schematic", None)
        if canvas is None:
            continue
        rows = []
        seen = set()
        for component in canvas.components():
            uid = int(component.get("id"))
            if uid in seen:
                raise ValueError("Duplicate PSCAD component ID within a schematic.")
            seen.add(uid)
            x, y = int(component.get("x", 0)), int(component.get("y", 0))
            plist = getattr(component, "params", None)
            params = {}
            for node in (() if plist is None else plist.findall("param")):
                key = node.get("name")
                if key in params:
                    raise ValueError("Duplicate PSCAD parameter name on a component.")
                if key and node.get("value") is not None:
                    params[key] = node.get("value")
            vertices = [(x + int(v.get("x")), y + int(v.get("y"))) for v in component.findall("vertex")]
            rows.append(dict(id=uid, definition=component.get("defn") or component.get("classid") or component.tag,
                             x=x, y=y, vertices=vertices, parameters=params))
        sheets[name] = rows
    return project, sheets


def open_project(filename: str, data: bytes) -> ProjectDocument:
    """Inspect a bounded standalone project without loading dependent libraries or running scripts."""
    name = Path(filename).name
    if (not name or "\\" in name or Path(name).suffix.lower() not in {".pscx", ".pslx"}
            or not 0 < len(data) <= MAX_PROJECT_BYTES):
        raise ValueError("Choose a nonempty PSCAD PSCX or PSLX file up to 8 MiB.")
    try:
        parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True, huge_tree=False)
        root = etree.fromstring(data, parser=parser)
        if root.tag != "project" or root.getroottree().docinfo.doctype:
            raise ValueError("Expected a PSCAD XML project without a document type declaration.")
        with TemporaryDirectory() as folder:
            path = Path(folder, name)
            path.write_bytes(data)
            project, sheets = _read_project(path)
            if not project.namespace:
                raise ValueError("Missing PSCAD project namespace.")
            return ProjectDocument(name, data, project.namespace, project.version, sheets)
    except (etree.Error, UnicodeError, TypeError, AttributeError, KeyError, AssertionError, OSError, ValueError) as exc:
        raise ValueError(f"PSCAD project could not be read. {exc}") from exc


def save_project(doc: ProjectDocument, stem: str) -> tuple[str, bytes]:
    """Write a separate native project through MHI, then reopen and verify the edited fields."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,62}", stem):
        raise ValueError("Use a project name starting with a letter and containing letters, digits or underscores.")
    extension = Path(doc.filename).suffix.lower()
    filename = stem + extension
    with TemporaryDirectory() as folder:
        original = Path(folder, "input", doc.filename)
        original.parent.mkdir()
        original.write_bytes(doc.source)
        try:
            project = ProjectFile(original)
            for (sheet, uid, parameter), value in doc.edits.items():
                component = project.definition[sheet].schematic.find_by_id(uid, raise_if_not_found=True)
                component[parameter] = value
            output = Path(folder, filename)
            project.save_as(output)
            data = output.read_bytes()
            restored = open_project(filename, data)
            if extension == ".pscx" and restored.name != stem:
                raise ValueError("Saved case namespace does not match the new filename.")
            for sheet, items in doc.sheets.items():
                if [i["id"] for i in restored.sheets[sheet]] != [i["id"] for i in items]:
                    raise ValueError("Saved schematic instance IDs changed.")
            for (sheet, uid, key), value in doc.edits.items():
                record = next(row for row in restored.sheets[sheet] if row["id"] == uid)
                if record["parameters"][key] != value:
                    raise ValueError("Saved parameter differs after reopening.")
            return filename, data
        except (etree.Error, TypeError, AttributeError, KeyError, AssertionError, StopIteration, OSError) as exc:
            raise ValueError(f"PSCAD could not write the project copy. {exc}") from exc
