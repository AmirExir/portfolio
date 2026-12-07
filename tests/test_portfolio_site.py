"""Offline regression checks for the portfolio's published local addresses."""

from __future__ import annotations

import os
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from collections import Counter
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CSS_URL = re.compile(r'''url\(\s*(?:"([^"]*)"|'([^']*)'|([^\s)]+))\s*\)''')


class _PageLinks(HTMLParser):
    """Collect static IDs, file references, and styles from one HTML page."""

    def __init__(self, content: str) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.references: list[tuple[str, str, str]] = []
        self.styles: list[str] = []
        self._in_style = False
        self.feed(content)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.ids.append(values["id"] or "")
        for attribute in ("href", "src", "poster"):
            if values.get(attribute):
                self.references.append((tag, attribute, values[attribute] or ""))
        if values.get("srcset"):
            for candidate in (values["srcset"] or "").split(","):
                address = candidate.strip().split(maxsplit=1)[0]
                if address:
                    self.references.append((tag, "srcset", address))
        if values.get("style"):
            self.styles.append(values["style"] or "")
        self._in_style = self._in_style or tag == "style"

    def handle_endtag(self, tag: str) -> None:
        if tag == "style":
            self._in_style = False

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self.styles.append(data)


def _local_target(address: str, source: Path, root: Path) -> Path | None:
    """Resolve a local URL against its containing file, ignoring query strings."""
    url = urlsplit(address)
    if url.scheme or url.netloc:
        return None
    path = unquote(url.path)
    if not path:
        return source
    target = root / path.lstrip("/") if path.startswith("/") else source.parent / path
    return Path(os.path.abspath(target))


def _exact_file_exists(path: Path, root: Path) -> bool:
    """Check each filename's exact spelling even on case-insensitive macOS."""
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return False
    current = root
    for part in parts:
        if not current.is_dir() or part not in {entry.name for entry in current.iterdir()}:
            return False
        current /= part
    return current.is_file()


def _css_errors(content: str, source: Path, root: Path) -> list[str]:
    """Resolve CSS assets relative to the stylesheet rather than the page."""
    content = re.sub(r"/\*.*?\*/", "", content, flags=re.DOTALL)
    errors = []
    for match in CSS_URL.finditer(content):
        address = next(group for group in match.groups() if group is not None)
        target = _local_target(address, source, root)
        if target is not None and not _exact_file_exists(target, root):
            errors.append(f"{source.name}: missing CSS asset {address}")
    return errors


def _page_errors(source: Path, root: Path) -> list[str]:
    """Validate static local links, fragment targets, and linked CSS assets."""
    page = _PageLinks(source.read_text(encoding="utf-8"))
    errors = [f"Duplicate ID: {name}" for name, count in Counter(page.ids).items() if count > 1]
    checked_stylesheets: set[Path] = set()
    for tag, attribute, address in page.references:
        target = _local_target(address, source, root)
        if target is None:
            continue
        if not _exact_file_exists(target, root):
            errors.append(f"{tag}[{attribute}]: missing local file {address}")
            continue
        fragment = unquote(urlsplit(address).fragment)
        if fragment and attribute == "href" and target.suffix.lower() == ".html":
            ids = page.ids if target == source else _PageLinks(target.read_text(encoding="utf-8")).ids
            if fragment not in ids:
                errors.append(f"Missing fragment: {address}")
        if target.suffix.lower() == ".css" and target not in checked_stylesheets:
            checked_stylesheets.add(target)
            errors.extend(_css_errors(target.read_text(encoding="utf-8"), target, root))
    for style in page.styles:
        errors.extend(_css_errors(style, source, root))
    return errors


class PortfolioAddressTests(unittest.TestCase):
    """Keep portfolio downloads, scripts, images, and navigation resolvable."""

    def test_portfolio_local_addresses_resolve(self) -> None:
        errors = _page_errors(REPOSITORY_ROOT / "index.html", REPOSITORY_ROOT)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_grid_atlas_loads_the_public_dark_basemap(self) -> None:
        """Guard the style used by the embedded and full-screen MapLibre map."""
        script = (REPOSITORY_ROOT / "grid-atlas.js").read_text(encoding="utf-8")
        self.assertIn("style: 'https://tiles.openfreemap.org/styles/dark'", script)

    def test_northeast_arrows_request_text_presentation(self) -> None:
        content = unescape((REPOSITORY_ROOT / "index.html").read_text(encoding="utf-8"))
        self.assertNotRegex(content, "↗(?!\ufe0e)")

    def test_power_journey_and_contingencies_share_one_animation(self) -> None:
        """Keep grid exploration in the hero instead of a duplicated project scene."""
        content = (REPOSITORY_ROOT / "index.html").read_text(encoding="utf-8")
        self.assertEqual(
            re.findall(r'data-scene="(?:field|contingency)"', content),
            ['data-scene="field"'],
        )
        self.assertNotIn('id="contingencyScene"', content)
        self.assertNotIn("assets/js/contingency-scene.js", content)
        self.assertIn('id="heroField"', content)
        selectors = re.findall(
            r'<select\b([^>]*\bdata-power-state-select\b[^>]*)>(.*?)</select>',
            content,
            flags=re.DOTALL,
        )
        self.assertEqual(len(selectors), 1, "The single grid needs one native scenario selector")
        attributes, options = selectors[0]
        self.assertIn('aria-controls="heroField"', attributes)
        self.assertEqual(
            re.findall(r'<option\b[^>]*\bvalue="([^"]+)"', options),
            ["auto", "base", "open", "redistributed", "substation"],
        )
        self.assertNotIn("hero-grid-tools", content)
        self.assertNotIn("power-contact-panel", content)
        self.assertNotIn("data-power-contact", content)

    def test_project_names_and_gnn_launch_are_unambiguous(self) -> None:
        """Keep the featured cards and detail sections aligned with the apps."""
        content = (REPOSITORY_ROOT / "index.html").read_text(encoding="utf-8")
        for anchor, title in (
            ("gnn-predictor", "Power Grid GNN"),
            ("ercot-dashboard", "ERCOT Grid Intelligence Dashboard"),
        ):
            self.assertIn(f'<h3 id="{anchor}">{title}</h3>', content)
            self.assertIn(f'<h3><a href="#{anchor}">{title}</a></h3>', content)
        gnn_launches = re.findall(
            r'<a\b[^>]*href="(https://[^"]+\.streamlit\.app/)"[^>]*>([^<]*(?:GNN|Analyzer)[^<]*)</a>',
            content,
        )
        self.assertEqual(gnn_launches, [(
            "https://ai-in-power-system-electrical-engineering-hw6ktvbujtbw5zygqxxj.streamlit.app/",
            "Open Power Grid GNN",
        )])
        self.assertNotIn("portfolio-kucwkosbrixdtcgkae7yvm.streamlit.app", content)
        self.assertNotIn("ERCOT Load Forecast Dashboard</h3>", content)

    def test_gnn_study_is_reachable_from_the_card_and_sitemap(self) -> None:
        """Keep the public study reachable without running a solver or hosted app."""
        home = (REPOSITORY_ROOT / "index.html").read_text(encoding="utf-8")
        card = next(section for section in re.findall(r"<article\b.*?</article>", home, re.DOTALL)
                    if "data-project-card" in section and "Power Grid GNN" in section)
        detail = next(section for section in re.findall(r"<article\b.*?</article>", home, re.DOTALL)
                      if 'id="gnn-predictor"' in section)
        for section in (card, detail):
            self.assertIn('href="gnn-study.html"', section)
            self.assertIn('src="assets/images/aeglab-network-desk.webp"', section)
            for paragraph in re.findall(r"<p\b[^>]*>(.*?)</p>", section, re.DOTALL):
                self.assertNotRegex(paragraph, r"\d[\d,]*\s+(?:of\s+\d|false alarms|held-out)")
        self.assertIn('src="assets/images/aeglab-feeder-verification.webp"', detail)
        study = (REPOSITORY_ROOT / "gnn-study.html").read_text(encoding="utf-8")
        self.assertIn('AEGLab?study=feeder', study)
        self.assertIn('990 of 1,001', study)
        self.assertIn('288 false alarms', study)
        self.assertIn('https://amirexirpe.com/GNN/AEGLAB_HELP.html', study)
        self.assertIn('https://amirexirpe.com/GNN/AEGLAB_DESKTOP.html', study)
        self.assertIn('src="assets/images/aeglab-python-desktop.webp"', study)
        self.assertTrue((REPOSITORY_ROOT / "GNN" / "AEGLAB_HELP.md").is_file())
        for vendor in ("PSS®E", "PSCAD", "ASPEN OneLiner", "GE PSLF", "PowerWorld Simulator"):
            self.assertRegex(study, rf"<h3\b[^>]*>{re.escape(vendor)}</h3>")
        sitemap = ET.parse(REPOSITORY_ROOT / "sitemap.xml")
        self.assertIn("https://amirexirpe.com/gnn-study.html",
                      [entry.text for entry in sitemap.findall(".//{*}loc")])
        errors = _page_errors(REPOSITORY_ROOT / "gnn-study.html", REPOSITORY_ROOT)
        self.assertEqual(errors, [], "\n".join(errors))


class AddressValidatorTests(unittest.TestCase):
    """Prove that the address checks catch regressions independently of the site."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.page = self.root / "index.html"

    def _write(self, name: str, content: str = "") -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def test_query_strings_spaces_root_paths_and_css_relative_assets(self) -> None:
        self._write("Research Paper.pdf")
        self._write("assets/images/Control Room.jpeg")
        self._write("assets/js/portfolio.js")
        self._write("assets/css/portfolio.css", 'body { background: url("../images/Control%20Room.jpeg?v=2"); }')
        self._write("atlas.html", '<section id="map"></section>')
        self._write("index.html", '''
            <link href="assets/css/portfolio.css?v=2" rel="stylesheet">
            <script src="assets/js/portfolio.js" defer></script>
            <a href="Research%20Paper.pdf?v=1#page=2">Paper</a>
            <a href="/Research Paper.pdf">Paper</a>
            <a href="#work">Work</a><section id="work"></section>
            <a href="atlas.html#map">Map</a><iframe src="atlas.html?region=ercot"></iframe>
            <a href="https://example.com/missing">External</a>
            <a href="mailto:contact@example.com">Email</a>
        ''')
        self.assertEqual(_page_errors(self.page, self.root), [])

    def test_missing_files_and_case_mismatches_are_reported(self) -> None:
        self._write("AmirExir_Final.pdf")
        self._write("index.html", '''
            <a href="Amir_Exir_Final.pdf">Missing paper</a>
            <a href="amirexir_final.pdf">Incorrect case</a>
            <script src="missing.js"></script><iframe src="missing.html"></iframe>
        ''')
        errors = _page_errors(self.page, self.root)
        self.assertEqual(len(errors), 4)
        self.assertTrue(all("missing local file" in error for error in errors))

    def test_srcset_files_are_validated(self) -> None:
        self._write("images/hero-small.jpg")
        self._write(
            "index.html",
            '<img src="images/hero-small.jpg" '
            'srcset="images/hero-small.jpg 640w, images/hero-large.jpg 1024w" alt="">',
        )
        self.assertEqual(
            _page_errors(self.page, self.root),
            ["img[srcset]: missing local file images/hero-large.jpg"],
        )

    def test_duplicate_ids_and_missing_fragments_are_reported(self) -> None:
        self._write("index.html", '<div id="work"></div><div id="work"></div><a href="#Work">Work</a>')
        self.assertEqual(_page_errors(self.page, self.root), ["Duplicate ID: work", "Missing fragment: #Work"])

    def test_missing_css_assets_are_reported_and_data_urls_are_ignored(self) -> None:
        self._write("assets/site.css", '''
            /* background: url(unused.jpg); */
            .hero { background: url("missing photo.jpg?v=1"); }
            .icon { background: url(data:image/png;base64,AAAA); }
        ''')
        self._write("index.html", '<link rel="stylesheet" href="assets/site.css">')
        self.assertEqual(_page_errors(self.page, self.root), ["site.css: missing CSS asset missing photo.jpg?v=1"])


if __name__ == "__main__":
    unittest.main()
