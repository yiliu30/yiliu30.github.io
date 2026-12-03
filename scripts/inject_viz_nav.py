#!/usr/bin/env python3
"""Add gallery, download and GitHub links to published visualization HTML.

Run AFTER Hugo has generated public/. Copy original HTML bytes from the same
source checkout into a download directory; never edit inference-viz sources.
"""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import re
import tempfile
from urllib.parse import quote

REPO_URL = "https://github.com/yiliu30/inference-viz"
GALLERY_URL = "https://yiliu30.github.io/viz/"
MARKER = "<!-- inference-viz:github-navigation -->"
BODY_END = re.compile(r"</body\s*>", flags=re.IGNORECASE)

STYLE = """<style id="inference-viz-github-navigation-style">
/* Scoped to this small fixed bar; original page CSS remains untouched. */
#inference-viz-github-navigation {
  all: initial !important;
  position: fixed !important;
  right: max(12px, env(safe-area-inset-right)) !important;
  bottom: max(12px, env(safe-area-inset-bottom)) !important;
  z-index: 2147483645 !important;
  display: flex !important;
  align-items: center !important;
  flex-wrap: wrap !important;
  justify-content: flex-end !important;
  gap: 6px !important;
  padding: 6px !important;
  box-sizing: border-box !important;
  max-width: calc(100vw - 24px) !important;
  border: 1px solid rgba(255,255,255,.25) !important;
  border-radius: 12px !important;
  background: rgba(17,24,39,.94) !important;
  box-shadow: 0 4px 16px rgba(0,0,0,.25) !important;
}
#inference-viz-github-navigation a {
  all: initial !important;
  display: inline-flex !important;
  box-sizing: border-box !important;
  align-items: center !important;
  justify-content: center !important;
  min-height: 30px !important;
  padding: 5px 9px !important;
  border-radius: 7px !important;
  color: #f9fafb !important;
  font: 600 12px/1.25 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif !important;
  text-decoration: none !important;
  white-space: nowrap !important;
  cursor: pointer !important;
  pointer-events: auto !important;
}
#inference-viz-github-navigation a:hover { background: #374151 !important; }
#inference-viz-github-navigation a:focus-visible {
  outline: 2px solid #7dd3fc !important;
  outline-offset: 2px !important;
}
#inference-viz-github-navigation a:last-child {
  background: #f9fafb !important;
  color: #111827 !important;
}
#inference-viz-github-navigation a:last-child:hover { background: #dbeafe !important; }
@media (max-width: 420px) {
  #inference-viz-github-navigation { gap: 2px !important; padding: 4px !important; }
  #inference-viz-github-navigation a { padding: 5px 7px !important; font-size: 11px !important; }
}
</style>"""


def bar(filename: str, downloadable: bool = True) -> str:
    download = (
        f'  <a href="downloads/{quote(filename, safe="")}"'
        f' download="{escape(filename, quote=True)}"'
        ' aria-label="Download original HTML">&#8595; Download HTML</a>\n'
        if downloadable else ""
    )
    return (
        f"{MARKER}\n{STYLE}\n"
        '<nav id="inference-viz-github-navigation" aria-label="Inference Viz project links">\n'
        f'  <a href="{GALLERY_URL}" aria-label="Back to visualization gallery">&#8592; Back to gallery</a>\n'
        + download
        + f'  <a href="{REPO_URL}" target="_blank" rel="noopener noreferrer"'
        ' aria-label="Star Inference Viz on GitHub">&#9733; Star project</a>\n'
        '</nav>\n'
    )


def inject(html: str, filename: str, downloadable: bool = True) -> str:
    if MARKER in html:
        return html  # Safe to rerun without duplicating links.
    matches = list(BODY_END.finditer(html))
    if not matches:
        raise ValueError(f"{filename}: missing closing </body> tag")
    position = matches[-1].start()
    return html[:position] + bar(filename, downloadable) + html[position:]


def publish(directory: Path, source_directory: Path) -> tuple[int, int]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing published visualization directory: {directory}")
    if not source_directory.is_dir():
        raise FileNotFoundError(f"Missing original visualization directory: {source_directory}")
    if directory.resolve() == source_directory.resolve():
        raise ValueError("Source and published directories must be different")
    if (directory / "downloads").resolve().is_relative_to(source_directory.resolve()):
        raise ValueError("Download directory must not be inside original sources")

    pages = [p for p in sorted(directory.glob("*.html")) if p.name != "admin.html"]
    sources = sorted(p for p in source_directory.glob("*.html") if p.name not in ("admin.html", "index.html"))
    if not sources:
        raise RuntimeError(f"No original visualization pages found in {source_directory}")
    source_names = {p.name for p in sources}
    published_names = {p.name for p in pages}
    if missing := source_names - published_names:
        raise FileNotFoundError(f"Original visualizations missing from publish output: {sorted(missing)}")
    if unexpected := published_names - source_names - {"index.html"}:
        raise FileNotFoundError(f"Published visualizations missing original sources: {sorted(unexpected)}")

    # Serve a same-origin copy so the browser's download attribute works without
    # cross-origin requests, JavaScript, or any dependence on the current DOM.
    downloads = directory / "downloads"
    downloads.mkdir(exist_ok=True)
    for source in sources:
        original_bytes = source.read_bytes()
        target = downloads / source.name
        target.write_bytes(original_bytes)
        if target.read_bytes() != original_bytes:
            raise RuntimeError(f"Download copy differs from source: {source.name}")

    updated = 0
    for path in pages:
        original = path.read_text(encoding="utf-8")
        result = inject(original, path.name, downloadable=path.name in source_names)
        if result != original:
            path.write_text(result, encoding="utf-8")
            updated += 1
    print(f"Navigation: {updated} updated, {len(pages)} published pages checked; {len(sources)} original HTML downloads (admin excluded)")
    return updated, len(pages)


def self_test() -> None:
    sample = '<!doctype html>\n<html><head><title>Demo</title></head><body><button onclick="void(0)">Try</button></body></html>'
    first = inject(sample, 'tiny_gpu_trace_explorer (2).html')
    assert first.startswith(sample.split('</body>')[0])
    assert first.endswith('</body></html>')
    assert 'href="https://yiliu30.github.io/viz/"' in first
    assert 'Back to gallery' in first
    assert 'View source' not in first
    assert 'Star project' in first
    assert 'href="downloads/tiny_gpu_trace_explorer%20%282%29.html"' in first
    assert 'download="tiny_gpu_trace_explorer (2).html"' in first
    assert 'Download HTML' in first
    assert 'Download HTML' not in inject(sample, 'index.html', downloadable=False)
    special = bar('a #&".html')
    assert 'href="downloads/a%20%23%26%22.html"' in special
    assert 'download="a #&amp;&quot;.html"' in special
    assert first.count(MARKER) == 1
    assert inject(first, 'tiny_gpu_trace_explorer (2).html') == first
    try:
        inject('<html><body>Broken', 'broken.html')
    except ValueError:
        pass
    else:
        raise AssertionError('A missing </body> tag must fail, not silently skip navigation')
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        source = base / "source"
        public = base / "public"
        source.mkdir()
        public.mkdir()
        filename = 'tiny_gpu_trace_explorer (2).html'
        # Include CRLF to verify byte-for-byte copying, not normalized text.
        original_bytes = sample.replace("\n", "\r\n").encode("utf-8")
        (source / filename).write_bytes(original_bytes)
        (source / 'admin.html').write_text(sample, encoding='utf-8')
        (public / filename).write_text(sample, encoding='utf-8')
        (public / 'admin.html').write_text(sample, encoding='utf-8')
        (public / 'index.html').write_text(sample, encoding='utf-8')
        assert publish(public, source) == (2, 2)
        assert publish(public, source) == (0, 2)
        assert (source / filename).read_bytes() == original_bytes
        assert (public / 'downloads' / filename).read_bytes() == original_bytes
        assert 'Download HTML' in (public / filename).read_text(encoding='utf-8')
        assert 'Download HTML' not in (public / 'index.html').read_text(encoding='utf-8')
        assert not (public / 'downloads' / 'index.html').exists()
        assert not (public / 'downloads' / 'admin.html').exists()
        assert (public / 'admin.html').read_text(encoding='utf-8') == sample
        try:
            publish(source, source)
        except ValueError:
            pass
        else:
            raise AssertionError("Refuse to modify the original source directory")
    print('Navigation injector self-test passed')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, help='Published viz directory, e.g. public/viz')
    parser.add_argument('--source-directory', type=Path, help='Original HTML directory from the same build checkout')
    parser.add_argument('--self-test', action='store_true', help='Run a local smoke test')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not args.directory:
            parser.error('Provide the published visualization directory')
        if not args.source_directory:
            parser.error('Provide --source-directory with the original HTML files')
        publish(args.directory, args.source_directory)


if __name__ == '__main__':
    main()
