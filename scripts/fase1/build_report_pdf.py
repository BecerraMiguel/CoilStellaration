"""Build the Phase 1 PDF report from its versioned Markdown source.

docs/reports/01_fase1_informe.md -> (python-markdown) HTML -> (WeasyPrint) PDF at
docs/reports/01_fase1_informe.pdf. Figures are re-encoded as palette PNGs (<= 96 colours) in a
temporary folder so the PDF stays under the 1000 KB limit of the pre-commit hook.

Usage:
    uv run python scripts/fase1/build_report_pdf.py [docs/reports/OTHER_REPORT.md]
"""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

import markdown
from PIL import Image
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "reports" / "01_fase1_informe.md"

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm;
        @bottom-center { content: counter(page) " / " counter(pages);
                         font-size: 8pt; color: #666; } }
body { font-family: "DejaVu Sans", sans-serif; font-size: 9.6pt; line-height: 1.42;
       color: #191919; }
h1 { font-size: 17pt; color: #0e3d7e; margin: 0 0 4pt 0; }
h2 { font-size: 13pt; color: #0e3d7e; border-bottom: 1px solid #c2c2c2; padding-bottom: 2pt;
     margin-top: 16pt; page-break-after: avoid; }
h3 { font-size: 11pt; color: #1757ac; margin-top: 12pt; page-break-after: avoid; }
p, li { text-align: justify; hyphens: auto; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.3pt; background: #f3f3f3;
       padding: 0 2px; }
pre { background: #f6f6f6; padding: 6pt; font-size: 7.8pt; white-space: pre-wrap; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0; font-size: 8.2pt;
        page-break-inside: avoid; }
th, td { border-bottom: 1px solid #e0e0e0; padding: 2.5pt 4pt; vertical-align: top; }
th { background: #eef4fc; text-align: left; }
img { max-width: 100%; display: block; margin: 6pt auto 2pt auto; }
figure, p:has(> img) { page-break-inside: avoid; page-break-after: avoid; }
.caption { font-size: 8.2pt; color: #555; text-align: center; margin: 0 6% 8pt 6%; }
blockquote { border-left: 3px solid #84b9f3; margin-left: 0; padding-left: 8pt; color: #444; }
"""


def strip_front_matter(text: str) -> str:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        return text[end + 4 :]
    return text


def shrink_images(html: str, base: Path, tmp: Path) -> str:
    def repl(match: re.Match) -> str:
        src = match.group(1)
        path = (base / src).resolve()
        out = tmp / path.name
        if not out.exists():
            img = Image.open(path).convert("RGB")
            img.quantize(colors=96, method=Image.Quantize.MEDIANCUT).save(out, optimize=True)
        return f'src="{out.as_uri()}"'

    return re.sub(r'src="([^"]+\.png)"', repl, html)


def add_captions(html: str) -> str:
    """Render each image's alt text as a caption below it."""
    return re.sub(
        r'<p><img alt="([^"]*)" ([^>]*)></p>',
        r'<p><img alt="\1" \2></p><p class="caption">\1</p>',
        html,
    )


def main() -> int:
    src = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else SRC
    out = src.with_suffix(".pdf")
    text = strip_front_matter(src.read_text())
    leftover = re.findall(r"<!-- [A-Z_]+ -->", text)
    if leftover:
        print(f"warning: unfilled placeholders {leftover}")
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    body = add_captions(body)
    with tempfile.TemporaryDirectory() as tmp:
        body = shrink_images(body, src.parent, Path(tmp))
        head = f"<head><meta charset='utf-8'><style>{CSS}</style></head>"
        html = f"<html>{head}<body>{body}</body></html>"
        HTML(string=html, base_url=str(src.parent)).write_pdf(out)
    size = out.stat().st_size / 1024
    print(f"wrote {out} ({size:.0f} KB)")
    if size > 1000:
        print("WARNING: larger than the 1000 KB pre-commit limit")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
