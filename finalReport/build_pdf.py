"""Build final_report.pdf from final_report.md (figures embedded, no external files needed).

Needs the `markdown` package and Microsoft Edge or Google Chrome:
    python -m pip install markdown
    python finalReport/build_pdf.py

Steps: Markdown -> self-contained HTML (images inlined as base64) -> headless browser
print-to-PDF. The intermediate HTML is kept as final_report.html.
"""

import base64
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
SRC = HERE / "final_report.md"
HTML = HERE / "final_report.html"
PDF = HERE / "final_report.pdf"

BROWSERS = [  # Chrome first: headless Edge silently wrote nothing on our Windows machine
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "msedge", "google-chrome", "chromium", "chromium-browser",
]

CSS = """
@page {
  size: Letter;
  margin: 20mm 18mm 20mm 18mm;
  @bottom-center { content: counter(page) " / " counter(pages); font: 9pt 'Segoe UI', Arial, sans-serif; color: #666; }
}
html { font-size: 10.5pt; }
body { font-family: Georgia, 'Times New Roman', serif; line-height: 1.45; color: #111; max-width: 100%; }
h1, h2, h3, h4 { font-family: 'Segoe UI', Arial, sans-serif; color: #111; line-height: 1.25; page-break-after: avoid; break-after: avoid; }
h1 { font-size: 20pt; margin: 0 0 6pt 0; }
h2 { font-size: 14.5pt; margin: 20pt 0 6pt 0; border-bottom: 1px solid #bbb; padding-bottom: 3pt; }
h3 { font-size: 12pt; margin: 14pt 0 4pt 0; }
h4 { font-size: 10.5pt; margin: 10pt 0 3pt 0; }
p { margin: 0 0 7pt 0; text-align: left; }
ul, ol { margin: 0 0 7pt 0; padding-left: 20pt; }
li { margin-bottom: 3pt; }
blockquote { margin: 8pt 0; padding: 6pt 12pt; border-left: 3px solid #2a6fdb; background: #f3f6fb; }
blockquote p { margin: 0; text-align: left; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 9pt; background: #f2f2f2; padding: 0 2pt; border-radius: 2pt; }
hr { border: 0; border-top: 1px solid #ccc; margin: 14pt 0; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt 0; font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.6pt; page-break-inside: avoid; break-inside: avoid; }
th, td { border: 1px solid #ccc; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #eef1f5; }
tr:nth-child(even) td { background: #fafafa; }
.figure { margin: 10pt 0 12pt 0; page-break-inside: avoid; break-inside: avoid; }
.figure img { display: block; max-width: 100%; max-height: 260pt; margin: 0 auto 4pt auto; }
.figure p.caption { font-size: 9pt; line-height: 1.35; text-align: left; color: #222; }
.title-block p { text-align: left; }
a { color: #1a56b0; text-decoration: none; }
"""


def inline_images(html: str) -> str:
    def repl(m):
        src = m.group(1)
        path = (HERE / src).resolve()
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{data}"'
    return re.sub(r'src="(figures/[^"]+\.png)"', repl, html)


def wrap_figures(html: str) -> str:
    # <p><img ...></p> followed by the "Figure N." caption paragraph -> one unbreakable block
    pattern = re.compile(r'<p>(<img [^>]+>)</p>\s*<p>(<strong>Figure \d+\.</strong>.*?)</p>', re.S)
    return pattern.sub(r'<div class="figure">\1<p class="caption">\2</p></div>', html)


def find_browser() -> str:
    for b in BROWSERS:
        if Path(b).exists() or shutil.which(b):
            return b
    sys.exit("No Edge/Chrome found for printing to PDF.")


def main():
    body = markdown.markdown(SRC.read_text(encoding="utf-8"), extensions=["tables", "sane_lists"])
    body = wrap_figures(inline_images(body))
    title = re.search(r"<h1>(.*?)</h1>", body).group(1)
    HTML.write_text(f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{title}</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    browser = find_browser()
    if PDF.exists():
        PDF.unlink()
    # A separate profile keeps a running browser window from taking over the job.
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-first-run",
                        f"--user-data-dir={profile}", "--no-pdf-header-footer",
                        f"--print-to-pdf={PDF}", HTML.as_uri()], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    print("wrote", PDF, f"({PDF.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
