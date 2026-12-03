"""Render a Markdown file to PDF (Markdown -> styled HTML -> headless Edge/Chrome print).
Usage: python scripts/md2pdf.py docs/writeup.md out.pdf"""
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

src, out = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
body = markdown.markdown(src.read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
css = """
@page { size: A4; margin: 13mm 12mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.6pt; line-height: 1.32; color: #111; }
h1 { font-size: 13.5pt; margin: 0 0 4px; } h2 { font-size: 10.5pt; margin: 9px 0 3px; border-bottom: 1px solid #ccc; }
p, li { margin: 2px 0; } ul { padding-left: 16px; margin: 2px 0; }
table { border-collapse: collapse; margin: 4px 0; font-size: 7.8pt; }
th, td { border: 1px solid #bbb; padding: 1px 5px; text-align: left; } th { background: #f0f0f0; }
code { font-family: Consolas, monospace; font-size: 7.8pt; background: #f4f4f4; padding: 0 2px; }
"""
html = out.with_suffix(".html")
html.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>",
                encoding="utf-8")
browser = next((p for p in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                            shutil.which("chromium"), shutil.which("google-chrome")] if p and Path(p).exists()), None)
import tempfile
import time
if out.exists():
    out.unlink()
prof = tempfile.mkdtemp()  # separate profile: a running browser would otherwise swallow the call
subprocess.run([browser, "--headless=new", "--disable-gpu", f"--user-data-dir={prof}", "--no-pdf-header-footer",
                f"--print-to-pdf={out}", html.as_uri()], capture_output=True, timeout=120)
for _ in range(120):  # the launcher may return before the renderer has written the file
    if out.exists() and out.stat().st_size > 0:
        break
    time.sleep(0.5)
time.sleep(1)
html.unlink()
shutil.rmtree(prof, ignore_errors=True)
assert out.exists(), "PDF was not written"
print("wrote", out)
