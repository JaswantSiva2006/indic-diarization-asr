"""Assemble the submission folder: notebook, write-up (PDF + MD), results tables, outputs.zip.
Usage: python scripts/package_submission.py OUT_DIR"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
PY = sys.executable
subprocess.run([PY, str(ROOT / "scripts" / "build_notebook.py")], check=True)
shutil.copy(ROOT / "notebooks" / "diarization_asr_pipeline.ipynb", out)
shutil.copy(ROOT / "docs" / "writeup.md", out)
subprocess.run([PY, str(ROOT / "scripts" / "md2pdf.py"), str(ROOT / "docs" / "writeup.md"), str(out / "writeup.pdf")], check=True)
tables = out / "results_tables"
shutil.rmtree(tables, ignore_errors=True)
shutil.copytree(ROOT / "results" / "final", tables, ignore=shutil.ignore_patterns("diarizen_clips.txt"))
subprocess.run([PY, str(ROOT / "scripts" / "make_outputs_zip.py"), str(out / "outputs.zip")], check=True)
print("submission folder ->", out)
for p in sorted(out.iterdir()):
    print(" ", p.name)
