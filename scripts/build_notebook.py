"""Generate the self-contained Colab notebook from src/ (so notebook and code never drift apart).

Usage: python scripts/build_notebook.py  -> notebooks/diarization_asr_pipeline.ipynb
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "notebooks" / "diarization_asr_pipeline.ipynb"
MODULES = ["data.py", "textnorm.py", "metrics.py", "audio.py", "extract_audio.py", "lid.py", "asr.py",
           "diarize.py", "diarizen_run.py", "nemotron_run.py", "combine.py", "align.py", "run_asr.py",
           "pipeline_v2.py", "make_ref_rttm.py", "evaluate.py", "report.py"]

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md(open(ROOT / "notebooks" / "intro.md", encoding="utf-8").read())

code(r'''
# ---- configuration ---------------------------------------------------------------------------
# RUN_FULL=True re-runs every model on all 100 clips (~6-8 GPU-hours on a T4, split across stages).
# RUN_FULL=False downloads the RTTM / transcript outputs we produced and recomputes every metric
# and table from them (a few minutes, CPU is enough).
RUN_FULL = False
LIMIT = None            # e.g. 5 to smoke-test the full pipeline on 5 clips
WORK = "/content/work"
PRECOMPUTED_URL = "__PRECOMPUTED_URL__"   # outputs.zip in the submission Drive folder
import os; os.makedirs(WORK, exist_ok=True); os.chdir("/content")
!nvidia-smi --query-gpu=name,memory.total --format=csv || true
''')

code(r'''
%%capture
!apt-get -qq install -y ffmpeg > /dev/null
import torch, torchaudio
T = torch.__version__.split("+")[0]; TA = torchaudio.__version__.split("+")[0]
!pip install -q "pyannote.audio>=4.1" "torch=={T}" "torchaudio=={TA}" pyannote.metrics dover-lap uroman rapidfuzz \
    "yt-dlp[default]" deno gdown "onnxruntime-gpu[cuda,cudnn]" soundfile tabulate
''')

code(r'''
# Secrets: add HF_TOKEN (read token with access to the pyannote + ai4bharat gated repos) and
# SARVAM_API_KEY in the Colab "Secrets" panel (key icon on the left).
import os
try:
    from google.colab import userdata
    for k in ("HF_TOKEN", "SARVAM_API_KEY"):
        try:
            os.environ[k] = userdata.get(k)
        except Exception:
            print("secret not set:", k)
except ImportError:
    pass
''')

md("## Source code\nAll pipeline code lives in `src/` (written out below so the notebook is self-contained).")
for m in MODULES:
    body = (SRC / m).read_text(encoding="utf-8").lstrip("﻿")
    code(f"%%writefile src/{m}\n{body}")
code('import sys; sys.path.insert(0, "/content/src")')

md(open(ROOT / "notebooks" / "steps.md", encoding="utf-8").read())

nb = {"cells": [], "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
# the steps markdown contains code blocks fenced with ```python ... ``` -> split them into code cells
final = []
for c in cells:
    if c["cell_type"] == "markdown" and "```python" in c["source"]:
        parts = c["source"].split("```python")
        if parts[0].strip():
            final.append({"cell_type": "markdown", "metadata": {}, "source": parts[0].strip()})
        for p in parts[1:]:
            src, _, rest = p.partition("```")
            final.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": src.strip("\n")})
            if rest.strip():
                final.append({"cell_type": "markdown", "metadata": {}, "source": rest.strip()})
    else:
        final.append(c)
# notebook JSON wants source as a list of lines
for c in final:
    c["source"] = [ln + "\n" for ln in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
nb["cells"] = final
(ROOT / "src").mkdir(exist_ok=True)
nb["cells"].insert(2, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                       "source": ["import os; os.makedirs('src', exist_ok=True)"]})
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", OUT, len(final), "cells")
