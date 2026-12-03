"""Mirror diar_asr/src into a private Kaggle dataset so Kaggle jobs can import it.

Usage: python kaggle_jobs/sync_code.py [message]
"""
import json
import os
OWNER = os.environ.get("KAGGLE_OWNER", "jaswantsiva")
import shutil
import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "diar_asr" / "src"
STAGE = ROOT / "kaggle_jobs" / "_code_ds"
SLUG = f"{OWNER}/diar-asr-code"

if STAGE.exists():
    shutil.rmtree(STAGE)
STAGE.mkdir(parents=True)
for p in [*SRC.glob("*.py"), *SRC.glob("*.sh"), *SRC.glob("*.json"), *SRC.glob("*.txt")]:
    shutil.copy(p, STAGE / p.name)
(STAGE / "dataset-metadata.json").write_text(json.dumps(
    {"title": "diar-asr-code", "id": SLUG, "licenses": [{"name": "CC0-1.0"}]}))

api = KaggleApi()
api.authenticate()
try:
    api.dataset_status(SLUG)
    exists = True
except Exception:  # noqa: BLE001
    exists = False
if exists:
    api.dataset_create_version(str(STAGE), version_notes=sys.argv[1] if len(sys.argv) > 1 else "update", quiet=True)
    print("versioned", SLUG)
else:
    api.dataset_create_new(str(STAGE), public=False, quiet=True)
    print("created", SLUG)
