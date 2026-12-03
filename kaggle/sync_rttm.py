"""Upload diar_asr/results/rttm/<sys>/ folders as private dataset <owner>/diar-rttm (dir-mode zip keeps subfolders).
Usage: python sync_rttm.py SYS [SYS ...]"""
import json, os, shutil, sys
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
OWNER = os.environ.get("KAGGLE_OWNER", "jaswantsiva")
ROOT = Path(__file__).resolve().parent.parent
STAGE = ROOT / "kaggle_jobs" / f"_rttm_ds_{OWNER}"
SLUG = f"{OWNER}/diar-rttm"
if STAGE.exists():
    shutil.rmtree(STAGE)
STAGE.mkdir(parents=True)
for s in sys.argv[1:]:
    shutil.copytree(ROOT / "diar_asr" / "results" / "rttm" / s, STAGE / s)
(STAGE / "dataset-metadata.json").write_text(json.dumps({"title": "diar-rttm", "id": SLUG, "licenses": [{"name": "CC0-1.0"}]}))
api = KaggleApi(); api.authenticate()
try:
    api.dataset_status(SLUG); exists = True
except Exception:  # noqa: BLE001
    exists = False
if exists:
    api.dataset_create_version(str(STAGE), version_notes="rttm", quiet=True, dir_mode="zip"); print("versioned", SLUG)
else:
    api.dataset_create_new(str(STAGE), public=False, quiet=True, dir_mode="zip"); print("created", SLUG)
