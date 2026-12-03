"""Copy diar_asr/.secrets/{hf_token,sarvam_api_key} into a PRIVATE Kaggle dataset for the jobs.
Never prints the values."""
import json
import os
OWNER = os.environ.get("KAGGLE_OWNER", "jaswantsiva")
import shutil
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "diar_asr" / ".secrets"
STAGE = ROOT / "kaggle_jobs" / "_secrets_ds"
SLUG = f"{OWNER}/diar-secrets"

if STAGE.exists():
    shutil.rmtree(STAGE)
STAGE.mkdir(parents=True)
found = []
for name in ("hf_token", "sarvam_api_key"):
    if (SRC / name).exists():
        shutil.copy(SRC / name, STAGE / name)
        found.append(name)
assert found, "no secrets found"
(STAGE / "dataset-metadata.json").write_text(json.dumps({"title": "diar-secrets", "id": SLUG,
                                                         "licenses": [{"name": "unknown"}]}))
api = KaggleApi()
api.authenticate()
try:
    api.dataset_status(SLUG)
    api.dataset_create_version(str(STAGE), version_notes="update", quiet=True)
except Exception:  # noqa: BLE001
    api.dataset_create_new(str(STAGE), public=False, quiet=True)
shutil.rmtree(STAGE)
print("synced (private):", found)
