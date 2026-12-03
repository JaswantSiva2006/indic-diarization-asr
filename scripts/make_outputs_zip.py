"""Pack every pipeline output needed to recompute all tables: results/{rttm,asr}/ + results/lid_*.json -> outputs.zip"""
import sys
import zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs.zip"
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for sub in ["rttm", "asr"]:
        for p in sorted((ROOT / "results" / sub).rglob("*")):
            if p.is_file() and p.suffix in (".rttm", ".json"):
                z.write(p, p.relative_to(ROOT).as_posix()); n += 1
    for p in sorted((ROOT / "results").glob("lid_*.json")):
        z.write(p, p.relative_to(ROOT).as_posix()); n += 1
print(n, "files ->", out, f"{out.stat().st_size / 1e6:.1f} MB")
