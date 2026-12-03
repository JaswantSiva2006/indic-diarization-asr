"""Assemble every reported system from the raw run outputs and score them (reference used for scoring only).

Inputs (results/):  rttm/<system>/            diarizer outputs (+ post-processed '+bridge' variants)
                    asr/<rttm>__<asr>/         baseline segment ASR (run_asr.py)
                    asr/<rttm>__v2__<asr>/     improved pipeline (pipeline_v2.py), MMS-LID
                    asr/doverlap__v2lid__<asr>/ the clips whose language changed under the final LID, re-run
Derived here:       asr/doverlap__v2L__<asr>/          = v2 run with the LID re-runs overlaid
                    asr/doverlap+bridge__v2L__<asr>/   = same words re-attributed to the bridged diarization
Outputs:            results/final/{all,dev,test,subset}/   evaluate.py CSVs + report.py tables
Usage: python scripts/final_results.py [--skip-all]   (--skip-all: reuse results/final/all scores)
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
PY = sys.executable
CSV = str(ROOT / "data" / "youtube_segments.csv")


def run(*args):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run([PY, *map(str, args)], check=True, cwd=ROOT / "src")


def have(p: Path) -> bool:
    return p.exists() and any(p.iterdir())


# ---- derived runs ------------------------------------------------------------------------------
for asr in ["indicconformer-rnnt", "sarvam"]:
    v2, fix = R / "asr" / f"doverlap__v2__{asr}", R / "asr" / f"doverlap__v2lid__{asr}"
    if have(v2):
        ov = ["--overlay", fix] if have(fix) else []
        run("reattribute.py", v2, R / "rttm" / "doverlap", R / "asr" / f"doverlap__v2L__{asr}", *ov)
        run("reattribute.py", R / "asr" / f"doverlap__v2L__{asr}", R / "rttm" / "doverlap+bridge",
            R / "asr" / f"doverlap+bridge__v2L__{asr}")
        if have(R / "rttm" / "doverlap4+bridge"):  # final diarization: 4-system fusion + bridging
            run("reattribute.py", R / "asr" / f"doverlap__v2L__{asr}", R / "rttm" / "doverlap4+bridge",
                R / "asr" / f"doverlap4+bridge__v2L__{asr}")

# segment-level ASR on the fused diarization with the final LID: speakers come from the segments, so the
# bridged diarization only changes the DER columns -> same transcripts, scored against doverlap+bridge
seg = R / "asr" / "doverlap__segL__indicconformer-rnnt"
if have(seg):
    import shutil
    dst = R / "asr" / "doverlap+bridge__segL__indicconformer-rnnt"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(seg, dst)

# ---- system lists --------------------------------------------------------------------------------
DIAR = ["pyannote-3.1", "pyannote-community1", "nemotron", "diarizen", "doverlap", "doverlap4",
        "pyannote-community1+bridge", "nemotron+bridge", "diarizen+bridge", "doverlap+bridge", "doverlap4+bridge"]
diar_args = [f"{d}={R / 'rttm' / d}" for d in DIAR if have(R / "rttm" / d)]


def asr_arg(name):
    rttm = name.split("__")[0]
    rdir = ROOT / "data" / "rttm_oracle" if rttm == "oracle" else R / "rttm" / rttm
    return f"{name}={rdir},{R / 'asr' / name}"


asr_names = sorted(p.name for p in (R / "asr").iterdir() if p.is_dir() and have(p) and "__v2lid__" not in p.name)
full = [n for n in asr_names if "sarvam" not in n and "doverlap__indicconformer-rnnt" != n
        and not n.startswith("doverlap__segL")]
subset_only = [n for n in asr_names if n not in full]

PAIRS = [("pyannote-community1__indicconformer-rnnt", "doverlap+bridge__v2L__indicconformer-rnnt"),
         ("pyannote-community1__indicconformer-rnnt", "doverlap+bridge__segL__indicconformer-rnnt"),
         ("pyannote-community1__indicconformer-rnnt", "doverlap4+bridge__v2L__indicconformer-rnnt"),
         ("pyannote-community1__sarvam", "doverlap+bridge__v2L__sarvam"),
         ("pyannote-community1__sarvam", "doverlap4+bridge__v2L__sarvam")]


def report(out, names):
    pairs = [f"{b}:{i}" for b, i in PAIRS if b in names and i in names]
    run("report.py", out, *(["--pairs", *pairs] if pairs else []))


def filter_csvs(src: Path, dst: Path, keep: set[str]):
    """Per-clip CSVs restricted to a clip list (corpus metrics are recomputed from these by report.py)."""
    import csv
    dst.mkdir(parents=True, exist_ok=True)
    for f in list(src.glob("diar_*.csv")) + list(src.glob("asr_*.csv")):
        rows = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["clip_id"] in keep]
        if rows:
            with open(dst / f.name, "w", newline="", encoding="utf-8") as g:
                w = csv.DictWriter(g, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


# 1) every system that covers all clips is scored once on all 99 clips
ALL = R / "final" / "all"
if "--skip-all" not in sys.argv:
    run("evaluate.py", "--csv", CSV, "--out", ALL, "--diar", *diar_args, "--asr", *map(asr_arg, full))
report(ALL, full)

# 2) dev / test split and the Saaras subset are subsets of the same per-clip scores
for tag, lst in [("dev", ROOT / "data" / "split_dev.txt"), ("test", ROOT / "data" / "split_test.txt"),
                 ("subset", ROOT / "src" / "sarvam_subset.txt")]:
    out = R / "final" / tag
    filter_csvs(ALL, out, set(open(lst).read().split()))
    names = full
    if tag == "subset":  # systems that only exist on the subset (Saaras, fusion-only run)
        run("evaluate.py", "--csv", CSV, "--out", out, "--only", lst, "--asr", *map(asr_arg, subset_only))
        for f in out.glob(f"*_{lst.stem}.csv"):
            f.replace(out / f.name.replace(f"_{lst.stem}.csv", ".csv"))
        names = asr_names
    report(out, names)
print("done ->", R / "final")
