"""Assemble every reported system from the raw run outputs and score them (reference used for scoring only).

Inputs (results/):  rttm/<system>/            diarizer outputs (+ post-processed '+bridge' variants)
                    asr/<rttm>__<asr>/         baseline segment ASR (run_asr.py)
                    asr/<rttm>__v2__<asr>/     improved pipeline (pipeline_v2.py), MMS-LID
                    asr/doverlap__v2lid__<asr>/ the clips whose language changed under the final LID, re-run
Derived here:       asr/doverlap__v2L__<asr>/          = v2 run with the LID re-runs overlaid
                    asr/doverlap+bridge__v2L__<asr>/   = same words re-attributed to the bridged diarization
Outputs:            results/final/{all,subset,test}/   evaluate.py CSVs + report.py tables
Usage: python scripts/final_results.py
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

for tag, only, names in [("all", None, full), ("subset", ROOT / "src" / "sarvam_subset.txt", asr_names),
                         ("dev", ROOT / "data" / "split_dev.txt", full), ("test", ROOT / "data" / "split_test.txt", full)]:
    out = R / "final" / tag
    args = ["evaluate.py", "--csv", CSV, "--out", out, "--diar", *diar_args, "--asr", *map(asr_arg, names)]
    if only:
        args += ["--only", only]
    run(*args)
    pairs = []
    for base, impr in [("pyannote-community1__indicconformer-rnnt", "doverlap+bridge__v2L__indicconformer-rnnt"),
                       ("pyannote-community1__indicconformer-rnnt", "doverlap+bridge__segL__indicconformer-rnnt"),
                       ("pyannote-community1__indicconformer-rnnt", "doverlap4+bridge__v2L__indicconformer-rnnt"),
                       ("pyannote-community1__sarvam", "doverlap+bridge__v2L__sarvam"),
                       ("pyannote-community1__sarvam", "doverlap4+bridge__v2L__sarvam")]:
        if base in names and impr in names:
            pairs.append(f"{base}:{impr}")
    run("report.py", out, *(["--pairs", *pairs] if pairs else []))
print("done ->", R / "final")
