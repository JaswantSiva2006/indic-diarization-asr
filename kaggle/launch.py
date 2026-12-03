"""Create + push a Kaggle script kernel that runs shell commands against the code dataset.

Usage: python kaggle_jobs/launch.py NAME --cmd "..." [--cmd "..."] [--gpu] [--src kernel-slug ...]
                                          [--ds dataset-slug ...] [--pip "pkgs"]
Inside commands: $CODE = code dir, $AUDIO = extracted audio dir, $IN = /kaggle/input, $W = /kaggle/working.
"""
import argparse
import json
import os
OWNER = os.environ.get("KAGGLE_OWNER", "jaswantsiva")
import subprocess
import sys
from pathlib import Path

TEMPLATE = r'''
import glob, os, subprocess, sys, time
def sh(cmd):
    print("+", cmd, flush=True)
    t = time.time()
    r = subprocess.run(cmd, shell=True, executable="/bin/bash", env=ENV)
    print(f"exit={r.returncode} ({time.time()-t:.0f}s)", flush=True)
    return r.returncode
ENV = dict(os.environ)
code = glob.glob("/kaggle/input/**/run_asr.py", recursive=True)
ENV["CODE"] = os.path.dirname(code[0]) if code else ""
aud = sorted(glob.glob("/kaggle/input/**/*.wav", recursive=True))
ENV["AUDIO"] = os.path.dirname(aud[0]) if aud else ""
ENV["IN"], ENV["W"] = "/kaggle/input", "/kaggle/working"
ENV["PYTHONPATH"] = ENV["CODE"] + ":" + ENV.get("PYTHONPATH", "")
sec = glob.glob("/kaggle/input/**/hf_token", recursive=True)
if sec:
    ENV["HF_TOKEN"] = open(sec[0]).read().strip()
sk = glob.glob("/kaggle/input/**/sarvam_api_key", recursive=True)
if sk:
    ENV["SARVAM_API_KEY"] = open(sk[0]).read().strip()
print("CODE", ENV["CODE"], "AUDIO", ENV["AUDIO"], "n_wav", len(aud), "hf", bool(sec), "sarvam", bool(sk), flush=True)
PIP = __PIP__
if PIP:
    sh(f"pip install -q {PIP}")
for c in __CMDS__:
    sh(c)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--cmd", action="append", default=[])
    ap.add_argument("--sh", action="append", default=[], help="local bash script file(s), run in order")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--src", nargs="*", default=[f"{OWNER}/diar-audio-extract"])
    ap.add_argument("--ds", nargs="*", default=[f"{OWNER}/diar-asr-code"])
    ap.add_argument("--pip", default="")
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    a.cmd = a.cmd + [Path(f).read_text(encoding="utf-8") for f in a.sh]
    assert a.cmd, "need --cmd or --sh"
    d = Path(__file__).resolve().parent / "runs" / a.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "job.py").write_text(TEMPLATE.replace("__PIP__", repr(a.pip)).replace("__CMDS__", repr(a.cmd)))
    meta = {"id": f"{OWNER}/{a.name}", "title": a.name, "code_file": "job.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": a.gpu, "enable_internet": True,
            "dataset_sources": a.ds, "competition_sources": [], "kernel_sources": a.src}
    if a.gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    if a.no_push:
        print("prepared", d)
        return
    args = [sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(d)]
    if a.gpu:
        args += ["--accelerator", "NvidiaTeslaT4"]
    subprocess.run(args, check=True)


if __name__ == "__main__":
    main()
