"""Render sh/tpl/asr.sh into sh/gen/NAME.sh.
Usage: python mkjob.py NAME SYS ASR SHARD [--runner run_asr.py|pipeline_v2.py] [--extra '...'] [--gpu]"""
import argparse
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("sys"); ap.add_argument("asr"); ap.add_argument("shard")
ap.add_argument("--runner", default="run_asr.py"); ap.add_argument("--extra", default=""); ap.add_argument("--gpu", action="store_true")
a = ap.parse_args()
tag = "__" if a.runner == "run_asr.py" else "__v2__"
pipx = '"onnxruntime-gpu[cuda,cudnn]"' if a.gpu else "onnxruntime"
s = (Path(__file__).parent / "sh/tpl/asr.sh").read_text()
for k, v in {"__PIPX__": pipx, "__SYS__": a.sys, "__RUNTAG__": tag, "__ASR__": a.asr, "__SHARD__": a.shard,
             "__RUNNER__": a.runner, "__EXTRA__": a.extra}.items():
    s = s.replace(k, v)
out = Path(__file__).parent / "sh/gen" / f"{a.name}.sh"; out.parent.mkdir(exist_ok=True); out.write_text(s)
print(out)
