"""DiariZen inference (run inside the dedicated Python 3.10 / torch 2.1 environment).

Usage: python diarizen_run.py AUDIO_DIR OUT_DIR [--shard i/n] [--resume DIR] [--model ID]
Long clips can exceed T4 memory at the default segmentation batch size (32); on OOM we retry the clip
with batch sizes 16 -> 8 -> 4.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from diarizen.pipelines.inference import DiariZenPipeline

ap = argparse.ArgumentParser()
ap.add_argument("audio_dir")
ap.add_argument("out_dir")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--resume", default=None)
ap.add_argument("--model", default="BUT-FIT/diarizen-wavlm-large-s80-md-v2")
a = ap.parse_args()
audio_dir, out_dir = Path(a.audio_dir), Path(a.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
if a.resume and Path(a.resume).exists():
    for f in Path(a.resume).glob("*.rttm"):
        if not (out_dir / f.name).exists():
            shutil.copy(f, out_dir / f.name)
k, n = map(int, a.shard.split("/"))
pipe = DiariZenPipeline.from_pretrained(a.model)
print("using", a.model, flush=True)
timing = {"model": a.model}
wavs = [p for i, p in enumerate(sorted(audio_dir.glob("*.wav"))) if i % n == k]
for i, p in enumerate(wavs):
    dst = out_dir / f"{p.stem}.rttm"
    if dst.exists():
        continue
    t0 = time.time()
    ann = None
    for bs in (None, 16, 8, 4):
        try:
            if bs:
                pipe._segmentation.batch_size = bs
                torch.cuda.empty_cache()
            ann = pipe(str(p), sess_name=p.stem)
            break
        except (MemoryError, torch.cuda.OutOfMemoryError, RuntimeError) as e:
            print(f"  OOM-ish on {p.stem} (bs={bs}): {repr(e)[:120]}", flush=True)
    pipe._segmentation.batch_size = 32
    if ann is None:
        print("FAILED", p.stem, flush=True)
        continue
    dt = time.time() - t0
    with open(dst, "w") as f:
        for turn, _, spk in ann.itertracks(yield_label=True):
            f.write(f"SPEAKER {p.stem} 1 {turn.start:.3f} {turn.duration:.3f} <NA> <NA> {spk} <NA> <NA>\n")
    timing[p.stem] = dt
    print(f"[{k}:{i + 1}/{len(wavs)}] {p.stem} spk={len(ann.labels())} {dt:.1f}s", flush=True)
json.dump(timing, open(out_dir / f"timing_{k}.json", "w"), indent=1)
