"""DiariZen inference (run inside the dedicated Python 3.10 / torch 2.1 environment).

Usage: python diarizen_run.py AUDIO_DIR OUT_DIR [model_id]
"""
import json
import sys
import time
from pathlib import Path

from diarizen.pipelines.inference import DiariZenPipeline

audio_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
cands = [sys.argv[3]] if len(sys.argv) > 3 else ["BUT-FIT/diarizen-wavlm-large-s80-md-v2",
                                                 "BUT-FIT/diarizen-wavlm-large-s80-md"]
pipe, used = None, None
for mid in cands:
    try:
        pipe = DiariZenPipeline.from_pretrained(mid)
        used = mid
        break
    except Exception as e:  # noqa: BLE001
        print("could not load", mid, repr(e)[:300], flush=True)
assert pipe is not None
print("using", used, flush=True)
out_dir.mkdir(parents=True, exist_ok=True)
timing = {"model": used}
wavs = sorted(audio_dir.glob("*.wav"))
for i, p in enumerate(wavs):
    t0 = time.time()
    ann = pipe(str(p), sess_name=p.stem)
    dt = time.time() - t0
    with open(out_dir / f"{p.stem}.rttm", "w") as f:
        for turn, _, spk in ann.itertracks(yield_label=True):
            f.write(f"SPEAKER {p.stem} 1 {turn.start:.3f} {turn.duration:.3f} <NA> <NA> {spk} <NA> <NA>\n")
    timing[p.stem] = dt
    print(f"[{i + 1}/{len(wavs)}] {p.stem} spk={len(ann.labels())} {dt:.1f}s", flush=True)
json.dump(timing, open(out_dir / "timing.json", "w"), indent=1)
