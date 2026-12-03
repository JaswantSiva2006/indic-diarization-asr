"""NVIDIA Nemotron-3-Diarization (streaming Sortformer, up to 8 speakers) inference -> RTTMs.
Runs inside its own NeMo environment. Usage: python nemotron_run.py AUDIO_DIR OUT_DIR
"""
import json
import re
import sys
import time
from pathlib import Path

import torch
from nemo.collections.asr.models import SortformerEncLabelModel

audio_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
m = SortformerEncLabelModel.from_pretrained("nvidia/Nemotron-3-Diarization").to("cuda").eval().float()
sm = m.sortformer_modules
sm.chunk_len, sm.chunk_right_context, sm.fifo_len, sm.spkcache_update_period = 340, 40, 40, 300
m._check_streaming_parameters()
timing = {}
for i, p in enumerate(sorted(audio_dir.glob("*.wav"))):
    t0 = time.time()
    with torch.no_grad():
        segs = m.diarize(audio=[str(p)], batch_size=1)[0]
    lines = []
    for s in segs:
        txt = s if isinstance(s, str) else " ".join(map(str, s))
        nums = re.findall(r"\d+\.?\d*", txt)
        spk = re.findall(r"speaker_?\d+", txt)
        if len(nums) >= 2 and spk:
            a, b = float(nums[0]), float(nums[1])
            if b > a:
                lines.append(f"SPEAKER {p.stem} 1 {a:.3f} {b - a:.3f} <NA> <NA> {spk[0]} <NA> <NA>\n")
    (out_dir / f"{p.stem}.rttm").write_text("".join(lines))
    timing[p.stem] = time.time() - t0
    print(f"[{i + 1}] {p.stem} {len(lines)} segs {timing[p.stem]:.1f}s first={segs[:1]}", flush=True)
json.dump(timing, open(out_dir / "timing.json", "w"))
