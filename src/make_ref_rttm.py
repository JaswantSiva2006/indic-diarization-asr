"""Write reference RTTMs (clipped to the audio window) from the CSV.
Used ONLY for scoring and for the oracle-diarization analysis (ASR upper bound); never by a pipeline.
Usage: python make_ref_rttm.py CSV OUT_DIR
"""
import sys
from pathlib import Path

from audio import write_rttm
from data import load_clips

out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for c in load_clips(sys.argv[1]):
    segs = [(t.start, min(t.end, c.duration), t.speaker) for t in c.turns if t.start < c.duration]
    write_rttm([s for s in segs if s[1] > s[0]], c.clip_id, out / f"{c.clip_id}.rttm")
print("wrote", len(list(out.glob("*.rttm"))))
