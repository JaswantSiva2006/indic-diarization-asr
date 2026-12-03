"""Pick a language-stratified evaluation subset for the paid Sarvam API (budget-limited).

One or two clips per script, preferring multi-speaker clips of moderate length, until the audio
budget is reached. Selection uses only clip metadata (script, length, #speakers), never system output.
Usage: python pick_subset.py CSV BUDGET_MIN OUT_TXT
"""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import load_clips  # noqa: E402

clips = load_clips(sys.argv[1])
budget = float(sys.argv[2]) * 60
by = defaultdict(list)
for c in clips:
    if 60 <= c.duration <= 420 and len(c.speakers) >= 2:
        by[c.script].append(c)
for k in by:  # prefer more speakers, then mid-length
    by[k].sort(key=lambda c: (-min(len(c.speakers), 4), abs(c.duration - 240)))
picked, total = [], 0.0
for rnd in range(3):
    for k in sorted(by):
        if len(by[k]) > rnd and total + by[k][rnd].duration <= budget:
            picked.append(by[k][rnd])
            total += by[k][rnd].duration
Path(sys.argv[3]).write_text("\n".join(c.clip_id for c in picked) + "\n")
for c in picked:
    print(c.clip_id, c.script, round(c.duration), len(c.speakers))
print(f"{len(picked)} clips, {total / 60:.1f} min")
