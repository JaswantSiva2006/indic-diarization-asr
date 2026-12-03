"""Quick sanity statistics over the reference labels (scripts, overlap, parse integrity)."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import load_clips  # noqa: E402

clips = load_clips(sys.argv[1])
print("clips:", len(clips))
print("scripts:", Counter(c.script for c in clips).most_common())
empty = sum(1 for c in clips for t in c.turns if not t.text)
print("turns:", sum(len(c.turns) for c in clips), "turns without text:", empty)
bad = [(c.clip_id, t) for c in clips for t in c.turns if t.end <= t.start or t.end > c.duration + 0.5]
print("bad-time turns:", len(bad), bad[:5])
dups = Counter(c.video_id for c in clips)
print("repeated video ids:", [v for v, n in dups.items() if n > 1])
for c in clips:
    if c.script in ("Latin", "Arabic", "Unknown"):
        print(c.clip_id, c.script, c.turns[0].text[:80])
