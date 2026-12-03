import csv
import re
import statistics as st
import sys
from collections import Counter

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
print(len(rows), list(rows[0].keys()))
durs = [float(r["end_sec"]) - float(r["start_sec"]) for r in rows]
print("dur min/med/max/total_h:", min(durs), st.median(durs), max(durs), sum(durs) / 3600)
print("unique videos:", len({r["video_id"] for r in rows}))
nspk = Counter(len(set(re.findall(r"Speaker (\w+)", r["diarization_segments"]))) for r in rows)
print("speakers per clip:", sorted(nspk.items()))
turns = [r["diarization_segments"].count("[") for r in rows]
print("turns min/med/max:", min(turns), st.median(turns), max(turns))
# overlap stats from GT
ov_tot = 0.0
sp_tot = 0.0
for r in rows:
    segs = [(float(a), float(b)) for a, b in re.findall(r"\[([\d.]+)-([\d.]+)\]", r["diarization_segments"])]
    ev = sorted([(s, 1) for s, e in segs] + [(e, -1) for s, e in segs])
    c, prev = 0, None
    for t, d in ev:
        if prev is not None and c >= 2:
            ov_tot += t - prev
        if prev is not None and c >= 1:
            sp_tot += t - prev
        c += d
        prev = t
print(f"overlap fraction of speech: {ov_tot / max(sp_tot, 1e-9):.3f}  speech h: {sp_tot / 3600:.2f}")
for i in [0, 1, 50]:
    r = rows[i]
    print("----", r["video_id"], r["youtube_link"], r["start_sec"], r["end_sec"])
    print(r["diarization_segments"][:600])
    print(r["asr_segments"][:1200])
