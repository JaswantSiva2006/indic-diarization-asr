"""Word-level speaker attribution shared by pipeline_v2.py and reattribute.py (numpy only)."""
from __future__ import annotations

import numpy as np


def assign_speakers(word_times, segs):
    """Speaker with max overlap per word; nearest segment when the word falls in a gap."""
    if not segs:
        return ["spk0"] * len(word_times)
    arr = np.array([(s, e) for s, e, _ in segs])
    labels = [spk for _, _, spk in segs]
    out = []
    for ws, we in word_times:
        ov = np.minimum(arr[:, 1], we) - np.maximum(arr[:, 0], ws)
        if ov.max() > 0:
            # aggregate overlap per speaker (a word may touch two segments of the same speaker)
            tot: dict[str, float] = {}
            for k in np.nonzero(ov > 0)[0]:
                tot[labels[k]] = tot.get(labels[k], 0) + ov[k]
            out.append(max(tot, key=tot.get))
        else:
            mid = (ws + we) / 2
            dist = np.minimum(np.abs(arr[:, 0] - mid), np.abs(arr[:, 1] - mid))
            out.append(labels[int(np.argmin(dist))])
    return out


def smooth(spk: list[str], times, max_dur=0.6) -> list[str]:
    """Remove isolated single-word speaker flips (A B A with a short B word) caused by boundary jitter."""
    s = list(spk)
    for i in range(1, len(s) - 1):
        if s[i - 1] == s[i + 1] != s[i] and times[i][1] - times[i][0] < max_dur:
            s[i] = s[i - 1]
    return s


def regroup(words, times, spks):
    segs = []
    for w, (s, e), k in zip(words, times, spks):
        if segs and segs[-1]["speaker"] == k and s - segs[-1]["end"] < 1.0:
            segs[-1]["end"] = round(e, 3)
            segs[-1]["text"] += " " + w
        else:
            segs.append({"start": round(s, 3), "end": round(e, 3), "speaker": k, "text": w})
    return segs
