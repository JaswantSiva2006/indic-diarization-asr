"""Diarization post-processing: bridge short pauses inside a speaker's turn.

The references mark one turn per utterance and keep the pauses inside it (turns cover 93.7 % of the
audio), whereas diarizers cut at every pause. Gaps shorter than `gap` seconds between two segments of the
same speaker are filled when no other speaker is active in the gap. `gap` is chosen on a fixed dev split
(scripts/split.py) and reported on the held-out test clips.
Usage: python postproc.py IN_RTTM_DIR OUT_RTTM_DIR --gap 1.0
"""
from __future__ import annotations

import argparse
from pathlib import Path

from audio import read_rttm, write_rttm


def bridge(segs, gap: float):
    segs = sorted(segs)
    by = {}
    for s, e, k in segs:
        by.setdefault(k, []).append([s, e])
    out = []
    for k, lst in by.items():
        others = [(s, e) for s, e, kk in segs if kk != k]
        merged = [lst[0]]
        for s, e in lst[1:]:
            ps, pe = merged[-1]
            g0, g1 = pe, s
            busy = any(os_ < g1 and oe > g0 for os_, oe in others)
            if 0 <= g1 - g0 < gap and not busy:
                merged[-1][1] = max(pe, e)
            else:
                merged.append([s, e])
        out += [(s, e, k) for s, e in merged]
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--gap", type=float, default=1.0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(a.inp).glob("*.rttm")):
        write_rttm(bridge(read_rttm(p), a.gap), p.stem, out / p.name)


if __name__ == "__main__":
    main()
