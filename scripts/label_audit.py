"""Audit the reference diarization labels against independent evidence (analysis only, never a pipeline input).

For every clip, at 10 ms resolution:
  * consensus speech  = frames where >= K of the N diarization systems detect speech
  * energy speech     = frames whose 30 ms RMS is within 35 dB of the clip's 95th-percentile RMS
  * ref_unlabelled    = consensus speech AND energy speech AND no reference speaker  -> likely missing labels
  * ref_silent        = reference speech AND energy says silence for >= 1 s runs  -> likely loose boundaries
  * ref_overrun       = reference turns ending past the clip window (seconds)
Clips are ranked by (ref_unlabelled + ref_silent) / duration; the top of the list is the hand-check queue.
Usage: python label_audit.py CSV AUDIO_DIR OUT_CSV SYS_RTTM_DIR [SYS_RTTM_DIR ...] [--k 3]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from audio import SR, load_wav, read_rttm  # noqa: E402
from data import load_clips  # noqa: E402

STEP = 0.01


def mask(segs, n):
    m = np.zeros(n, dtype=bool)
    for s, e, *_ in segs:
        m[max(0, int(round(s / STEP))):min(n, int(round(e / STEP)))] = True
    return m


def energy_speech(x: np.ndarray, n: int) -> np.ndarray:
    hop, win = int(SR * STEP), int(SR * 0.03)
    pad = np.pad(x, (0, max(0, n * hop + win - len(x))))
    fr = np.lib.stride_tricks.sliding_window_view(pad, win)[::hop][:n]
    db = 10 * np.log10((fr.astype(np.float64) ** 2).mean(1) + 1e-12)
    return db > np.percentile(db, 95) - 35


def runs(m: np.ndarray, min_len: int) -> int:
    """Number of frames inside True-runs of length >= min_len."""
    tot, cnt = 0, 0
    for v in np.append(m, False):
        if v:
            cnt += 1
        else:
            tot += cnt if cnt >= min_len else 0
            cnt = 0
    return tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("audio_dir")
    ap.add_argument("out")
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    rows = []
    for c in load_clips(a.csv):
        wav = Path(a.audio_dir) / f"{c.clip_id}.wav"
        if not wav.exists():
            continue
        x = load_wav(wav)
        dur = len(x) / SR
        n = int(dur / STEP)
        ref = mask([(t.start, t.end) for t in c.turns], n)
        overrun = sum(max(0.0, t.end - dur) for t in c.turns)
        votes = np.zeros(n, dtype=int)
        n_sys = 0
        for d in a.systems:
            f = Path(d) / f"{c.clip_id}.rttm"
            if f.exists():
                votes += mask(read_rttm(f), n)
                n_sys += 1
        en = energy_speech(x, n)
        cons = votes >= min(a.k, max(n_sys, 1))
        unl = runs(cons & en & ~ref, 50) * STEP          # >= 0.5 s of agreed, energetic, unlabelled speech
        sil = runs(ref & ~en, 100) * STEP                # >= 1 s of labelled "speech" that is silent
        ts = sorted((t.start, t.end) for t in c.turns)
        gaps = [b[0] - a_[1] for a_, b in zip(ts, ts[1:])]
        rows.append({"clip_id": c.clip_id, "script": c.script, "dur": round(dur, 1),
                     "ref_speech_s": round(float(ref.sum()) * STEP, 1),
                     "sys_speech_s": round(float((votes > 0).sum()) * STEP / 1, 1) if n_sys else "",
                     "energy_speech_in_ref": round(float((en & ref).sum() / max(ref.sum(), 1)), 3),
                     "ref_gaps_gt_0.2s": sum(g > 0.2 for g in gaps), "ref_turns": len(ts), "n_systems": n_sys,
                     "ref_unlabelled_s": round(unl, 1), "ref_silent_s": round(sil, 1),
                     "ref_overrun_s": round(overrun, 1),
                     "suspect_frac": round((unl + sil) / dur, 4)})
    rows.sort(key=lambda r: -r["suspect_frac"])
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tot = sum(r["dur"] for r in rows)
    print(f"{len(rows)} clips, {tot / 3600:.2f} h | unlabelled-but-agreed speech "
          f"{sum(r['ref_unlabelled_s'] for r in rows) / 60:.1f} min | labelled-but-silent "
          f"{sum(r['ref_silent_s'] for r in rows) / 60:.1f} min | overrun {sum(r['ref_overrun_s'] for r in rows) / 60:.1f} min")
    for r in rows[:10]:
        print(r)


if __name__ == "__main__":
    main()
