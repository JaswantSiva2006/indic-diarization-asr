"""Improved speaker-attributed ASR: window-level ASR + forced alignment + word-level speaker assignment.

Why: the baseline transcribes each diarized segment in isolation. Diarizers fragment speech into many
short turns (backchannels, overlaps, mis-split turns); short fragments starve the ASR of acoustic and
linguistic context and words cut at segment borders are lost or duplicated. Here ASR and diarization
are decoupled (as in WhisperX, Bain et al., 2023):
  1. speech windows: union of all diarized speech, split only at pauses into <= max_win s windows
     (speaker changes inside a window are allowed);
  2. ASR on each window (any backend; language from clip-level LID);
  3. word timestamps via uroman + MMS CTC forced alignment (align.py);
  4. every word gets the diarization speaker with the largest temporal overlap (nearest segment if none);
     in overlapped regions the word goes to the speaker whose turn covers more of the word;
  5. consecutive same-speaker words are regrouped into turns.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from align import Aligner
from asr import make_asr
from audio import SR, load_wav, read_rttm, split_long
from run_asr import detect_languages


def speech_windows(segs, dur, max_win=25.0, min_gap=0.3, x=None):
    """Union of speech, split at pauses >= min_gap, then packed greedily into windows <= max_win."""
    iv = sorted((max(0.0, s), min(dur, e)) for s, e, _ in segs if e > s)
    merged: list[list[float]] = []
    for s, e in iv:
        if merged and s - merged[-1][1] < min_gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    # long continuous regions are split at low-energy points
    regions = []
    for s, e in merged:
        regions.extend(split_long(x, s, e, max_len=max_win, min_len=max_win / 2) if x is not None and e - s > max_win
                       else [(s, e)])
    windows: list[list[float]] = []
    for s, e in regions:
        if windows and e - windows[-1][0] <= max_win and s - windows[-1][1] < 1.5:
            windows[-1][1] = e
        else:
            windows.append([s, e])
    pad = 0.15
    return [(max(0.0, s - pad), min(dur, e + pad)) for s, e in windows]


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--rttm-dir", required=True)
    ap.add_argument("--asr", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lid-cache", required=True)
    ap.add_argument("--sarvam-model", default="saaras:v4")
    ap.add_argument("--max-win", type=float, default=25.0)
    ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", default=None, help="file with clip ids to process")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th clip starting at i")
    a = ap.parse_args()
    audio_dir, rttm_dir, out = Path(a.audio_dir), Path(a.rttm_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    langs = detect_languages(audio_dir, Path(a.lid_cache))
    kw = {"model": a.sarvam_model} if a.asr.startswith("sarvam") else {}
    if a.asr.startswith("indicconformer") and "-" in a.asr:
        kw = {"decoding": a.asr.split("-")[1]}
    asr = make_asr(a.asr, **kw)
    aligner = Aligner()
    for i, p in enumerate([w for w in sorted(audio_dir.glob("*.wav")) if not a.only or w.stem in set(open(a.only).read().split())][: a.limit][int(a.shard.split("/")[0])::int(a.shard.split("/")[1])]):
        uri = p.stem
        dst = out / f"{uri}.json"
        if dst.exists() or not (rttm_dir / f"{uri}.rttm").exists():
            continue
        t0 = time.time()
        x = load_wav(p)
        dur = len(x) / SR
        segs = read_rttm(rttm_dir / f"{uri}.rttm")
        lang = langs[uri]["lang"]
        wins = speech_windows(segs, dur, a.max_win, x=x)
        texts = asr.transcribe([x[int(s * SR):int(e * SR)] for s, e in wins], lang)
        words, times = [], []
        for (s, e), txt in zip(wins, texts):
            ws = txt.split()
            if not ws:
                continue
            tt = aligner.align(x[int(s * SR):int(e * SR)], ws, lang, offset=s)
            words += ws
            times += tt
        spks = assign_speakers(times, segs)
        if not a.no_smooth:
            spks = smooth(spks, times)
        res = regroup(words, times, spks)
        json.dump({"lang": lang, "asr": asr.name, "pipeline": "v2-window-align", "segments": res,
                   "words": [[round(s, 3), round(e, 3), k, w] for w, (s, e), k in zip(words, times, spks)]},
                  open(dst, "w"), ensure_ascii=False, indent=0)
        print(f"[{i + 1}] {uri} {len(wins)} windows {len(words)} words {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
