"""Baseline speaker-attributed ASR: transcribe every diarized speaker segment independently.

For each clip:
  1. read the diarizer's RTTM, merge same-speaker segments separated by < 0.5 s;
  2. split segments longer than 29.5 s at the quietest 100 ms frame (Whisper / Sarvam REST limit);
  3. transcribe each piece with the chosen ASR backend in the clip's detected language;
  4. write [{start, end, speaker, text}] JSON.
Overlap handling in this baseline: overlapped regions belong to every active speaker's segment, so they
are transcribed once per speaker (the standard "ASR on diarized segments" recipe).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from audio import SR, load_wav, merge_same_speaker, read_rttm, split_long
from asr import make_asr


def detect_languages(audio_dir: Path, cache: Path) -> dict:
    if cache.exists():
        return json.load(open(cache))
    from lid import MMSLid
    lid = MMSLid()
    res = {}
    for p in sorted(audio_dir.glob("*.wav")):
        code, top = lid(load_wav(p))
        res[p.stem] = {"lang": code, "top": top}
        print("lid", p.stem, code, flush=True)
    del lid
    json.dump(res, open(cache, "w"), indent=1, ensure_ascii=False)
    return res


def speaker_pieces(x, segs, max_gap=0.5, min_dur=0.2):
    pieces = []
    for s, e, spk in merge_same_speaker(segs, max_gap=max_gap):
        e = min(e, len(x) / SR)
        if e - s < min_dur:
            continue
        for a, b in split_long(x, s, e):
            pieces.append((a, b, spk))
    return pieces


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--rttm-dir", required=True)
    ap.add_argument("--asr", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lid-cache", required=True)
    ap.add_argument("--sarvam-key-file", default=None)
    ap.add_argument("--sarvam-model", default="saaras:v4")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", default=None, help="file with clip ids to process")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th clip starting at i")
    a = ap.parse_args()
    audio_dir, rttm_dir, out = Path(a.audio_dir), Path(a.rttm_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    langs = detect_languages(audio_dir, Path(a.lid_cache))
    kw = {}
    if a.asr.startswith("sarvam"):
        kw = {"key_path": a.sarvam_key_file, "model": a.sarvam_model}
    if a.asr.startswith("indicconformer") and "-" in a.asr:
        kw = {"decoding": a.asr.split("-")[1]}
    asr = make_asr(a.asr, **kw)
    wavs = [w for w in sorted(audio_dir.glob("*.wav")) if not a.only or w.stem in set(open(a.only).read().split())][: a.limit][int(a.shard.split("/")[0])::int(a.shard.split("/")[1])]
    for i, p in enumerate(wavs):
        uri = p.stem
        dst = out / f"{uri}.json"
        if dst.exists() or not (rttm_dir / f"{uri}.rttm").exists():
            continue
        x = load_wav(p)
        pieces = speaker_pieces(x, read_rttm(rttm_dir / f"{uri}.rttm"))
        t0 = time.time()
        texts = asr.transcribe([x[int(s * SR):int(e * SR)] for s, e, _ in pieces], langs[uri]["lang"])
        segs = [{"start": round(s, 3), "end": round(e, 3), "speaker": spk, "text": t}
                for (s, e, spk), t in zip(pieces, texts)]
        json.dump({"lang": langs[uri]["lang"], "asr": asr.name, "segments": segs}, open(dst, "w"),
                  ensure_ascii=False, indent=0)
        print(f"[{i + 1}/{len(wavs)}] {uri} {len(pieces)} segs {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
