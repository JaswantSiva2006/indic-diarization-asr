"""Score diarization (RTTM) and speaker-attributed transcripts (JSON) against the CSV references.

Usage:
  python evaluate.py --csv youtube_segments.csv --diar NAME=RTTM_DIR [...] \
                     --asr NAME=RTTM_DIR,JSON_DIR [...] --out results/ [--only clip_list.txt]
Writes per-clip CSVs (diar_NAME.csv, asr_NAME_{norm,raw}.csv) and summary.csv
(corpus-level: summed errors / summed totals; JER = mean over clips).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

from audio import read_rttm
from data import load_clips
from metrics import Agg, cpwer, diarization_scores, segments_to_words, wer_and_wder
from textnorm import LoanwordLexicon, hyp_norm, ref_native

# YouTube reports "This video is unavailable" (removed/private) -> no audio can be obtained.
UNAVAILABLE = {"GUVrL5ltiP4"}


def reference(clip):
    """Reference turns clipped to the audio window (labels sometimes run past end_sec)."""
    dur = clip.duration
    turns = [(t.start, min(t.end, dur), t.speaker, t.text) for t in clip.turns if t.start < dur]
    return [(s, e, spk, txt) for s, e, spk, txt in turns if e > s]


def build_lexicon(clips) -> LoanwordLexicon:
    by_script = defaultdict(list)
    for c in clips:
        by_script[c.script].extend(t.text for t in c.turns)
    return LoanwordLexicon.from_references(by_script)


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def score_diar(clips, rttm_dir: Path, name: str, backend: str = "frames"):
    agg, rows = Agg(), []
    for c in clips:
        f = rttm_dir / f"{c.clip_id}.rttm"
        hyp = read_rttm(f) if f.exists() else []
        ref = [(s, e, spk) for s, e, spk, _ in reference(c)]
        d = diarization_scores(ref, hyp, uem_end=c.duration, backend=backend)
        agg.add_diar(d)
        rows.append({"system": name, "clip_id": c.clip_id, "script": c.script, "dur": round(c.duration, 2),
                     **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}})
    return rows, agg.summary()


def _score_asr_clip(job):
    """Score one clip (top-level so it can run in a worker process)."""
    c, rttm_dir, json_dir, name, lex = job
    jf = json_dir / f"{c.clip_id}.json"
    if not jf.exists():
        return None
    ref = reference(c)
    f = rttm_dir / f"{c.clip_id}.rttm"
    hyp_diar = read_rttm(f) if f.exists() else []
    d = diarization_scores([(s, e, spk) for s, e, spk, _ in ref], hyp_diar, uem_end=c.duration)
    hyp = json.load(open(jf, encoding="utf-8"))
    rw = segments_to_words([(s, e, spk, ref_native(t)) for s, e, spk, t in ref])
    if hyp.get("words"):  # exact word times available (aligned pipeline)
        hw = segments_to_words([(s, e, k, hyp_norm(w, c.script, lex)) for s, e, k, w in hyp["words"]])
    else:
        hw = segments_to_words([(h["start"], h["end"], h["speaker"], hyp_norm(h["text"], c.script, lex))
                                for h in hyp["segments"]])
    cp = cpwer(rw, hw)
    ww = wer_and_wder(rw, hw)
    row = {"system": name, "clip_id": c.clip_id, "script": c.script, "lang": hyp.get("lang"),
           "dur": round(c.duration, 2), "der": round(d["der"], 5), "jer": round(d["jer"], 5),
           "total": round(d["total"], 3), "n_ref_spk": d["n_ref_spk"], "n_hyp_spk": d["n_hyp_spk"],
           **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in {**cp, **ww}.items() if k != "mapping"}}
    return d, cp, ww, row


def score_asr(clips, rttm_dir: Path, json_dir: Path, name: str, lex: LoanwordLexicon | None, workers: int = 1):
    jobs = [(c, rttm_dir, json_dir, name, lex) for c in clips]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_score_asr_clip, jobs, chunksize=1))
    else:
        results = [_score_asr_clip(j) for j in jobs]
    agg, rows = Agg(), []
    for r in results:  # clip order preserved -> identical aggregates to the sequential loop
        if r is None:
            continue
        d, cp, ww, row = r
        agg.add_diar(d)
        agg.add_asr(cp, ww)
        rows.append(row)
    return rows, agg.summary()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--diar", nargs="*", default=[], help="NAME=RTTM_DIR")
    ap.add_argument("--asr", nargs="*", default=[], help="NAME=RTTM_DIR,JSON_DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="restrict scoring to the clip ids listed in this file")
    ap.add_argument("--backend", default="frames", choices=["frames", "pyannote"])
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="parallel clip scoring")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = load_clips(a.csv)
    lex = build_lexicon(clips)  # lexicon from all references (scoring only)
    clips = [c for c in clips if c.video_id not in UNAVAILABLE]
    tag = ""
    if a.only:
        keep = set(open(a.only).read().split())
        clips = [c for c in clips if c.clip_id in keep]
        tag = "_" + Path(a.only).stem
    summ = []
    for spec in a.diar:
        name, d = spec.split("=", 1)
        rows, s = score_diar(clips, Path(d), name, a.backend)
        write_csv(rows, out / f"diar_{name}{tag}.csv")
        summ.append({"system": name, "kind": "diar", "clips": len(rows), **s})
        print(f"{name:40s} " + " ".join(f"{k}={v:.4f}" for k, v in s.items()), flush=True)
    for spec in a.asr:
        name, dirs = spec.split("=", 1)
        rd, jd = dirs.split(",")
        for view, lx in (("norm", lex), ("raw", None)):
            rows, s = score_asr(clips, Path(rd), Path(jd), name, lx, a.workers)
            write_csv(rows, out / f"asr_{name}_{view}{tag}.csv")
            summ.append({"system": name, "kind": f"asr-{view}", "clips": len(rows), **s})
            print(f"{name:40s} {view:4s} n={len(rows)} " + " ".join(f"{k}={v:.4f}" for k, v in s.items()),
                  flush=True)
    keys = sorted({k for r in summ for k in r}, key=lambda k: (k not in ("system", "kind", "clips"), k))
    for r in summ:
        for k in keys:
            r.setdefault(k, "")
    write_csv([{k: r[k] for k in keys} for r in summ], out / f"summary{tag}.csv")


if __name__ == "__main__":
    main()
