"""Score diarization (RTTM) and speaker-attributed transcripts (JSON) against the CSV references.

Usage:
  python evaluate.py --csv youtube_segments.csv --diar NAME=RTTM_DIR [...] \
                     --asr NAME=RTTM_DIR,JSON_DIR [...] --out results/
Writes per-clip CSVs and a summary table (corpus-level: summed errors / summed totals).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from audio import read_rttm
from data import load_clips
from metrics import Agg, cpwer, diarization_scores, segments_to_words, wer_and_wder
from textnorm import LoanwordLexicon, hyp_norm, ref_native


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


def score_diar(clips, rttm_dir: Path, name: str) -> tuple[pd.DataFrame, dict]:
    agg, rows = Agg(), []
    for c in clips:
        f = rttm_dir / f"{c.clip_id}.rttm"
        hyp = read_rttm(f) if f.exists() else []
        ref = [(s, e, spk) for s, e, spk, _ in reference(c)]
        d = diarization_scores(ref, hyp, uem_end=c.duration)
        agg.add_diar(d)
        rows.append({"system": name, "clip_id": c.clip_id, "script": c.script, "dur": c.duration, **d})
    return pd.DataFrame(rows), agg.summary()


def score_asr(clips, rttm_dir: Path, json_dir: Path, name: str, lex: LoanwordLexicon | None):
    agg, rows = Agg(), []
    for c in clips:
        ref = reference(c)
        f = rttm_dir / f"{c.clip_id}.rttm"
        hyp_diar = read_rttm(f) if f.exists() else []
        d = diarization_scores([(s, e, spk) for s, e, spk, _ in ref], hyp_diar, uem_end=c.duration)
        agg.add_diar(d)
        jf = json_dir / f"{c.clip_id}.json"
        hyp = json.load(open(jf, encoding="utf-8")) if jf.exists() else {"segments": []}
        rw = segments_to_words([(s, e, spk, ref_native(t)) for s, e, spk, t in ref])
        if hyp.get("words"):  # exact word times available (aligned pipeline)
            hw = segments_to_words([(s, e, k, hyp_norm(w, c.script, lex)) for s, e, k, w in hyp["words"]])
        else:
            hw = segments_to_words([(h["start"], h["end"], h["speaker"], hyp_norm(h["text"], c.script, lex))
                                    for h in hyp["segments"]])
        cp = cpwer(rw, hw)
        ww = wer_and_wder(rw, hw)
        agg.add_asr(cp, ww)
        cp.pop("mapping")
        rows.append({"system": name, "clip_id": c.clip_id, "script": c.script, "dur": c.duration,
                     "der": d["der"], "jer": d["jer"], "total": d["total"], "n_ref_spk": d["n_ref_spk"], "n_hyp_spk": d["n_hyp_spk"],
                     **cp, **ww})
    return pd.DataFrame(rows), agg.summary()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--diar", nargs="*", default=[], help="NAME=RTTM_DIR")
    ap.add_argument("--asr", nargs="*", default=[], help="NAME=RTTM_DIR,JSON_DIR")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = load_clips(a.csv)
    lex = build_lexicon(clips)
    summ = []
    for spec in a.diar:
        name, d = spec.split("=", 1)
        df, s = score_diar(clips, Path(d), name)
        df.to_csv(out / f"diar_{name}.csv", index=False)
        summ.append({"system": name, "kind": "diar", **s})
        print(name, {k: round(v, 4) for k, v in s.items()}, flush=True)
    for spec in a.asr:
        name, dirs = spec.split("=", 1)
        rd, jd = dirs.split(",")
        for view, lx in (("norm", lex), ("raw", None)):
            df, s = score_asr(clips, Path(rd), Path(jd), name, lx)
            df.to_csv(out / f"asr_{name}_{view}.csv", index=False)
            summ.append({"system": name, "kind": f"asr-{view}", **s})
            print(name, view, {k: round(v, 4) for k, v in s.items()}, flush=True)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
