## Step 0 — Data, splits, reference RTTMs
The reference CSV is used **only** to build scoring references (`data/rttm_oracle`, the oracle-segment analysis)
and the fixed dev/test split (by hash of the clip id; dev = 39 clips, used to choose the one post-processing
hyper-parameter).

```python
!mkdir -p data
import gdown
from pathlib import Path
gdown.download(id="1Ijs1IWypIY2GAjpNUKV2XNZY6o7dFvSm", output="data/youtube_segments.csv", quiet=True)
!python scripts/split.py data/youtube_segments.csv
!cd src && python make_ref_rttm.py ../data/youtube_segments.csv ../data/rttm_oracle
```

## Step 1 — Audio extraction
Each `[start_sec, end_sec]` window is pulled straight from the YouTube stream (yt-dlp resolves the audio URL,
ffmpeg seeks over HTTP and decodes only the window) → 16 kHz mono 16-bit WAV. Fallbacks: `--download-sections`,
then full download + trim. `GUVrL5ltiP4` is no longer available (99 clips, 12.26 h).

```python
if RUN_FULL:
    !cd src && python extract_audio.py --csv ../data/youtube_segments.csv --out {AUDIO} --workers 8 {"--limit "+str(LIMIT) if LIMIT else ""}
else:
    # outputs.zip = every RTTM, transcript JSON and LID file we produced (Drive link, or upload it to /content)
    import os, gdown
    if not os.path.exists("outputs.zip"):
        try:
            gdown.download(PRECOMPUTED_URL, "outputs.zip", quiet=False, fuzzy=True)
        except Exception as e:
            print("download failed:", e, "-> upload outputs.zip with the file browser on the left, then re-run")
    !unzip -q -o outputs.zip -d /content
    !ls {WORK}/rttm {WORK}/asr
```

## Step 2 — Baseline diarization (four open systems, no oracle speaker count)

| system | type | notes |
|---|---|---|
| pyannote 3.1 | powerset segmentation + WeSpeaker embeddings + agglomerative clustering | classic open baseline |
| pyannote community-1 | same family, VBx clustering, better embeddings | pyannote.audio 4.x |
| DiariZen (WavLM-large, s80-md-v2) | WavLM-Conformer EEND segmentation + VBx | own Python 3.10 env |
| Nemotron-3 Sortformer | end-to-end streaming Sortformer | own NeMo env |

```python
if RUN_FULL:
    for b in ["pyannote-3.1", "pyannote-community1"]:
        !cd src && python diarize.py --backend {b} --audio-dir {AUDIO} --out-dir {WORK}/rttm/{b} {"--limit "+str(LIMIT) if LIMIT else ""}
    # DiariZen and Nemotron need their own environments (torch 2.1 / NeMo main): built side by side with uv
    !bash src/run_extra_envs.sh {AUDIO} {WORK}/rttm
```

## Step 3 — Language ID
Baseline: clip-level **MMS-LID-256** (8 × 10 s windows, restricted to the 22 scheduled languages + English).
Improved: MMS proposes its top-3; **IndicConformer** decodes speech windows greedily over the *union* of all its
languages' token sets and every non-blank frame votes for the language owning its arg-max token; the candidate
with most votes wins, except that Urdu never overrides MMS (spoken Hindi/Urdu are acoustically one language).

```python
if RUN_FULL:
    !cd src && python run_lid.py {AUDIO} {WORK}/lid_mms.json
    !cd src && python lid_votes.py {AUDIO} {WORK}/lid_mms.json {WORK}/lid_votes.json
    import json
    v = json.load(open(f"{WORK}/lid_votes.json"))
    final = {k: {**x, "lang": x["mms"] if x["lang"] == "ur" and x["mms"] != "ur" else x["lang"]} for k, x in v.items()}
    json.dump(final, open(f"{WORK}/lid_final.json", "w"), indent=1)
    open("src/lid_changed.txt", "w").write("\n".join(k for k, x in final.items() if x["lang"] != x["mms"]))
!python scripts/lid_accuracy.py data/youtube_segments.csv {WORK}/lid_mms.json | tail -1
!python scripts/lid_accuracy.py data/youtube_segments.csv {WORK}/lid_final.json | tail -1
```

## Step 4 — ASR on diarized segments (baseline)
Every diarized speaker segment (same-speaker pieces < 0.5 s apart merged, > 29.5 s split at the quietest 100 ms)
is transcribed independently in the MMS-LID language. Overlapped regions are transcribed once per active
speaker. Systems: **IndicConformer-600M** (open, 22 languages, RNNT), **Whisper-large-v3** (generic multilingual),
**Sarvam Saaras v4** (API, 21-clip language-stratified subset because of API credit).

```python
BEST = "pyannote-community1"   # best single diarizer when the ASR runs were launched (Nemotron, 0.3 pp better, finished later)
if RUN_FULL:
    for asr in ["indicconformer-rnnt", "whisper"]:
        !cd src && python run_asr.py --audio-dir {AUDIO} --rttm-dir {WORK}/rttm/{BEST} --asr {asr} --out {WORK}/asr/{BEST}__{asr} --lid-cache {WORK}/lid_mms.json
    !cd src && python run_asr.py --audio-dir {AUDIO} --rttm-dir {WORK}/rttm/{BEST} --asr sarvam --only sarvam_subset.txt --out {WORK}/asr/{BEST}__sarvam --lid-cache {WORK}/lid_mms.json
    # oracle-segment analysis (reference turns as segments) - scoring aid only
    !cd src && python run_asr.py --audio-dir {AUDIO} --rttm-dir ../data/rttm_oracle --asr indicconformer-rnnt --out {WORK}/asr/oracle__indicconformer-rnnt --lid-cache {WORK}/lid_mms.json
```

## Step 5 — Improved pipeline
1. **DOVER-Lap** fusion of the diarizers (Hungarian label mapping, overlap-aware voting). The ASR speech windows
   come from the 3-system fusion (community-1 + Nemotron + pyannote 3.1); the final diarization adds DiariZen
   (4-system fusion), and words are re-attributed to it from their aligned times.
2. **Pause bridging**: gaps < 3 s between two segments of the same speaker are filled when nobody else speaks
   (the references keep intra-turn pauses inside a turn). The 3 s value was picked on the dev split.
3. **Window-level ASR**: speech is cut only at pauses into windows (speaker changes allowed inside): ≤ 25 s for
   Saaras, ≤ 10 s for IndicConformer, whose output collapses on longer inputs.
4. **Forced alignment** (uroman romanisation + MMS-300m CTC aligner) gives word timestamps in every script.
5. **Word-level speaker attribution**: each word takes the speaker with the largest temporal overlap, isolated
   single-word flips are smoothed, words are regrouped into turns — each word is attributed exactly once.
6. **Final LID** for the clips whose language changed (re-decoded); speaker attribution on the bridged diarization
   is recomputed from the stored word times (`reattribute.py`, no new ASR calls).

```python
if RUN_FULL:
    # 3-system fusion (drove the ASR windows; DiariZen finished later) and the final 4-system fusion
    !cd src && python combine.py {WORK}/rttm/doverlap {WORK}/rttm/pyannote-community1 {WORK}/rttm/nemotron {WORK}/rttm/pyannote-3.1
    !cd src && python combine.py {WORK}/rttm/doverlap4 {WORK}/rttm/nemotron {WORK}/rttm/pyannote-community1 {WORK}/rttm/diarizen {WORK}/rttm/pyannote-3.1
    for s in ["pyannote-community1", "nemotron", "diarizen", "pyannote-3.1", "doverlap", "doverlap4"]:
        !cd src && python postproc.py {WORK}/rttm/{s} {WORK}/rttm/{s}+bridge --gap 3
    # ablation: 25 s windows + alignment on the baseline diarization (shows the IndicConformer long-input collapse)
    !cd src && python pipeline_v2.py --audio-dir {AUDIO} --rttm-dir {WORK}/rttm/{BEST} --asr indicconformer-rnnt --out {WORK}/asr/{BEST}__v2__indicconformer-rnnt --lid-cache {WORK}/lid_mms.json
    # fusion only (segment ASR on the fused diarization), Saaras subset
    !cd src && python run_asr.py --audio-dir {AUDIO} --rttm-dir {WORK}/rttm/doverlap --asr indicconformer-rnnt --only sarvam_subset.txt --out {WORK}/asr/doverlap__indicconformer-rnnt --lid-cache {WORK}/lid_mms.json
    # window length per ASR: IndicConformer silently drops words on inputs > ~10 s (measured by comparing its
    # window output with its own segment output - no reference involved), Saaras is fine with 25 s
    for asr, only, win in [("indicconformer-rnnt", "", 10), ("sarvam", "--only sarvam_subset.txt", 25)]:
        !cd src && python pipeline_v2.py --audio-dir {AUDIO} --rttm-dir {WORK}/rttm/doverlap --asr {asr} {only} --max-win {win} --out {WORK}/asr/doverlap__v2__{asr} --lid-cache {WORK}/lid_mms.json
        !cd src && python pipeline_v2.py --audio-dir {AUDIO} --rttm-dir {WORK}/rttm/doverlap --asr {asr} --only lid_changed.txt --max-win {win} --out {WORK}/asr/doverlap__v2lid__{asr} --lid-cache {WORK}/lid_final.json
    # segment-level ASR on the fused diarization with the final LID (the alternative improved IndicConformer system)
    !cd src && python run_asr.py --audio-dir {AUDIO} --rttm-dir {WORK}/rttm/doverlap --asr indicconformer-rnnt --out {WORK}/asr/doverlap__segL__indicconformer-rnnt --lid-cache {WORK}/lid_final.json
```

## Step 6 — Evaluation and tables
DER / JER (collar 0, overlap scored, Hungarian speaker mapping; cross-checked against `pyannote.metrics`),
speaker-count accuracy, cpWER, cpCER, WDER and WER over the full clip window, corpus-level (summed errors /
summed reference). `final_results.py` derives the improved runs (LID overlay + re-attribution to the bridged
diarization), scores every system once on all clips and derives the dev split, the held-out test split and the Saaras subset from the same per-clip scores (Saaras-only systems are scored on the subset).

```python
!python scripts/final_results.py 2>&1 | grep -v "^+"
from IPython.display import Markdown, display
for tag in ["all", "dev", "test", "subset"]:
    print(f"\n===== {tag} =====")
    for f in sorted(Path(f"{WORK}/final/{tag}").glob("summary_table*.md")):
        display(Markdown(f.read_text()))
```

```python
# per-video baseline vs improved (every clip, every metric) and per-language breakdown
import pandas as pd
for f in sorted(Path(f"{WORK}/final/all").glob("per_video_*.csv")):
    print(f.name); display(pd.read_csv(f).head(20))
display(pd.read_csv(sorted(Path(f"{WORK}/final/all").glob("by_language*.csv"))[0]))
```
