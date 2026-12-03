## Step 1 — Audio extraction
Each `[start_sec, end_sec]` window is pulled straight from the YouTube stream (yt-dlp resolves the
audio URL, ffmpeg seeks over HTTP and decodes only the window) and stored as 16 kHz mono 16-bit WAV.
Fallbacks: `--download-sections`, then full download + trim.

```python
!mkdir -p data
import gdown
gdown.download(id="1Ijs1IWypIY2GAjpNUKV2XNZY6o7dFvSm", output="data/youtube_segments.csv", quiet=True)
if RUN_FULL:
    !python src/extract_audio.py --csv data/youtube_segments.csv --out {WORK}/audio --workers 8
```

## Step 2 — Baseline diarization
Four open systems, each run with its default/recommended configuration and **no oracle speaker count**:

| system | type | notes |
|---|---|---|
| pyannote 3.1 | segmentation (powerset) + WeSpeaker embeddings + agglomerative clustering | classic open baseline |
| pyannote community-1 | same family, VBx clustering, better embeddings | pyannote.audio 4.x |
| DiariZen (WavLM-large, s80-md-v2) | WavLM-Conformer EEND segmentation + VBx clustering | own Python 3.10 env |
| Nemotron-3-Diarization | end-to-end streaming Sortformer (≤ 8 speakers) | own NeMo env |

```python
import os
os.environ["AUDIO"] = f"{WORK}/audio"
if RUN_FULL:
    for b in ["pyannote-3.1", "pyannote-community1"]:
        !cd src && python diarize.py --backend {b} --audio-dir {WORK}/audio --out-dir {WORK}/rttm/{b} {"--limit "+str(LIMIT) if LIMIT else ""}
    # DiariZen and Nemotron need their own environments (torch 2.1 / NeMo): see run_extra_envs.sh
    !bash src/run_extra_envs.sh {WORK}/audio {WORK}/rttm
else:
    # outputs.zip = every RTTM, transcript JSON and lid.json we produced (Drive link or a manual upload)
    import os, gdown
    if not os.path.exists("outputs.zip"):
        try:
            gdown.download(PRECOMPUTED_URL, "outputs.zip", quiet=False, fuzzy=True)
        except Exception as e:
            print("download failed:", e, "-> upload outputs.zip with the file browser on the left, then re-run")
    !unzip -q -o outputs.zip -d {WORK}
    !ls {WORK} {WORK}/rttm {WORK}/asr
```

## Step 3 — ASR on diarized segments (baseline)
Every diarized speaker segment (same-speaker pieces < 0.5 s apart merged, > 29.5 s split at the quietest
100 ms) is transcribed independently. Overlapped regions are transcribed once per active speaker.
Language comes from clip-level MMS-LID (the pipeline never sees the reference).

```python
!python src/make_ref_rttm.py data/youtube_segments.csv {WORK}/rttm/oracle   # scoring / oracle analysis only
if RUN_FULL:
    BEST = "pyannote-community1"   # best single system when the ASR runs were launched (Nemotron finished later, 0.3 pp DER better)
    !cd src && python run_lid.py {WORK}/audio {WORK}/lid.json   # clip-level MMS-LID-256
    for asr in ["indicconformer-rnnt", "whisper"]:
        !cd src && python run_asr.py --audio-dir {WORK}/audio --rttm-dir {WORK}/rttm/{BEST} --asr {asr} --out {WORK}/asr/{BEST}__{asr} --lid-cache {WORK}/lid.json
    # Sarvam Saaras v4 (paid API) on the language-stratified 21-clip subset
    !cd src && python run_asr.py --audio-dir {WORK}/audio --rttm-dir {WORK}/rttm/{BEST} --asr sarvam --only sarvam_subset.txt --out {WORK}/asr/{BEST}__sarvam --lid-cache {WORK}/lid.json
```

## Step 4 — Improved pipeline
1. **DOVER-Lap** fusion of the diarizers (overlap-aware voting after Hungarian label mapping).
2. **Window-level ASR**: speech is cut only at pauses into ≤ 25 s windows (speaker changes allowed inside).
3. **Forced alignment** (uroman romanisation + MMS-300m CTC aligner) gives word timestamps for every script.
4. **Word-level speaker attribution**: each word takes the speaker with the largest temporal overlap,
   isolated single-word flips are smoothed, words are regrouped into turns.

```python
if RUN_FULL:
    !cd src && python combine.py {WORK}/rttm/doverlap {WORK}/rttm/pyannote-community1 {WORK}/rttm/nemotron {WORK}/rttm/pyannote-3.1
    for R in ["pyannote-community1", "doverlap"]:
        !cd src && python pipeline_v2.py --audio-dir {WORK}/audio --rttm-dir {WORK}/rttm/{R} --asr indicconformer-rnnt --out {WORK}/asr/{R}__v2__indicconformer-rnnt --lid-cache {WORK}/lid.json
    !cd src && python pipeline_v2.py --audio-dir {WORK}/audio --rttm-dir {WORK}/rttm/__V2RTTM__ --asr sarvam --only sarvam_subset.txt --out {WORK}/asr/__V2RTTM____v2__sarvam --lid-cache {WORK}/lid.json
```

## Evaluation
DER / JER with `pyannote.metrics` (collar 0, overlap scored), speaker-count accuracy, cpWER, WDER, WER
and cpCER, all computed over the full clip window. Scores are corpus-level (summed errors / summed
reference), with per-video tables.

```python
!cd src && python evaluate.py --csv ../data/youtube_segments.csv --out {WORK}/results \
   --diar $(ls -d {WORK}/rttm/*/ | xargs -n1 basename | sed "s|.*|&={WORK}/rttm/&|") \
   --asr $(for d in {WORK}/asr/*/; do n=$(basename $d); r=${n%%__*}; r=${r#v2__}; echo "$n={WORK}/rttm/$r,$d"; done)
!cd src && python report.py {WORK}/results
import pandas as pd
pd.read_csv(f"{WORK}/results/summary.csv")
```
