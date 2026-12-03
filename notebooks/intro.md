# Speaker Diarization + ASR on multilingual Indic YouTube audio

End-to-end, reproducible pipeline for the diarization benchmarking & enhancement task:

1. **Extraction** – 100 YouTube windows → 16 kHz mono WAV (99 available; `GUVrL5ltiP4` is no longer on YouTube).
2. **Baseline diarization** – pyannote 3.1, pyannote community-1, DiariZen (WavLM-Conformer), NVIDIA Nemotron-3 Sortformer.
   DER / JER (collar 0, **overlap scored**), speaker-count accuracy.
3. **ASR on diarized segments** – IndicConformer-600M (open, 22 Indic languages), Whisper-large-v3 (generic multilingual),
   Sarvam Saaras v4 (API; language-stratified subset because of API credit). cpWER, WDER (+ WER, cpCER).
4. **Improved pipeline** – 4-system DOVER-Lap fusion + same-speaker pause bridging, LID re-ranking with IndicConformer
   frame votes, window-level ASR + forced alignment + word-level speaker attribution. Same metrics, per model and per video.

The reference labels are used **only** for scoring (and for an explicitly labelled oracle-segmentation analysis).

### Headline results (corpus level, normalised view)

| | clips | baseline | improved | Δ |
|---|---|---|---|---|
| DER (diarization) | 99 | 25.80 | 21.37 | −4.43 |
| DER, held-out test split | 61 | 27.05 | 22.88 | −4.17 |
| cpWER, IndicConformer (A) | 99 | 46.13 | 41.76 | −4.37 |
| cpWER, IndicConformer (A), test split | 61 | 45.75 | 41.28 | −4.47 |
| WDER, IndicConformer (B) | 99 | 9.98 | 5.15 | −4.83 |
| cpWER, Saaras v4 | 21 | 30.21 | 25.20 | −5.01 |
| WDER, Saaras v4 | 21 | 6.84 | 4.45 | −2.39 |

Set `RUN_FULL = True` to recompute everything from audio (GPU + HF token + Sarvam key), or keep it `False` to rebuild
every table from the produced outputs (`outputs.zip`) on CPU in a few minutes.
