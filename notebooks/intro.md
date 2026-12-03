# Speaker Diarization + ASR on multilingual Indic YouTube audio

End-to-end, reproducible pipeline for the diarization benchmarking & enhancement task:

1. **Extraction** – 100 YouTube windows → 16 kHz mono WAV (99 available; `GUVrL5ltiP4` is no longer on YouTube).
2. **Baseline diarization** – pyannote 3.1, pyannote community-1, DiariZen (WavLM-Conformer), NVIDIA Nemotron-3 Sortformer.
   DER / JER (collar 0, **overlap scored**), speaker-count accuracy.
3. **ASR on diarized segments** – IndicConformer-600M (open, 22 Indic languages), Whisper-large-v3 (generic multilingual),
   Sarvam Saaras v4 (API; language-stratified subset because of API credit). cpWER, WDER (+ WER, cpCER).
4. **Improved pipeline** – diarization fusion + window-level ASR + forced alignment + word-level speaker attribution
   (a two-stage language-ID re-ranker was also tried and rejected — see the writeup). Same metrics, per model and per video.

The reference labels are used **only** for scoring (and for an explicitly labelled oracle-segmentation analysis).

__RESULTS__
