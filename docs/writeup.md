# Speaker diarization + ASR on multilingual Indic YouTube audio

**Data.** 100 YouTube windows (12.3 h, 2–8 speakers, 9 scripts / 10 languages: Hindi, Marathi, Gujarati, Telugu,
Tamil, Kannada, Odia, Bengali, Punjabi, Malayalam). One video (`GUVrL5ltiP4`) is no longer available, so all
numbers are over 99 clips (12.26 h). Reference labels are used only for scoring and for clearly marked
oracle analyses.

## 1. Pipeline

| stage | baseline | improved |
|---|---|---|
| audio | yt-dlp stream URL → ffmpeg HTTP seek → 16 kHz mono WAV | same |
| diarization | best single system (of pyannote 3.1, pyannote community-1, DiariZen-WavLM, Nemotron-3 Sortformer) | __FUSION__ |
| language ID | MMS-LID-256, clip level | same (CTC re-ranking tried and rejected, §3) |
| ASR unit | one request per diarized speaker segment | ≤ 25 s *speech windows* cut at pauses (speaker changes allowed inside) |
| speaker attribution | segment label | forced word alignment (uroman + MMS-300m CTC) → each word takes the max-overlap speaker → single-word-flip smoothing |
| overlap | overlapped region transcribed once per active speaker | each word attributed once (no duplicated words) |

__RESULTS_TABLE__

## 2. What worked, what did not

__FINDINGS__

## 3. Indic-specific observations

* **Language ID is the silent killer for Odia.** MMS-LID-256 labels 7 of 9 Odia clips as Gujarati/Assamese. A
  language-conditioned ASR then decodes in the wrong script and the clip scores ~100 % WER regardless of
  diarization. Re-ranking MMS's top-3 by the IndicConformer CTC posterior mass of each language's token set
  (one softmax over the union vocabulary) fixes 6 of the 7 Odia errors but breaks 12 correct clips
  (Gujarati → Hindi/Marathi, Marathi → Kannada, Punjabi → Urdu): the summed log-mass is biased towards languages
  with large, frequent token sets, so overall accuracy falls from 92/99 to 81/99. Any margin threshold that
  repairs this would be tuned on the reference labels, so the pipeline keeps plain MMS-LID and this is reported
  as a negative result. The Odia failure stays the largest single source of ASR error.
* **Code-mixing and numerals.** References write English loanwords and numbers as `native(english)`
  (`कॉफी(coffee)`, `एक(1)`). Systems emit either form (Whisper and Saaras often output Latin `coffee` / `1`).
  Plain WER punishes a correct transcription; we report a *raw* view (native script only) and a *normalised*
  view where Latin/digit hypothesis tokens are mapped to native spellings with a per-script lexicon harvested
  from the references' own `native(english)` pairs (250–1,833 entries per script) — scoring only, applied
  identically to every system.
* **cpCER alongside cpWER.** Agglutinative Dravidian languages (Tamil, Telugu, Kannada, Malayalam) have long words,
  so one wrong suffix costs a whole word; character-level cpCER is the fairer comparison across languages.
* __INDIC_MORE__

## 4. Reference-label quality

* Every clip's last reference turn runs past the window end (4.1 min in total) with its text truncated
  mid-sentence; turns are clipped to the window and these words cannot be fully matched by any system.
* Audit (no listening needed, `scripts/label_audit.py`): frames where the diarizers agree on speech and the
  signal is energetic but no reference speaker is active total 3.8 min; reference "speech" that is acoustically
  silent for ≥ 1 s runs totals 1.4 min. Reference turns cover 93.7 % of the audio and pauses inside a turn are
  not cut out, so part of every system's "miss" is the reference's loose turn boundaries.
* __LABEL_MORE__

## 5. Research this builds on

pyannote.audio 3.1 / community-1 (Bredin 2023, Plaquet & Bredin 2023 – powerset segmentation, VBx) ·
DiariZen (Han et al. 2025 – WavLM-Conformer EEND + VBx) · Sortformer / Nemotron (Park et al. 2024) ·
DOVER-Lap (Raj et al. 2021) · WhisperX-style alignment-based word attribution (Bain et al. 2023) ·
MMS + uroman forced alignment (Pratap et al. 2023) · IndicConformer (AI4Bharat, IndicVoices) ·
WDER (Shafey et al. 2019) · cpWER (CHiME-6, Watanabe et al. 2020) · JER (DIHARD-II, Ryant et al. 2019).

## 6. Limitations and next steps

__LIMITS__
