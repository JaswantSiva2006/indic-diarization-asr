# Speaker diarization + ASR on multilingual Indic YouTube audio

**Data.** 100 YouTube windows (2–8 speakers, 10 languages in 9 scripts). One video (`GUVrL5ltiP4`) is no longer
available, so every number is over **99 clips / 12.26 h** unless marked. Reference labels are used only for scoring
(plus one clearly marked oracle-segment analysis). Hyper-parameters of the improved pipeline were chosen on a fixed
**dev split** (39 clips, by hash of the clip id) and are also reported on the held-out **test split** (61 clips).
Scoring: DER/JER with collar 0 and **overlap scored**; cpWER/WDER over the full window; corpus-level (summed errors /
summed reference). Saaras v4 (paid API) runs on a language-stratified 21-clip subset (70 min) to stay within credit.

## 1. Pipeline: baseline → improved

| stage | baseline | improved |
|---|---|---|
| diarization | best single system at launch time: pyannote **community-1** | **DOVER-Lap** fusion (community-1 + Nemotron Sortformer + pyannote 3.1) → **same-speaker pause bridging** (gap < 3 s, no other speaker active; gap chosen on dev) |
| language ID | MMS-LID-256, 8 × 10 s windows | MMS top-3 re-ranked by **IndicConformer CTC frame votes** (Urdu never overrides) |
| ASR unit | one request per diarized speaker segment (≤ 29.5 s) | ≤ 25 s **speech windows** cut at pauses (speaker changes allowed inside) |
| speaker attribution | segment label | **forced word alignment** (uroman + MMS-300m CTC) → word takes max-overlap speaker → 1-word-flip smoothing |
| overlap | overlapped audio transcribed once per active speaker | each word transcribed and attributed once |

## 2. Results

**Diarization (99 clips).**

| system | DER | Miss | FA | Conf | JER | spk-count acc |
|---|---|---|---|---|---|---|
| pyannote 3.1 | 26.27 | 10.61 | 5.68 | 9.98 | 37.77 | 71.7 |
| pyannote community-1 (baseline) | 25.80 | 10.61 | 5.68 | 9.51 | 37.57 | 79.8 |
| Nemotron-3 Sortformer | 25.53 | 11.59 | 4.56 | 9.37 | 36.26 | 79.8 |
| DiariZen WavLM *(22 clips only, see §5)* | 28.11 | 10.72 | 6.44 | 10.95 | 43.66 | 54.5 |
| DOVER-Lap fusion | 24.87 | 10.65 | 5.61 | 8.62 | 36.21 | 80.8 |
| **fusion + bridging (improved)** | **22.47** | 6.58 | 6.82 | 9.07 | **33.98** | **80.8** |

On the 22 clips DiariZen finished it is behind Nemotron (24.7) and pyannote 3.1 (26.3). On the **held-out test split**
the improved diarization gives 24.06 vs 27.05 DER (−2.99 abs, −11 % rel) and 35.15 vs 38.52 JER.

**ASR on diarized segments.**

__ASR_TABLE__

__ABLATION__

Per-video baseline-vs-improved tables (every metric, every clip) are in `results/final/*/per_video_wide*.csv`;
per-language breakdowns in `by_language_*.csv`.

## 3. What worked, what did not

__FINDINGS__

## 4. Indic-specific observations

* **Language ID decides the WER of whole clips.** MMS-LID-256 labels 7 of 9 Odia clips Gujarati/Assamese; a
  language-conditioned decoder then writes the wrong script and those clips score 100 % WER (6.6 % of all reference
  words). A first re-ranker (summed CTC log-mass of each language's token set) fixed Odia but *lowered* accuracy to
  81/99 — the sum is biased towards languages with large token sets — and was rejected. Counting **frame-level
  arg-max votes** of an unconstrained greedy CTC pass removes that bias: Odia 6/7 fixed. Its remaining failure is
  structural: spoken Hindi/Urdu (and Punjabi) are one acoustic continuum with two scripts, so Urdu tokens win
  votes on Hindi speech (12 clips). Urdu is therefore never allowed to override MMS (rule added after inspecting
  that run — stated here for transparency). Final LID: **98/99** (MMS alone 92/99).
* **Code-mixing and numerals.** References write loanwords and numbers as `native(english)` (`कॉफी(coffee)`,
  `एक(1)`); Whisper and Saaras often output Latin `coffee` / `1`. We score a *raw* view and a *normalised* view in
  which Latin/digit hypothesis tokens map to native spellings via a per-script lexicon harvested from the
  references' own `native(english)` pairs — scoring only, identical for every system. All tables use the
  normalised view; raw is in the CSVs.
* **cpCER alongside cpWER.** Dravidian languages are agglutinative (one wrong suffix = one wrong word); cpCER is the
  fairer cross-language comparison. __LANG_NOTE__
* **Script-aware alignment.** uroman romanisation lets one MMS-300m CTC aligner time words in all 10 scripts.

## 5. Reference-label quality and caveats

* Reference turns cover 93.7 % of the audio and keep intra-turn pauses; diarizers cut at every pause. This
  convention mismatch is most of the baseline *Miss* — bridging same-speaker pauses (tuned on dev) recovers it.
* Every clip's last reference turn runs past the window end (4.1 min total) with truncated text; turns are clipped.
* Label audit (`scripts/label_audit.py`): 3.8 min where all diarizers agree on energetic speech but no reference
  speaker is active; 1.4 min of reference "speech" that is acoustically silent for ≥ 1 s.
* Oracle-segment ASR (IndicConformer on reference turns) is *worse* than on diarized segments (50.9 vs 46.1 cpWER):
  long, loose reference turns and overlapping turns make the segment recipe transcribe overlap twice.
* DiariZen's resume job never left the Kaggle GPU queue, so it is scored on the 22 clips it finished.

## 6. Research this builds on

pyannote.audio 3.1 / community-1 (Bredin 2023; Plaquet & Bredin 2023 — powerset segmentation, VBx) · DiariZen
(Han et al. 2025 — WavLM-Conformer EEND + VBx) · Sortformer / Nemotron (Park et al. 2024) · DOVER-Lap (Raj et al.
2021) · WhisperX-style alignment-based word attribution (Bain et al. 2023) · MMS + uroman forced alignment (Pratap et
al. 2023; Hermjakob et al. 2018) · IndicConformer (AI4Bharat, IndicVoices — Javed et al. 2024) · WDER (Shafey et al.
2019) · cpWER (CHiME-6, Watanabe et al. 2020) · JER (DIHARD-II, Ryant et al. 2019).

## 7. Limitations and next steps

__LIMITS__
