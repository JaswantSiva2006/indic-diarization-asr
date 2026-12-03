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
| diarization | best single system at launch time: pyannote **community-1** | **DOVER-Lap** fusion of 4 systems (Nemotron, community-1, DiariZen, pyannote 3.1) → **same-speaker pause bridging** (gap < 3 s, no other speaker active; gap chosen on dev) |
| language ID | MMS-LID-256, 8 × 10 s windows | MMS top-3 re-ranked by **IndicConformer CTC frame votes** (Urdu never overrides) |
| ASR unit | one request per diarized speaker segment (≤ 29.5 s) | (B) **speech windows** cut at pauses, ≤ 10 s IndicConformer / ≤ 25 s Saaras (speaker changes allowed inside); (A) segments of the fused diarization |
| speaker attribution | segment label | **forced word alignment** (uroman + MMS-300m CTC) → word takes max-overlap speaker → 1-word-flip smoothing |
| overlap | overlapped audio transcribed once per active speaker | each word transcribed and attributed once |

## 2. Results

**Diarization (99 clips).**

| system | DER | Miss | FA | Conf | JER | spk-count acc |
|---|---|---|---|---|---|---|
| pyannote 3.1 | 26.27 | 10.61 | 5.68 | 9.98 | 37.77 | 71.7 |
| pyannote community-1 (baseline) | 25.80 | 10.61 | 5.68 | 9.51 | 37.57 | 79.8 |
| Nemotron-3 Sortformer | 25.53 | 11.59 | 4.56 | 9.37 | 36.26 | 79.8 |
| DiariZen WavLM-large | 25.75 | 11.18 | 5.98 | 8.59 | 36.66 | 76.8 |
| DOVER-Lap, 3 systems (no DiariZen) | 24.87 | 10.65 | 5.61 | 8.62 | 36.21 | **80.8** |
| DOVER-Lap, 4 systems | 23.45 | 10.04 | 4.93 | 8.49 | 34.59 | 77.8 |
| 3-system fusion + bridging | 22.47 | 6.58 | 6.82 | 9.07 | 33.98 | **80.8** |
| **4-system fusion + bridging (improved)** | **21.37** | 6.59 | 5.95 | 8.83 | **32.59** | 77.8 |

Improved vs baseline: **−4.43 DER abs (−17 % rel)**, −4.98 JER; on the **held-out test split** 22.88 vs 27.05 DER
(−4.17) and 33.21 vs 38.52 JER; better DER on 95/99 clips. The 4- vs 3-system choice was made on dev (18.66 vs
19.63); it costs speaker-count accuracy (DiariZen over-counts on 2-speaker clips).

**ASR on diarized segments.**

Normalised view, corpus level. (A) and (B) are the two improved IndicConformer systems: (A) is best on cpWER /
cpCER, (B) on WDER / DER (dev cpWER 42.64 vs 42.89 — A is the dev choice for cpWER, B for speaker attribution).

| diarization → ASR | clips | DER | cpWER | cpCER | WER | WDER |
|---|---|---|---|---|---|---|
| community-1 → IndicConformer segments (**baseline**) | 99 | 25.80 | 46.13 | 30.26 | 44.12 | 9.98 |
| community-1 → Whisper-large-v3 segments | 99 | 25.80 | 94.92 | 75.96 | 93.39 | 28.68 |
| (A) 3-sys fusion + bridge → IndicConformer segments, final LID | 99 | 22.47 | **41.76** | **25.23** | **40.43** | 6.93 |
| (B) 4-sys fusion + bridge → IndicConformer 10 s windows + alignment, final LID | 99 | **21.37** | 42.90 | 27.78 | 40.49 | **5.15** |
| reference turns → IndicConformer (oracle-segment analysis) | 99 | 0 | 50.94 | 35.95 | 49.86 | 12.26 |
| community-1 → IndicConformer segments (subset) | 21 | 21.21 | 37.68 | 24.63 | 35.10 | 6.37 |
| (A) on the Saaras subset | 21 | 17.34 | 35.52 | 21.91 | 33.87 | 4.91 |
| community-1 → **Saaras v4** segments (**baseline**) | 21 | 21.21 | 30.21 | 21.08 | 24.97 | 6.84 |
| (B) 4-sys fusion + bridge → Saaras 25 s windows + alignment, final LID | 21 | **15.90** | **25.20** | **16.02** | **20.94** | **4.45** |

**Held-out test split (61 clips), IndicConformer:** cpWER 45.75 → 41.28 (A), cpCER 29.45 → 24.19 (A), WDER
10.02 → 4.83 (B), DER 27.05 → 22.88 (B). Improved (A) is better than the baseline on 66/99 clips by cpWER (worse on 12),
(B) on 76/99 by WDER (worse on 18).

**Ablation (IndicConformer, 99 clips; each row adds one change to the row above).**

| step | DER | cpWER | cpCER | WDER |
|---|---|---|---|---|
| baseline (community-1, segments, MMS-LID) | 25.80 | 46.13 | 30.26 | 9.98 |
| 25 s windows + alignment on community-1 (rejected) | 25.80 | 56.39 | 44.81 | 8.34 |
| 3-sys fusion, 10 s windows + alignment + word attribution | 24.87 | 46.65 | 32.21 | 7.75 |
| + final LID (7 clips re-decoded) | 24.87 | 43.48 | 28.37 | 5.83 |
| + pause bridging (words re-attributed) | 22.47 | 43.48 | 28.36 | 5.82 |
| + DiariZen in the fusion = **(B)** | 21.37 | 42.90 | 27.78 | 5.15 |
| alternative: segments of the fusion + final LID = **(A)** | 22.47 | 41.76 | 25.23 | 6.93 |

Per-video baseline-vs-improved tables (every metric, every clip) are in `results/final/*/per_video_*.csv`;
per-language breakdowns in `by_language_*.csv`.

## 3. What worked, what did not

* **Fusion beats every single diarizer** (no single system is best on every clip) and is the only change that
  lowers Confusion; adding DiariZen helps DER but lowers speaker-count accuracy (80.8 → 77.8 %).
* **Pause bridging** is the largest diarization gain (−2.4 DER on the fusion, all from Miss): the references keep
  intra-turn pauses, diarizers do not. A minimum-speaker-duration filter was tried and rejected on dev.
* **Language ID is the largest single ASR gain** (−3.2 cpWER from 7 clips): a wrong language makes the decoder
  write the wrong script and the clip scores ~100 %.
* **Word-level attribution halves WDER** (9.98 → 5.15): every word is transcribed and attributed once, so overlap
  is no longer transcribed twice and boundary words follow the diarization exactly.
* **IndicConformer collapses on long inputs**: at 25 s windows it drops ~26 % of its words (words per window vs
  its own segment output: 0.94 at ≤ 10 s, ~0.7 at 15–25 s; measured without references), hence 10 s windows.
  Even at 10 s, window decoding keeps cpCER above segment decoding — (A) vs (B) is this trade-off. Saaras is
  stable on 25 s windows and gains on every metric.
* **Whisper-large-v3** is far behind on every language (WER 82–126 % per language): it hallucinates, translates to
  English or writes the wrong script, so it was not carried into the improved pipeline.
* **Oracle segments are worse** than diarized ones for segment ASR (50.9 vs 46.1): long loose turns and
  overlapping turns transcribed twice — another reason for window-level ASR + word attribution.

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
  fairer cross-language comparison. Final IndicConformer (A) cpCER is lowest for Kannada (17.6) although its cpWER is 41.8 — the largest word/char gap, as expected for agglutinative words; Odia goes from 97.8 to 47.7 cpWER from the LID fix alone. Saaras v4 is the most accurate ASR on every language of the subset (25.2 vs 35.5 cpWER for the best IndicConformer system).
* **Script-aware alignment.** uroman romanisation lets one MMS-300m CTC aligner time words in all 10 scripts.

## 5. Reference-label quality and caveats

* Reference turns cover 93.7 % of the audio and keep intra-turn pauses; diarizers cut at every pause. This
  convention mismatch is most of the baseline *Miss* — bridging same-speaker pauses (tuned on dev) recovers it.
* Every clip's last reference turn runs past the window end (4.1 min total) with truncated text; turns are clipped.
* Label audit (`scripts/label_audit.py`): 3.8 min where all diarizers agree on energetic speech but no reference
  speaker is active; 1.4 min of reference "speech" that is acoustically silent for ≥ 1 s.
* Oracle-segment ASR (IndicConformer on reference turns) is *worse* than on diarized segments (50.9 vs 46.1 cpWER):
  long, loose reference turns and overlapping turns make the segment recipe transcribe overlap twice.
* Saaras could not auto-detect Nepali (unsupported) and produced garbage on the one clip re-labelled Nepali, so
  Saaras keeps the MMS language there (rule: never switch to a language the ASR does not support).

## 6. Research this builds on

pyannote.audio 3.1 / community-1 (Bredin 2023; Plaquet & Bredin 2023 — powerset segmentation, VBx) · DiariZen
(Han et al. 2025 — WavLM-Conformer EEND + VBx) · Sortformer / Nemotron (Park et al. 2024) · DOVER-Lap (Raj et al.
2021) · WhisperX-style alignment-based word attribution (Bain et al. 2023) · MMS + uroman forced alignment (Pratap et
al. 2023; Hermjakob et al. 2018) · IndicConformer (AI4Bharat, IndicVoices — Javed et al. 2024) · WDER (Shafey et al.
2019) · cpWER (CHiME-6, Watanabe et al. 2020) · JER (DIHARD-II, Ryant et al. 2019).

## 7. Limitations and next steps

* Saaras covers 21 clips (≈ ₹71 of the ₹100 credit); IndicConformer is the 99-clip system.
* (A) and (B) trade cpCER for WDER. Next: decode IndicConformer per diarized segment (A's accuracy) and attribute its
  words by forced alignment (B's attribution) — needs one more GPU pass.
* **Overlap.** Today each overlapped word goes to one speaker; the second speaker's words are lost (≈ 6–7 % Miss
  remains, mostly overlap). Plan: detect overlap with the powerset segmentation, separate those regions
  (e.g. SepFormer / target-speaker extraction conditioned on each speaker's embedding), transcribe each stream and
  attribute by alignment; or train a target-speaker ASR on IndicVoices conversations.
* Fine-tune the segmentation model and clustering threshold on in-domain Indic conversations (the dev split is
  too small to tune more than one hyper-parameter honestly); the Urdu rule was added after inspection.
* The references are noisy (§5); absolute numbers carry ~1–2 points of label noise.
