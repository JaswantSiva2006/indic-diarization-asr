# Speaker diarization + ASR benchmark on multilingual Indic YouTube audio

Benchmark of open speaker-diarization systems and ASR-on-diarized-segments for 100 Indic YouTube clips
(10 languages, 2–8 speakers), and an improved pipeline with measured gains. The write-up is
[`docs/writeup.md`](docs/writeup.md) (PDF in the submission folder); the reproducible Colab notebook is
[`notebooks/diarization_asr_pipeline.ipynb`](notebooks/diarization_asr_pipeline.ipynb).

## Layout

| path | what |
|---|---|
| `src/` | the pipeline: extraction, diarizers, LID, ASR backends, fusion, post-processing, alignment, scoring |
| `scripts/` | dev/test split, final tables (`final_results.py`), label audit, LID accuracy, notebook builder, PDF export |
| `notebooks/` | Colab notebook (generated from `src/` + `notebooks/*.md` by `scripts/build_notebook.py`) |
| `kaggle/` | how the full runs were executed on Kaggle (job scripts for every reported run) |
| `results/final/` | every reported table: `all/` (99 clips), `subset/` (21-clip Saaras subset), `test/` (held-out split), `diarizen22/` |
| `tests/` | metric, DER/JER, alignment and attribution unit tests |

## Reproduce

* **Tables from the produced outputs (minutes, CPU):** open the notebook in Colab, keep `RUN_FULL = False`, set
  `PRECOMPUTED_URL` to the Drive link of `outputs.zip` (or upload `outputs.zip` to `/content`), *Run all*.
* **Locally:** unzip `outputs.zip` into the repository root (it creates `results/rttm`, `results/asr`,
  `results/lid_*.json`), put the task CSV at `data/youtube_segments.csv`, then

  ```
  python scripts/split.py
  cd src && python make_ref_rttm.py ../data/youtube_segments.csv ../data/rttm_oracle && cd ..
  python scripts/final_results.py
  ```
* **Everything from audio:** `RUN_FULL = True` in the notebook (needs `HF_TOKEN` with access to the gated pyannote
  and AI4Bharat models and `SARVAM_API_KEY` in Colab secrets; ~10 T4 GPU-hours in total).

The reference transcripts are never an input to the pipeline; they are used for scoring and for the
explicitly labelled oracle-segment analysis only. Unit tests: `python tests/test_metrics.py`,
`python tests/test_der.py`, `python tests/test_align.py`.
