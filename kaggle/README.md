# Kaggle job tooling

How the full runs were executed (free Kaggle T4 GPUs / CPU sessions). These scripts were run from a
`kaggle_jobs/` folder placed next to this repository (`../kaggle_jobs`), which is why they resolve paths as
`ROOT/diar_asr/...`.

* `sync_code.py` mirrors `src/` into a private dataset `<owner>/diar-asr-code`; `sync_secrets.py` puts the HF
  token / Sarvam key into a private dataset `<owner>/diar-secrets` (values are never printed).
* `sync_rttm.py SYS ...` uploads diarizer outputs as `<owner>/diar-rttm` so ASR jobs can consume them.
* `launch.py NAME --sh sh/X.sh [--gpu] --src ... --ds ...` wraps shell steps into a script kernel and pushes it.
* `mkjob.py` renders `sh/tpl/asr.sh` (baseline `run_asr.py` or improved `pipeline_v2.py`, sharded `i/n`);
  `sh/gen/` holds the exact scripts used for the reported runs.
* `kg2.py` runs any of the above as a second Kaggle account (token read from `~/.kaggle/access_token_2`).
* `wait_status.py` blocks until kernels finish; outputs are fetched with `kaggle kernels output`.
