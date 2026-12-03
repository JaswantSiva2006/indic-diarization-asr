#!/usr/bin/env bash
# DiariZen (torch 2.1 / Python 3.10) and Nemotron-3 Sortformer (NeMo main / Python 3.12) need their own
# environments; uv builds both side by side in a couple of minutes.
# Usage: bash run_extra_envs.sh AUDIO_DIR RTTM_ROOT
set -euo pipefail
AUDIO=$1; OUT=$2; SRC=$(cd "$(dirname "$0")" && pwd); T=${TMPDIR:-/tmp}
pip install -q uv
# --- DiariZen ---
uv python install 3.10
uv venv -p 3.10 $T/dz && DZ=$T/dz/bin/python
[ -d $T/DiariZen ] || git clone --depth 1 --recursive https://github.com/BUTSpeechFIT/DiariZen.git $T/DiariZen
uv pip install --python $DZ torch==2.1.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu121
(cd $T/DiariZen && uv pip install --python $DZ -r requirements.txt && uv pip install --python $DZ -e .)
(cd $T/DiariZen/pyannote-audio && uv pip install --python $DZ -e .)
(cd $T/DiariZen && $DZ $SRC/diarizen_run.py $AUDIO $OUT/diarizen)
# --- Nemotron-3-Diarization (streaming Sortformer) ---
uv venv -p 3.12 $T/nemo && NM=$T/nemo/bin/python
uv pip install --python $NM Cython packaging
uv pip install --python $NM "nemo_toolkit[asr] @ git+https://github.com/NVIDIA/NeMo.git@main" soundfile
(cd $SRC && $NM nemotron_run.py $AUDIO $OUT/nemotron)