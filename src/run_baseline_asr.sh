#!/usr/bin/env bash
# Baseline ASR on one diarizer's segments for the given ASR systems.
# usage: run_baseline_asr.sh RTTM_DIR DIAR_NAME OUT_ROOT LID_JSON asr1 [asr2 ...]
RTTM=$1; DN=$2; OUT=$3; LID=$4; shift 4
for A in "$@"; do
  python run_asr.py --audio-dir $AUDIO --rttm-dir $RTTM --asr $A --out $OUT/${DN}__${A} --lid-cache $LID
done
