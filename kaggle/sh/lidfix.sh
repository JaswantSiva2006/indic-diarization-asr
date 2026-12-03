set -x
pip install -q uroman "onnxruntime-gpu[cuda,cudnn]" 2>&1 | tail -1
cd $CODE
RT=$(dirname "$(find $IN -path "*/doverlap/*.rttm" | head -1)")
cp $CODE/lid_final.json $W/lid.json
python pipeline_v2.py --audio-dir $AUDIO --rttm-dir $RT --asr indicconformer-rnnt --only lid_changed.txt --out $W/asr/doverlap__v2lid__indicconformer-rnnt --lid-cache $W/lid.json
python pipeline_v2.py --audio-dir $AUDIO --rttm-dir $RT --asr sarvam --only lid_changed_sub.txt --out $W/asr/doverlap__v2lid__sarvam --lid-cache $W/lid.json
ls $W/asr/*/
