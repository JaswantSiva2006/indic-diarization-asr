set -x
pip install -q gdown uroman onnxruntime 2>&1 | tail -1
cd $CODE
RT=$(dirname "$(find $IN -path "*/doverlap/*.rttm" | head -1)")
cp $CODE/lid_mms.json $W/lid.json; cp $CODE/lid_final.json $W/lid_final.json
python pipeline_v2.py --audio-dir $AUDIO --rttm-dir $RT --asr indicconformer-rnnt --max-win 10 --out $W/asr/doverlap__v2__indicconformer-rnnt --lid-cache $W/lid.json --shard 1/4
python pipeline_v2.py --audio-dir $AUDIO --rttm-dir $RT --asr indicconformer-rnnt --max-win 10 --only lid_changed.txt --out $W/asr/doverlap__v2lid__indicconformer-rnnt --lid-cache $W/lid_final.json --shard 1/4
ls $W/asr/*/ | wc -l
