set -x
pip install -q gdown onnxruntime 2>&1 | tail -1
cd $CODE
RT=$(dirname "$(find $IN -path "*/doverlap/*.rttm" | head -1)")
cp $CODE/lid_final.json $W/lid_final.json
python run_asr.py --audio-dir $AUDIO --rttm-dir $RT --asr indicconformer-rnnt --out $W/asr/doverlap__segL__indicconformer-rnnt --lid-cache $W/lid_final.json --shard 0/3
ls $W/asr/*/ | wc -l
