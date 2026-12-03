set -x
pip install -q gdown onnxruntime 2>&1 | tail -1
mkdir -p $W/data && cd $CODE
RT=$(dirname "$(find $IN -path "*/doverlap/*.rttm" | head -1)")
echo "RTTM dir $RT: $(ls $RT | wc -l) files"
cp $CODE/lid_mms.json $W/lid.json
python pipeline_v2.py --audio-dir $AUDIO --rttm-dir $RT --asr indicconformer-rnnt --out $W/asr/doverlap__v2__indicconformer-rnnt --lid-cache $W/lid.json --shard 2/3 
ls $W/asr/*/ | wc -l
