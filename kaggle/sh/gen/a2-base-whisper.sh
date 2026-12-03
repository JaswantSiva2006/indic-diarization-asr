set -x
pip install -q gdown "onnxruntime-gpu[cuda,cudnn]" 2>&1 | tail -1
mkdir -p $W/data && cd $CODE
RT=$(dirname "$(find $IN -path "*/pyannote-community1/*.rttm" | head -1)")
echo "RTTM dir $RT: $(ls $RT | wc -l) files"
cp $CODE/lid_mms.json $W/lid.json
python run_asr.py --audio-dir $AUDIO --rttm-dir $RT --asr whisper --out $W/asr/pyannote-community1__whisper --lid-cache $W/lid.json --shard 0/1 
ls $W/asr/*/ | wc -l
