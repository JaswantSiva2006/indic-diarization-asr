set -x
pip install -q gdown onnxruntime 2>&1 | tail -1
mkdir -p $W/data && cd $CODE
RT=$(dirname "$(find $IN -path "*/pyannote-community1/*.rttm" | head -1)")
echo "RTTM dir $RT: $(ls $RT | wc -l) files"
cp $CODE/lid_mms.json $W/lid.json
python run_asr.py --audio-dir $AUDIO --rttm-dir $RT --asr sarvam --out $W/asr/pyannote-community1__sarvam --lid-cache $W/lid.json --shard 0/1 --only sarvam_subset.txt
ls $W/asr/*/ | wc -l
