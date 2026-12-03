set -x
pip install -q gdown __PIPX__ 2>&1 | tail -1
mkdir -p $W/data && cd $CODE
RT=$(dirname "$(find $IN -path "*/__SYS__/*.rttm" | head -1)")
echo "RTTM dir $RT: $(ls $RT | wc -l) files"
cp $CODE/lid_mms.json $W/lid.json
python __RUNNER__ --audio-dir $AUDIO --rttm-dir $RT --asr __ASR__ --out $W/asr/__SYS____RUNTAG____ASR__ --lid-cache $W/lid.json --shard __SHARD__ __EXTRA__
ls $W/asr/*/ | wc -l
