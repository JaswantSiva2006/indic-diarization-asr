set -x
pip install -q gdown "onnxruntime-gpu[cuda,cudnn]" 2>&1 | tail -2
mkdir -p $W/data && cd $CODE
python -c "import gdown;gdown.download(id='1Ijs1IWypIY2GAjpNUKV2XNZY6o7dFvSm', output='$W/data/youtube_segments.csv', quiet=True)"
python make_ref_rttm.py $W/data/youtube_segments.csv $W/rttm/oracle
cp $CODE/lid_mms.json $W/lid.json
python refine_lid.py $AUDIO $W/lid.json $W/lid_refined.json 2>&1 | grep -v Warning | tail -n 120
[ -f $W/lid_refined.json ] || cp $W/lid.json $W/lid_refined.json
python run_asr.py --audio-dir $AUDIO --rttm-dir $W/rttm/oracle --asr indicconformer-rnnt --out $W/asr/oracle__indicconformer-rnnt --lid-cache $W/lid_refined.json
ls $W/asr/*/ | wc -l
