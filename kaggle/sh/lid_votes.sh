set -x
pip install -q "onnxruntime-gpu[cuda,cudnn]" 2>&1 | tail -1
cd $CODE && ls lid_votes.py
python lid_votes.py $AUDIO $CODE/lid_mms.json $W/lid_votes.json 2>&1 | grep -v -i warn
