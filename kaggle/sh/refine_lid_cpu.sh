set -x
pip install -q onnxruntime 2>&1 | tail -1
cd $CODE
nproc
python refine_lid.py $AUDIO $CODE/lid_mms.json $W/lid_refined.json 2>&1 | grep -v Warning | tail -n 120