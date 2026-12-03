set -x
pip install -q uv
uv venv -p 3.12 /kaggle/tmp/nemo
PY=/kaggle/tmp/nemo/bin/python
uv pip install --python $PY Cython packaging 2>&1 | tail -2
uv pip install --python $PY "nemo_toolkit[asr] @ git+https://github.com/NVIDIA/NeMo.git@main" soundfile 2>&1 | tail -3
$PY -c "import torch;print(torch.__version__, torch.cuda.is_available())"
cd $CODE && HF_TOKEN=$HF_TOKEN $PY nemotron_run.py $AUDIO $W/rttm/nemotron
ls $W/rttm/nemotron | wc -l
