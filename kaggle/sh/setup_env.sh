set -x
python -c "import torch,torchaudio;print('torch', torch.__version__, 'ta', torchaudio.__version__)"
T=$(python -c "import torch;print(torch.__version__.split('+')[0])")
TA=$(python -c "import torchaudio;print(torchaudio.__version__.split('+')[0])")
pip install -q "pyannote.audio>=4.1" "torch==$T" "torchaudio==$TA" uroman dover-lap pyannote.metrics rapidfuzz 2>&1 | tail -5
pip list 2>/dev/null | grep -i -E "^(torch|torchaudio|torchcodec|pyannote|transformers|numpy|soundfile|uroman|dover)"
