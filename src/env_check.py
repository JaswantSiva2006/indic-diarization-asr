"""Smoke-test the Kaggle environment: imports, model loading and one forward pass each."""
import time

import numpy as np
import torch

print("torch", torch.__version__, torch.cuda.is_available())
x = (np.random.randn(16000 * 20) * 0.05).astype("float32")
t = time.time()
from asr import WhisperASR  # noqa: E402
w = WhisperASR()
print("whisper:", w.transcribe([x[:16000 * 5]], "hi"), f"{time.time() - t:.0f}s")
del w
from lid import MMSLid  # noqa: E402
print("lid:", MMSLid()(x))
from align import Aligner  # noqa: E402
al = Aligner()
print("align:", al.align(x[:16000 * 5], ["नमस्ते", "दोस्तों", "coffee"], "hi"))
import pyannote.audio  # noqa: E402
print("pyannote.audio", pyannote.audio.__version__)
from pyannote.metrics.diarization import DiarizationErrorRate  # noqa: E402,F401
import subprocess  # noqa: E402
print(subprocess.run(["dover-lap", "--help"], capture_output=True, text=True).stdout[:200])
print("ENV OK")
