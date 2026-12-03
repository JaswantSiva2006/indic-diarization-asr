"""Clip-level language ID for every clip -> lid.json (shared by all ASR runs).
Usage: python run_lid.py AUDIO_DIR OUT_JSON [device]"""
import sys
from pathlib import Path

from run_asr import detect_languages

if __name__ == "__main__":
    import lid
    dev = sys.argv[3] if len(sys.argv) > 3 else "cuda"
    if dev != "cuda":
        _orig = lid.MMSLid.__init__
        lid.MMSLid.__init__ = lambda self, model_id="facebook/mms-lid-256", device=dev: _orig(self, model_id, device)
    res = detect_languages(Path(sys.argv[1]), Path(sys.argv[2]))
    print(len(res), "clips")
