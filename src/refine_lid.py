"""Two-stage language ID: MMS-LID proposes the top-3 languages, IndicConformer's CTC head decides.

Motivation (measured on this data): MMS-LID-256 confuses Odia with Gujarati / Assamese on 7 of 9 Odia
clips, which makes any language-conditioned ASR decode in the wrong script. The ASR model's own CTC
posterior mass per language (see IndicConformerASR.language_scores) is a much sharper acoustic
language score among close candidates.
Usage: python refine_lid.py AUDIO_DIR LID_JSON OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np

from asr import IndicConformerASR
from audio import SR, load_wav
from lid import MMS_TO_CODE

audio_dir, lid_in, out = Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3])
asr = IndicConformerASR()
res = {}
for p in sorted(audio_dir.glob("*.wav")):
    info = lid_in[p.stem]
    cands = [MMS_TO_CODE[k] for k in info["top"]] or [info["lang"]]
    x = load_wav(p)
    n = int(20 * SR)
    starts = np.linspace(0, max(0, len(x) - n), num=min(4, max(1, len(x) // n))).astype(int)
    scores = asr.language_scores([x[s:s + n] for s in starts], cands)
    best = max(scores, key=scores.get)
    res[p.stem] = {"lang": best, "mms": info["lang"], "scores": scores}
    print(p.stem, info["lang"], "->", best, {k: round(v, 1) for k, v in scores.items()}, flush=True)
json.dump(res, open(out, "w"), indent=1)
