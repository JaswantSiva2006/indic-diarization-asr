"""Two-stage language ID, v2: MMS-LID proposes its top-3 languages; IndicConformer decides by frame votes.

Each speech window is decoded greedily by IndicConformer's CTC head over the UNION of all 22 languages'
token sets (no language given). Every non-blank frame votes for the language that owns its arg-max token
(asr.IndicConformerASR.language_votes). The clip's language is the MMS top-3 candidate with most votes.
Decision rule fixed before scoring; the reference is not used.
Usage: python lid_votes.py AUDIO_DIR LID_JSON OUT_JSON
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
    cands = [MMS_TO_CODE[k] for k in info.get("top", {})] or [info["lang"]]
    x = load_wav(p)
    n = int(15 * SR)
    starts = np.linspace(0, max(0, len(x) - n), num=min(8, max(1, len(x) // n))).astype(int)
    wins = [x[s:s + n] for s in starts if np.sqrt(np.mean(x[s:s + n] ** 2)) > 1e-3]
    votes = asr.language_votes(wins)
    ok = [c for c in cands if c in votes]
    best = max(ok, key=lambda c: votes[c]) if ok and max(votes[c] for c in ok) > 0 else info["lang"]
    top_all = sorted(votes, key=votes.get, reverse=True)[:4]
    res[p.stem] = {"lang": best, "mms": info["lang"], "cands": cands,
                   "votes": {k: votes[k] for k in top_all + [c for c in ok if c not in top_all]}}
    print(p.stem, info["lang"], "->", best, res[p.stem]["votes"], flush=True)
json.dump(res, open(out, "w"), indent=1)
