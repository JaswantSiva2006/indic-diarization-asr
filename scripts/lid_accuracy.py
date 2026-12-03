"""Compare pipeline LID (lid.json) with the script of the reference transcript.
Script-level check only (Hindi vs Marathi share Devanagari, so those are separated with frequent function
words: Marathi 'आहे/आणि/नाही' vs Hindi 'है/और/नहीं')."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import load_clips  # noqa: E402

SCRIPT_OF = {"hi": "Devanagari", "mr": "Devanagari", "gu": "Gujarati", "te": "Telugu", "ta": "Tamil",
             "kn": "Kannada", "or": "Odia", "bn": "Bengali", "as": "Bengali", "pa": "Gurmukhi", "ml": "Malayalam"}


def ref_lang(c):
    if c.script != "Devanagari":
        return {v: k for k, v in SCRIPT_OF.items() if k not in ("as", "mr", "hi")}.get(c.script, c.script)
    words = Counter(w for t in c.turns for w in t.text.split())
    mr = sum(words[w] for w in ("आहे", "आणि", "नाही", "आहेत", "मला"))
    hi = sum(words[w] for w in ("है", "और", "नहीं", "हैं", "मुझे"))
    return "mr" if mr > hi else "hi"


lid = json.load(open(sys.argv[2]))
ok, conf = 0, Counter()
for c in load_clips(sys.argv[1]):
    if c.clip_id not in lid:
        continue
    gt, pr = ref_lang(c), lid[c.clip_id]["lang"]
    ok += gt == pr
    if gt != pr:
        conf[(gt, pr)] += 1
        print("MISMATCH", c.clip_id, "ref", gt, "lid", pr, lid[c.clip_id].get("top", lid[c.clip_id].get("scores", "")))
print(f"LID accuracy {ok}/{len(lid)}", dict(conf))
