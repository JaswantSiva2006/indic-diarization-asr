"""Re-attribute the aligned words of a pipeline_v2 run to a different diarization (no new ASR calls).

pipeline_v2 stores every word with its forced-alignment time. Speaker attribution is a pure function of
those times and the RTTM, so a post-processed diarization (e.g. postproc.py pause bridging) can be
applied to an existing transcript run: assign_speakers -> smooth -> regroup, exactly as in pipeline_v2.
Usage: python reattribute.py IN_JSON_DIR RTTM_DIR OUT_JSON_DIR [--overlay DIR ...]
  --overlay: JSON dirs whose clips replace those in IN_JSON_DIR (e.g. a re-run of a few clips).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from audio import read_rttm
from attribution import assign_speakers, regroup, smooth


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("rttm"); ap.add_argument("out")
    ap.add_argument("--overlay", nargs="*", default=[])
    a = ap.parse_args()
    files = {p.name: p for p in Path(a.inp).glob("*.json")}
    for d in a.overlay:
        files.update({p.name: p for p in Path(d).glob("*.json")})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, p in sorted(files.items()):
        d = json.load(open(p, encoding="utf-8"))
        rt = Path(a.rttm) / (p.stem + ".rttm")
        if rt.exists() and d.get("words"):
            words = [w[3] for w in d["words"]]
            times = [(w[0], w[1]) for w in d["words"]]
            spks = smooth(assign_speakers(times, read_rttm(rt)), times)
            d["segments"] = regroup(words, times, spks)
            d["words"] = [[s, e, k, w] for w, (s, e), k in zip(words, times, spks)]
        json.dump(d, open(out / name, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(len(files), "clips ->", out)


if __name__ == "__main__":
    main()
