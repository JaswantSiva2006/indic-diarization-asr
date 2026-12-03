"""DOVER-Lap ensemble of several diarization systems (Raj et al., SLT 2021).

DOVER-Lap maps speaker labels across systems (Hungarian / greedy on overlap), then does weighted
voting per region, preserving overlapped speech (unlike plain DOVER).
Usage: python combine.py OUT_DIR RTTM_DIR1 RTTM_DIR2 [RTTM_DIR3 ...] [--weights w1 w2 ...]
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--mapping", default="hungarian", choices=["hungarian", "greedy"])
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    uris = set.intersection(*[{p.stem for p in Path(d).glob("*.rttm")} for d in a.inputs])
    with tempfile.TemporaryDirectory() as td:
        files = []
        for i, d in enumerate(a.inputs):
            f = Path(td) / f"sys{i}.rttm"
            with open(f, "w") as w:
                for u in sorted(uris):
                    w.write(open(Path(d) / f"{u}.rttm").read())
            files.append(str(f))
        comb = Path(td) / "comb.rttm"
        cmd = ["dover-lap", str(comb), *files, "--label-mapping", a.mapping]
        if a.weights:
            cmd += ["--weight-type", "custom", "--custom-weight", "[" + ",".join(map(str, a.weights)) + "]"]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        per = defaultdict(list)
        for line in open(comb):
            p = line.split()
            if p and p[0] == "SPEAKER":
                per[p[1]].append(line)
    for u in uris:
        with open(out / f"{u}.rttm", "w") as w:
            w.writelines(per.get(u, []))
    print("combined", len(uris), "clips ->", out)


if __name__ == "__main__":
    main()
