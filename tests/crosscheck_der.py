"""Cross-check src/der.py against pyannote.metrics (collar 0, overlap scored) on random and real data.
Usage: python crosscheck_der.py [REF_RTTM_DIR HYP_RTTM_DIR]"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pyannote.core import Annotation, Segment, Timeline  # noqa: E402
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate  # noqa: E402

from audio import read_rttm  # noqa: E402
from der import der_jer  # noqa: E402


def ann(segs):
    a = Annotation()
    for i, (s, e, spk) in enumerate(segs):
        a[Segment(s, e), i] = spk
    return a


def compare(ref, hyp, dur):
    uem = Timeline([Segment(0, dur)])
    p_der = DiarizationErrorRate(collar=0.0, skip_overlap=False)(ann(ref), ann(hyp), uem=uem)
    p_jer = JaccardErrorRate(collar=0.0, skip_overlap=False)(ann(ref), ann(hyp), uem=uem)
    m = der_jer(ref, hyp, dur)
    return p_der, m["der"], p_jer, m["jer"]


def rand_segs(rng, dur, n_spk, n):
    out = []
    for _ in range(n):
        s = round(rng.uniform(0, dur - 1), 2)
        out.append((s, round(min(dur, s + rng.uniform(0.3, 8)), 2), f"s{rng.randrange(n_spk)}"))
    return out


rng = random.Random(0)
worst_d = worst_j = 0.0
for _ in range(200):
    dur = rng.uniform(30, 300)
    ref, hyp = rand_segs(rng, dur, rng.randint(2, 6), 40), rand_segs(rng, dur, rng.randint(1, 7), 40)
    pd_, md, pj, mj = compare(ref, hyp, dur)
    worst_d, worst_j = max(worst_d, abs(pd_ - md)), max(worst_j, abs(pj - mj))
print(f"random: max |DER diff| = {worst_d:.5f}, max |JER diff| = {worst_j:.5f}")

if len(sys.argv) == 3:
    rd, hd = Path(sys.argv[1]), Path(sys.argv[2])
    diffs = []
    for f in sorted(rd.glob("*.rttm")):
        h = hd / f.name
        if not h.exists():
            continue
        ref = read_rttm(f)
        dur = max(e for _, e, _ in ref)
        pd_, md, pj, mj = compare(ref, read_rttm(h), dur)
        diffs.append((abs(pd_ - md), abs(pj - mj)))
    print(f"real ({len(diffs)} clips): max |DER diff| = {max(d for d, _ in diffs):.5f}, "
          f"max |JER diff| = {max(j for _, j in diffs):.5f}")
