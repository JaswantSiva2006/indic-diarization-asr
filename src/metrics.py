"""Diarization and speaker-attributed ASR metrics.

Diarization (overlap is always scored, collar = 0):
  DER, JER          -> pyannote.metrics (DiarizationErrorRate / JaccardErrorRate, skip_overlap=False)
  speaker count     -> exact-match accuracy and mean absolute error
Speaker-attributed ASR:
  cpWER  (Watanabe et al., CHiME-6): concatenate each speaker's words, find the speaker
         permutation (Hungarian) minimising total word errors, divide by #reference words.
  WDER   (Shafey et al., 2019): align the time-ordered hypothesis and reference word streams,
         map hypothesis->reference speakers (Hungarian on aligned pairs) and count
         (S_IS + C_IS) / (S + C): correct/substituted words carrying the wrong speaker.
  WER    speaker-agnostic, time-ordered word stream (isolates pure ASR quality).
  cpCER  character-level cpWER (robust to word-segmentation ambiguity in agglutinative languages).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

Seg = tuple[float, float, str]          # (start, end, speaker)
WordSeg = tuple[float, float, str, str]  # (start, end, speaker, text)


# ------------------------------------------------------------------ diarization
def to_annotation(segs: list[Seg], uri: str = "clip"):
    from pyannote.core import Annotation, Segment
    ann = Annotation(uri=uri)
    for i, (s, e, spk) in enumerate(segs):
        if e > s:
            ann[Segment(s, e), i] = spk
    return ann


def diarization_scores(ref: list[Seg], hyp: list[Seg], uem_end: float | None = None,
                       backend: str = "frames") -> dict:
    """DER/JER with collar 0 and overlap scored. backend='frames' (der.py, 10 ms, no pandas) or
    'pyannote' (pyannote.metrics, exact segment arithmetic) - the two agree to < 0.1 % absolute."""
    if backend == "frames":
        from der import der_jer
        return der_jer(ref, hyp, uem_end)
    from pyannote.core import Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate
    r, h = to_annotation(ref), to_annotation(hyp)
    uem = Timeline([Segment(0, uem_end)]) if uem_end else None
    der = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    comp = der(r, h, uem=uem, detailed=True)
    jer = JaccardErrorRate(collar=0.0, skip_overlap=False)
    j = jer(r, h, uem=uem)
    n_ref, n_hyp = len(r.labels()), len(h.labels())
    return {
        "der": comp["diarization error rate"], "jer": float(j),
        "miss": comp["missed detection"], "fa": comp["false alarm"], "conf": comp["confusion"],
        "total": comp["total"], "n_ref_spk": n_ref, "n_hyp_spk": n_hyp,
    }


# ------------------------------------------------------------------ word-level helpers
def _spk_streams(words: list[WordSeg]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for s, e, spk, w in sorted(words, key=lambda x: (x[0], x[1])):
        out.setdefault(spk, []).append(w)
    return out


def _cp_errors(ref: dict[str, list], hyp: dict[str, list], join: str | None = None) -> tuple[int, int, dict]:
    """Return (min total edit errors, #ref units, best hyp->ref mapping).

    join=None  -> word level (lists of tokens); join=" " -> character level on joined strings.
    """
    rk, hk = list(ref), list(hyp)
    n = max(len(rk), len(hk))
    def seq(x):
        return x if join is None else join.join(x)
    cost = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            r = seq(ref[rk[i]]) if i < len(rk) else ([] if join is None else "")
            h = seq(hyp[hk[j]]) if j < len(hk) else ([] if join is None else "")
            cost[i, j] = Levenshtein.distance(r, h)
    ri, ci = linear_sum_assignment(cost)
    total_ref = sum(len(seq(v)) for v in ref.values())
    mapping = {hk[j]: rk[i] for i, j in zip(ri, ci) if i < len(rk) and j < len(hk)}
    return int(cost[ri, ci].sum()), total_ref, mapping


def cpwer(ref_words: list[WordSeg], hyp_words: list[WordSeg]) -> dict:
    ref, hyp = _spk_streams(ref_words), _spk_streams(hyp_words)
    err, n, mapping = _cp_errors(ref, hyp)
    cerr, cn, _ = _cp_errors(ref, hyp, join=" ")
    return {"cp_err": err, "cp_n": n, "cpwer": err / max(n, 1), "cpc_err": cerr, "cpc_n": cn,
            "cpcer": cerr / max(cn, 1), "mapping": mapping}


def wer_and_wder(ref_words: list[WordSeg], hyp_words: list[WordSeg]) -> dict:
    """Speaker-agnostic WER and WDER over the time-ordered word streams."""
    rw = sorted(ref_words, key=lambda x: (x[0], x[1]))
    hw = sorted(hyp_words, key=lambda x: (x[0], x[1]))
    rt, ht = [w[3] for w in rw], [w[3] for w in hw]
    ops = Levenshtein.editops(rt, ht)
    n_err = len(ops)
    # aligned pairs = all positions not touched by insert/delete; substitutions are explicit
    sub = {(o.src_pos, o.dest_pos) for o in ops if o.tag == "replace"}
    deleted = {o.src_pos for o in ops if o.tag == "delete"}
    inserted = {o.dest_pos for o in ops if o.tag == "insert"}
    pairs = []
    i = j = 0
    while i < len(rt) and j < len(ht):
        if i in deleted:
            i += 1
            continue
        if j in inserted:
            j += 1
            continue
        pairs.append((i, j))
        i += 1
        j += 1
    n_sub = len(sub)
    rspk = sorted({w[2] for w in rw})
    hspk = sorted({w[2] for w in hw})
    if pairs and rspk and hspk:
        co = np.zeros((len(hspk), len(rspk)))
        for i, j in pairs:
            co[hspk.index(hw[j][2]), rspk.index(rw[i][2])] += 1
        hi, ri = linear_sum_assignment(-co)
        mp = {hspk[a]: rspk[b] for a, b in zip(hi, ri)}
        wrong = sum(1 for i, j in pairs if mp.get(hw[j][2]) != rw[i][2])
    else:
        wrong = 0
    return {"wer_err": n_err, "wer_n": len(rt), "wer": n_err / max(len(rt), 1),
            "wder_wrong": wrong, "wder_n": len(pairs), "wder": wrong / max(len(pairs), 1),
            "n_sub": n_sub}


def segments_to_words(segs: list[WordSeg]) -> list[WordSeg]:
    """Split (start, end, spk, text) segments into words with uniformly interpolated times."""
    out = []
    for s, e, spk, text in segs:
        toks = text.split()
        if not toks:
            continue
        step = (e - s) / len(toks)
        out.extend((s + k * step, s + (k + 1) * step, spk, t) for k, t in enumerate(toks))
    return out


@dataclass
class Agg:
    """Corpus-level accumulator (sums of errors / sums of totals, not mean of ratios)."""
    der_num: float = 0.0
    der_den: float = 0.0
    miss: float = 0.0
    fa: float = 0.0
    conf: float = 0.0
    jer_sum: float = 0.0
    n: int = 0
    spk_exact: int = 0
    spk_abs: float = 0.0
    cp_err: int = 0
    cp_n: int = 0
    cpc_err: int = 0
    cpc_n: int = 0
    wer_err: int = 0
    wer_n: int = 0
    wd_wrong: int = 0
    wd_n: int = 0

    def add_diar(self, d: dict) -> None:
        self.der_num += d["der"] * d["total"]
        self.der_den += d["total"]
        self.miss += d["miss"]
        self.fa += d["fa"]
        self.conf += d["conf"]
        self.jer_sum += d["jer"]
        self.n += 1
        self.spk_exact += int(d["n_ref_spk"] == d["n_hyp_spk"])
        self.spk_abs += abs(d["n_ref_spk"] - d["n_hyp_spk"])

    def add_asr(self, c: dict, w: dict) -> None:
        self.cp_err += c["cp_err"]
        self.cp_n += c["cp_n"]
        self.cpc_err += c["cpc_err"]
        self.cpc_n += c["cpc_n"]
        self.wer_err += w["wer_err"]
        self.wer_n += w["wer_n"]
        self.wd_wrong += w["wder_wrong"]
        self.wd_n += w["wder_n"]

    def summary(self) -> dict:
        d = max(self.der_den, 1e-9)
        out = {"DER": self.der_num / d, "Miss": self.miss / d, "FA": self.fa / d, "Conf": self.conf / d,
               "JER": self.jer_sum / max(self.n, 1), "SpkAcc": self.spk_exact / max(self.n, 1),
               "SpkMAE": self.spk_abs / max(self.n, 1)}
        if self.cp_n:
            out.update({"cpWER": self.cp_err / self.cp_n, "cpCER": self.cpc_err / max(self.cpc_n, 1),
                        "WER": self.wer_err / max(self.wer_n, 1), "WDER": self.wd_wrong / max(self.wd_n, 1)})
        return out
