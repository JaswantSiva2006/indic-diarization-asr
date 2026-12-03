"""Dependency-light DER / JER (numpy + scipy), frame-based at 10 ms.

Definitions follow NIST md-eval / pyannote.metrics with collar = 0 and overlap scored:
  per frame t: N_ref(t), N_sys(t), N_corr(t) (= correctly mapped speakers active in both)
  miss = sum max(0, N_ref - N_sys)      fa = sum max(0, N_sys - N_ref)
  conf = sum min(N_ref, N_sys) - N_corr  DER = (miss + fa + conf) / sum N_ref
  The ref<->sys mapping is the one-to-one assignment maximising total co-activity (Hungarian).
JER (Ryant et al., DIHARD-II): one-to-one mapping maximising the total Jaccard index; per reference
speaker JER_i = 1 - |ref_i ∩ sys_map(i)| / |ref_i ∪ sys_map(i)| (1 if unmapped); JER = mean_i JER_i.
Cross-checked against pyannote.metrics on Kaggle (tests/crosscheck_der.py).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

STEP = 0.01


def _activity(segs, n_frames):
    labels = sorted({s[2] for s in segs})
    A = np.zeros((len(labels), n_frames), dtype=bool)
    for s, e, spk in segs:
        a, b = int(round(s / STEP)), int(round(e / STEP))
        A[labels.index(spk), max(a, 0):min(b, n_frames)] = True
    return labels, A


def der_jer(ref, hyp, uem_end: float) -> dict:
    n = int(round(uem_end / STEP))
    rl, R = _activity(ref, n)
    hl, H = _activity(hyp, n)
    Rf, Hf = R.astype(np.float32), H.astype(np.float32)
    nref, nsys = R.sum(0), H.sum(0)
    total = float(nref.sum()) * STEP
    if len(rl) and len(hl):
        co = Rf @ Hf.T  # frames where ref i and sys j are both active
        ri, hi = linear_sum_assignment(-co)
        corr_frames = float(co[ri, hi].sum())
        inter = co
        union = R.sum(1)[:, None] + H.sum(1)[None, :] - co
        jac = np.where(union > 0, inter / np.maximum(union, 1), 0)
        jri, jhi = linear_sum_assignment(-jac)
        jmap = dict(zip(jri, jhi))
    else:
        corr_frames, jmap, jac = 0.0, {}, None
    miss = float(np.maximum(nref.astype(int) - nsys, 0).sum()) * STEP
    fa = float(np.maximum(nsys.astype(int) - nref, 0).sum()) * STEP
    conf = float(np.minimum(nref, nsys).sum()) * STEP - corr_frames * STEP
    der = (miss + fa + conf) / total if total > 0 else 0.0
    jers = [1.0 - (jac[i, jmap[i]] if i in jmap else 0.0) for i in range(len(rl))]
    jer = float(np.mean(jers)) if jers else 0.0
    return {"der": der, "jer": jer, "miss": miss, "fa": fa, "conf": conf, "total": total,
            "n_ref_spk": len(rl), "n_hyp_spk": len(hl)}
