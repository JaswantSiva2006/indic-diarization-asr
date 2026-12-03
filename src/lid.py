"""Clip-level spoken language identification with MMS-LID (Pratap et al., 2023).

The pipeline never looks at reference transcripts, so it needs its own language decision
(IndicConformer and Whisper both take a language code). We score several 10 s windows of the clip,
average the log-probabilities and take the argmax restricted to the languages Sarvam targets
(22 scheduled Indian languages + English), which removes confusions with e.g. Nepali/Urdu dialects
that are not plausible here but leaves the decision fully data-driven.
"""
from __future__ import annotations

import numpy as np
import torch

# ISO 639-3 (MMS labels) -> ISO 639-1-ish codes used by IndicConformer / Whisper / Sarvam
MMS_TO_CODE = {
    "hin": "hi", "mar": "mr", "guj": "gu", "tel": "te", "tam": "ta", "kan": "kn", "ory": "or",
    "ben": "bn", "pan": "pa", "mal": "ml", "asm": "as", "urd": "ur", "eng": "en", "npi": "ne",
    "san": "sa", "snd": "sd", "kas": "ks", "mai": "mai", "kok": "kok", "doi": "doi", "mni": "mni",
    "sat": "sat", "brx": "brx",
}


class MMSLid:
    def __init__(self, model_id: str = "facebook/mms-lid-256", device: str = "cuda"):
        from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
        self.fe = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(model_id).to(device).eval()
        self.device = device
        id2label = self.model.config.id2label
        self.allowed = [i for i, lab in id2label.items() if lab in MMS_TO_CODE]
        self.labels = id2label

    @torch.no_grad()
    def __call__(self, x: np.ndarray, sr: int = 16000, win: float = 10.0, n_win: int = 8) -> tuple[str, dict]:
        n = int(win * sr)
        if len(x) <= n:
            starts = [0]
        else:
            starts = np.linspace(0, len(x) - n, num=min(n_win, max(1, len(x) // n))).astype(int).tolist()
        logp = None
        for s in starts:
            chunk = x[s:s + n]
            if np.sqrt(np.mean(chunk ** 2)) < 1e-3:  # skip silence
                continue
            inp = self.fe(chunk, sampling_rate=sr, return_tensors="pt").to(self.device)
            lp = torch.log_softmax(self.model(**inp).logits[0].float(), -1).cpu().numpy()
            logp = lp if logp is None else logp + lp
        if logp is None:
            return "hi", {}
        best = max(self.allowed, key=lambda i: logp[i])
        top = sorted(self.allowed, key=lambda i: -logp[i])[:3]
        return MMS_TO_CODE[self.labels[best]], {self.labels[i]: float(logp[i]) for i in top}
