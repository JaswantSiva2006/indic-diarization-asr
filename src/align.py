"""Language-agnostic word timestamps for any ASR output via CTC forced alignment.

Most Indic ASR systems (IndicConformer, Sarvam REST) return text without reliable word times, so we
recover them with the multilingual MMS forced-alignment recipe (Pratap et al., 2023, "Scaling Speech
Technology to 1,000+ Languages"):
  1. romanise each word with uroman (Hermjakob et al., 2018) -> works for every Indic script;
  2. run the MMS-300m CTC aligner (trained on 1130 languages with romanised targets);
  3. Viterbi CTC alignment of the romanised character sequence -> per-word start / end.
Words whose romanisation is empty (e.g. pure punctuation) get times interpolated from neighbours.
"""
from __future__ import annotations

import re

import numpy as np
import torch

SR = 16000
ISO3 = {"hi": "hin", "mr": "mar", "gu": "guj", "te": "tel", "ta": "tam", "kn": "kan", "or": "ory",
        "bn": "ben", "pa": "pan", "ml": "mal", "en": "eng", "as": "asm", "ur": "urd"}


class Aligner:
    def __init__(self, model_id: str = "MahmoudAshraf/mms-300m-1130-forced-aligner", device: str | None = None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        import uroman
        from transformers import AutoTokenizer, Wav2Vec2ForCTC
        self.ur = uroman.Uroman()
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id, torch_dtype=self.dtype).to(device).eval()
        self.device = device
        self.vocab = self.tok.get_vocab()
        self.blank = self.vocab.get("<blank>", self.vocab.get(self.tok.pad_token, 0))
        self.frame_sec = 0.02

    def romanize(self, words: list[str], lang: str) -> list[list[int]]:
        out = []
        for w in words:
            r = self.ur.romanize_string(w, lcode=ISO3.get(lang)).lower()
            r = re.sub(r"[^a-z' ]", "", r).replace(" ", "")
            out.append([self.vocab[c] for c in r if c in self.vocab])
        return out

    @torch.no_grad()
    def emissions(self, x: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(x).to(self.device, self.dtype).unsqueeze(0)
        t = (t - t.mean()) / (t.std() + 1e-5)
        return torch.log_softmax(self.model(t).logits[0].float(), -1).cpu().numpy()

    def align(self, x: np.ndarray, words: list[str], lang: str, offset: float = 0.0) -> list[tuple[float, float]]:
        if not words:
            return []
        toks = self.romanize(words, lang)
        flat = [t for w in toks for t in w]
        dur = len(x) / SR
        if not flat or len(x) < SR * 0.1:
            return _uniform(words, offset, offset + dur)
        em = self.emissions(x)
        if len(flat) * 2 + 1 > len(em) * 2:  # too many targets for the frames: give up gracefully
            return _uniform(words, offset, offset + dur)
        spans = _ctc_viterbi(em, flat, self.blank)
        if spans is None:
            return _uniform(words, offset, offset + dur)
        times: list[tuple[float, float] | None] = []
        k = 0
        for w in toks:
            if not w:
                times.append(None)
                continue
            s = spans[k][0] * self.frame_sec + offset
            e = (spans[k + len(w) - 1][1] + 1) * self.frame_sec + offset
            times.append((s, e))
            k += len(w)
        return _fill(times, offset, offset + dur)


def _uniform(words, s, e):
    step = (e - s) / max(len(words), 1)
    return [(s + i * step, s + (i + 1) * step) for i in range(len(words))]


def _fill(times, s0, e0):
    out = list(times)
    for i, t in enumerate(out):
        if t is None:
            prev_e = next((out[j][1] for j in range(i - 1, -1, -1) if out[j] is not None), s0)
            next_s = next((times[j][0] for j in range(i + 1, len(times)) if times[j] is not None), e0)
            out[i] = (prev_e, max(prev_e, next_s))
    return out


def _ctc_viterbi(em: np.ndarray, tokens: list[int], blank: int):
    """Standard CTC Viterbi alignment. Returns per-token (first_frame, last_frame) or None."""
    T = em.shape[0]
    ext = [blank]
    for t in tokens:
        ext += [t, blank]
    S = len(ext)
    ext = np.array(ext)
    neg = -1e30
    dp = np.full(S, neg)
    dp[0] = em[0, ext[0]]
    if S > 1:
        dp[1] = em[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)  # 0: stay, 1: from s-1, 2: from s-2
    can_skip = np.zeros(S, dtype=bool)
    can_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    for t in range(1, T):
        stay = dp
        prev1 = np.concatenate([[neg], dp[:-1]])
        prev2 = np.where(can_skip, np.concatenate([[neg, neg], dp[:-2]]), neg)
        stacked = np.stack([stay, prev1, prev2])
        arg = np.argmax(stacked, axis=0)
        dp = stacked[arg, np.arange(S)] + em[t, ext]
        back[t] = arg
    end = S - 1 if S == 1 or dp[S - 1] >= dp[S - 2] else S - 2
    if dp[end] <= neg / 2:
        return None
    path = np.zeros(T, dtype=np.int64)
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans = []
    for k in range(len(tokens)):
        frames = np.nonzero(path == 2 * k + 1)[0]
        if len(frames) == 0:
            return None
        spans.append((int(frames[0]), int(frames[-1])))
    return spans
