"""ASR backends with a common interface:  backend.transcribe(list_of_16k_float32_arrays, lang) -> list[str]

  whisper        openai/whisper-large-v3 (HF transformers, fp16, batched)          - generic multilingual
  indicconformer ai4bharat/indic-conformer-600m-multilingual (CTC / RNNT decoding)  - open Indic SOTA
  sarvam         Sarvam AI Saaras REST API (<= 30 s per request)                    - commercial Indic
"""
from __future__ import annotations

import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

SR = 16000

WHISPER_LANGS = {"hi", "mr", "gu", "te", "ta", "kn", "bn", "pa", "ml", "ur", "en", "ne", "as", "sa", "sd"}
SARVAM_LANG = {"hi": "hi-IN", "mr": "mr-IN", "gu": "gu-IN", "te": "te-IN", "ta": "ta-IN", "kn": "kn-IN",
               "or": "od-IN", "bn": "bn-IN", "pa": "pa-IN", "ml": "ml-IN", "en": "en-IN", "as": "as-IN",
               "ur": "ur-IN", "ne": "ne-IN", "sa": "sa-IN", "kok": "kok-IN", "mai": "mai-IN", "doi": "doi-IN",
               "brx": "brx-IN", "ks": "ks-IN", "mni": "mni-IN", "sat": "sat-IN", "sd": "sd-IN"}


class WhisperASR:
    name = "whisper-large-v3"

    def __init__(self, model_id: str = "openai/whisper-large-v3", device: str = "cuda", batch_size: int = 16):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.proc = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.float16).to(device).eval()
        self.device, self.bs = device, batch_size

    @torch.no_grad()
    def transcribe(self, wavs: list[np.ndarray], lang: str) -> list[str]:
        out: list[str] = []
        # sort by length for efficient batching, restore order afterwards
        order = sorted(range(len(wavs)), key=lambda i: len(wavs[i]))
        res: dict[int, str] = {}
        for k in range(0, len(order), self.bs):
            idx = order[k:k + self.bs]
            feats = self.proc([wavs[i] for i in idx], sampling_rate=SR, return_tensors="pt").input_features
            gen_kw = {"task": "transcribe", "num_beams": 1, "max_new_tokens": 440,
                      "no_repeat_ngram_size": 0, "condition_on_prev_tokens": False}
            if lang in WHISPER_LANGS:
                gen_kw["language"] = lang
            ids = self.model.generate(feats.to(self.device, torch.float16), **gen_kw)
            for i, t in zip(idx, self.proc.batch_decode(ids, skip_special_tokens=True)):
                res[i] = t.strip()
        out = [res[i] for i in range(len(wavs))]
        return out


class IndicConformerASR:
    name = "indicconformer-600m"

    def __init__(self, model_id: str = "ai4bharat/indic-conformer-600m-multilingual", decoding: str = "rnnt",
                 device: str = "cuda"):
        import onnxruntime as ort
        from transformers import AutoModel
        try:  # make pip-installed CUDA/cuDNN libraries visible to onnxruntime-gpu
            ort.preload_dlls()
        except Exception as e:  # noqa: BLE001
            print("preload_dlls failed", repr(e)[:200])
        # The repo's own from_pretrained() loads from the symlinked HF cache, which recent onnxruntime
        # rejects for external-data ONNX files ("External data path escapes model directory").
        # Download into a real directory and build the model class directly from it.
        import json as _json
        from huggingface_hub import snapshot_download
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        loc = snapshot_download(model_id, local_dir=os.environ.get("INDICCONF_DIR", "/tmp/indicconformer"))
        cfg = {k: v for k, v in _json.load(open(os.path.join(loc, "config.json"))).items() if k != "auto_map"}
        cfg_cls = get_class_from_dynamic_module("model_onnx.IndicASRConfig", model_id)
        mdl_cls = get_class_from_dynamic_module("model_onnx.IndicASRModel", model_id)
        self.model = mdl_cls(cfg_cls(ts_folder=loc, **cfg))
        enc = getattr(self.model, "models", {}).get("encoder")
        print("IndicConformer encoder providers:", enc.get_providers() if enc is not None else None, flush=True)
        self.decoding = decoding
        self.name = f"indicconformer-600m-{decoding}"

    @torch.no_grad()
    def language_scores(self, wavs: list[np.ndarray], langs: list[str]) -> dict[str, float]:
        """ASR-acoustic language score: the CTC head is one softmax over the union of all languages'
        token sets; per frame, the log-probability mass falling on language L's tokens
        (logsumexp over L's mask, blank shared by all) measures how well L explains the audio.
        Summed over frames of a few speech windows."""
        m = self.model
        tot = {lg: 0.0 for lg in langs}
        for w in wavs:
            if len(w) < SR:
                continue
            enc, _ = m.encode(torch.from_numpy(np.ascontiguousarray(w)).float().unsqueeze(0))
            lp = m.models["ctc_decoder"].run(["logprobs"], {"encoder_output": enc})[0][0]  # (T, V)
            lp = torch.from_numpy(lp).log_softmax(-1)
            for lg in langs:
                if lg in m.language_masks:
                    mask = torch.tensor(m.language_masks[lg])
                    tot[lg] += float(torch.logsumexp(lp[:, mask], dim=-1).sum())
                else:
                    tot[lg] = -1e18
        return tot

    @torch.no_grad()
    def language_votes(self, wavs: list[np.ndarray]) -> dict[str, int]:
        """Unconstrained greedy CTC over the union vocabulary: count, per language, the non-blank frames
        whose arg-max token belongs to that language's token set. Unlike summed log-mass this is not
        inflated by the size of a language's token set (each frame casts exactly one vote)."""
        m = self.model
        masks = {lg: np.asarray(mk, dtype=bool).reshape(-1) for lg, mk in m.language_masks.items()}
        votes = {lg: 0 for lg in masks}
        for w in wavs:
            if len(w) < SR:
                continue
            enc, _ = m.encode(torch.from_numpy(np.ascontiguousarray(w)).float().unsqueeze(0))
            lp = m.models["ctc_decoder"].run(["logprobs"], {"encoder_output": enc})[0][0]  # (T, V)
            arg = np.asarray(lp).argmax(-1)
            blank = np.bincount(arg).argmax()  # CTC blank dominates the frame-wise arg-max
            for tok in arg[arg != blank]:
                for lg, mk in masks.items():
                    if tok < len(mk) and mk[tok]:
                        votes[lg] += 1
        return votes

    @torch.no_grad()
    def transcribe(self, wavs: list[np.ndarray], lang: str) -> list[str]:
        out = []
        for w in wavs:
            if len(w) < SR * 0.2:
                out.append("")
                continue
            t = torch.from_numpy(np.ascontiguousarray(w)).float().unsqueeze(0)
            try:
                txt = self.model(t, lang, self.decoding)
            except Exception as e:  # noqa: BLE001
                print("indicconformer error", repr(e)[:200])
                txt = ""
            out.append(txt if isinstance(txt, str) else str(txt))
        return out


class SarvamASR:
    """Sarvam Saaras REST API. One request per <=30 s segment, run with a small thread pool."""

    def __init__(self, model: str = "saaras:v4", mode: str | None = "transcribe", key_path: str | None = None,
                 workers: int = 6):
        import requests  # noqa: F401
        key = os.environ.get("SARVAM_API_KEY")
        if not key and key_path:
            key = open(key_path).read().strip()
        assert key, "Sarvam API key missing"
        self._key, self.model, self.mode, self.workers = key, model, mode, workers
        self.name = f"sarvam-{model.replace(':', '-')}"
        self.url = "https://api.sarvam.ai/speech-to-text"

    def _one(self, w: np.ndarray, lang: str) -> str:
        import requests
        import soundfile as sf
        if len(w) < SR * 0.2:
            return ""
        buf = io.BytesIO()
        sf.write(buf, w, SR, format="WAV", subtype="PCM_16")
        data = {"model": self.model, "language_code": SARVAM_LANG.get(lang, "unknown")}
        if self.mode:
            data["mode"] = self.mode
        for attempt in range(6):
            try:
                r = requests.post(self.url, headers={"api-subscription-key": self._key},
                                  files={"file": ("a.wav", buf.getvalue(), "audio/wav")}, data=data, timeout=120)
                if r.status_code == 200:
                    return (r.json().get("transcript") or "").strip()
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    continue
                print("sarvam error", r.status_code, r.text[:300], flush=True)
                if r.status_code in (401, 402, 403) or "credit" in r.text.lower() or "quota" in r.text.lower():
                    raise RuntimeError(f"Sarvam billing/auth error {r.status_code}: stop to save budget")
                return ""
            except RuntimeError:
                raise
            except Exception as e:  # noqa: BLE001
                print("sarvam exception", repr(e)[:200])
                time.sleep(2 ** attempt)
        return ""

    def transcribe(self, wavs: list[np.ndarray], lang: str) -> list[str]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda w: self._one(w, lang), wavs))


def make_asr(name: str, **kw):
    if name == "whisper":
        return WhisperASR(**kw)
    if name.startswith("indicconformer"):
        return IndicConformerASR(decoding=kw.pop("decoding", "rnnt"), **kw)
    if name.startswith("sarvam"):
        return SarvamASR(**kw)
    raise ValueError(name)
