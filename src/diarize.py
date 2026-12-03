"""Run a diarization system over every clip and write one RTTM per clip.

Backends (each may need its own environment, see the notebook):
  pyannote-3.1        pyannote/speaker-diarization-3.1            (Bredin 2023; Plaquet & Bredin 2023)
  pyannote-community1 pyannote/speaker-diarization-community-1    (pyannote.audio 4, VBx clustering)
  diarizen            BUT-FIT/diarizen-wavlm-large-s80-md-v2      (Han et al., 2025: WavLM-Conformer EEND + clustering)
  sortformer          NVIDIA Sortformer end-to-end diarizer         (Park et al., 2024)

Usage: python diarize.py --backend pyannote-3.1 --audio-dir A --out-dir O [--hf-token-file F]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from audio import load_wav, write_rttm

PYANNOTE_IDS = {
    "pyannote-3.1": "pyannote/speaker-diarization-3.1",
    "pyannote-community1": "pyannote/speaker-diarization-community-1",
}


def _annotation_to_segs(ann) -> list[tuple[float, float, str]]:
    return [(t.start, t.end, str(lab)) for t, _, lab in ann.itertracks(yield_label=True)]


class PyannoteDiarizer:
    def __init__(self, backend: str, token: str | None, device: str = "cuda", **params):
        from pyannote.audio import Pipeline
        mid = PYANNOTE_IDS[backend]
        try:
            self.pipe = Pipeline.from_pretrained(mid, token=token)
        except TypeError:  # pyannote.audio 3.x
            self.pipe = Pipeline.from_pretrained(mid, use_auth_token=token)
        self.pipe.to(torch.device(device))
        self.params = params

    def __call__(self, x: np.ndarray, **kw) -> dict:
        wav = {"waveform": torch.from_numpy(x).float().unsqueeze(0), "sample_rate": 16000}
        out = self.pipe(wav, **{**self.params, **kw})
        res = {}
        if hasattr(out, "speaker_diarization"):  # pyannote.audio 4.x DiarizeOutput
            res["segs"] = _annotation_to_segs(out.speaker_diarization)
            res["exclusive"] = _annotation_to_segs(out.exclusive_speaker_diarization)
        else:
            res["segs"] = _annotation_to_segs(out)
        return res


def run(backend: str, audio_dir: str, out_dir: str, token: str | None, limit: int | None = None, **params) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "exclusive").mkdir(exist_ok=True)
    diar = PyannoteDiarizer(backend, token, **params)
    wavs = sorted(Path(audio_dir).glob("*.wav"))[:limit]
    timing = {}
    for i, p in enumerate(wavs):
        uri = p.stem
        if (out / f"{uri}.rttm").exists():
            continue
        x = load_wav(p)
        t0 = time.time()
        res = diar(x)
        timing[uri] = {"sec": time.time() - t0, "dur": len(x) / 16000}
        write_rttm(res["segs"], uri, out / f"{uri}.rttm")
        if "exclusive" in res:
            write_rttm(res["exclusive"], uri, out / "exclusive" / f"{uri}.rttm")
        print(f"[{i + 1}/{len(wavs)}] {uri} spk={len({s[2] for s in res['segs']})} "
              f"rtf={timing[uri]['sec'] / timing[uri]['dur']:.3f}", flush=True)
    with open(out / "timing.json", "w") as f:
        json.dump(timing, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=list(PYANNOTE_IDS))
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hf-token-file", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    tok = os.environ.get("HF_TOKEN") or (open(a.hf_token_file).read().strip() if a.hf_token_file else None)
    run(a.backend, a.audio_dir, a.out_dir, tok, a.limit)
