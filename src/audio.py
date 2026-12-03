"""Audio helpers: loading, RTTM I/O, segment merging and silence-aware chunking."""
from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 16000


def load_wav(path: str | Path) -> np.ndarray:
    try:
        import soundfile as sf
        x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except ImportError:  # stdlib fallback for 16-bit PCM WAV
        import wave
        with wave.open(str(path)) as w:
            sr, ch = w.getframerate(), w.getnchannels()
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            if ch > 1:
                x = x.reshape(-1, ch)
    assert sr == SR, f"{path}: expected {SR} Hz, got {sr}"
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x


def write_rttm(segs: list[tuple[float, float, str]], uri: str, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for s, e, spk in sorted(segs):
            if e - s > 1e-3:
                f.write(f"SPEAKER {uri} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>\n")


def read_rttm(path: str | Path) -> list[tuple[float, float, str]]:
    segs = []
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if len(p) >= 8 and p[0] == "SPEAKER":
            s, d = float(p[3]), float(p[4])
            segs.append((s, s + d, p[7]))
    return sorted(segs)


def merge_same_speaker(segs: list[tuple[float, float, str]], max_gap: float = 0.5,
                       max_len: float | None = None) -> list[tuple[float, float, str]]:
    """Merge consecutive segments of the same speaker separated by < max_gap seconds."""
    out: list[list] = []
    last_by_spk: dict[str, int] = {}
    for s, e, spk in sorted(segs):
        k = last_by_spk.get(spk)
        if k is not None and s - out[k][1] < max_gap and (max_len is None or e - out[k][0] <= max_len):
            out[k][1] = max(out[k][1], e)
            continue
        out.append([s, e, spk])
        last_by_spk[spk] = len(out) - 1
    return [tuple(x) for x in sorted(out)]


def split_long(x: np.ndarray, start: float, end: float, max_len: float = 29.5,
               min_len: float = 10.0) -> list[tuple[float, float]]:
    """Split [start, end] into pieces <= max_len, cutting at the lowest-energy 100 ms frame."""
    pieces = []
    s = start
    while end - s > max_len:
        lo, hi = s + min_len, s + max_len
        a, b = int(lo * SR), int(hi * SR)
        seg = x[a:b]
        hop = SR // 100
        n = max(1, len(seg) // hop)
        energy = np.array([np.mean(seg[i * hop:(i + 1) * hop] ** 2) for i in range(n)])
        win = 10
        if n > win:
            energy = np.convolve(energy, np.ones(win) / win, mode="same")
        cut = lo + int(np.argmin(energy)) * hop / SR
        pieces.append((s, cut))
        s = cut
    pieces.append((s, end))
    return pieces
