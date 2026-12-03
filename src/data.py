"""Parsing of youtube_segments.csv into reference diarization / transcripts.

The CSV stores, per clip:
  diarization_segments: "Speaker A [1.29-2.81] | Speaker B [3.25-4.83] | ..."
  asr_segments:         "[1.29-2.81] text | [3.25-4.83] text | ..."
Both lists share boundaries and order, so the n-th text belongs to the n-th speaker turn.
All times are relative to start_sec of the clip.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

_DIAR_RE = re.compile(r"Speaker\s+(\S+)\s*\[\s*([\d.]+)\s*-\s*([\d.]+)\s*\]")
_ASR_RE = re.compile(r"^\s*\[\s*([\d.]+)\s*-\s*([\d.]+)\s*\]\s*(.*)$", re.S)


@dataclass
class Turn:
    speaker: str
    start: float
    end: float
    text: str = ""


@dataclass
class Clip:
    clip_id: str
    video_id: str
    url: str
    start_sec: float
    end_sec: float
    turns: list[Turn] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end_sec - self.start_sec

    @property
    def speakers(self) -> list[str]:
        return sorted({t.speaker for t in self.turns})

    @property
    def script(self) -> str:
        return dominant_script(" ".join(t.text for t in self.turns))


def clip_id_of(video_id: str, start: float, end: float) -> str:
    return f"{video_id}_{int(float(start))}_{int(float(end))}"


def _split_asr(s: str) -> list[tuple[float, float, str]]:
    # split on " | " only where the next chunk starts with a timestamp, so '|' inside text is safe
    parts = re.split(r"\s*\|\s*(?=\[\s*[\d.]+\s*-\s*[\d.]+\s*\])", s.strip())
    out = []
    for p in parts:
        m = _ASR_RE.match(p)
        if m:
            out.append((float(m.group(1)), float(m.group(2)), m.group(3).strip()))
    return out


def load_clips(csv_path: str) -> list[Clip]:
    clips = []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            diar = [(m.group(1), float(m.group(2)), float(m.group(3)))
                    for m in _DIAR_RE.finditer(row["diarization_segments"])]
            asr = _split_asr(row["asr_segments"])
            turns = []
            for i, (spk, s, e) in enumerate(diar):
                text = ""
                if i < len(asr) and abs(asr[i][0] - s) < 0.05 and abs(asr[i][1] - e) < 0.05:
                    text = asr[i][2]
                else:  # fall back to time matching
                    cands = [a for a in asr if abs(a[0] - s) < 0.05 and abs(a[1] - e) < 0.05]
                    text = cands[0][2] if cands else ""
                turns.append(Turn(spk, s, e, text))
            clips.append(Clip(clip_id_of(row["video_id"], row["start_sec"], row["end_sec"]), row["video_id"],
                              row["youtube_link"], float(row["start_sec"]), float(row["end_sec"]), turns))
    return clips


# ---------------------------------------------------------------- scripts / languages
_SCRIPT_RANGES = {
    "Devanagari": (0x0900, 0x097F), "Bengali": (0x0980, 0x09FF), "Gurmukhi": (0x0A00, 0x0A7F),
    "Gujarati": (0x0A80, 0x0AFF), "Odia": (0x0B00, 0x0B7F), "Tamil": (0x0B80, 0x0BFF),
    "Telugu": (0x0C00, 0x0C7F), "Kannada": (0x0C80, 0x0CFF), "Malayalam": (0x0D00, 0x0D7F),
    "Arabic": (0x0600, 0x06FF), "Latin": (0x0041, 0x007A),
}


def char_script(ch: str) -> str | None:
    o = ord(ch)
    for name, (a, b) in _SCRIPT_RANGES.items():
        if a <= o <= b:
            return name
    if "LATIN" in unicodedata.name(ch, ""):
        return "Latin"
    return None


def dominant_script(text: str) -> str:
    text = re.sub(r"\([^)]*\)", " ", text)  # ignore the (english) glosses
    c = Counter(s for s in map(char_script, text) if s)
    return c.most_common(1)[0][0] if c else "Unknown"
