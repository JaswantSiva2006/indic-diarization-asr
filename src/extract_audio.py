"""Step 1: download each YouTube window and store it as 16 kHz mono WAV.

Strategy (fastest first):
  1. resolve the bestaudio stream URL with yt-dlp, then let ffmpeg seek into it over HTTP
     and decode only [start_sec, end_sec]  -> no full-file download;
  2. fall back to yt-dlp --download-sections;
  3. fall back to downloading the whole audio track and trimming locally.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SR = 16000


def clip_id(row: dict) -> str:
    return f"{row['video_id']}_{int(float(row['start_sec']))}_{int(float(row['end_sec']))}"


def _run(cmd: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _ffmpeg_trim(src: str, start: float, end: float, out: Path, headers: str | None = None) -> bool:
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if headers:
        cmd += ["-headers", headers]
    cmd += ["-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", src, "-vn", "-ac", "1", "-ar", str(SR),
            "-sample_fmt", "s16", str(out)]
    r = _run(cmd)
    return r.returncode == 0 and out.exists() and out.stat().st_size > 1000


def _wav_duration(p: Path) -> float:
    return (p.stat().st_size - 44) / (2 * SR)


def extract_one(row: dict, out_dir: Path, cookies: str | None = None) -> dict:
    cid = clip_id(row)
    out = out_dir / f"{cid}.wav"
    start, end = float(row["start_sec"]), float(row["end_sec"])
    want = end - start
    if out.exists() and abs(_wav_duration(out) - want) < 1.0:
        return {"clip_id": cid, "status": "cached", "method": "cache", "dur": _wav_duration(out)}
    base = ["yt-dlp", "--no-playlist", "--quiet", "--no-warnings", "-f", "bestaudio/best"]
    if cookies:
        base += ["--cookies", cookies]
    url = row["youtube_link"]
    errors = []

    # 1) stream URL + ffmpeg HTTP seek
    try:
        r = _run(base + ["-j", url], timeout=300)
        if r.returncode == 0:
            info = json.loads(r.stdout.splitlines()[-1])
            hdrs = "".join(f"{k}: {v}\r\n" for k, v in (info.get("http_headers") or {}).items())
            if _ffmpeg_trim(info["url"], start, end, out, hdrs) and abs(_wav_duration(out) - want) < 2.0:
                return {"clip_id": cid, "status": "ok", "method": "stream_seek", "dur": _wav_duration(out)}
        errors.append(("stream_seek", r.stderr[-400:]))
    except Exception as e:  # noqa: BLE001
        errors.append(("stream_seek", repr(e)))

    # 2) / 3) download (section or whole) then trim
    with tempfile.TemporaryDirectory() as td:
        for method, extra in (("sections", ["--download-sections", f"*{start}-{end}"]), ("full", [])):
            try:
                r = _run(base + extra + ["-o", f"{td}/{method}.%(ext)s", url], timeout=1800)
                files = list(Path(td).glob(f"{method}.*"))
                if r.returncode == 0 and files:
                    s, e = (0.0, want) if method == "sections" else (start, end)
                    if _ffmpeg_trim(str(files[0]), s, e, out) and abs(_wav_duration(out) - want) < 2.0:
                        return {"clip_id": cid, "status": "ok", "method": method, "dur": _wav_duration(out)}
                errors.append((method, r.stderr[-400:]))
            except Exception as e:  # noqa: BLE001
                errors.append((method, repr(e)))
    return {"clip_id": cid, "status": "failed", "errors": errors}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cookies", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    assert shutil.which("ffmpeg"), "ffmpeg not on PATH"
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))[: a.limit]
    results = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(extract_one, r, out_dir, a.cookies): r for r in rows}
        for f in as_completed(futs):
            res = f.result()
            results.append(res)
            print(res["clip_id"], res["status"], res.get("method"), flush=True)
    ok = sum(r["status"] != "failed" for r in results)
    print(f"extracted {ok}/{len(rows)}")
    with open(out_dir / "extract_manifest.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
