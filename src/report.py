"""Build the results tables from evaluate.py outputs (no pandas needed).

Writes into RESULTS_DIR:
  summary_table.md     corpus-level DER / JER / SpkAcc / cpWER / cpCER / WER / WDER per system
  per_video_B__vs__I.csvbaseline vs improved per video, with deltas (if --pairs given)
  by_language.csv      corpus-level metrics per language for every system
Usage: python report.py RESULTS_DIR [--view norm] [--pairs BASE:IMPR ...] [--tag _subset]
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

SCRIPT_LANG = {"Devanagari": "Hindi/Marathi", "Gujarati": "Gujarati", "Telugu": "Telugu", "Tamil": "Tamil",
               "Kannada": "Kannada", "Odia": "Odia", "Bengali": "Bengali", "Gurmukhi": "Punjabi",
               "Malayalam": "Malayalam"}


def load(path: Path) -> list[dict]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def corpus(rows: list[dict]) -> dict:
    tot = sum(r["total"] for r in rows) or 1e-9
    out = {"clips": len(rows),
           "DER": sum(r["der"] * r["total"] for r in rows) / tot,
           "JER": st.mean(r["jer"] for r in rows),
           "SpkAcc": st.mean(float(r["n_ref_spk"] == r["n_hyp_spk"]) for r in rows),
           "SpkMAE": st.mean(abs(r["n_ref_spk"] - r["n_hyp_spk"]) for r in rows)}
    if "cp_err" in rows[0]:
        out.update({"cpWER": sum(r["cp_err"] for r in rows) / sum(r["cp_n"] for r in rows),
                    "cpCER": sum(r["cpc_err"] for r in rows) / sum(r["cpc_n"] for r in rows),
                    "WER": sum(r["wer_err"] for r in rows) / sum(r["wer_n"] for r in rows),
                    "WDER": sum(r["wder_wrong"] for r in rows) / max(sum(r["wder_n"] for r in rows), 1)})
    return out


def fmt_table(rows: list[dict], cols: list[str]) -> str:
    pct = {"DER", "JER", "SpkAcc", "cpWER", "cpCER", "WER", "WDER"}
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(f"{100 * v:.2f}" if c in pct and isinstance(v, float) else
                         (f"{v:.2f}" if isinstance(v, float) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--view", default="norm")
    ap.add_argument("--tag", default="")
    ap.add_argument("--pairs", nargs="*", default=[], help="BASE:IMPROVED system names")
    a = ap.parse_args()
    R = Path(a.results)
    diar = {f.stem[5:-len(a.tag)] if a.tag else f.stem[5:]: load(f)
            for f in sorted(R.glob(f"diar_*{a.tag}.csv")) if a.tag or not f.stem.endswith("_saaras_subset")}
    asr = {}
    for f in sorted(R.glob(f"asr_*_{a.view}{a.tag}.csv")):
        name = f.stem[4:-len(f"_{a.view}{a.tag}")]
        asr[name] = load(f)
    summary = [{"system": k, "kind": "diarization", **corpus(v)} for k, v in diar.items()]
    summary += [{"system": k, "kind": "diar+ASR", **corpus(v)} for k, v in asr.items() if v]
    cols = ["system", "kind", "clips", "DER", "JER", "SpkAcc", "SpkMAE", "cpWER", "cpCER", "WER", "WDER"]
    md = fmt_table(summary, cols)
    (R / f"summary_table{a.tag}_{a.view}.md").write_text(md, encoding="utf-8")
    print(md)
    # per language
    by = []
    for name, rows in {**{k: v for k, v in diar.items()}, **asr}.items():
        groups = defaultdict(list)
        for r in rows:
            groups[SCRIPT_LANG.get(r["script"], r["script"])].append(r)
        for lang, g in sorted(groups.items()):
            by.append({"system": name, "language": lang, **corpus(g)})
    if by:
        keys = sorted({k for r in by for k in r}, key=lambda k: (k not in ("system", "language", "clips"), k))
        with open(R / f"by_language{a.tag}_{a.view}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows(by)
    # baseline vs improved per video
    for pair in a.pairs:
        b, i = pair.split(":")
        B = {r["clip_id"]: r for r in (asr.get(b) or diar.get(b) or [])}
        I = {r["clip_id"]: r for r in (asr.get(i) or diar.get(i) or [])}
        metrics = [m for m in ("der", "jer", "cpwer", "wder", "wer", "cpcer") if B and m in next(iter(B.values()))]
        rows = []
        for cid in sorted(set(B) & set(I)):
            row = {"clip_id": cid, "language": SCRIPT_LANG.get(B[cid]["script"], B[cid]["script"]),
                   "dur": B[cid]["dur"], "n_ref_spk": B[cid]["n_ref_spk"],
                   "n_spk_base": B[cid]["n_hyp_spk"], "n_spk_impr": I[cid]["n_hyp_spk"]}
            for m in metrics:
                row[f"{m}_base"], row[f"{m}_impr"] = B[cid][m], I[cid][m]
                row[f"{m}_delta"] = round(I[cid][m] - B[cid][m], 5)
            rows.append(row)
        if rows:
            out = R / f"per_video_{b}__vs__{i}{a.tag}.csv"
            with open(out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            for m in metrics:
                d = [r[f"{m}_delta"] for r in rows]
                print(f"{b} -> {i} {m}: better on {sum(x < 0 for x in d)}/{len(d)} clips, "
                      f"worse on {sum(x > 0 for x in d)}, median delta {st.median(d):+.4f}")


if __name__ == "__main__":
    main()
