"""Build the results tables from evaluate.py outputs.

Writes:
  results/summary_table.md        corpus-level DER / JER / SpkAcc / cpWER / cpCER / WER / WDER per system
  results/per_video.csv           per model per video metrics (long format)
  results/per_video_wide.csv      baseline vs improved side by side per video
  results/by_language.csv         corpus-level metrics per script / language
Usage: python report.py RESULTS_DIR [--baseline NAME] [--improved NAME]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SCRIPT_LANG = {"Devanagari": "Hindi/Marathi", "Gujarati": "Gujarati", "Telugu": "Telugu", "Tamil": "Tamil",
               "Kannada": "Kannada", "Odia": "Odia", "Bengali": "Bengali", "Gurmukhi": "Punjabi",
               "Malayalam": "Malayalam"}


def corpus(df: pd.DataFrame) -> dict:
    out = {"clips": len(df)}
    if "total" in df:  # diarization-only frame
        out["DER"] = (df.der * df.total).sum() / df.total.sum()
    else:
        out["DER"] = (df.der * df.dur).sum() / df.dur.sum()  # duration-weighted approximation
    out["JER"] = df.jer.mean()
    out["SpkAcc"] = (df.n_ref_spk == df.n_hyp_spk).mean()
    out["SpkMAE"] = (df.n_ref_spk - df.n_hyp_spk).abs().mean()
    if "cp_err" in df:
        out["cpWER"] = df.cp_err.sum() / df.cp_n.sum()
        out["cpCER"] = df.cpc_err.sum() / df.cpc_n.sum()
        out["WER"] = df.wer_err.sum() / df.wer_n.sum()
        out["WDER"] = df.wder_wrong.sum() / max(df.wder_n.sum(), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--improved", default=None)
    ap.add_argument("--view", default="norm")
    a = ap.parse_args()
    R = Path(a.results)
    frames = []
    for f in sorted(R.glob(f"asr_*_{a.view}.csv")):
        frames.append(pd.read_csv(f))
    diar_frames = [pd.read_csv(f) for f in sorted(R.glob("diar_*.csv"))]
    rows = []
    for df in diar_frames:
        rows.append({"system": df.system.iloc[0], "kind": "diarization", **corpus(df)})
    for df in frames:
        rows.append({"system": df.system.iloc[0], "kind": "diar+asr", **corpus(df)})
    summ = pd.DataFrame(rows)
    pct = [c for c in ["DER", "JER", "SpkAcc", "cpWER", "cpCER", "WER", "WDER"] if c in summ]
    show = summ.copy()
    for c in pct:
        show[c] = (100 * show[c]).round(2)
    if "SpkMAE" in show:
        show["SpkMAE"] = show.SpkMAE.round(2)
    (R / "summary_table.md").write_text(show.to_markdown(index=False))
    print(show.to_string(index=False))
    if frames:
        allv = pd.concat(frames)
        allv.to_csv(R / "per_video.csv", index=False)
        by = []
        for (sysn, scr), g in allv.groupby(["system", "script"]):
            by.append({"system": sysn, "language": SCRIPT_LANG.get(scr, scr), **corpus(g)})
        pd.DataFrame(by).to_csv(R / "by_language.csv", index=False)
        if a.baseline and a.improved:
            cols = ["der", "jer", "cpwer", "wder", "wer", "cpcer", "n_ref_spk", "n_hyp_spk"]
            b = allv[allv.system == a.baseline].set_index("clip_id")[cols + ["script", "dur"]]
            i = allv[allv.system == a.improved].set_index("clip_id")[cols]
            w = b.join(i, lsuffix="_base", rsuffix="_impr")
            for c in ["der", "jer", "cpwer", "wder"]:
                w[f"{c}_delta"] = w[f"{c}_impr"] - w[f"{c}_base"]
            w.to_csv(R / "per_video_wide.csv")
            for c in ["der", "jer", "cpwer", "wder"]:
                print(f"{c}: improved on {(w[f'{c}_delta'] < 0).mean():.0%} of clips, "
                      f"median delta {w[f'{c}_delta'].median():+.4f}")


if __name__ == "__main__":
    main()
