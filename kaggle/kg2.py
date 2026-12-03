"""Run the Kaggle CLI (or one of our helper scripts) as the SECOND Kaggle account.
Usage: python kg2.py kaggle <cli args...>      |   python kg2.py script.py <args...>
The token is read from ~/.kaggle/access_token_2 and passed via KAGGLE_API_TOKEN (never printed)."""
import os
import runpy
import sys
from pathlib import Path

os.environ["KAGGLE_API_TOKEN"] = (Path.home() / ".kaggle" / "access_token_2").read_text().strip()
os.environ["KAGGLE_ACCOUNT"] = "2"
os.environ["KAGGLE_OWNER"] = "jaswantsed24b011"
target, rest = sys.argv[1], sys.argv[2:]
if target == "kaggle":
    sys.argv = ["kaggle", *rest]
    runpy.run_module("kaggle", run_name="__main__")
else:
    sys.argv = [target, *rest]
    runpy.run_path(target, run_name="__main__")
