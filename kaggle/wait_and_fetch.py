"""Poll a Kaggle kernel until it finishes, then download its output.

Usage: python kaggle_jobs/wait_and_fetch.py <user>/<kernel-slug> <out_dir> [poll_seconds]
"""
import sys
import time

from kaggle.api.kaggle_api_extended import KaggleApi

ref, out_dir = sys.argv[1], sys.argv[2]
poll = int(sys.argv[3]) if len(sys.argv) > 3 else 20

api = KaggleApi()
api.authenticate()

last = None
while True:
    resp = api.kernels_status(ref)
    status = str(getattr(resp, "status", resp)).split(".")[-1].lower()
    if status != last:
        print(time.strftime("%H:%M:%S"), "status:", status, flush=True)
        last = status
    if status in ("complete", "error", "cancelacknowledged", "cancelrequested"):
        msg = getattr(resp, "failure_message", None)
        if msg:
            print("failure:", msg, flush=True)
        break
    time.sleep(poll)

api.kernels_output(ref, path=out_dir, force=True)
print("output saved to", out_dir, flush=True)
