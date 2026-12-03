"""Block until one or more Kaggle kernels reach a terminal state; print their final statuses.
Usage: python wait_status.py user/slug [user/slug ...] [--any]"""
import sys
import time

from kaggle.api.kaggle_api_extended import KaggleApi

refs = [r for r in sys.argv[1:] if not r.startswith("--")]
any_mode = "--any" in sys.argv
api = KaggleApi()
api.authenticate()
done = {}
while True:
    for r in refs:
        if r in done:
            continue
        try:
            st = str(api.kernels_status(r).status).split(".")[-1].lower()
        except Exception as e:  # noqa: BLE001
            st = f"err:{e!r}"[:60]
        if st in ("complete", "error", "cancelacknowledged"):
            done[r] = st
            print(time.strftime("%H:%M:%S"), r, st, flush=True)
    if len(done) == len(refs) or (any_mode and done):
        break
    time.sleep(30)
