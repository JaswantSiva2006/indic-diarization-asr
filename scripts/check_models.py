import sys

import requests

tok = open(sys.argv[1]).read().strip()
for mid in sys.argv[2:]:
    r = requests.get(f"https://huggingface.co/api/models/{mid}", headers={"Authorization": f"Bearer {tok}"}, timeout=30)
    j = r.json() if r.status_code == 200 else {}
    print(mid, r.status_code, "gated=", j.get("gated"), "lib=", j.get("library_name"),
          "files=", [s["rfilename"] for s in j.get("siblings", [])][:8])
