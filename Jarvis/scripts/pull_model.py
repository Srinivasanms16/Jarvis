import json
import sys
import time

import requests

model = sys.argv[1] if len(sys.argv) > 1 else "qwen3-vl:2b-instruct"
last, t = -1, time.time()
with requests.post("http://localhost:11434/api/pull", json={"model": model, "stream": True}, stream=True, timeout=(5, 3600)) as r:
    for line in r.iter_lines():
        if not line:
            continue
        e = json.loads(line)
        if e.get("error"):
            print("ERROR", e["error"], flush=True)
            sys.exit(1)
        if e.get("total") and e.get("completed") is not None:
            pct = int(e["completed"] * 100 / e["total"])
            if e["total"] > 50 * 2**20 and pct // 10 != last // 10:
                print(f"{pct}% of {e['total'] / 2**30:.2f} GB ({time.time() - t:.0f}s)", flush=True)
                last = pct
        elif e.get("status") and "pulling" not in e["status"]:
            print(e["status"], flush=True)
print(f"done in {time.time() - t:.0f}s", flush=True)
