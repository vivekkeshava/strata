"""Run Headroom's compress() in its own venv. stdin: {"messages", "kwargs"} -> stdout JSON."""
import json
import sys
import time

import headroom

req = json.load(sys.stdin)
t0 = time.perf_counter()
res = headroom.compress(req["messages"], **req.get("kwargs", {}))
ms = (time.perf_counter() - t0) * 1000
json.dump({"messages": res.messages, "ms": ms, "transforms": res.transforms_applied}, sys.stdout)
