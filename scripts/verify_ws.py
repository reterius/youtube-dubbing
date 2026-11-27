#!/usr/bin/env python3
import json
from pathlib import Path
import sys

vid = sys.argv[1] if len(sys.argv) > 1 else "w0sdcrX_rck"
base = Path(f"/opt/yt-dub-local/workspace/{vid}")
print("exists", base.exists())
for p in sorted(base.iterdir()) if base.exists() else []:
    print(p.name, p.stat().st_size)
merged = base / "merged_segments.json"
if merged.exists():
    d = json.loads(merged.read_text(encoding="utf-8"))
    print("segments", len(d))
    if d:
        print("first", d[0].get("start_sec"), d[0].get("text", "")[:80])
        print("last", d[-1].get("start_sec"), d[-1].get("text", "")[:80])
