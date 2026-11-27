#!/usr/bin/env python3
import json
from pathlib import Path
import sys

p = Path(sys.argv[1] if len(sys.argv) > 1 else "workspace/w0sdcrX_rck/translated_segments.json")
d = json.loads(p.read_text(encoding="utf-8"))
texts = [(s.get("text_en") or "").strip() for s in d]
chars = sum(len(t) for t in texts)
words = sum(len(t.split()) for t in texts)
print("segments", len(d))
print("chars", chars)
print("words", words)
