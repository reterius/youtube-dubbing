#!/usr/bin/env python3
import json
from pathlib import Path
from youtube_transcript_api import YouTubeTranscriptApi

vid = "w0sdcrX_rck"
api = YouTubeTranscriptApi()
tl = api.list(vid)
print("AVAILABLE:")
for t in tl:
    print(f"  code={t.language_code} generated={t.is_generated}")

try:
    tr = tl.find_manually_created_transcript(["tr"])
    kind = "manual"
except Exception:
    tr = tl.find_generated_transcript(["tr"])
    kind = "generated"

fetched = tr.fetch()
snippets = list(getattr(fetched, "snippets", fetched))
print("\nLIVE YouTube", kind, "count=", len(snippets))
print("--- first 12 ---")
for s in snippets[:12]:
    text = getattr(s, "text", None) or s["text"]
    start = float(getattr(s, "start", None) if hasattr(s, "start") else s["start"])
    dur = float(getattr(s, "duration", None) if hasattr(s, "duration") else s["duration"])
    print(f"{start:7.3f} +{dur:5.2f} | {text.replace(chr(10), ' ')}")

raw_path = Path(__file__).resolve().parents[1] / "workspace" / vid / "raw_transcript.json"
raw = json.loads(raw_path.read_text(encoding="utf-8"))
print("\nSAVED raw_transcript.json count=", len(raw))
print("--- first 12 ---")
for r in raw[:12]:
    print(f"{float(r['start']):7.3f} +{float(r['duration']):5.2f} | {r['text']}")
