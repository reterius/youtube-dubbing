#!/usr/bin/env python3
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "extractor.py"
t = p.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
old = '''        snippets = getattr(fetched, "snippets", fetched)
        return [
            {
                "text": getattr(s, "text", s["text"]),
                "start": float(getattr(s, "start", s["start"])),
                "duration": float(getattr(s, "duration", s["duration"])),
            }
            for s in snippets
        ]'''
new = '''        snippets = getattr(fetched, "snippets", fetched)
        out = []
        for s in snippets:
            if hasattr(s, "text"):
                text = s.text
                start = float(s.start)
                duration = float(s.duration)
            else:
                text = s["text"]
                start = float(s["start"])
                duration = float(s["duration"])
            out.append({"text": text, "start": start, "duration": duration})
        return out'''
if old not in t:
    raise SystemExit("block not found")
p.write_text(t.replace(old, new), encoding="utf-8", newline="\n")
print("ok")
