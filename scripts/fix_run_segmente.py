#!/usr/bin/env python3
from pathlib import Path

for rel in ("main.py", "src/segmenter.py"):
    p = Path(__file__).resolve().parents[1] / rel
    if not p.exists():
        continue
    raw = p.read_bytes()
    text = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    # Fix truncated identifier (trailing r dropped)
    fixed = text.replace(b"run_segmente", b"run_segmenter")
    # Avoid double-fix if already correct longer form got partially matched —
    # run_segmenter contains run_segmente as prefix! So do careful replace.
    # Better approach: only replace exact token run_segmente not followed by r
    import re

    s = text.decode("utf-8")
    s2 = re.sub(r"\brun_segmente\b", "run_segmenter", s)
    # If we accidentally made run_segmenterr, fix
    s2 = s2.replace("run_segmenterr", "run_segmenter")
    p.write_text(s2, encoding="utf-8", newline="\n")
    print(rel, "changed", s != s2)
    for i, line in enumerate(s2.splitlines(), 1):
        if "run_segment" in line:
            print(f"  {i}: {line.strip()}")
