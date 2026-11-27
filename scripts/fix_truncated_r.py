#!/usr/bin/env python3
"""Fix known trailing-r truncations in source files."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FIXES = [
    (r"\bmerged_du\b", "merged_dur"),
    (r"\brun_segmente\b", "run_segmenter"),
]

for path in list((ROOT / "src").glob("*.py")) + [ROOT / "main.py"]:
    s = path.read_text(encoding="utf-8")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    orig = s
    for pat, repl in FIXES:
        s = re.sub(pat, repl, s)
    # undo accidental double suffix
    s = s.replace("merged_durr", "merged_dur")
    s = s.replace("run_segmenterr", "run_segmenter")
    if s != orig:
        path.write_text(s, encoding="utf-8", newline="\n")
        print("fixed", path.relative_to(ROOT))
    else:
        print("ok", path.relative_to(ROOT))
