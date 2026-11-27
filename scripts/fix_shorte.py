#!/usr/bin/env python3
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "synthesizer.py"
t = p.read_text(encoding="utf-8")
# Fix truncated variable name from earlier scp/edit corruption
fixed = t.replace("current = shorte\n", "current = shorter\n")
fixed = fixed.replace("current = shorte\r\n", "current = shorter\n")
if fixed == t:
    hits = [repr(ln) for ln in t.splitlines() if "current = short" in ln]
    print("no change; hits:", hits)
else:
    p.write_text(fixed.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    print("fixed", p)
print([ln for ln in p.read_text().splitlines() if "current = short" in ln])
