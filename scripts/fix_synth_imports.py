#!/usr/bin/env python3
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "synthesizer.py"
t = p.read_text(encoding="utf-8")
repls = [
    ("from .elevenlabs_synth import run_elevenlabs_synthesize\n",
     "from .elevenlabs_synth import run_elevenlabs_synthesizer\n"),
    ("from .openvoice_synth import run_openvoice_synthesize\n",
     "from .openvoice_synth import run_openvoice_synthesizer\n"),
]
changed = False
for old, new in repls:
    if old in t:
        t = t.replace(old, new)
        changed = True
p.write_text(t.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
print("changed", changed)
for i, line in enumerate(t.splitlines(), 1):
    if "elevenlabs" in line or "openvoice_synth import" in line:
        print(f"{i}:{line}")
