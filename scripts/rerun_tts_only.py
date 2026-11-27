#!/usr/bin/env python3
"""Re-run TTS + assemble using existing translated_segments + current reference wavs."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import bootstrap_env, workspace_paths
from src.synthesizer import run_synthesizer
from src.assembler import assemble

vid = sys.argv[1] if len(sys.argv) > 1 else "w0sdcrX_rck"
bootstrap_env()
paths = workspace_paths(vid)
# wipe chunks + outputs so new refs are used
for p in paths["chunks"].glob("chunk*.wav"):
    p.unlink()
for key in ("output_wav", "output_mp3"):
    if paths[key].exists():
        paths[key].unlink()

print("refs:", paths["reference_voice"], paths["reference_voice"].stat().st_size)
alt = paths["base"] / "reference_voice_b.wav"
print("ref_b:", alt.exists(), alt.stat().st_size if alt.exists() else 0)

run_synthesizer(vid)
wav, mp3 = assemble(vid, force=True)
print("DONE", wav, mp3)
