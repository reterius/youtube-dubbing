#!/usr/bin/env python3
"""Wipe chunks + outputs, run Melo+OpenVoice synth + assemble."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["TTS_BACKEND"] = "openvoice"

from src.assembler import assemble
from src.config import bootstrap_env, workspace_paths
from src.synthesizer import run_synthesizer


def main() -> None:
    vid = sys.argv[1] if len(sys.argv) > 1 else "w0sdcrX_rck"
    bootstrap_env()
    paths = workspace_paths(vid)
    if not paths["translated_segments"].exists():
        raise SystemExit(f"missing {paths['translated_segments']}")
    for p in paths["chunks"].glob("chunk*.wav"):
        p.unlink()
    melo_base = paths["chunks"] / "melo_base"
    if melo_base.exists():
        for p in melo_base.glob("*.wav"):
            p.unlink()
    for key in ("output_wav", "output_mp3"):
        if paths[key].exists():
            paths[key].unlink()
    print("refs:", paths["reference_voice"].exists(), (paths["base"] / "reference_voice_b.wav").exists())
    run_synthesizer(vid)
    wav, mp3 = assemble(vid, force=True)
    print("DONE", wav, mp3)


if __name__ == "__main__":
    main()
