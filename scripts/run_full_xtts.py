#!/usr/bin/env python3
"""Translate + XTTS + assemble for existing merged_segments.json (full or scoped)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["TTS_BACKEND"] = "xtts"
os.environ.setdefault("COQUI_TOS_AGREED", "1")

from src.assembler import assemble
from src.config import bootstrap_env, workspace_paths
from src.synthesizer import run_synthesizer
from src.translator import run_translator


def main() -> None:
    vid = sys.argv[1] if len(sys.argv) > 1 else "w0sdcrX_rck"
    bootstrap_env()
    paths = workspace_paths(vid)
    if not paths["merged_segments"].exists():
        raise SystemExit(f"missing {paths['merged_segments']}")
    force = "--force" in sys.argv
    import json

    merged = json.loads(paths["merged_segments"].read_text(encoding="utf-8"))
    print(
        f"segments={len(merged)} last_start={merged[-1]['start_sec'] if merged else None}"
    )
    print(
        "refs:",
        paths["reference_voice"].exists(),
        (paths["base"] / "reference_voice_b.wav").exists(),
    )

    if force:
        if paths["translated_segments"].exists():
            paths["translated_segments"].unlink()
        for p in paths["chunks"].glob("chunk*.wav"):
            p.unlink()
        melo_base = paths["chunks"] / "melo_base"
        if melo_base.exists():
            for p in melo_base.glob("*.wav"):
                p.unlink()
        for key in ("output_wav", "output_mp3"):
            if paths[key].exists():
                paths[key].unlink()

    # Resume-friendly: keep existing translated_segments + finished chunks
    if not paths["translated_segments"].exists():
        print("translate...")
        run_translator(vid)
    else:
        print("translate... skipped (cache)")
    print("xtts...")
    run_synthesizer(vid)
    print("assemble...")
    wav, mp3 = assemble(vid, force=True)
    print("DONE", wav, mp3)


if __name__ == "__main__":
    main()
