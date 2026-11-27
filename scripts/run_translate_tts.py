#!/usr/bin/env python3
"""Translate + TTS + assemble for an existing merged_segments.json workspace."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.assembler import assemble
from src.config import bootstrap_env, workspace_paths
from src.synthesizer import run_synthesizer
from src.translator import run_translator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id")
    args = ap.parse_args()
    bootstrap_env()
    paths = workspace_paths(args.video_id)
    wd = paths["base"]
    merged = wd / "merged_segments.json"
    if not merged.exists():
        raise SystemExit(f"missing {merged}")
    for name in ("translated_segments.json", "output_en.wav", "output_en.mp3"):
        p = wd / name
        if p.exists():
            p.unlink()
    chunk_dir = paths["chunks"]
    if chunk_dir.exists():
        for f in chunk_dir.glob("chunk*.wav"):
            f.unlink()
    print("refs:", paths["reference_voice"].exists(), (wd / "reference_voice_b.wav").exists())
    print("translate...")
    run_translator(args.video_id)
    print("tts...")
    run_synthesizer(args.video_id)
    print("assemble...")
    wav, meta = assemble(args.video_id, force=True)
    print("DONE", wav, meta)


if __name__ == "__main__":
    main()
