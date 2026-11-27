#!/usr/bin/env python3
"""Fetch API transcript + merge FULL video (no torch/TTS deps)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import bootstrap_env, workspace_paths
from src.extractor import _fetch_turkish_transcript_api, save_transcript
from src.segmenter import run_segmenter


def main() -> None:
    vid = sys.argv[1] if len(sys.argv) > 1 else "w0sdcrX_rck"
    bootstrap_env()
    paths = workspace_paths(vid)
    print("Fetching clean TR transcript from YouTube API...")
    rows = _fetch_turkish_transcript_api(vid)
    save_transcript(vid, rows)
    print(f"API rows: {len(rows)}")
    for key in ("merged_segments", "translated_segments", "output_wav", "output_mp3"):
        p = paths[key]
        if p.exists():
            p.unlink()
    # keep refs + elevenlabs_voice_id cache
    for p in paths["chunks"].glob("chunk*.wav"):
        p.unlink()
    print("refs kept:", paths["reference_voice"].exists(), (paths["base"] / "reference_voice_b.wav").exists())
    run_segmenter(vid, rows, max_duration_sec=None)
    merged = json.loads(paths["merged_segments"].read_text(encoding="utf-8"))
    print(f"merged FULL segments: {len(merged)} last_start={merged[-1]['start_sec']}")
    for s in merged[:3]:
        print(f"  {s['id']} {s['start_sec']:.2f} | {s['text']}")


if __name__ == "__main__":
    main()
