#!/usr/bin/env python3
"""Quota-light smoke: first 40s with ElevenLabs Instant Voice Clone + custom refs."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["TTS_BACKEND"] = "elevenlabs"

from src.assembler import assemble
from src.config import bootstrap_env, refresh_runtime_config, workspace_paths
from src.extractor import _fetch_turkish_transcript_api, save_transcript
from src.segmenter import run_segmenter
from src.synthesizer import run_synthesizer
from src.translator import run_translator


def main() -> None:
    vid = sys.argv[1] if len(sys.argv) > 1 else "w0sdcrX_rck"
    max_dur = float(sys.argv[2]) if len(sys.argv) > 2 else 40.0
    bootstrap_env()
    refresh_runtime_config()
    paths = workspace_paths(vid)

    if not paths["reference_voice"].exists():
        raise SystemExit(f"missing custom ref: {paths['reference_voice']}")

    skip_fetch = "--skip-fetch" in sys.argv
    for key in ("translated_segments", "output_wav", "output_mp3"):
        p = paths[key]
        if p.exists():
            p.unlink()
    for p in paths["chunks"].glob("chunk*.wav"):
        p.unlink()

    print("refs kept:", paths["reference_voice"].exists(), (paths["base"] / "reference_voice_b.wav").exists())

    if skip_fetch and paths["merged_segments"].exists():
        print("using existing merged_segments (--skip-fetch)")
    else:
        print("Fetching clean TR transcript from YouTube API...")
        try:
            rows = _fetch_turkish_transcript_api(vid)
            save_transcript(vid, rows)
        except Exception as exc:
            if paths["raw_transcript"].exists():
                print(f"API fetch failed ({exc}); using local raw_transcript.json")
                rows = json.loads(paths["raw_transcript"].read_text(encoding="utf-8"))
            else:
                raise
        if paths["merged_segments"].exists():
            paths["merged_segments"].unlink()
        run_segmenter(vid, rows, max_duration_sec=max_dur)

    merged = json.loads(paths["merged_segments"].read_text(encoding="utf-8"))
    print(f"merged first-{max_dur}s segments: {len(merged)}")
    for s in merged[:5]:
        print(f"  {s['id']} {s['start_sec']:.2f} | {s['text']}")

    print("translate...")
    run_translator(vid)
    translated = json.loads(paths["translated_segments"].read_text(encoding="utf-8"))
    chars = sum(len((s.get("text_en") or "").strip()) for s in translated)
    print(f"EN chars (quota use ~{chars}): {chars}")

    print("elevenlabs...")
    run_synthesizer(vid)
    wav, mp3 = assemble(vid, force=True)
    print("DONE", wav, mp3)


if __name__ == "__main__":
    main()
