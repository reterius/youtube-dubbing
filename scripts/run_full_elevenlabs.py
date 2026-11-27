#!/usr/bin/env python3
"""Full-video dub with ElevenLabs Instant Voice Clone (keeps custom refs)."""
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
    skip_fetch = "--skip-fetch" in sys.argv
    force_chunks = "--force-chunks" in sys.argv
    bootstrap_env()
    refresh_runtime_config()
    paths = workspace_paths(vid)

    if not paths["reference_voice"].exists():
        raise SystemExit(f"missing custom ref: {paths['reference_voice']}")

    print(
        "refs kept:",
        paths["reference_voice"].exists(),
        (paths["base"] / "reference_voice_b.wav").exists(),
    )
    voice_cache = paths["base"] / "elevenlabs_voice_id.txt"
    print("voice_cache:", voice_cache.exists())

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
        run_segmenter(vid, rows, max_duration_sec=None)

    if paths["translated_segments"].exists():
        paths["translated_segments"].unlink()
    for key in ("output_wav", "output_mp3"):
        if paths[key].exists():
            paths[key].unlink()
    if force_chunks or True:
        for p in paths["chunks"].glob("chunk*.wav"):
            p.unlink()

    merged = json.loads(paths["merged_segments"].read_text(encoding="utf-8"))
    print(
        f"merged FULL segments: {len(merged)} last_start={merged[-1]['start_sec'] if merged else None}"
    )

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
