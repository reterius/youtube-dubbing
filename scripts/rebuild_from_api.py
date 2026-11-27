#!/usr/bin/env python3
"""Refresh raw_transcript from YouTube API (not VTT), then rebuild first N seconds."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import bootstrap_env, workspace_paths
from src.extractor import _fetch_turkish_transcript_api, extract_video_id, save_transcript
from src.segmenter import run_segmenter
from src.translator import run_translator
from src.synthesizer import run_synthesizer
from src.assembler import assemble

vid = sys.argv[1] if len(sys.argv) > 1 else "w0sdcrX_rck"
raw_dur = sys.argv[2] if len(sys.argv) > 2 else "full"
if str(raw_dur).lower() in ("full", "all", "0", "none", "-1"):
    max_dur: float | None = None
else:
    max_dur = float(raw_dur)

bootstrap_env()
paths = workspace_paths(vid)

print("Fetching clean TR transcript from YouTube API...")
rows = _fetch_turkish_transcript_api(vid)
print(f"API rows: {len(rows)}")
print("sample:", rows[0]["text"], "/", rows[1]["text"] if len(rows) > 1 else "")
save_transcript(vid, rows)

# wipe derived (keep audio + custom refs)
for key in ("merged_segments", "translated_segments", "output_wav", "output_mp3"):
    p = paths[key]
    if p.exists():
        p.unlink()
        print("removed", p.name)
for p in paths["chunks"].glob("chunk*.wav"):
    p.unlink()
melo_base = paths["chunks"] / "melo_base"
if melo_base.exists():
    for p in melo_base.glob("*.wav"):
        p.unlink()

# Keep reference_voice.wav / _b.wav as provided by user
print("refs kept:", paths["reference_voice"].exists(), (paths["base"] / "reference_voice_b.wav").exists())

run_segmenter(vid, rows, max_duration_sec=max_dur)
merged = json.loads(paths["merged_segments"].read_text(encoding="utf-8"))
scope = "FULL" if max_dur is None else f"first-{max_dur}s"
print(f"merged {scope} segments: {len(merged)}")
for s in merged[:4]:
    print(f"  {s['id']} {s['start_sec']:.2f} | {s['text']}")
if merged:
    print(f"  ... last {merged[-1]['id']} {merged[-1]['start_sec']:.2f} | {merged[-1]['text'][:60]}")

# Heavy stages: if --local-light only segment; else continue when torch available
if "--segment-only" in sys.argv:
    print("segment-only done")
    raise SystemExit(0)

run_translator(vid)
run_synthesizer(vid)
wav, mp3 = assemble(vid, force=True)
print("DONE", mp3)
