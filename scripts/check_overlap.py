#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import soundfile as sf

vid = sys.argv[1] if len(sys.argv) > 1 else "W8JJTpYu75Y"
base = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"/opt/yt-dub-local/workspace/{vid}")
segs = json.loads((base / "translated_segments.json").read_text(encoding="utf-8"))

print(f"{'id':>3} {'start':>7} {'end':>7} {'win':>6} {'chunk':>6} {'over':>6}  text_en")
for s in segs:
    sid = int(s["id"])
    chunk = base / "chunks" / f"chunk_{sid:04d}.wav"
    dur = 0.0
    if chunk.exists():
        info = sf.info(str(chunk))
        dur = info.frames / info.samplerate
    start = float(s["start_sec"])
    win = float(s["available_window"])
    overflow = max(0.0, dur - win)
    text = (s.get("text_en") or "")[:55]
    print(f"{sid:3d} {start:7.2f} {float(s['end_sec']):7.2f} {win:6.2f} {dur:6.2f} {overflow:6.2f}  {text}")

print("\nOVERLAPS:")
for i, s in enumerate(segs[:-1]):
    sid = int(s["id"])
    chunk = base / "chunks" / f"chunk_{sid:04d}.wav"
    if not chunk.exists():
        continue
    info = sf.info(str(chunk))
    dur = info.frames / info.samplerate
    end_placed = float(s["start_sec"]) + dur
    next_start = float(segs[i + 1]["start_sec"])
    if end_placed > next_start + 0.02:
        print(
            f"  chunk {sid}: {float(s['start_sec']):.2f}->{end_placed:.2f} "
            f"overlaps next@{next_start:.2f} by {end_placed - next_start:.2f}s | {s.get('text_en','')[:40]}"
        )
