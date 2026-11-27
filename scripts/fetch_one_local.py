#!/usr/bin/env python3
"""Download TR transcript + audio locally (for VPS IP blocks)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import workspace_paths
from src.extractor import run_extract
from src.segmenter import run_segmenter
from src.voice_sampler import extract_reference_voice


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--max-segments", type=int, default=None)
    p.add_argument("--max-duration-sec", type=float, default=None)
    args = p.parse_args()

    result = run_extract(args.url)
    summary = {
        "status": result.get("status"),
        "video_id": result.get("video_id"),
        "resumed": result.get("resumed"),
        "segment_count": len(result.get("segments") or []),
        "raw_audio": result.get("raw_audio"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if result.get("status") != "ok":
        return 0

    vid = result["video_id"]
    if args.max_segments or args.max_duration_sec:
        merged = workspace_paths(vid)["merged_segments"]
        if merged.exists():
            merged.unlink()
    run_segmenter(
        vid,
        result.get("segments"),
        max_segments=args.max_segments,
        max_duration_sec=args.max_duration_sec,
    )
    extract_reference_voice(vid)

    paths = workspace_paths(vid)
    for key in ("raw_transcript", "raw_audio", "merged_segments", "reference_voice"):
        path = paths[key]
        print(f"{key}: exists={path.exists()} size={path.stat().st_size if path.exists() else 0}")
    print(f"LOCAL_VIDEO_ID={vid}")
    print(f"LOCAL_WORKSPACE={paths['base']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
