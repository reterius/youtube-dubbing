"""Pick densest clean speech from FULL transcript; export strong XTTS refs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .config import (
    REFERENCE_MAX_SEC,
    REFERENCE_MIN_SEC,
    REFERENCE_SAMPLE_RATE,
    REFERENCE_SKIP_INTRO_SEC,
    ensure_ffmpeg,
    workspace_paths,
)
from .segmenter import merge_segments


def _segments_for_voice(video_id: str) -> list[dict[str, Any]]:
    """Use FULL raw transcript for ref picking (not the 60s dub subset)."""
    paths = workspace_paths(video_id)
    raw_path = paths["raw_transcript"]
    if raw_path.exists():
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        return merge_segments(raw)
    return json.loads(paths["merged_segments"].read_text(encoding="utf-8"))


def find_best_reference_window(
    segments: list[dict[str, Any]],
    skip_intro: float = REFERENCE_SKIP_INTRO_SEC,
    min_sec: float = REFERENCE_MIN_SEC,
    max_sec: float = REFERENCE_MAX_SEC,
) -> tuple[float, float]:
    usable = [s for s in segments if float(s["end_sec"]) > skip_intro]
    if not usable:
        return skip_intro, skip_intro + min(max_sec, min_sec + 2.0)

    clipped: list[dict[str, float]] = []
    for s in usable:
        start = max(float(s["start_sec"]), skip_intro)
        end = float(s["end_sec"])
        if end <= start:
            continue
        clipped.append({"start_sec": start, "end_sec": end, "duration_sec": end - start})
    if not clipped:
        return skip_intro, skip_intro + min_sec

    best: tuple[float, float, float] | None = None
    for i in range(len(clipped)):
        speech = 0.0
        for j in range(i, len(clipped)):
            speech += clipped[j]["duration_sec"]
            wall_start = clipped[i]["start_sec"]
            wall_end = clipped[j]["end_sec"]
            wall = wall_end - wall_start
            if wall < min_sec:
                continue
            if wall > max_sec:
                trimmed_end = wall_start + max_sec
                if trimmed_end <= clipped[j]["start_sec"]:
                    break
                trimmed_speech = 0.0
                for k in range(i, j + 1):
                    s0 = clipped[k]["start_sec"]
                    s1 = min(clipped[k]["end_sec"], trimmed_end)
                    if s1 > s0:
                        trimmed_speech += s1 - s0
                wall = max_sec
                wall_end = trimmed_end
                speech_eff = trimmed_speech
            else:
                speech_eff = speech

            if speech_eff < min_sec * 0.65:
                if wall >= max_sec:
                    break
                continue

            # Prefer denser + longer speech (better XTTS speaker embedding)
            density = speech_eff / max(wall, 1e-3)
            score = density * (0.85 + 0.15 * (speech_eff / max_sec))
            if best is None or score > best[0]:
                best = (score, wall_start, wall_end)
            if wall >= max_sec:
                break

    if best is None:
        start = clipped[0]["start_sec"]
        end = min(clipped[-1]["end_sec"], start + max_sec)
        if end - start < min_sec:
            end = start + min_sec
        return start, end
    return best[1], best[2]


def find_secondary_window(
    segments: list[dict[str, Any]],
    primary: tuple[float, float],
    skip_intro: float = REFERENCE_SKIP_INTRO_SEC,
    length: float = 10.0,
) -> tuple[float, float] | None:
    """Second clip far from primary — multi-ref improves XTTS clone stability."""
    p0, p1 = primary
    best = None
    for s in segments:
        start = float(s["start_sec"])
        end = float(s["end_sec"])
        if end <= skip_intro:
            continue
        if start < p1 + 2.0 and end > p0 - 2.0:
            continue
        dur = end - start
        if dur < 2.0:
            continue
        score = min(dur, length)
        if best is None or score > best[0]:
            best = (score, start, min(end, start + length))
    if best is None:
        return None
    return best[1], best[2]


def _ffmpeg_extract(raw: Path, out: Path, start: float, duration: float) -> None:
    ffmpeg = ensure_ffmpeg()
    # Stronger speech cleanup for clone quality
    af = (
        "highpass=f=80,lowpass=f=9000,"
        "silenceremove=start_periods=1:start_silence=0.15:start_threshold=-40dB:"
        "stop_periods=-1:stop_silence=0.2:stop_threshold=-40dB,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    cmd = [
        ffmpeg, "-y",
        "-ss", f"{start:.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(raw),
        "-af", af,
        "-ar", str(REFERENCE_SAMPLE_RATE),
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(out),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not out.exists() or out.stat().st_size < 1000:
        raise RuntimeError(f"ref extract failed: {result.stderr or result.stdout}")


def extract_reference_voice(video_id: str, force: bool = False) -> Path:
    paths = workspace_paths(video_id)
    out = paths["reference_voice"]
    out_b = paths["base"] / "reference_voice_b.wav"
    if not force and out.exists() and out.stat().st_size > 0:
        return out

    segments = _segments_for_voice(video_id)
    start, end = find_best_reference_window(segments)
    duration = min(max(end - start, REFERENCE_MIN_SEC), REFERENCE_MAX_SEC)

    raw = paths["raw_audio"]
    if not raw.exists():
        raise FileNotFoundError(f"raw_audio yok: {raw}")

    _ffmpeg_extract(raw, out, start, duration)

    # Optional second ref clip for multi-conditioning
    sec = find_secondary_window(segments, (start, start + duration))
    if sec is not None:
        s2, e2 = sec
        try:
            _ffmpeg_extract(raw, out_b, s2, max(6.0, e2 - s2))
        except Exception:
            if out_b.exists():
                out_b.unlink()
    return out
