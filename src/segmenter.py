"""Merge short caption lines into pacing-aware sentence blocks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import (
    LAST_SEGMENT_TAIL_PAD_SEC,
    MAX_SEGMENT_DURATION_SEC,
    MERGE_GAP_THRESHOLD_SEC,
    OVERLAP_GUARD_SEC,
    TARGET_WORDS_PER_SEC,
    workspace_paths,
)
from .dedupe import collapse_phrase_repeats, merge_caption_texts

_SENTENCE_END = re.compile(r"[.!?…]\s*$")


def _ends_sentence(text: str) -> bool:
    return bool(_SENTENCE_END.search((text or "").strip()))


def merge_segments(raw_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not raw_segments:
        return []

    normalized: list[dict[str, float | str]] = []
    for row in raw_segments:
        text = collapse_phrase_repeats((row.get("text") or "").replace("\n", " ").strip())
        if not text:
            continue
        start = float(row["start"])
        duration = float(row.get("duration") or 0.0)
        # Drop ultra-short twin cues that are pure prefixes (keep longer later)
        normalized.append(
            {
                "text": text,
                "start_sec": start,
                "end_sec": start + max(duration, 0.05),
                "duration_sec": max(duration, 0.05),
            }
        )
    if not normalized:
        return []

    # Pre-pass: drop cue if next cue within 0.2s is a strict extension of this text
    filtered: list[dict[str, Any]] = []
    i = 0
    while i < len(normalized):
        cur = normalized[i]
        if i + 1 < len(normalized):
            nxt = normalized[i + 1]
            gap = float(nxt["start_sec"]) - float(cur["start_sec"])
            cl = str(cur["text"]).lower().rstrip(".,!?;:")
            nl = str(nxt["text"]).lower().rstrip(".,!?;:")
            if gap <= 0.25 and (nl.startswith(cl) or cl in nl) and len(nl) >= len(cl):
                # skip short twin; keep next
                i += 1
                continue
        filtered.append(cur)
        i += 1
    normalized = filtered

    blocks: list[dict[str, Any]] = []
    cur = dict(normalized[0])

    for nxt in normalized[1:]:
        gap = float(nxt["start_sec"]) - float(cur["end_sec"])
        merged_end = float(nxt["end_sec"])
        merged_dur = merged_end - float(cur["start_sec"])
        can_merge = (
            not _ends_sentence(str(cur["text"]))
            and gap < MERGE_GAP_THRESHOLD_SEC
            and merged_dur <= MAX_SEGMENT_DURATION_SEC
        )
        if can_merge:
            cur["text"] = merge_caption_texts(str(cur["text"]), str(nxt["text"]))
            cur["end_sec"] = merged_end
            cur["duration_sec"] = merged_dur
        else:
            cur["text"] = collapse_phrase_repeats(str(cur["text"]))
            blocks.append(cur)
            cur = dict(nxt)
    cur["text"] = collapse_phrase_repeats(str(cur["text"]))
    blocks.append(cur)

    return _attach_windows(blocks)


def _attach_windows(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    n = len(blocks)
    for i, block in enumerate(blocks):
        start = float(block["start_sec"])
        end = float(block["end_sec"])
        duration = float(block["duration_sec"])
        if i + 1 < n:
            available = float(blocks[i + 1]["start_sec"]) - start
        else:
            available = duration + LAST_SEGMENT_TAIL_PAD_SEC
        available = max(available - OVERLAP_GUARD_SEC, duration * 0.5, 0.25)
        max_word_budget = max(2, int(round(available * TARGET_WORDS_PER_SEC)))
        out.append(
            {
                "id": i,
                "text": str(block["text"]).strip(),
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "duration_sec": round(duration, 3),
                "available_window": round(available, 3),
                "max_word_budget": max_word_budget,
            }
        )
    return out


def run_segmenter(
    video_id: str,
    raw_segments: list[dict[str, Any]] | None = None,
    max_segments: int | None = None,
    max_duration_sec: float | None = None,
) -> Path:
    paths = workspace_paths(video_id)
    out = paths["merged_segments"]
    if (
        out.exists()
        and out.stat().st_size > 0
        and max_segments is None
        and max_duration_sec is None
    ):
        return out

    if raw_segments is None:
        raw_segments = json.loads(paths["raw_transcript"].read_text(encoding="utf-8"))

    merged = merge_segments(raw_segments)
    if max_duration_sec is not None and max_duration_sec > 0:
        merged = [b for b in merged if float(b["start_sec"]) < float(max_duration_sec)]
    if max_segments is not None and max_segments > 0:
        merged = merged[:max_segments]
    for i, block in enumerate(merged):
        block["id"] = i
    out.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
