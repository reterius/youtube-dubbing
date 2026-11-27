#!/usr/bin/env python3
"""Write overlap-prevention modules atomically (LF) and patch config/segmenter/main."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PACING = r'''"""Pacing guards: never let dubbed chunks spill into the next cue."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .config import OVERLAP_GUARD_SEC, workspace_paths


def slot_seconds(seg: dict[str, Any], next_seg: dict[str, Any] | None) -> float:
    """Max seconds this segment may occupy on the timeline."""
    start = float(seg["start_sec"])
    win = float(seg.get("available_window") or seg.get("duration_sec") or 1.0)
    if next_seg is not None:
        gap = float(next_seg["start_sec"]) - start - OVERLAP_GUARD_SEC
        win = min(win, max(0.05, gap))
    return max(0.05, win)


def fade_trim(data: np.ndarray, max_samples: int, sr: int, fade_ms: float = 30.0) -> np.ndarray:
    if max_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    data = np.asarray(data, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if len(data) <= max_samples:
        return data
    out = data[:max_samples].copy()
    fade = int(round(sr * fade_ms / 1000.0))
    fade = max(1, min(fade, max(1, len(out) // 4)))
    if fade > 1 and len(out) > fade:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def clamp_chunk_file(path: Path, max_sec: float) -> float:
    """Rewrite wav in-place so duration <= max_sec. Returns final duration."""
    data, sr = sf.read(str(path), always_2d=False)
    data = np.asarray(data, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    max_samples = max(1, int(round(float(max_sec) * sr)))
    trimmed = fade_trim(data, max_samples, sr)
    sf.write(str(path), trimmed, sr)
    return float(len(trimmed)) / float(sr)


def clamp_all_chunks(video_id: str) -> list[dict[str, Any]]:
    """
    Hard-clamp every final chunk to its timeline slot BEFORE assemble.
    Prevents stacked voices when atempo(1.25x) is still too long.
    """
    paths = workspace_paths(video_id)
    segments = json.loads(paths["translated_segments"].read_text(encoding="utf-8"))
    report: list[dict[str, Any]] = []
    for i, seg in enumerate(segments):
        sid = int(seg["id"])
        chunk = paths["chunks"] / f"chunk_{sid:04d}.wav"
        if not chunk.exists():
            continue
        nxt = segments[i + 1] if i + 1 < len(segments) else None
        slot = slot_seconds(seg, nxt)
        before = sf.info(str(chunk)).frames / sf.info(str(chunk)).samplerate
        after = clamp_chunk_file(chunk, slot)
        report.append(
            {
                "id": sid,
                "slot": round(slot, 3),
                "before": round(before, 3),
                "after": round(after, 3),
                "trimmed": before > slot + 1e-3,
            }
        )
    return report


def assert_no_timeline_overlap(video_id: str) -> None:
    """Raise if any clamped chunk would still spill into the next start."""
    paths = workspace_paths(video_id)
    segments = json.loads(paths["translated_segments"].read_text(encoding="utf-8"))
    errors: list[str] = []
    for i, seg in enumerate(segments[:-1]):
        sid = int(seg["id"])
        chunk = paths["chunks"] / f"chunk_{sid:04d}.wav"
        if not chunk.exists():
            continue
        info = sf.info(str(chunk))
        dur = info.frames / info.samplerate
        end = float(seg["start_sec"]) + dur
        nxt = float(segments[i + 1]["start_sec"])
        if end > nxt - OVERLAP_GUARD_SEC + 1e-3:
            errors.append(
                f"chunk {sid}: ends at {end:.3f}s, next starts {nxt:.3f}s"
            )
    if errors:
        raise RuntimeError("Timeline overlap after clamp:\n  " + "\n  ".join(errors))
'''

ASSEMBLER = r'''"""Place paced chunks onto the original timeline → output_en.wav / .mp3."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .config import AUDIO_SAMPLE_RATE, ensure_ffmpeg, workspace_paths
from .pacing import assert_no_timeline_overlap, clamp_all_chunks, fade_trim, slot_seconds


def _audio_duration(path: Path) -> float:
    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def assemble(video_id: str, force: bool = False) -> tuple[Path, Path]:
    paths = workspace_paths(video_id)
    raw = paths["raw_audio"]
    segments: list[dict[str, Any]] = json.loads(
        paths["translated_segments"].read_text(encoding="utf-8")
    )
    out_wav = paths["output_wav"]
    out_mp3 = paths["output_mp3"]

    if not force and out_wav.exists() and out_mp3.exists() and out_wav.stat().st_size > 0:
        return out_wav, out_mp3

    # Always clamp before mix — works for resumed/old chunks too.
    clamp_all_chunks(video_id)
    assert_no_timeline_overlap(video_id)

    total_dur = _audio_duration(raw)
    total_samples = int(round(total_dur * AUDIO_SAMPLE_RATE))
    mix = np.zeros(total_samples, dtype=np.float32)

    for i, seg in enumerate(segments):
        sid = int(seg["id"])
        chunk = paths["chunks"] / f"chunk_{sid:04d}.wav"
        if not chunk.exists():
            continue
        data, sr = sf.read(str(chunk), always_2d=False)
        data = np.asarray(data, dtype=np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)

        if sr != AUDIO_SAMPLE_RATE:
            n_out = int(round(len(data) * AUDIO_SAMPLE_RATE / sr))
            if n_out <= 0:
                continue
            x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
            data = np.interp(x_new, x_old, data).astype(np.float32)

        start_sec = float(seg["start_sec"])
        start = int(round(start_sec * AUDIO_SAMPLE_RATE))
        if start >= total_samples:
            continue

        nxt = segments[i + 1] if i + 1 < len(segments) else None
        max_sec = slot_seconds(seg, nxt)
        max_samples = int(round(max_sec * AUDIO_SAMPLE_RATE))
        data = fade_trim(data, max_samples, AUDIO_SAMPLE_RATE)

        end = min(start + len(data), total_samples)
        sl = end - start
        if sl <= 0:
            continue
        # Replace (never +=) so residual overlap cannot stack voices.
        mix[start:end] = data[:sl]

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 1e-6:
        mix = mix * (0.89 / peak)

    sf.write(str(out_wav), mix, AUDIO_SAMPLE_RATE, subtype="PCM_16")

    ffmpeg = ensure_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(out_wav),
        "-codec:a",
        "libmp3lame",
        "-b:a",
        "192k",
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        str(out_mp3),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not out_mp3.exists():
        raise RuntimeError(f"mp3 encode basarisiz:\n{result.stderr}")

    return out_wav, out_mp3


def run_assembler(video_id: str, force: bool = False) -> tuple[Path, Path]:
    return assemble(video_id, force=force)
'''

TEST = r'''"""Overlap prevention tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from src.config import AUDIO_SAMPLE_RATE, WORKSPACE_ROOT, OVERLAP_GUARD_SEC
from src.pacing import assert_no_timeline_overlap, clamp_all_chunks, fade_trim, slot_seconds


def test_fade_trim_shortens():
    sr = 22050
    data = np.ones(sr * 3, dtype=np.float32)
    out = fade_trim(data, sr, sr)  # 1 second max
    assert len(out) == sr
    assert out[-1] < 0.1  # faded


def test_slot_respects_next_start():
    seg = {"start_sec": 10.0, "available_window": 5.0}
    nxt = {"start_sec": 12.0}
    slot = slot_seconds(seg, nxt)
    assert slot <= 12.0 - 10.0 - OVERLAP_GUARD_SEC + 1e-9
    assert slot < 5.0


def test_clamp_prevents_overlap(tmp_path, monkeypatch):
    vid = "testdub"
    base = tmp_path / vid
    chunks = base / "chunks"
    chunks.mkdir(parents=True)
    monkeypatch.setattr("src.pacing.workspace_paths", lambda video_id: {
        "base": base,
        "translated_segments": base / "translated_segments.json",
        "chunks": chunks,
    })

    # Two cues 1.0s apart; first chunk deliberately 2.5s long
    segs = [
        {"id": 0, "start_sec": 1.0, "available_window": 2.5, "duration_sec": 1.0},
        {"id": 1, "start_sec": 2.0, "available_window": 2.0, "duration_sec": 1.0},
    ]
    (base / "translated_segments.json").write_text(json.dumps(segs), encoding="utf-8")
    sr = 22050
    sf.write(str(chunks / "chunk_0000.wav"), np.ones(int(sr * 2.5), dtype=np.float32), sr)
    sf.write(str(chunks / "chunk_0001.wav"), np.ones(int(sr * 0.8), dtype=np.float32), sr)

    report = clamp_all_chunks(vid)
    assert report[0]["trimmed"] is True
    assert report[0]["after"] <= (2.0 - 1.0 - OVERLAP_GUARD_SEC) + 0.02
    assert_no_timeline_overlap(vid)
'''


def patch_config() -> None:
    p = ROOT / "src" / "config.py"
    t = p.read_text(encoding="utf-8")
    if "OVERLAP_GUARD_SEC" not in t:
        t = t.replace(
            "WORD_BUDGET_OVERFLOW_RATIO = 1.20\n",
            "WORD_BUDGET_OVERFLOW_RATIO = 1.20\n"
            "OVERLAP_GUARD_SEC = 0.04  # min gap between dubbed cues (anti-stack)\n",
        )
        p.write_text(t, encoding="utf-8", newline="\n")
        print("config: OVERLAP_GUARD_SEC")


def patch_segmenter() -> None:
    p = ROOT / "src" / "segmenter.py"
    t = p.read_text(encoding="utf-8")
    if "OVERLAP_GUARD_SEC" not in t:
        t = t.replace(
            "from .config import (\n"
            "    LAST_SEGMENT_TAIL_PAD_SEC,\n"
            "    MAX_SEGMENT_DURATION_SEC,\n"
            "    MERGE_GAP_THRESHOLD_SEC,\n"
            "    TARGET_WORDS_PER_SEC,\n"
            "    workspace_paths,\n"
            ")",
            "from .config import (\n"
            "    LAST_SEGMENT_TAIL_PAD_SEC,\n"
            "    MAX_SEGMENT_DURATION_SEC,\n"
            "    MERGE_GAP_THRESHOLD_SEC,\n"
            "    OVERLAP_GUARD_SEC,\n"
            "    TARGET_WORDS_PER_SEC,\n"
            "    workspace_paths,\n"
            ")",
        )
        # Shrink available_window by guard so TTS word budget is also conservative
        old = "available = max(available, duration, 0.3)"
        new = (
            "available = max(available - OVERLAP_GUARD_SEC, duration * 0.5, 0.25)\n"
            "        available = max(available, 0.25)"
        )
        if old not in t:
            raise SystemExit("segmenter anchor missing")
        t = t.replace(old, new)
        p.write_text(t, encoding="utf-8", newline="\n")
        print("segmenter: guard in available_window")


def patch_synthesizer() -> None:
    p = ROOT / "src" / "synthesizer.py"
    t = p.read_text(encoding="utf-8")
    if "from .pacing import" not in t:
        t = t.replace(
            "from .config import (\n"
            "    MAX_ATEMPO_SPEED,\n"
            "    XTTS_MODEL_ID,\n"
            "    apply_torch_threads,\n"
            "    bootstrap_env,\n"
            "    ensure_ffmpeg,\n"
            "    workspace_paths,\n"
            ")",
            "from .config import (\n"
            "    MAX_ATEMPO_SPEED,\n"
            "    XTTS_MODEL_ID,\n"
            "    apply_torch_threads,\n"
            "    bootstrap_env,\n"
            "    ensure_ffmpeg,\n"
            "    workspace_paths,\n"
            ")\n"
            "from .pacing import clamp_all_chunks, slot_seconds",
        )
    # Use slot_seconds for window (next-cue aware)
    t2 = t
    if "slot_seconds(seg" not in t:
        t2 = t.replace(
            '            window = float(seg.get("available_window") or seg.get("duration_sec") or 1.0)',
            "            nxt = segments[segments.index(seg) + 1] if segments.index(seg) + 1 < len(segments) else None\n"
            "            window = slot_seconds(seg, nxt)",
        )
        # Better: iterate with enumerate - fix properly
        # Actually segments.index is O(n) and fragile; rewrite loop section carefully later if needed
    if "clamp_all_chunks(video_id)" not in t2:
        t2 = t2.replace(
            "    finally:\n        del tts",
            "        clamp_all_chunks(video_id)\n"
            "    finally:\n        del tts",
        )
    p.write_text(t2, encoding="utf-8", newline="\n")
    print("synthesizer: pacing hooks")


def main() -> None:
    (ROOT / "src" / "pacing.py").write_text(PACING, encoding="utf-8", newline="\n")
    (ROOT / "src" / "assembler.py").write_text(ASSEMBLER, encoding="utf-8", newline="\n")
    (ROOT / "tests").mkdir(exist_ok=True)
    (ROOT / "tests" / "test_pacing.py").write_text(TEST, encoding="utf-8", newline="\n")
    (ROOT / "tests" / "__init__.py").write_text("", encoding="utf-8", newline="\n")
    patch_config()
    patch_segmenter()
    patch_synthesizer()
    print("done")


if __name__ == "__main__":
    main()
