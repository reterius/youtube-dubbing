#!/usr/bin/env python3
"""Rewrite assembler.py + patch synthesizer trim; re-assemble one video."""
from __future__ import annotations

from pathlib import Path

ASSEMBLER = r'''"""Place paced chunks onto the original timeline → output_en.wav / .mp3."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .config import AUDIO_SAMPLE_RATE, ensure_ffmpeg, workspace_paths


def _audio_duration(path: Path) -> float:
    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def _fade_trim(data: np.ndarray, max_samples: int, fade_ms: float = 25.0) -> np.ndarray:
    """Hard-cap length so chunks never overlap; short fade-out avoids clicks."""
    if max_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if len(data) <= max_samples:
        return data
    out = data[:max_samples].copy()
    fade = int(round(AUDIO_SAMPLE_RATE * fade_ms / 1000.0))
    fade = max(1, min(fade, len(out) // 4))
    if fade > 1:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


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

        # Never spill into the next cue (or past available_window).
        if i + 1 < len(segments):
            next_start = float(segments[i + 1]["start_sec"])
            max_sec = max(0.05, next_start - start_sec - 0.02)
        else:
            max_sec = float(seg.get("available_window") or seg.get("duration_sec") or 1.0)
        win = float(seg.get("available_window") or max_sec)
        max_sec = min(max_sec, win)
        max_samples = int(round(max_sec * AUDIO_SAMPLE_RATE))
        data = _fade_trim(data, max_samples)

        end = min(start + len(data), total_samples)
        sl = end - start
        if sl <= 0:
            continue
        # Replace, do not sum — prevents stacked voices on any residual overlap.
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

SYNTH_TRIM = '''
def _hard_trim_to_window(src: Path, dst: Path, window: float) -> None:
    """If atempo still overflows, cut with fade-out to available_window."""
    data, sr = sf.read(str(src), always_2d=False)
    data = np.asarray(data, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    max_samples = max(1, int(round(float(window) * sr)))
    if len(data) <= max_samples:
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        return
    out = data[:max_samples].copy()
    fade = max(1, min(int(sr * 0.025), len(out) // 4))
    out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    sf.write(str(dst), out, sr)
'''


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    (root / "src" / "assembler.py").write_text(ASSEMBLER, encoding="utf-8", newline="\n")
    print("wrote assembler.py")

    synth = root / "src" / "synthesizer.py"
    t = synth.read_text(encoding="utf-8")
    if "_hard_trim_to_window" not in t:
        # insert helper before synthesize_segments
        anchor = "def synthesize_segments(video_id: str) -> list[Path]:"
        if anchor not in t:
            raise SystemExit("anchor missing in synthesizer")
        t = t.replace(anchor, SYNTH_TRIM + "\n" + anchor)
        # after atempo / copy, always hard-trim
        old = """            if actual <= window + 1e-3:
                shutil.copy2(raw_path, final_path)
            else:
                speed = min(actual / max(window, 0.05), MAX_ATEMPO_SPEED)
                _apply_atempo(raw_path, final_path, speed)
            produced.append(final_path)"""
        new = """            if actual <= window + 1e-3:
                shutil.copy2(raw_path, final_path)
            else:
                speed = min(actual / max(window, 0.05), MAX_ATEMPO_SPEED)
                _apply_atempo(raw_path, final_path, speed)
            # Guarantee no spill into next cue even if atempo maxed out
            _hard_trim_to_window(final_path, final_path, window)
            produced.append(final_path)"""
        if old not in t:
            raise SystemExit("synth replace block missing")
        t = t.replace(old, new)
        synth.write_text(t, encoding="utf-8", newline="\n")
        print("patched synthesizer.py")
    else:
        print("synthesizer already patched")


if __name__ == "__main__":
    main()
