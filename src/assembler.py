"""Place paced chunks onto the original timeline — replace, never stack."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .config import AUDIO_SAMPLE_RATE, OVERLAP_GUARD_SEC, ensure_ffmpeg, workspace_paths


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

        # Soft ceiling: never write past next cue (fit-loop should already ensure this).
        if i + 1 < len(segments):
            max_sec = max(
                0.05,
                float(segments[i + 1]["start_sec"]) - start_sec - OVERLAP_GUARD_SEC,
            )
        else:
            max_sec = float(seg.get("available_window") or 1.0)
        max_samples = int(round(max_sec * AUDIO_SAMPLE_RATE))
        if len(data) > max_samples:
            # Last-resort: only if fit-loop + atempo still spilled.
            # Prefer ending on near-silence sample rather than arbitrary mid-phone.
            cut = max_samples
            # search last 40ms for lowest-energy sample as cut point
            search = min(len(data), max_samples)
            window = data[max(0, search - int(AUDIO_SAMPLE_RATE * 0.04)) : search]
            if len(window) > 8:
                local = np.abs(window)
                # cut at quietest point in the search region, mapped back
                off = int(np.argmin(local))
                cut = max(1, search - len(window) + off)
                cut = min(cut, max_samples)
            data = data[:cut].copy()
            fade = min(int(AUDIO_SAMPLE_RATE * 0.02), max(1, len(data) // 5))
            data[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            print(f"[assemble] last-resort quiet-cut chunk {sid:04d}")

        end = min(start + len(data), total_samples)
        sl = end - start
        if sl <= 0:
            continue
        mix[start:end] = data[:sl]  # replace, never +=

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 1e-6:
        mix = mix * (0.89 / peak)

    sf.write(str(out_wav), mix, AUDIO_SAMPLE_RATE, subtype="PCM_16")
    ffmpeg = ensure_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-i", str(out_wav),
        "-codec:a", "libmp3lame", "-b:a", "192k",
        "-ar", str(AUDIO_SAMPLE_RATE), str(out_mp3),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not out_mp3.exists():
        raise RuntimeError(f"mp3 encode basarisiz:\n{result.stderr}")
    return out_wav, out_mp3


def run_assembler(video_id: str, force: bool = False) -> tuple[Path, Path]:
    return assemble(video_id, force=force)
