"""ElevenLabs Instant Voice Clone + TTS with the same fit-loop pacing as XTTS."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .config import (
    ELEVENLABS_API_KEY,
    ELEVENLABS_MODEL_ID,
    ELEVENLABS_VOICE_ID,
    MAX_ATEMPO_SPEED,
    MAX_FIT_RETRIES,
    MIN_FIT_WORDS,
    OVERLAP_GUARD_SEC,
    ensure_ffmpeg,
    workspace_paths,
)
from .textfit import next_fit_english, window_word_budget

API_BASE = "https://api.elevenlabs.io/v1"


def _wav_duration(path: Path) -> float:
    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def _apply_atempo(src: Path, dst: Path, speed: float) -> None:
    ffmpeg = ensure_ffmpeg()
    speed = max(0.5, min(float(speed), MAX_ATEMPO_SPEED))
    factors: list[float] = []
    remaining = speed
    while remaining > 2.0 + 1e-6:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5 - 1e-6:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    filt = ",".join(f"atempo={f:.4f}" for f in factors)
    cmd = [
        ffmpeg, "-y", "-i", str(src),
        "-filter:a", filt, "-ar", "22050", "-ac", "1",
        "-c:a", "pcm_s16le", str(dst),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not dst.exists():
        raise RuntimeError(f"atempo failed ({speed}): {result.stderr}")


def _slot_window(seg: dict[str, Any], next_seg: dict[str, Any] | None) -> float:
    start = float(seg["start_sec"])
    win = float(seg.get("available_window") or seg.get("duration_sec") or 1.0)
    if next_seg is not None:
        gap = float(next_seg["start_sec"]) - start - OVERLAP_GUARD_SEC
        win = min(win, max(0.05, gap))
    return max(0.05, win)


def _api_key() -> str:
    key = (ELEVENLABS_API_KEY or os.environ.get("ELEVENLABS_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("ELEVENLABS_API_KEY missing (.env)")
    return key


def _headers(json_body: bool = False) -> dict[str, str]:
    h = {"xi-api-key": _api_key()}
    if json_body:
        h["Content-Type"] = "application/json"
        h["Accept"] = "audio/mpeg"
    return h


def _ref_files(paths: dict[str, Path]) -> list[Path]:
    refs = [paths["reference_voice"]]
    alt = paths["base"] / "reference_voice_b.wav"
    if alt.exists() and alt.stat().st_size > 1000:
        refs.append(alt)
    for r in refs:
        if not r.exists():
            raise RuntimeError(f"reference missing: {r}")
    return refs


def ensure_instant_voice(video_id: str) -> str:
    """Return voice_id: env/cache, or create Instant Voice Clone from reference wavs."""
    paths = workspace_paths(video_id)
    cache = paths["base"] / "elevenlabs_voice_id.txt"
    env_id = (ELEVENLABS_VOICE_ID or os.environ.get("ELEVENLABS_VOICE_ID") or "").strip()
    if env_id:
        cache.write_text(env_id + "\n", encoding="utf-8")
        return env_id
    if cache.exists():
        cached = cache.read_text(encoding="utf-8").strip()
        if cached:
            print(f"[elevenlabs] using cached voice_id={cached[:8]}...")
            return cached

    import urllib.request

    refs = _ref_files(paths)
    boundary = "----ytDubBoundary7f3a9c"
    body = bytearray()

    def add_field(name: str, value: str) -> None:
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(value.encode("utf-8"))
        body.extend(b"\r\n")

    def add_file(name: str, path: Path) -> None:
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(
            (
                f'Content-Disposition: form-data; name="{name}"; '
                f'filename="{path.name}"\r\n'
            ).encode()
        )
        body.extend(b"Content-Type: audio/wav\r\n\r\n")
        body.extend(path.read_bytes())
        body.extend(b"\r\n")

    add_field("name", f"yt-dub-{video_id}")
    add_field(
        "description",
        f"Instant voice clone for yt-dub-local video {video_id}",
    )
    add_field("labels", '{"source":"yt-dub-local"}')
    for ref in refs:
        add_file("files", ref)
    body.extend(f"--{boundary}--\r\n".encode())

    req = urllib.request.Request(
        f"{API_BASE}/voices/add",
        data=bytes(body),
        method="POST",
        headers={
            "xi-api-key": _api_key(),
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Accept": "application/json",
        },
    )
    print(f"[elevenlabs] creating Instant Voice Clone from {len(refs)} ref(s)...")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        detail = ""
        if hasattr(exc, "read"):
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
        raise RuntimeError(f"voice clone failed: {exc} {detail}") from exc

    voice_id = payload.get("voice_id") or payload.get("voiceId")
    if not voice_id:
        raise RuntimeError(f"voice clone response missing voice_id: {payload}")
    cache.write_text(str(voice_id) + "\n", encoding="utf-8")
    print(f"[elevenlabs] voice_id cached ({str(voice_id)[:8]}...)")
    return str(voice_id)


def _tts_to_wav(voice_id: str, text: str, out_wav: Path) -> None:
    import urllib.error
    import urllib.request

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    mp3_path = out_wav.with_suffix(".mp3")
    payload = json.dumps(
        {
            "text": text,
            "model_id": ELEVENLABS_MODEL_ID,
            "voice_settings": {
                "stability": 0.45,
                "similarity_boost": 0.85,
                "style": 0.0,
                "use_speaker_boost": True,
            },
        }
    ).encode("utf-8")
    url = f"{API_BASE}/text-to-speech/{voice_id}?output_format=mp3_44100_128"
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers=_headers(json_body=True),
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                mp3_path.write_bytes(resp.read())
            break
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"TTS HTTP {exc.code}: {body}") from exc
    else:
        raise RuntimeError("TTS failed after retries")

    ffmpeg = ensure_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-i", str(mp3_path),
        "-ar", "22050", "-ac", "1", "-c:a", "pcm_s16le", str(out_wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not out_wav.exists():
        raise RuntimeError(f"mp3->wav failed: {result.stderr}")
    mp3_path.unlink(missing_ok=True)


def _fit_segment(
    voice_id: str,
    text: str,
    window: float,
    raw_path: Path,
    final_path: Path,
    source_tr: str | None = None,
    max_words: int | None = None,
) -> tuple[str, float, list[str]]:
    log: list[str] = []
    current = text.strip()
    word_budget = (
        int(max_words)
        if max_words is not None
        else window_word_budget(window)
    )
    for attempt in range(MAX_FIT_RETRIES + 1):
        _tts_to_wav(voice_id, current, raw_path)
        actual = _wav_duration(raw_path)
        log.append(f"try{attempt}: {actual:.2f}s / win {window:.2f}s | {current}")
        if actual <= window + 1e-3:
            shutil.copy2(raw_path, final_path)
            return current, actual, log
        ratio = actual / max(window, 0.05)
        if ratio <= MAX_ATEMPO_SPEED + 1e-6:
            _apply_atempo(raw_path, final_path, ratio)
            return current, _wav_duration(final_path), log
        nxt, method = next_fit_english(
            current,
            min_words=MIN_FIT_WORDS,
            max_words=word_budget,
            source_tr=source_tr,
        )
        if nxt is None or nxt == current:
            _apply_atempo(raw_path, final_path, MAX_ATEMPO_SPEED)
            final_dur = _wav_duration(final_path)
            log.append(
                f"WARN cannot fit further; atempo {MAX_ATEMPO_SPEED} -> {final_dur:.2f}s"
            )
            return current, final_dur, log
        log.append(f"{method}: {current!r} -> {nxt!r}")
        current = nxt
    _apply_atempo(raw_path, final_path, MAX_ATEMPO_SPEED)
    return current, _wav_duration(final_path), log


def synthesize_elevenlabs(video_id: str) -> list[Path]:
    paths = workspace_paths(video_id)
    segments = json.loads(paths["translated_segments"].read_text(encoding="utf-8"))
    chunks_dir = paths["chunks"]
    chunks_dir.mkdir(parents=True, exist_ok=True)

    expected = [chunks_dir / f"chunk_{int(s['id']):04d}.wav" for s in segments]
    if expected and all(p.exists() and p.stat().st_size > 0 for p in expected):
        return expected

    voice_id = ensure_instant_voice(video_id)
    produced: list[Path] = []
    dirty = False
    for i, seg in enumerate(segments):
        sid = int(seg["id"])
        text = (seg.get("text_en") or "").strip()
        nxt = segments[i + 1] if i + 1 < len(segments) else None
        window = _slot_window(seg, nxt)
        raw_path = chunks_dir / f"chunk_raw_{sid:04d}.wav"
        final_path = chunks_dir / f"chunk_{sid:04d}.wav"

        if final_path.exists() and final_path.stat().st_size > 0:
            produced.append(final_path)
            continue
        if not text:
            sf.write(str(final_path), np.zeros(2205, dtype=np.float32), 22050)
            produced.append(final_path)
            continue

        fitted, dur, log = _fit_segment(
            voice_id,
            text,
            window,
            raw_path,
            final_path,
            source_tr=(seg.get("text") or "").strip() or None,
            max_words=window_word_budget(
                window, max_word_budget=seg.get("max_word_budget")
            ),
        )
        for line in log:
            print(f"[eleven {sid:04d}] {line}")
        if fitted != text:
            seg["text_en_original"] = text
            seg["text_en"] = fitted
            seg["fit_shortened"] = True
            if any(line.startswith("rewrite:") for line in log):
                seg["fit_rewritten"] = True
            dirty = True
        seg["tts_duration_sec"] = round(dur, 3)
        seg["tts_backend"] = "elevenlabs"
        produced.append(final_path)

    if dirty:
        paths["translated_segments"].write_text(
            json.dumps(segments, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    try:
        from .rewrite_llm import unload_rewrite_llm

        unload_rewrite_llm()
    except Exception:
        pass
    return produced


def run_elevenlabs_synthesizer(video_id: str) -> list[Path]:
    return synthesize_elevenlabs(video_id)
