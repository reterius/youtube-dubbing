"""Rewrite synthesizer.py on disk with soundfile-safe XTTS path."""
from pathlib import Path

CONTENT = r'''"""XTTS-v2 cloning with cached speaker latents + ffmpeg atempo pacing."""

from __future__ import annotations

import gc
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .config import (
    MAX_ATEMPO_SPEED,
    XTTS_MODEL_ID,
    apply_torch_threads,
    bootstrap_env,
    ensure_ffmpeg,
    workspace_paths,
)


def _wav_duration(path: Path) -> float:
    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def _apply_atempo(src: Path, dst: Path, speed: float) -> None:
    """Pitch-preserving time stretch. Chains atempo filters if needed (0.5-2.0 each)."""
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
        ffmpeg,
        "-y",
        "-i",
        str(src),
        "-filter:a",
        filt,
        "-ar",
        "22050",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not dst.exists():
        raise RuntimeError(f"atempo basarisiz ({speed}): {result.stderr}")


def _patch_xtts_audio_loader() -> None:
    """Avoid torchaudio/torchcodec CUDA deps; load ref wav via soundfile."""
    import torch
    from TTS.tts.models import xtts as xtts_mod

    def load_audio(audiopath, sampling_rate):
        data, sr = sf.read(str(audiopath), dtype="float32", always_2d=False)
        data = np.asarray(data, dtype=np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if int(sr) != int(sampling_rate) and len(data) > 1:
            n_out = max(1, int(round(len(data) * float(sampling_rate) / float(sr))))
            x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
            data = np.interp(x_new, x_old, data).astype(np.float32)
        wav = torch.from_numpy(data).float()
        # XTTS expects mono 1-D then unsqueezes internally in places; match torchaudio (C, T)
        return wav.unsqueeze(0), int(sampling_rate)

    xtts_mod.load_audio = load_audio


def _load_xtts():
    bootstrap_env()
    apply_torch_threads()
    _patch_xtts_audio_loader()
    from TTS.api import TTS

    tts = TTS(model_name=XTTS_MODEL_ID, progress_bar=False, gpu=False)
    return tts


def _get_conditioning_latents(tts, reference_wav: Path):
    """Compute speaker latents once; reuse across all segments (~40% CPU save)."""
    model = tts.synthesizer.tts_model
    if hasattr(model, "get_conditioning_latents"):
        return model.get_conditioning_latents(audio_path=[str(reference_wav)])
    if hasattr(model, "get_speaker_embedding"):
        emb = model.get_speaker_embedding(str(reference_wav))
        return None, emb
    raise RuntimeError("XTTS model conditioning API bulunamadi.")


def _synthesize_one(
    tts,
    text: str,
    reference_wav: Path,
    out_path: Path,
    gpt_cond_latent,
    speaker_embedding,
) -> None:
    model = tts.synthesizer.tts_model
    if gpt_cond_latent is not None and hasattr(model, "inference"):
        import torch

        try:
            with torch.no_grad():
                result = model.inference(
                    text=text,
                    language="en",
                    gpt_cond_latent=gpt_cond_latent,
                    speaker_embedding=speaker_embedding,
                    temperature=0.7,
                    enable_text_splitting=True,
                )
            wav = result["wav"]
            if hasattr(wav, "cpu"):
                wav = wav.cpu().numpy()
            wav = np.asarray(wav, dtype=np.float32)
            sr = getattr(model, "output_sample_rate", None) or 24000
            if hasattr(model, "args") and getattr(model.args, "output_sample_rate", None):
                sr = model.args.output_sample_rate
            sf.write(str(out_path), wav, int(sr))
            return
        except Exception:
            # transformers/coqui version skew — fall back to high-level API
            pass

    tts.tts_to_file(
        text=text,
        file_path=str(out_path),
        speaker_wav=str(reference_wav),
        language="en",
    )


def synthesize_segments(video_id: str) -> list[Path]:
    paths = workspace_paths(video_id)
    segments = json.loads(paths["translated_segments"].read_text(encoding="utf-8"))
    ref = paths["reference_voice"]
    chunks_dir = paths["chunks"]
    chunks_dir.mkdir(parents=True, exist_ok=True)

    expected = []
    all_done = True
    for seg in segments:
        sid = int(seg["id"])
        final = chunks_dir / f"chunk_{sid:04d}.wav"
        expected.append(final)
        if not (final.exists() and final.stat().st_size > 0):
            all_done = False
    if all_done and expected:
        return expected

    tts = _load_xtts()
    produced: list[Path] = []
    try:
        try:
            gpt_cond_latent, speaker_embedding = _get_conditioning_latents(tts, ref)
        except Exception:
            gpt_cond_latent, speaker_embedding = None, None

        for seg in segments:
            sid = int(seg["id"])
            text = (seg.get("text_en") or "").strip()
            window = float(seg.get("available_window") or seg.get("duration_sec") or 1.0)
            raw_path = chunks_dir / f"chunk_raw_{sid:04d}.wav"
            final_path = chunks_dir / f"chunk_{sid:04d}.wav"

            if final_path.exists() and final_path.stat().st_size > 0:
                produced.append(final_path)
                continue

            if not text:
                sf.write(str(final_path), np.zeros(2205, dtype=np.float32), 22050)
                produced.append(final_path)
                continue

            _synthesize_one(
                tts, text, ref, raw_path, gpt_cond_latent, speaker_embedding
            )
            actual = _wav_duration(raw_path)
            if actual <= window + 1e-3:
                shutil.copy2(raw_path, final_path)
            else:
                speed = min(actual / max(window, 0.05), MAX_ATEMPO_SPEED)
                _apply_atempo(raw_path, final_path, speed)
            produced.append(final_path)
    finally:
        del tts
        gc.collect()
        try:
            import torch

            if hasattr(torch, "cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return produced


def run_synthesizer(video_id: str) -> list[Path]:
    return synthesize_segments(video_id)
'''

path = Path("/opt/yt-dub-local/src/synthesizer.py")
# also write local if present
local = Path(__file__).resolve().parents[1] / "src" / "synthesizer.py"
for p in (local, path):
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(CONTENT, encoding="utf-8", newline="\n")
        print("wrote", p)
    except Exception as exc:
        print("skip", p, exc)
