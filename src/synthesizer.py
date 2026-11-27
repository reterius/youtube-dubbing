"""XTTS-v2 cloning: fit-loop shortens English words then re-TTS (no mid-syllable cuts)."""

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
    MAX_FIT_RETRIES,
    MIN_FIT_WORDS,
    OPENVOICE_VENV_PYTHON,
    OVERLAP_GUARD_SEC,
    PROJECT_ROOT,
    TTS_BACKEND,
    XTTS_MODEL_ID,
    apply_torch_threads,
    bootstrap_env,
    ensure_ffmpeg,
    workspace_paths,
)
from .textfit import next_fit_english, window_word_budget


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
        raise RuntimeError(f"atempo basarisiz ({speed}): {result.stderr}")


def _patch_xtts_audio_loader() -> None:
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
        return torch.from_numpy(data).float().unsqueeze(0)

    xtts_mod.load_audio = load_audio


def _load_xtts():
    bootstrap_env()
    apply_torch_threads()
    _patch_xtts_audio_loader()
    from TTS.api import TTS
    return TTS(model_name=XTTS_MODEL_ID, progress_bar=False, gpu=False)


def _ref_paths(reference_wav: Path) -> list[str]:
    paths = [str(reference_wav)]
    alt = reference_wav.parent / "reference_voice_b.wav"
    if alt.exists() and alt.stat().st_size > 1000:
        paths.append(str(alt))
    return paths


def _get_conditioning_latents(tts, reference_wav: Path):
    model = tts.synthesizer.tts_model
    refs = _ref_paths(reference_wav)
    if hasattr(model, "get_conditioning_latents"):
        return model.get_conditioning_latents(audio_path=refs)
    if hasattr(model, "get_speaker_embedding"):
        return None, model.get_speaker_embedding(refs[0])
    raise RuntimeError("XTTS conditioning API yok")


def _synthesize_one(tts, text, reference_wav, out_path, gpt_cond_latent, speaker_embedding):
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
                    temperature=0.65,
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
            pass
    tts.tts_to_file(
        text=text,
        file_path=str(out_path),
        speaker_wav=str(reference_wav),
        language="en",
    )


def _slot_window(seg: dict[str, Any], next_seg: dict[str, Any] | None) -> float:
    start = float(seg["start_sec"])
    win = float(seg.get("available_window") or seg.get("duration_sec") or 1.0)
    if next_seg is not None:
        gap = float(next_seg["start_sec"]) - start - OVERLAP_GUARD_SEC
        win = min(win, max(0.05, gap))
    return max(0.05, win)


def _fit_segment(
    tts,
    text: str,
    window: float,
    reference_wav: Path,
    raw_path: Path,
    final_path: Path,
    gpt_cond_latent,
    speaker_embedding,
    source_tr: str | None = None,
    max_words: int | None = None,
) -> tuple[str, float, list[str]]:
    """
    TTS → if too long: meaning-safe shorten → last-resort rewrite → re-TTS.
    Mild atempo only when already close (ratio <= MAX_ATEMPO).
    Never hard-cuts audio mid-syllable.
    """
    log: list[str] = []
    current = text.strip()
    word_budget = (
        int(max_words)
        if max_words is not None
        else window_word_budget(window)
    )

    for attempt in range(MAX_FIT_RETRIES + 1):
        _synthesize_one(
            tts, current, reference_wav, raw_path, gpt_cond_latent, speaker_embedding
        )
        actual = _wav_duration(raw_path)
        log.append(f"try{attempt}: {actual:.2f}s / win {window:.2f}s | {current}")

        if actual <= window + 1e-3:
            shutil.copy2(raw_path, final_path)
            return current, actual, log

        ratio = actual / max(window, 0.05)

        # Close enough → pitch-preserving speedup only (no word cut needed)
        if ratio <= MAX_ATEMPO_SPEED + 1e-6:
            _apply_atempo(raw_path, final_path, ratio)
            return current, _wav_duration(final_path), log

        # Still too long → safe shorten, else last-resort rewrite (do NOT slice audio)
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

    # Exhausted retries
    _apply_atempo(raw_path, final_path, MAX_ATEMPO_SPEED)
    return current, _wav_duration(final_path), log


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
    dirty = False
    try:
        try:
            gpt_cond_latent, speaker_embedding = _get_conditioning_latents(tts, ref)
        except Exception:
            gpt_cond_latent, speaker_embedding = None, None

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
                tts,
                text,
                window,
                ref,
                raw_path,
                final_path,
                gpt_cond_latent,
                speaker_embedding,
                source_tr=(seg.get("text") or "").strip() or None,
                max_words=window_word_budget(
                    window, max_word_budget=seg.get("max_word_budget")
                ),
            )
            for line in log:
                print(f"[fit {sid:04d}] {line}")

            if fitted != text:
                seg["text_en_original"] = text
                seg["text_en"] = fitted
                seg["fit_shortened"] = True
                if any(line.startswith("rewrite:") for line in log):
                    seg["fit_rewritten"] = True
                dirty = True
            seg["tts_duration_sec"] = round(dur, 3)
            produced.append(final_path)

            # Safety: if still over after max atempo, leave as-is but flag
            # (assembler will not stack; may leave a tiny gap cut via replace clamp
            # only if absolutely required — preferred path is text fit)
            if dur > window + 0.05:
                print(
                    f"[fit {sid:04d}] STILL_OVER dur={dur:.2f} win={window:.2f} text={fitted!r}"
                )
    finally:
        try:
            from .rewrite_llm import unload_rewrite_llm

            unload_rewrite_llm()
        except Exception:
            pass
        del tts
        gc.collect()
        try:
            import torch
            if hasattr(torch, "cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    if dirty:
        paths["translated_segments"].write_text(
            json.dumps(segments, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return produced


def _run_openvoice_subprocess(video_id: str) -> list[Path]:
    """Run Melo+OpenVoice in its dedicated venv so Coqui deps stay untouched."""
    py = Path(OPENVOICE_VENV_PYTHON)
    if not py.exists():
        raise RuntimeError(
            f"OpenVoice python missing: {py}. Run scripts/setup_openvoice.sh first."
        )
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env.setdefault("TTS_BACKEND", "openvoice")
    cmd = [str(py), "-m", "src.openvoice_synth", video_id]
    print(f"[synthesizer] OpenVoice via {py}")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    if result.returncode != 0:
        raise RuntimeError(f"openvoice_synth failed (exit {result.returncode})")
    paths = workspace_paths(video_id)
    segments = json.loads(paths["translated_segments"].read_text(encoding="utf-8"))
    out = []
    for seg in segments:
        p = paths["chunks"] / f"chunk_{int(seg['id']):04d}.wav"
        if not p.exists() or p.stat().st_size == 0:
            raise RuntimeError(f"OpenVoice missing chunk: {p}")
        out.append(p)
    return out


def run_synthesizer(video_id: str) -> list[Path]:
    from .config import refresh_runtime_config

    refresh_runtime_config()
    backend = (TTS_BACKEND or "xtts").strip().lower()
    if backend in ("elevenlabs", "eleven", "11labs"):
        from .elevenlabs_synth import run_elevenlabs_synthesizer

        return run_elevenlabs_synthesizer(video_id)
    if backend in ("openvoice", "melo", "melo_openvoice", "melo+openvoice"):
        # Prefer in-process if openvoice is already importable (openvoice venv).
        try:
            import openvoice  # noqa: F401
            from .openvoice_synth import run_openvoice_synthesizer

            return run_openvoice_synthesizer(video_id)
        except ImportError:
            return _run_openvoice_subprocess(video_id)
    return synthesize_segments(video_id)
