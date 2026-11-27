"""MeloTTS (base EN) + OpenVoice V2 tone-color conversion.

Runs in the OpenVoice venv (see scripts/setup_openvoice.sh). Sequential RAM:
load Melo → synth all base chunks → free Melo → load converter → convert.
"""

from __future__ import annotations

import gc
import json
import os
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
    OPENVOICE_CKPT_DIR,
    OPENVOICE_SPEAKER,
    OVERLAP_GUARD_SEC,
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
        raise RuntimeError(f"atempo failed ({speed}): {result.stderr}")


def _slot_window(seg: dict[str, Any], next_seg: dict[str, Any] | None) -> float:
    start = float(seg["start_sec"])
    win = float(seg.get("available_window") or seg.get("duration_sec") or 1.0)
    if next_seg is not None:
        gap = float(next_seg["start_sec"]) - start - OVERLAP_GUARD_SEC
        win = min(win, max(0.05, gap))
    return max(0.05, win)


def _ref_list(paths: dict[str, Path]) -> list[str]:
    refs = [str(paths["reference_voice"])]
    alt = paths["base"] / "reference_voice_b.wav"
    if alt.exists() and alt.stat().st_size > 1000:
        refs.append(str(alt))
    return refs


def _resolve_ckpt() -> Path:
    raw = os.environ.get("OPENVOICE_CKPT_DIR") or str(OPENVOICE_CKPT_DIR)
    ckpt = Path(raw).expanduser().resolve()
    conv = ckpt / "converter" / "checkpoint.pth"
    if not conv.exists():
        raise RuntimeError(
            f"OpenVoice checkpoints missing: {conv}. Run scripts/setup_openvoice.sh"
        )
    return ckpt


def _pick_speaker(spk2id: dict) -> tuple[str, int]:
    preferred = [
        OPENVOICE_SPEAKER,
        "EN-US",
        "EN-Newest",
        "EN-BR",
        "EN-AU",
        "EN-Default",
    ]
    keys = list(spk2id.keys())
    lower_map = {k.lower().replace("_", "-"): k for k in keys}
    for want in preferred:
        if not want:
            continue
        key = lower_map.get(want.lower().replace("_", "-"))
        if key is not None:
            return key, int(spk2id[key])
    if not keys:
        raise RuntimeError("MeloTTS has no EN speakers")
    k0 = keys[0]
    return k0, int(spk2id[k0])


def _source_se_path(ckpt: Path, speaker_key: str) -> Path:
    # Melo keys like EN-US → file en-us.pth
    fname = speaker_key.lower().replace("_", "-") + ".pth"
    p = ckpt / "base_speakers" / "ses" / fname
    if not p.exists():
        # try without dashes
        alts = list((ckpt / "base_speakers" / "ses").glob("*.pth"))
        raise RuntimeError(f"source SE missing: {p}; available={[a.name for a in alts]}")
    return p


def _melo_to_file(model, text: str, speaker_id: int, out_path: Path, speed: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.tts_to_file(text, speaker_id, str(out_path), speed=float(speed))


def _fit_melo(
    model,
    text: str,
    window: float,
    speaker_id: int,
    raw_path: Path,
    fitted_path: Path,
    source_tr: str | None = None,
    max_words: int | None = None,
) -> tuple[str, float, list[str]]:
    """Generate EN with MeloTTS; shorten words / bump speed / mild atempo to fit window."""
    log: list[str] = []
    current = text.strip()
    speed = 1.0
    word_budget = (
        int(max_words)
        if max_words is not None
        else window_word_budget(window)
    )

    for attempt in range(MAX_FIT_RETRIES + 1):
        _melo_to_file(model, current, speaker_id, raw_path, speed)
        actual = _wav_duration(raw_path)
        log.append(
            f"try{attempt}: {actual:.2f}s / win {window:.2f}s speed={speed:.2f} | {current}"
        )

        if actual <= window + 1e-3:
            shutil.copy2(raw_path, fitted_path)
            return current, actual, log

        ratio = actual / max(window, 0.05)

        # Prefer Melo speed knob before text cuts
        if speed < MAX_ATEMPO_SPEED - 1e-6 and ratio <= MAX_ATEMPO_SPEED + 0.15:
            new_speed = min(MAX_ATEMPO_SPEED, speed * ratio)
            if new_speed > speed + 0.02:
                speed = new_speed
                log.append(f"melo_speed -> {speed:.3f}")
                continue

        if ratio <= MAX_ATEMPO_SPEED + 1e-6:
            _apply_atempo(raw_path, fitted_path, ratio)
            return current, _wav_duration(fitted_path), log

        nxt, method = next_fit_english(
            current,
            min_words=MIN_FIT_WORDS,
            max_words=word_budget,
            source_tr=source_tr,
        )
        if nxt is None or nxt == current:
            _apply_atempo(raw_path, fitted_path, MAX_ATEMPO_SPEED)
            final_dur = _wav_duration(fitted_path)
            log.append(
                f"WARN cannot fit further; atempo {MAX_ATEMPO_SPEED} -> {final_dur:.2f}s"
            )
            return current, final_dur, log

        log.append(f"{method}: {current!r} -> {nxt!r}")
        current = nxt
        speed = min(MAX_ATEMPO_SPEED, max(speed, ratio / 1.05))

    _apply_atempo(raw_path, fitted_path, MAX_ATEMPO_SPEED)
    return current, _wav_duration(fitted_path), log


def _free_torch() -> None:
    gc.collect()
    try:
        import torch

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def synthesize_openvoice(video_id: str) -> list[Path]:
    bootstrap_env()
    apply_torch_threads()
    paths = workspace_paths(video_id)
    segments = json.loads(paths["translated_segments"].read_text(encoding="utf-8"))
    chunks_dir = paths["chunks"]
    chunks_dir.mkdir(parents=True, exist_ok=True)
    base_dir = chunks_dir / "melo_base"
    base_dir.mkdir(parents=True, exist_ok=True)

    expected = [chunks_dir / f"chunk_{int(s['id']):04d}.wav" for s in segments]
    if expected and all(p.exists() and p.stat().st_size > 0 for p in expected):
        return expected

    ckpt = _resolve_ckpt()
    refs = _ref_list(paths)
    for r in refs:
        if not Path(r).exists():
            raise RuntimeError(f"reference missing: {r}")

    # ----- Phase A: MeloTTS base speech -----
    from melo.api import TTS as MeloTTS

    print("[openvoice] loading MeloTTS EN (CPU)...")
    melo = MeloTTS(language="EN", device="cpu")
    speaker_key, speaker_id = _pick_speaker(dict(melo.hps.data.spk2id))
    print(f"[openvoice] melo speaker={speaker_key} id={speaker_id}")

    dirty = False
    produced_base: list[Path] = []
    try:
        for i, seg in enumerate(segments):
            sid = int(seg["id"])
            text = (seg.get("text_en") or "").strip()
            nxt = segments[i + 1] if i + 1 < len(segments) else None
            window = _slot_window(seg, nxt)
            raw_path = base_dir / f"raw_{sid:04d}.wav"
            fitted_path = base_dir / f"fitted_{sid:04d}.wav"
            final_path = chunks_dir / f"chunk_{sid:04d}.wav"

            if final_path.exists() and final_path.stat().st_size > 0:
                produced_base.append(fitted_path if fitted_path.exists() else final_path)
                continue

            if not text:
                sf.write(str(fitted_path), np.zeros(2205, dtype=np.float32), 22050)
                produced_base.append(fitted_path)
                continue

            fitted, dur, log = _fit_melo(
                melo,
                text,
                window,
                speaker_id,
                raw_path,
                fitted_path,
                source_tr=(seg.get("text") or "").strip() or None,
                max_words=window_word_budget(
                    window, max_word_budget=seg.get("max_word_budget")
                ),
            )
            for line in log:
                print(f"[melo {sid:04d}] {line}")
            if fitted != text:
                seg["text_en_original"] = text
                seg["text_en"] = fitted
                seg["fit_shortened"] = True
                if any(line.startswith("rewrite:") for line in log):
                    seg["fit_rewritten"] = True
                dirty = True
            seg["tts_duration_sec"] = round(dur, 3)
            seg["tts_backend"] = "melo+openvoice"
            produced_base.append(fitted_path)
    finally:
        del melo
        _free_torch()

    if dirty:
        paths["translated_segments"].write_text(
            json.dumps(segments, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ----- Phase B: OpenVoice tone convert -----
    import torch
    from openvoice.api import ToneColorConverter

    print("[openvoice] loading ToneColorConverter (CPU)...")
    converter = ToneColorConverter(
        str(ckpt / "converter" / "config.json"), device="cpu"
    )
    converter.load_ckpt(str(ckpt / "converter" / "checkpoint.pth"))

    se_dir = paths["base"] / "openvoice_se"
    se_dir.mkdir(parents=True, exist_ok=True)
    se_path = se_dir / "target_se.pth"
    print(f"[openvoice] extract_se from {refs}")
    target_se = converter.extract_se(refs, se_save_path=str(se_path))
    src_se_file = _source_se_path(ckpt, speaker_key)
    source_se = torch.load(str(src_se_file), map_location="cpu")
    print(f"[openvoice] source_se={src_se_file.name}")

    produced: list[Path] = []
    try:
        for seg in segments:
            sid = int(seg["id"])
            fitted_path = base_dir / f"fitted_{sid:04d}.wav"
            final_path = chunks_dir / f"chunk_{sid:04d}.wav"
            if final_path.exists() and final_path.stat().st_size > 0:
                produced.append(final_path)
                continue
            if not fitted_path.exists():
                raise RuntimeError(f"missing melo fitted chunk: {fitted_path}")
            print(f"[openvoice] convert {sid:04d}")
            converter.convert(
                audio_src_path=str(fitted_path),
                src_se=source_se,
                tgt_se=target_se,
                output_path=str(final_path),
                message="@reterius",
            )
            if not final_path.exists() or final_path.stat().st_size == 0:
                raise RuntimeError(f"convert produced empty: {final_path}")
            # Normalize duration if convert drifted slightly over window
            nxt_idx = next(
                (i for i, s in enumerate(segments) if int(s["id"]) == sid), None
            )
            if nxt_idx is not None:
                nxt = (
                    segments[nxt_idx + 1]
                    if nxt_idx + 1 < len(segments)
                    else None
                )
                window = _slot_window(segments[nxt_idx], nxt)
                dur = _wav_duration(final_path)
                if dur > window + 0.05:
                    ratio = dur / window
                    if ratio <= MAX_ATEMPO_SPEED + 1e-6:
                        tmp = final_path.with_suffix(".tmp.wav")
                        _apply_atempo(final_path, tmp, ratio)
                        tmp.replace(final_path)
                        print(
                            f"[openvoice {sid:04d}] post-atempo {dur:.2f}->{_wav_duration(final_path):.2f}"
                        )
            produced.append(final_path)
    finally:
        try:
            from .rewrite_llm import unload_rewrite_llm

            unload_rewrite_llm()
        except Exception:
            pass
        del converter
        _free_torch()

    return produced


def run_openvoice_synthesizer(video_id: str) -> list[Path]:
    return synthesize_openvoice(video_id)


if __name__ == "__main__":
    import sys

    vid = sys.argv[1] if len(sys.argv) > 1 else ""
    if not vid:
        raise SystemExit("usage: python -m src.openvoice_synth <video_id>")
    out = run_openvoice_synthesizer(vid)
    print("DONE", len(out), "chunks")
