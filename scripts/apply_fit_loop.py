#!/usr/bin/env python3
"""Install meaning-preserving fit-loop (shorten words → re-TTS), no mid-syllable cuts."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TEXTFIT = r'''"""Shorten English lines by dropping whole words — never mid-syllable audio cuts."""

from __future__ import annotations

import re

_FILLER = re.compile(
    r"\b(basically|actually|literally|really|very|quite|simply|somehow|rather|"
    r"just|also|even|still|almost|nearly|perhaps|maybe|sort of|kind of)\b",
    re.IGNORECASE,
)
_LEAD = re.compile(r"^(and|but|so|well|now|then|also)\b[\s,]+", re.IGNORECASE)
_ADJ_ADV = {
    "big", "small", "large", "great", "huge", "tiny", "good", "bad", "new", "old",
    "long", "short", "high", "low", "many", "much", "more", "most", "some", "any",
    "important", "interesting", "possible", "natural", "special", "different",
    "quickly", "slowly", "clearly", "simply", "highly", "nearly", "almost",
    "entirely", "completely", "totally", "quite", "rather", "fairly",
}
_KEEP_TAIL = {".", "!", "?", ",", ";", ":"}


def word_list(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", (text or "").strip()) if w]


def join_words(words: list[str], punct: str = "") -> str:
    if not words:
        return ""
    out = " ".join(words).strip(" ,;")
    if punct and not out.endswith((".", "!", "?")):
        out += punct
    return out


def detect_punct(text: str) -> str:
    t = (text or "").rstrip()
    if t.endswith((".", "!", "?")):
        return t[-1]
    return ""


def shorten_english(text: str, min_words: int = 2) -> str | None:
    """
    One shortening step. Prefer meaning-preserving drops:
      1) filler words
      2) leading And/But/So...
      3) trailing clause after last comma
      4) one soft adjective/adverb
      5) drop last content word
    Returns None if text cannot be shortened further.
    """
    original = (text or "").strip()
    if not original:
        return None
    punct = detect_punct(original)
    words = word_list(original)

    # 1) fillers
    cleaned = _FILLER.sub("", original)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")
    w2 = word_list(cleaned)
    if len(w2) < len(words) and len(w2) >= min_words:
        return join_words(w2, punct)

    # 2) leading discourse marker
    cleaned2 = _LEAD.sub("", cleaned if w2 else original).strip()
    w3 = word_list(cleaned2)
    if len(w3) < len(words) and len(w3) >= min_words:
        return join_words(w3, punct)

    body = cleaned2 if w3 else original
    words = word_list(body)

    # 3) drop trailing clause after last comma (keep first clause)
    if "," in body:
        left = body.rsplit(",", 1)[0].strip()
        w4 = word_list(left)
        if len(w4) >= min_words and len(w4) < len(words):
            return join_words(w4, punct)

    # 4) drop one adjective/adverb (prefer later ones)
    for i in range(len(words) - 1, -1, -1):
        core = words[i].strip(".,!?;:\"'").lower()
        if core in _ADJ_ADV and len(words) - 1 >= min_words:
            kept = words[:i] + words[i + 1 :]
            return join_words(kept, punct)

    # 5) drop last content word
    if len(words) > min_words:
        return join_words(words[:-1], punct)

    return None
'''

SYNTHESIZER = r'''"""XTTS-v2 cloning: fit-loop shortens English words then re-TTS (no mid-syllable cuts)."""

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
    OVERLAP_GUARD_SEC,
    XTTS_MODEL_ID,
    apply_torch_threads,
    bootstrap_env,
    ensure_ffmpeg,
    workspace_paths,
)
from .textfit import shorten_english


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


def _get_conditioning_latents(tts, reference_wav: Path):
    model = tts.synthesizer.tts_model
    if hasattr(model, "get_conditioning_latents"):
        return model.get_conditioning_latents(audio_path=[str(reference_wav)])
    if hasattr(model, "get_speaker_embedding"):
        return None, model.get_speaker_embedding(str(reference_wav))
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
) -> tuple[str, float, list[str]]:
    """
    TTS → if too long: shorten English by whole words → re-TTS.
    Mild atempo only when already close (ratio <= MAX_ATEMPO).
    Never hard-cuts audio mid-syllable.
    """
    log: list[str] = []
    current = text.strip()
    best_path = raw_path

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

        # Still too long → drop whole words, re-TTS (do NOT slice audio)
        shorter = shorten_english(current, min_words=MIN_FIT_WORDS)
        if shorter is None or shorter == current:
            # Cannot shorten more; use max atempo as last non-cutting option
            _apply_atempo(raw_path, final_path, MAX_ATEMPO_SPEED)
            final_dur = _wav_duration(final_path)
            log.append(
                f"WARN cannot shorten further; atempo {MAX_ATEMPO_SPEED} -> {final_dur:.2f}s"
            )
            return current, final_dur, log

        log.append(f"shorten: {current!r} -> {shorter!r}")
        current = shorter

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
            )
            for line in log:
                print(f"[fit {sid:04d}] {line}")

            if fitted != text:
                seg["text_en_original"] = text
                seg["text_en"] = fitted
                seg["fit_shortened"] = True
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


def run_synthesizer(video_id: str) -> list[Path]:
    return synthesize_segments(video_id)
'''

ASSEMBLER = r'''"""Place paced chunks onto the original timeline — replace, never stack."""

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
'''

TEST = r'''"""textfit unit tests."""

from src.textfit import shorten_english


def test_removes_filler_first():
    s = shorten_english("This is really very important news.")
    assert s is not None
    assert "really" not in s.lower()
    assert "very" not in s.lower()
    assert "important" in s.lower() or "news" in s.lower()


def test_drops_words_not_letters():
    s = shorten_english("The moon formed quickly.")
    assert s is not None
    # whole words only
    assert "quickl" not in s  # would be syllable cut artifact
    assert len(s.split()) < 4


def test_stops_at_min_words():
    text = "Hello world"
    assert shorten_english(text, min_words=2) is None
'''


def patch_config() -> None:
    p = ROOT / "src" / "config.py"
    t = p.read_text(encoding="utf-8")
    additions = []
    if "OVERLAP_GUARD_SEC" not in t:
        additions.append("OVERLAP_GUARD_SEC = 0.04")
    if "MAX_FIT_RETRIES" not in t:
        additions.append("MAX_FIT_RETRIES = 5")
    if "MIN_FIT_WORDS" not in t:
        additions.append("MIN_FIT_WORDS = 2")
    if additions:
        block = "\n".join(additions) + "\n"
        t = t.replace(
            "WORD_BUDGET_OVERFLOW_RATIO = 1.20\n",
            "WORD_BUDGET_OVERFLOW_RATIO = 1.20\n" + block,
        )
        p.write_text(t, encoding="utf-8", newline="\n")
        print("config patched")


def main() -> None:
    (ROOT / "src" / "textfit.py").write_text(TEXTFIT, encoding="utf-8", newline="\n")
    (ROOT / "src" / "synthesizer.py").write_text(SYNTHESIZER, encoding="utf-8", newline="\n")
    (ROOT / "src" / "assembler.py").write_text(ASSEMBLER, encoding="utf-8", newline="\n")
    (ROOT / "tests").mkdir(exist_ok=True)
    (ROOT / "tests" / "__init__.py").write_text("", encoding="utf-8", newline="\n")
    (ROOT / "tests" / "test_textfit.py").write_text(TEST, encoding="utf-8", newline="\n")
    patch_config()
    print("ok")


if __name__ == "__main__":
    main()
