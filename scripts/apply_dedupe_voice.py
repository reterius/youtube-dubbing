#!/usr/bin/env python3
"""Install caption/translation dedupe + stronger voice-clone reference sampling."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEDUPE = r'''"""Collapse YouTube auto-caption / NLLB repetition artifacts."""

from __future__ import annotations

import re


def _norm_space(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def collapse_phrase_repeats(text: str) -> str:
    """
    Collapse immediate phrase repeats:
      'ekleyebilirsiniz ekleyebilirsiniz foo' -> 'ekleyebilirsiniz foo'
      'You can add you can add you can add to X' -> 'You can add to X'
    Also collapses exact consecutive word doubles.
    """
    s = _norm_space(text)
    if not s:
        return s

    # Repeated consecutive words: "foo foo" -> "foo"
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\b([^\s]+)(\s+\1\b)+", r"\1", s, flags=re.IGNORECASE)

    # Repeated multi-word phrases (2..8 tokens), greedy longest first
    words = s.split(" ")
    if len(words) < 2:
        return s
    changed = True
    while changed and len(words) >= 4:
        changed = False
        n = len(words)
        for L in range(min(8, n // 2), 1, -1):
            i = 0
            out: list[str] = []
            while i < n:
                chunk = words[i : i + L]
                if len(chunk) < L:
                    out.extend(words[i:])
                    break
                reps = 1
                while i + reps * L + L <= n and [
                    w.lower().strip(".,!?;:") for w in words[i + reps * L : i + reps * L + L]
                ] == [w.lower().strip(".,!?;:") for w in chunk]:
                    reps += 1
                out.extend(chunk)
                i += reps * L
                if reps > 1:
                    changed = True
            if changed:
                words = out
                break
        s = " ".join(words)

    return _norm_space(s)


def merge_caption_texts(cur: str, nxt: str) -> str:
    """
    YouTube auto captions often emit:
      cur='Foo bar'   nxt='Foo bar baz.'
    Concatenating would double; keep the longer extension instead.
    """
    a = _norm_space(cur)
    b = _norm_space(nxt)
    if not a:
        return b
    if not b:
        return a
    al = a.lower().rstrip(".,!?;:")
    bl = b.lower().rstrip(".,!?;:")
    if bl.startswith(al) or a in b:
        return collapse_phrase_repeats(b)
    if al.startswith(bl) or b in a:
        return collapse_phrase_repeats(a)
    # Near-duplicate with tiny timing twin
    if al == bl:
        return collapse_phrase_repeats(b if len(b) >= len(a) else a)
    return collapse_phrase_repeats(f"{a} {b}")
'''

SEGMENTER = r'''"""Merge short caption lines into pacing-aware sentence blocks."""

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
'''

# Patch translator: add dedupe import + apply on english
# We'll do surgical replace via python in main()

VOICE = r'''"""Pick densest clean speech from FULL transcript; export strong XTTS refs."""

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
'''


def patch_translator() -> None:
    p = ROOT / "src" / "translator.py"
    t = p.read_text(encoding="utf-8")
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    if "collapse_phrase_repeats" not in t:
        t = t.replace(
            "from .config import (",
            "from .dedupe import collapse_phrase_repeats\nfrom .config import (",
        )
    # After english assigned, collapse repeats
    old = '''            item = dict(seg)
            item["text_en"] = english
            item["word_count_en"] = _word_count(english)
            out.append(item)'''
    new = '''            english = collapse_phrase_repeats(english)
            item = dict(seg)
            item["text_en"] = english
            item["word_count_en"] = _word_count(english)
            out.append(item)'''
    if old in t:
        t = t.replace(old, new)
    p.write_text(t, encoding="utf-8", newline="\n")
    print("translator patched")


def patch_config() -> None:
    p = ROOT / "src" / "config.py"
    t = p.read_text(encoding="utf-8")
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    # Prefer longer refs for better clone
    t2 = t
    if "REFERENCE_MIN_SEC = 15.0" in t2:
        t2 = t2.replace("REFERENCE_MIN_SEC = 15.0", "REFERENCE_MIN_SEC = 16.0")
    if "REFERENCE_MAX_SEC = 22.0" in t2:
        t2 = t2.replace("REFERENCE_MAX_SEC = 22.0", "REFERENCE_MAX_SEC = 22.0")
    if "OVERLAP_GUARD_SEC" not in t2:
        t2 = t2.replace(
            "WORD_BUDGET_OVERFLOW_RATIO = 1.20\n",
            "WORD_BUDGET_OVERFLOW_RATIO = 1.20\nOVERLAP_GUARD_SEC = 0.04\n",
        )
    if t2 != t:
        p.write_text(t2, encoding="utf-8", newline="\n")
        print("config patched")
    else:
        print("config ok")


def patch_synthesizer_voice() -> None:
    """Use multi-ref + slightly lower temperature for stabler clone."""
    p = ROOT / "src" / "synthesizer.py"
    t = p.read_text(encoding="utf-8")
    t = t.replace("\r\n", "\n").replace("\r", "\n")

    # Multi-ref conditioning
    old_get = '''def _get_conditioning_latents(tts, reference_wav: Path):
    model = tts.synthesizer.tts_model
    if hasattr(model, "get_conditioning_latents"):
        return model.get_conditioning_latents(audio_path=[str(reference_wav)])
    if hasattr(model, "get_speaker_embedding"):
        return None, model.get_speaker_embedding(str(reference_wav))
    raise RuntimeError("XTTS conditioning API yok")'''

    new_get = '''def _ref_paths(reference_wav: Path) -> list[str]:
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
    raise RuntimeError("XTTS conditioning API yok")'''

    if old_get in t:
        t = t.replace(old_get, new_get)
        print("synthesizer multi-ref")
    elif "_ref_paths" not in t:
        print("WARN: synthesizer get_conditioning block not found exactly")

    # Lower temperature for more faithful clone
    if "temperature=0.7" in t:
        t = t.replace("temperature=0.7", "temperature=0.65")
        print("temperature 0.65")

    # tts_to_file fallback: prefer primary ref (API single path)
    p.write_text(t, encoding="utf-8", newline="\n")


def patch_main_force_ref() -> None:
    """When max_duration rebuilds, also refresh reference voice."""
    p = ROOT / "main.py"
    t = p.read_text(encoding="utf-8")
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    old = '''    with _step("3/6 Reference voice sample"):
        from src.voice_sampler import extract_reference_voice

        extract_reference_voice(video_id)'''
    new = '''    with _step("3/6 Reference voice sample"):
        from src.voice_sampler import extract_reference_voice

        # Rebuild ref from FULL transcript whenever we re-scope the job
        ref_force = bool(force or max_segments or max_duration_sec)
        if ref_force:
            ref = workspace_paths(video_id)["reference_voice"]
            if ref.exists():
                ref.unlink()
            alt = workspace_paths(video_id)["base"] / "reference_voice_b.wav"
            if alt.exists():
                alt.unlink()
        extract_reference_voice(video_id, force=ref_force)'''
    if old in t:
        t = t.replace(old, new)
        p.write_text(t, encoding="utf-8", newline="\n")
        print("main ref force")
    else:
        print("main ref block missing")


def main() -> None:
    (ROOT / "src" / "dedupe.py").write_text(DEDUPE, encoding="utf-8", newline="\n")
    (ROOT / "src" / "segmenter.py").write_text(SEGMENTER, encoding="utf-8", newline="\n")
    (ROOT / "src" / "voice_sampler.py").write_text(VOICE, encoding="utf-8", newline="\n")
    patch_config()
    patch_translator()
    patch_synthesizer_voice()
    patch_main_force_ref()
    # quick sanity
    from src.dedupe import collapse_phrase_repeats, merge_caption_texts

    assert "ekleyebilirsiniz konu" in collapse_phrase_repeats(
        "ekleyebilirsiniz ekleyebilirsiniz konuyla"
    )
    assert merge_caption_texts("Sizleri sevgi", "Sizleri sevgi selamlıyorum.") == collapse_phrase_repeats(
        "Sizleri sevgi selamlıyorum."
    )
    print("ok")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(ROOT))
    main()
