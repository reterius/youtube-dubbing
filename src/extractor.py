"""Transcript gate (skip if no TR) + audio download via yt-dlp."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

from .config import AUDIO_SAMPLE_RATE, ensure_ffmpeg, workspace_paths

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


class MissingTurkishTranscript(Exception):
    """Raised when neither API nor yt-dlp can find a TR caption track."""


def extract_video_id(url_or_id: str) -> str:
    raw = (url_or_id or "").strip()
    if VIDEO_ID_RE.match(raw):
        return raw

    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower().removeprefix("www.")

    if host == "youtu.be":
        candidate = parsed.path.strip("/").split("/")[0]
        if VIDEO_ID_RE.match(candidate):
            return candidate

    if host in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            vids = parse_qs(parsed.query).get("v", [])
            if vids and VIDEO_ID_RE.match(vids[0]):
                return vids[0]
        for prefix in ("/shorts/", "/embed/", "/live/", "/v/"):
            if parsed.path.startswith(prefix):
                candidate = parsed.path[len(prefix) :].split("/")[0]
                if VIDEO_ID_RE.match(candidate):
                    return candidate

    raise ValueError(f"Geçersiz YouTube URL / video id: {url_or_id!r}")


def _fetch_turkish_transcript_api(video_id: str) -> list[dict[str, Any]]:
    """Prefer manual TR, fall back to generated TR. Raise if neither exists."""
    api = YouTubeTranscriptApi()

    # Newer API (≥1.0): list + find + fetch
    if hasattr(api, "list"):
        transcript_list = api.list(video_id)
        try:
            transcript = transcript_list.find_manually_created_transcript(["tr"])
        except Exception:
            try:
                transcript = transcript_list.find_generated_transcript(["tr"])
            except Exception as exc:
                raise NoTranscriptFound(video_id, ["tr"], transcript_list) from exc
        fetched = transcript.fetch()
        snippets = getattr(fetched, "snippets", fetched)
        out = []
        for s in snippets:
            if hasattr(s, "text"):
                text = s.text
                start = float(s.start)
                duration = float(s.duration)
            else:
                text = s["text"]
                start = float(s["start"])
                duration = float(s["duration"])
            out.append({"text": text, "start": start, "duration": duration})
        return out

    # Legacy API
    try:
        return YouTubeTranscriptApi.get_transcript(video_id, languages=["tr"])
    except Exception:
        return YouTubeTranscriptApi.get_transcript(
            video_id, languages=["tr"], preserve_formatting=False
        )


_VTT_TIME = re.compile(
    r"(?:(\d+):)?(\d{2}):(\d{2})\.(\d{3})\s-->\s(?:(\d+):)?(\d{2}):(\d{2})\.(\d{3})"
)


def _ts_to_sec(h: str | None, m: str, s: str, ms: str) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _parse_vtt(text: str) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n"))
    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        # Optional cue id line before timing
        timing_idx = 0
        if not _VTT_TIME.search(lines[0]) and len(lines) > 1:
            timing_idx = 1
        m = _VTT_TIME.search(lines[timing_idx]) if timing_idx < len(lines) else None
        if not m:
            continue
        start = _ts_to_sec(m.group(1), m.group(2), m.group(3), m.group(4))
        end = _ts_to_sec(m.group(5), m.group(6), m.group(7), m.group(8))
        body_lines = []
        for ln in lines[timing_idx + 1 :]:
            cleaned = re.sub(r"<[^>]+>", "", ln).strip()
            if cleaned and not cleaned.startswith("NOTE"):
                body_lines.append(cleaned)
        body = " ".join(body_lines).strip()
        if not body:
            continue
        segments.append(
            {"text": body, "start": start, "duration": max(end - start, 0.05)}
        )
    # Deduplicate consecutive identical texts at same start
    deduped: list[dict[str, Any]] = []
    for seg in segments:
        if deduped and deduped[-1]["text"] == seg["text"] and abs(
            deduped[-1]["start"] - seg["start"]
        ) < 0.05:
            continue
        deduped.append(seg)
    return deduped


def _fetch_turkish_transcript_ytdlp(video_id: str, work: Path) -> list[dict[str, Any]]:
    """
    Fallback when youtube-transcript-api is blocked/rate-limited.
    Downloads only subtitle tracks (no media) via yt-dlp.
    """
    work.mkdir(parents=True, exist_ok=True)
    url = f"https://www.youtube.com/watch?v={video_id}"
    outtmpl = str(work / "subs")
    # Prefer manual tr, also allow auto-generated t
    cmd = [
        "yt-dlp",
        "--skip-download",
        "--write-sub",
        "--write-auto-sub",
        "--sub-langs",
        "tr",
        "--sub-format",
        "vtt",
        "--convert-subs",
        "vtt",
        "-o",
        outtmpl,
        "--force-overwrites",
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    candidates = sorted(work.glob("subs*.vtt")) + sorted(work.glob("*.tr*.vtt"))
    if not candidates:
        # yt-dlp may name as subs.tr.vtt / subs.tr-orig.vtt
        candidates = list(work.glob("*.vtt"))
    if not candidates:
        raise MissingTurkishTranscript(video_id)
    # Prefer non-auto filenames if both exist
    preferred = sorted(
        candidates,
        key=lambda p: (0 if ".tr.vtt" in p.name and "auto" not in p.name else 1, p.name),
    )
    text = preferred[0].read_text(encoding="utf-8", errors="replace")
    segments = _parse_vtt(text)
    if not segments:
        raise MissingTurkishTranscript(video_id)
    if result.returncode != 0 and not segments:
        raise RuntimeError(result.stderr or result.stdout)
    return segments


def _fetch_turkish_transcript(video_id: str) -> list[dict[str, Any]]:
    """API first; on block/error fall back to yt-dlp subtitles only."""
    try:
        return _fetch_turkish_transcript_api(video_id)
    except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable):
        # Confirmed absence via API — still try yt-dlp once (API can mis-report)
        pass
    except Exception:
        pass

    paths = workspace_paths(video_id)
    return _fetch_turkish_transcript_ytdlp(video_id, paths["base"] / "_subs")


def fetch_transcript_or_skip(video_id: str) -> dict[str, Any]:
    """
    Return {"status": "ok", "segments": [...]} o
           {"status": "SKIPPED_NO_TRANSCRIPT", "video_id": ...}.
    Never downloads audio on skip.
    """
    try:
        raw = _fetch_turkish_transcript(video_id)
    except (
        TranscriptsDisabled,
        NoTranscriptFound,
        VideoUnavailable,
        MissingTurkishTranscript,
    ):
        return {"status": "SKIPPED_NO_TRANSCRIPT", "video_id": video_id}
    except Exception:
        return {"status": "SKIPPED_NO_TRANSCRIPT", "video_id": video_id}

    segments = [
        {
            "text": (item.get("text") or "").replace("\n", " ").strip(),
            "start": float(item.get("start", 0.0)),
            "duration": float(item.get("duration", 0.0)),
        }
        for item in raw
        if (item.get("text") or "").strip()
    ]
    if not segments:
        return {"status": "SKIPPED_NO_TRANSCRIPT", "video_id": video_id}

    return {"status": "ok", "video_id": video_id, "segments": segments}


def save_transcript(video_id: str, segments: list[dict[str, Any]]) -> Path:
    paths = workspace_paths(video_id)
    paths["raw_transcript"].write_text(
        json.dumps(segments, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return paths["raw_transcript"]


def download_audio(video_id: str) -> Path:
    """Download best audio and convert to 44.1 kHz PCM WAV via yt-dlp + ffmpeg."""
    ensure_ffmpeg()
    paths = workspace_paths(video_id)
    out = paths["raw_audio"]
    if out.exists() and out.stat().st_size > 0:
        return out

    url = f"https://www.youtube.com/watch?v={video_id}"
    # yt-dlp writes intermediate, then ffmpeg remux to wav
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f",
        "bestaudio/best",
        "-x",
        "--audio-format",
        "wav",
        "--audio-quality",
        "0",
        "--postprocessor-args",
        f"ffmpeg:-ar {AUDIO_SAMPLE_RATE}",
        "-o",
        str(paths["base"] / "raw_audio.%(ext)s"),
        "--force-overwrites",
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not out.exists():
        # Fallback: download any audio then ffmpeg convert
        tmp = paths["base"] / "raw_audio_src"
        cmd2 = [
            "yt-dlp",
            "--no-playlist",
            "-f",
            "bestaudio/best",
            "-o",
            str(tmp) + ".%(ext)s",
            "--force-overwrites",
            url,
        ]
        result2 = subprocess.run(cmd2, capture_output=True, text=True)
        if result2.returncode != 0:
            raise RuntimeError(
                "yt-dlp ses indirme başarısız:\n"
                f"{result.stderr or result.stdout}\n{result2.stderr or result2.stdout}"
            )
        sources = list(paths["base"].glob("raw_audio_src.*"))
        if not sources:
            raise RuntimeError("yt-dlp çıktı dosyası bulunamadı.")
        src = sources[0]
        ff = [
            ensure_ffmpeg(),
            "-y",
            "-i",
            str(src),
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out),
        ]
        subprocess.run(ff, check=True, capture_output=True, text=True)
        try:
            src.unlink()
        except OSError:
            pass

    if not out.exists() or out.stat().st_size == 0:
        raise RuntimeError("raw_audio.wav üretilemedi.")
    return out


def run_extract(url: str) -> dict[str, Any]:
    """Transcript gate + optional audio download. Resume-aware."""
    video_id = extract_video_id(url)
    paths = workspace_paths(video_id)

    if paths["raw_transcript"].exists() and paths["raw_audio"].exists():
        segments = json.loads(paths["raw_transcript"].read_text(encoding="utf-8"))
        return {
            "status": "ok",
            "video_id": video_id,
            "segments": segments,
            "raw_audio": str(paths["raw_audio"]),
            "resumed": True,
        }

    gate = fetch_transcript_or_skip(video_id)
    if gate["status"] != "ok":
        return gate

    save_transcript(video_id, gate["segments"])
    audio = download_audio(video_id)
    return {
        "status": "ok",
        "video_id": video_id,
        "segments": gate["segments"],
        "raw_audio": str(audio),
        "resumed": False,
    }
