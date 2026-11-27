#!/usr/bin/env python3
"""CLI: YouTube TR→EN dubbing pipeline (prepare JSON, then TTS)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

# Ensure project root on sys.path when run as script
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.config import bootstrap_env, ensure_ffmpeg, workspace_paths

console = Console()


def _rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return -1.0


def _step(title: str):
    class _Timer:
        def __enter__(self):
            self.t0 = time.perf_counter()
            rss = _rss_mb()
            extra = f"  [dim]RSS={rss:.0f} MB[/]" if rss >= 0 else ""
            console.print(f"\n[bold cyan]▶ {title}[/]{extra}")
            return self

        def __exit__(self, exc_type, exc, tb):
            dt = time.perf_counter() - self.t0
            rss = _rss_mb()
            if exc_type is None:
                msg = f"  [green]✓[/] {title}  [dim]{dt:.1f}s"
                if rss >= 0:
                    msg += f"  RSS={rss:.0f} MB"
                console.print(msg + "[/]")
            else:
                console.print(f"  [red]✗[/] {title} failed after {dt:.1f}s")
            return False

    return _Timer()


def _synth_label(backend: str) -> str:
    b = (backend or "xtts").lower()
    if b.startswith("eleven"):
        return "ElevenLabs Instant Voice Clone + TTS"
    if b.startswith("openvoice") or b.startswith("melo"):
        return "MeloTTS + OpenVoice tone convert"
    return "XTTS-v2 synthesize + atempo pacing"


def _print_prepare_summary(paths: dict[str, Path]) -> None:
    translated = paths["translated_segments"]
    rows = json.loads(translated.read_text(encoding="utf-8"))
    console.print(
        Panel.fit(
            f"[bold green]PREPARE DONE[/]\n"
            f"Edit this JSON, then run with [cyan]--from-translated[/]:\n"
            f"[yellow]{translated}[/]\n"
            f"segments={len(rows)}",
            border_style="green",
        )
    )
    for s in rows[:5]:
        tr = (s.get("text") or "")[:70]
        en = (s.get("text_en") or "")[:70]
        console.print(f"  [dim]{s.get('id')}[/] TR: {tr}")
        console.print(f"     EN: {en}")
    if len(rows) > 5:
        console.print(f"  [dim]... +{len(rows) - 5} more[/]")


def run_pipeline(
    url: str,
    force: bool = False,
    max_segments: int | None = None,
    max_duration_sec: float | None = None,
    tts: str | None = None,
    keep_reference: bool = False,
    prepare_only: bool = False,
    from_translated: bool = False,
) -> int:
    if prepare_only and from_translated:
        raise SystemExit("--prepare-only and --from-translated cannot be used together")

    bootstrap_env()
    if tts:
        os.environ["TTS_BACKEND"] = tts.strip().lower()
    from src.config import refresh_runtime_config, TTS_BACKEND

    refresh_runtime_config()
    ensure_ffmpeg()

    from src.extractor import extract_video_id, run_extract

    video_id = extract_video_id(url)
    paths = workspace_paths(video_id)

    if force and not from_translated:
        for key in (
            "raw_transcript",
            "raw_audio",
            "merged_segments",
            "translated_segments",
            "output_wav",
            "output_mp3",
        ):
            p = paths[key]
            if p.exists():
                p.unlink()
        if not keep_reference:
            if paths["reference_voice"].exists():
                paths["reference_voice"].unlink()
            alt = paths["base"] / "reference_voice_b.wav"
            if alt.exists():
                alt.unlink()
        for chunk in paths["chunks"].glob("chunk*.wav"):
            chunk.unlink()

    mode = "prepare-only" if prepare_only else ("from-translated" if from_translated else "full")
    extra = f"\nmode={mode}\ntts={TTS_BACKEND}"
    if max_segments:
        extra += f"\nmax_segments={max_segments}"
    if max_duration_sec:
        extra += f"\nmax_duration_sec={max_duration_sec}"
    console.print(
        Panel.fit(
            f"[bold]yt-dub-local[/]\nvideo_id=[yellow]{video_id}[/]\n"
            f"workspace={paths['base']}{extra}",
            border_style="cyan",
        )
    )

    # ----- Stage A: prepare TR+EN JSON -----
    if not from_translated:
        with _step("1/6 Transcript gate + audio download"):
            extract = run_extract(url)

        if extract.get("status") == "SKIPPED_NO_TRANSCRIPT":
            console.print(
                f"\n[bold yellow]SKIPPED_NO_TRANSCRIPT[/]  video_id={extract.get('video_id')}"
            )
            return 0

        if extract.get("status") != "ok":
            console.print(f"[red]Extract hatası:[/] {extract}")
            return 1

        video_id = extract["video_id"]
        paths = workspace_paths(video_id)

        with _step("2/6 Sentence merge (pacing windows)"):
            from src.segmenter import run_segmenter

            # prepare-only / force must rebuild merge even after a prior max-duration clip
            if prepare_only or force or max_segments or max_duration_sec:
                if paths["merged_segments"].exists():
                    paths["merged_segments"].unlink()
                for key in ("translated_segments", "output_wav", "output_mp3"):
                    if paths[key].exists():
                        paths[key].unlink()
                for chunk in paths["chunks"].glob("chunk*.wav"):
                    chunk.unlink()
            run_segmenter(
                video_id,
                extract.get("segments"),
                max_segments=max_segments,
                max_duration_sec=max_duration_sec,
            )

        with _step("3/6 Reference voice sample"):
            from src.voice_sampler import extract_reference_voice

            ref_force = (
                bool(force or max_segments or max_duration_sec) and not keep_reference
            )
            if ref_force:
                if paths["reference_voice"].exists():
                    paths["reference_voice"].unlink()
                alt = paths["base"] / "reference_voice_b.wav"
                if alt.exists():
                    alt.unlink()
            if keep_reference and paths["reference_voice"].exists():
                console.print("[dim]keeping custom reference_voice*.wav[/]")
            else:
                extract_reference_voice(video_id, force=ref_force)

        with _step("4/6 Local NLLB translation (then free RAM)"):
            from src.translator import run_translator

            # Always refresh translation in prepare / full (edited JSON belongs to from-translated)
            if paths["translated_segments"].exists() and (
                prepare_only or force or max_segments or max_duration_sec
            ):
                paths["translated_segments"].unlink()
            run_translator(video_id)

        if prepare_only:
            _print_prepare_summary(paths)
            return 0

    else:
        # ----- Stage B entry: use edited translated_segments.json -----
        if not paths["translated_segments"].exists():
            raise SystemExit(
                f"missing {paths['translated_segments']}\n"
                f"Run with --prepare-only first, edit the JSON, then --from-translated."
            )
        rows = json.loads(paths["translated_segments"].read_text(encoding="utf-8"))
        if not rows or not any((r.get("text_en") or "").strip() for r in rows):
            raise SystemExit(
                f"{paths['translated_segments']} has no text_en — edit/prepare first."
            )
        console.print(
            f"[dim]using edited JSON:[/] {paths['translated_segments']}  "
            f"({len(rows)} segments)"
        )
        if not paths["reference_voice"].exists():
            raise SystemExit(
                f"missing {paths['reference_voice']} — need a reference for TTS"
            )
        # Wipe prior audio so TTS re-runs from edited text
        for key in ("output_wav", "output_mp3"):
            if paths[key].exists():
                paths[key].unlink()
        for chunk in paths["chunks"].glob("chunk*.wav"):
            chunk.unlink()

    # ----- Stage B: TTS + assemble -----
    from src.config import TTS_BACKEND

    if TTS_BACKEND.startswith("eleven"):
        console.print(
            "[bold yellow]WARNING:[/] ElevenLabs backend selected — this uses paid quota."
        )

    with _step(f"5/6 {_synth_label(TTS_BACKEND)} (then free RAM)"):
        from src.synthesizer import run_synthesizer

        run_synthesizer(video_id)

    with _step("6/6 Timeline assemble → output_en.wav/mp3"):
        from src.assembler import run_assembler

        wav, mp3 = run_assembler(video_id)

    table = Table(title="Outputs", show_header=True, header_style="bold")
    table.add_column("File")
    table.add_column("Path")
    table.add_row("WAV", str(wav))
    table.add_row("MP3", str(mp3))
    table.add_row("JSON", str(paths["translated_segments"]))
    console.print(table)
    console.print("[bold green]Done.[/]")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "YouTube TR→EN dubbing. "
            "Typical flow: --prepare-only → edit translated_segments.json → "
            "--from-translated --tts xtts|elevenlabs"
        )
    )
    parser.add_argument(
        "--url",
        required=True,
        help="YouTube URL or 11-char video id",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore workspace cache and re-run prepare stages",
    )
    parser.add_argument(
        "--max-segments",
        type=int,
        default=None,
        help="Only process first N merged sentence blocks (smoke / CPU time limit)",
    )
    parser.add_argument(
        "--max-duration-sec",
        type=float,
        default=None,
        help="Only process segments that start before this second (e.g. 40)",
    )
    parser.add_argument(
        "--tts",
        choices=["xtts", "elevenlabs", "openvoice"],
        default=None,
        help="TTS backend (default: env TTS_BACKEND or xtts). Prefer xtts for tests.",
    )
    parser.add_argument(
        "--keep-reference",
        action="store_true",
        help="Do not regenerate/delete reference_voice*.wav (use custom refs)",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help=(
            "Stop after translation. Writes workspace/<id>/translated_segments.json "
            "for manual TR/EN edits. Does not run TTS."
        ),
    )
    parser.add_argument(
        "--from-translated",
        action="store_true",
        help=(
            "Skip extract/merge/translate. Run TTS+assemble from existing "
            "workspace/<id>/translated_segments.json (after you edit it)."
        ),
    )
    args = parser.parse_args(argv)

    try:
        return run_pipeline(
            args.url,
            force=args.force,
            max_segments=args.max_segments,
            max_duration_sec=args.max_duration_sec,
            tts=args.tts,
            keep_reference=args.keep_reference,
            prepare_only=args.prepare_only,
            from_translated=args.from_translated,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/]")
        return 130
    except Exception as exc:
        console.print(f"[bold red]FATAL:[/] {exc}")
        console.print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
