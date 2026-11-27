#!/usr/bin/env python3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

seg = ROOT / "src" / "segmenter.py"
t = seg.read_text(encoding="utf-8")
old = '''def run_segmenter(
    video_id: str,
    raw_segments: list[dict[str, Any]] | None = None,
    max_segments: int | None = None,
) -> Path:
    paths = workspace_paths(video_id)
    out = paths["merged_segments"]
    if out.exists() and out.stat().st_size > 0 and max_segments is None:
        return out

    if raw_segments is None:
        raw_segments = json.loads(paths["raw_transcript"].read_text(encoding="utf-8"))

    merged = merge_segments(raw_segments)
    if max_segments is not None and max_segments > 0:
        merged = merged[:max_segments]
        for i, block in enumerate(merged):
            block["id"] = i
    out.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
'''
new = '''def run_segmenter(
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
if old not in t:
    raise SystemExit("segmenter block not found")
seg.write_text(t.replace(old, new), encoding="utf-8", newline="\n")

fetch = ROOT / "scripts" / "fetch_one_local.py"
ft = fetch.read_text(encoding="utf-8")
if "--max-duration-sec" not in ft:
    ft = ft.replace(
        '    p.add_argument("--max-segments", type=int, default=None)\n    args = p.parse_args()',
        '    p.add_argument("--max-segments", type=int, default=None)\n'
        '    p.add_argument("--max-duration-sec", type=float, default=None)\n'
        "    args = p.parse_args()",
    )
    ft = ft.replace(
        "    if args.max_segments:\n"
        '        merged = workspace_paths(vid)["merged_segments"]\n'
        "        if merged.exists():\n"
        "            merged.unlink()\n"
        "    run_segmenter(vid, result.get(\"segments\"), max_segments=args.max_segments)",
        "    if args.max_segments or args.max_duration_sec:\n"
        '        merged = workspace_paths(vid)["merged_segments"]\n'
        "        if merged.exists():\n"
        "            merged.unlink()\n"
        "    run_segmenter(\n"
        "        vid,\n"
        '        result.get("segments"),\n'
        "        max_segments=args.max_segments,\n"
        "        max_duration_sec=args.max_duration_sec,\n"
        "    )",
    )
    fetch.write_text(ft, encoding="utf-8", newline="\n")

main = ROOT / "main.py"
mt = main.read_text(encoding="utf-8")
if "max_duration_sec" not in mt:
    mt = mt.replace(
        "def run_pipeline(\n    url: str, force: bool = False, max_segments: int | None = None\n) -> int:",
        "def run_pipeline(\n"
        "    url: str,\n"
        "    force: bool = False,\n"
        "    max_segments: int | None = None,\n"
        "    max_duration_sec: float | None = None,\n"
        ") -> int:",
    )
    mt = mt.replace(
        '    extra = f"\\nmax_segments={max_segments}" if max_segments else ""',
        '    extra = ""\n'
        "    if max_segments:\n"
        '        extra += f"\\nmax_segments={max_segments}"\n'
        "    if max_duration_sec:\n"
        '        extra += f"\\nmax_duration_sec={max_duration_sec}"',
    )
    mt = mt.replace(
        "        if max_segments:\n"
        '            merged = paths["merged_segments"]\n'
        "            if merged.exists():\n"
        "                merged.unlink()\n"
        '            for key in ("translated_segments", "output_wav", "output_mp3"):\n'
        "                if paths[key].exists():\n"
        "                    paths[key].unlink()\n"
        '            for chunk in paths["chunks"].glob("chunk*.wav"):\n'
        "                chunk.unlink()\n"
        "        run_segmenter(video_id, extract.get(\"segments\"), max_segments=max_segments)",
        "        if max_segments or max_duration_sec:\n"
        '            merged = paths["merged_segments"]\n'
        "            if merged.exists():\n"
        "                merged.unlink()\n"
        '            for key in ("translated_segments", "output_wav", "output_mp3"):\n'
        "                if paths[key].exists():\n"
        "                    paths[key].unlink()\n"
        '            for chunk in paths["chunks"].glob("chunk*.wav"):\n'
        "                chunk.unlink()\n"
        "        run_segmenter(\n"
        "            video_id,\n"
        '            extract.get("segments"),\n'
        "            max_segments=max_segments,\n"
        "            max_duration_sec=max_duration_sec,\n"
        "        )",
    )
    mt = mt.replace(
        '    parser.add_argument(\n'
        '        "--max-segments",\n'
        "        type=int,\n"
        "        default=None,\n"
        '        help="Only process first N merged sentence blocks (smoke / CPU time limit)",\n'
        "    )\n"
        "    args = parser.parse_args(argv)\n"
        "\n"
        "    try:\n"
        "        return run_pipeline(\n"
        "            args.url, force=args.force, max_segments=args.max_segments\n"
        "        )",
        '    parser.add_argument(\n'
        '        "--max-segments",\n'
        "        type=int,\n"
        "        default=None,\n"
        '        help="Only process first N merged sentence blocks (smoke / CPU time limit)",\n'
        "    )\n"
        '    parser.add_argument(\n'
        '        "--max-duration-sec",\n'
        "        type=float,\n"
        "        default=None,\n"
        '        help="Only process segments that start before this second (e.g. 60)",\n'
        "    )\n"
        "    args = parser.parse_args(argv)\n"
        "\n"
        "    try:\n"
        "        return run_pipeline(\n"
        "            args.url,\n"
        "            force=args.force,\n"
        "            max_segments=args.max_segments,\n"
        "            max_duration_sec=args.max_duration_sec,\n"
        "        )",
    )
    main.write_text(mt, encoding="utf-8", newline="\n")

print("patched")
