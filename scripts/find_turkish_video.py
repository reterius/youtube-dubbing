#!/usr/bin/env python3
"""Find short-ish YouTube videos that are Turkish-spoken (TR captions + TR title/desc)."""
from __future__ import annotations

import json
import subprocess
from youtube_transcript_api import YouTubeTranscriptApi

# Candidates: known TR channels / talks (IDs we can probe)
QUERIES = [
    "ytsearch5:Türkçe TED konuşması kısa",
    "ytsearch5:Barış Özcan bilim kısa",
    "ytsearch8:Türkçe belgesel anlatım kısa",
]


def yt_search(query: str) -> list[dict]:
    r = subprocess.run(
        [
            "yt-dlp",
            "--flat-playlist",
            "--print",
            "%(id)s\t%(title)s\t%(duration)s\t%(language)s",
            "--no-warnings",
            query,
        ],
        capture_output=True,
        text=True,
    )
    rows = []
    for line in (r.stdout or "").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        vid, title, dur = parts[0], parts[1], parts[2]
        try:
            duration = int(float(dur)) if dur not in ("NA", "None", "") else None
        except ValueError:
            duration = None
        rows.append({"id": vid, "title": title, "duration": duration})
    return rows


def has_tr(vid: str) -> tuple[bool, str]:
    api = YouTubeTranscriptApi()
    try:
        tl = api.list(vid)
        kinds = []
        for t in tl:
            if t.language_code == "tr" or str(t.language_code).startswith("tr"):
                kinds.append("auto" if t.is_generated else "manual")
        if kinds:
            return True, ",".join(kinds)
        return False, ",".join(sorted({t.language_code for t in tl})[:6])
    except Exception as e:
        return False, type(e).__name__


def main() -> None:
    seen = set()
    found = []
    for q in QUERIES:
        print("SEARCH", q)
        for row in yt_search(q):
            vid = row["id"]
            if vid in seen:
                continue
            seen.add(vid)
            ok, info = has_tr(vid)
            dur = row["duration"]
            title = row["title"]
            print(f"  {vid} dur={dur} TR={ok} ({info}) | {title[:80]}")
            if not ok:
                continue
            # Prefer 2–12 minutes
            if dur is not None and (dur < 90 or dur > 15 * 60):
                continue
            # Heuristic: Turkish letters / words in title
            tr_hint = any(
                ch in title.lower()
                for ch in "çğıöşü"
            ) or any(
                w in title.lower()
                for w in ("türk", "nedir", "nasıl", "hakkında", "bilim", "tarih")
            )
            found.append({**row, "tr": info, "tr_hint": tr_hint})
    print("\nCANDIDATES")
    print(json.dumps(found[:15], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
