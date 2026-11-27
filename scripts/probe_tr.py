#!/usr/bin/env python3
from youtube_transcript_api import YouTubeTranscriptApi

tr_try = [
    "dQw4w9WgXcQ",
    "kJQP7kiw5Fk",
    "C0DPdy98e4c",
    "YQHsXMglC9A",
    "e-ORhEE9VVg",
    "fJ9rUzIMcZQ",
    "LXb3EKWsInQ",
    "9bZkp7q19f0",
    "jNQXAC9IVRw",
    "BaW_jenozKc",
]

api = YouTubeTranscriptApi()
for vid in tr_try:
    try:
        tl = api.list(vid)
        langs = []
        for t in tl:
            kind = "auto" if t.is_generated else "manual"
            langs.append(f"{t.language_code}:{kind}")
        has_tr = any(x.startswith("tr:") for x in langs)
        print(vid, "TR" if has_tr else "--", ",".join(langs[:10]))
    except Exception as e:
        print(vid, "ERR", type(e).__name__, str(e)[:100])
