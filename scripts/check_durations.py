#!/usr/bin/env python3
import subprocess

vids = ["eIho2S0ZahI", "aircAruvnKk", "WUvTyaaNkzM"]
for v in vids:
    url = f"https://www.youtube.com/watch?v={v}"
    r = subprocess.run(
        [
            "yt-dlp",
            "--print",
            "%(duration)s\t%(title)s",
            "--no-warnings",
            "--skip-download",
            url,
        ],
        capture_output=True,
        text=True,
    )
    line = (r.stdout or r.stderr or "").strip().splitlines()
    print(v, line[0] if line else f"ERR {r.returncode}")
