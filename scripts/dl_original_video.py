#!/usr/bin/env python3
import subprocess
from pathlib import Path

out = Path("/tmp/ytdub_dl")
out.mkdir(parents=True, exist_ok=True)
cmd = [
    "yt-dlp",
    "-f",
    "bv*[height<=720]+ba/b[height<=720]/b",
    "--merge-output-format",
    "mp4",
    "-o",
    str(out / "01_original_video.%(ext)s"),
    "--no-playlist",
    "https://www.youtube.com/watch?v=eIho2S0ZahI",
]
print("running", " ".join(cmd))
subprocess.run(cmd, check=True)
for p in sorted(out.iterdir()):
    print(p.name, p.stat().st_size)
