#!/usr/bin/env bash
set -euo pipefail
OUT="${1:-/tmp/ytdub_dl}"
mkdir -p "$OUT"
cd "$OUT"
yt-dlp \
  -f "bv*[height<=720]+ba/b[height<=720]/b" \
  --merge-output-format mp4 \
  -o "01_original_video.%(ext)s" \
  --no-playlist \
  "https://www.youtube.com/watch?v=eIho2S0ZahI"
ls -lh
