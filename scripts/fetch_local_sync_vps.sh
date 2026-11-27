#!/usr/bin/env bash
# Lokal makinede TR transkript + ses indir, VPS workspace'e scp et.
# VPS YouTube transcript API engeli için: indirme lokal, ağır modeller VPS.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
URL="${1:-}"
VPS_HOST="${VPS_HOST:-reterius-vps}"
VPS_APP="${VPS_APP:-/opt/yt-dub-local}"

if [[ -z "$URL" ]]; then
  echo "Usage: $0 <youtube_url_or_id>"
  exit 2
fi

cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Prefer project venv if present, else system python
if [[ -f "$ROOT/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
fi

python3 - <<PY
import json, sys
sys.path.insert(0, "$ROOT")
from src.extractor import extract_video_id, run_extract
from src.segmenter import run_segmenter
from src.voice_sampler import extract_reference_voice
from src.config import workspace_paths

url = """$URL"""
result = run_extract(url)
print(json.dumps({k: result.get(k) for k in ("status", "video_id", "resumed")}, ensure_ascii=False))
if result.get("status") != "ok":
    sys.exit(0)
vid = result["video_id"]
run_segmenter(vid, result.get("segments"))
extract_reference_voice(vid)
paths = workspace_paths(vid)
print("LOCAL_VIDEO_ID=" + vid)
print("LOCAL_WORKSPACE=" + str(paths["base"]))
PY

VIDEO_ID="$(python3 - <<PY
import sys
sys.path.insert(0, "$ROOT")
from src.extractor import extract_video_id
print(extract_video_id("""$URL"""))
PY
)"

LOCAL_WS="$ROOT/workspace/$VIDEO_ID"
if [[ ! -f "$LOCAL_WS/raw_transcript.json" ]]; then
  echo "Skip veya transkript yok — sync yapılmadı ($VIDEO_ID)"
  exit 0
fi

echo "==> sync workspace -> ${VPS_HOST}:${VPS_APP}/workspace/${VIDEO_ID}"
ssh -o BatchMode=yes "$VPS_HOST" "mkdir -p ${VPS_APP}/workspace/${VIDEO_ID}/chunks"
# Windows OpenSSH alias; from WSL may need Host in ~/.ssh/config
scp -o BatchMode=yes -r \
  "$LOCAL_WS/raw_transcript.json" \
  "$LOCAL_WS/raw_audio.wav" \
  "$LOCAL_WS/merged_segments.json" \
  "$LOCAL_WS/reference_voice.wav" \
  "$VPS_HOST:${VPS_APP}/workspace/${VIDEO_ID}/"

echo "==> done. VPS'te devam:"
echo "  ssh $VPS_HOST 'cd $VPS_APP && source .venv/bin/activate && export COQUI_TOS_AGREED=1 && python main.py --url $VIDEO_ID'"
