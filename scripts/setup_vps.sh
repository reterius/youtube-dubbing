#!/usr/bin/env bash
# Idempotent VPS bootstrap for yt-dub-local (4c/8GB CPU).
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/yt-dub-local}"
SWAP_FILE="${SWAP_FILE:-/swapfile-ytdub}"
SWAP_SIZE_GB="${SWAP_SIZE_GB:-4}"

echo "==> apt packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq ffmpeg python3-venv python3-pip python3-dev build-essential libsndfile1

if [[ ! -d "$APP_DIR" ]]; then
  echo "APP_DIR missing: $APP_DIR"
  exit 1
fi

echo "==> swap (${SWAP_SIZE_GB}G) if none"
if [[ "$(swapon --show | wc -l)" -eq 0 ]]; then
  if [[ ! -f "$SWAP_FILE" ]]; then
    fallocate -l "${SWAP_SIZE_GB}G" "$SWAP_FILE" || dd if=/dev/zero of="$SWAP_FILE" bs=1M count=$((SWAP_SIZE_GB * 1024))
    chmod 600 "$SWAP_FILE"
    mkswap "$SWAP_FILE"
  fi
  swapon "$SWAP_FILE" || true
  if ! grep -q "$SWAP_FILE" /etc/fstab 2>/dev/null; then
    echo "$SWAP_FILE none swap sw 0 0" >> /etc/fstab
  fi
fi
free -h

echo "==> venv + deps"
cd "$APP_DIR"
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip wheel setuptools
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

export COQUI_TOS_AGREED=1
python - <<'PY'
from src.config import ensure_ffmpeg, bootstrap_env
bootstrap_env()
print("ffmpeg:", ensure_ffmpeg())
print("setup ok")
PY

echo "==> done. Run:"
echo "  cd $APP_DIR && source .venv/bin/activate && export COQUI_TOS_AGREED=1"
echo "  python main.py --url 'https://www.youtube.com/watch?v=...'"
