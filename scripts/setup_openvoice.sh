#!/usr/bin/env bash
# Separate venv for MeloTTS + OpenVoice V2 (keeps Coqui/XTTS venv intact).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${OPENVOICE_VENV:-$ROOT/.venv-openvoice}"
CKPT_DIR="${OPENVOICE_CKPT_DIR:-$ROOT/models/openvoice/checkpoints_v2}"
# Official S3 link is dead; HF mirrors via scripts/download_openvoice_ckpt.py
CKPT_ZIP_URL="${OPENVOICE_CKPT_URL:-}"

echo "== OpenVoice setup =="
echo "ROOT=$ROOT"
echo "VENV=$VENV"
echo "CKPT_DIR=$CKPT_DIR"

python3 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install -U pip wheel setuptools
pip install torch==2.6.0+cpu torchaudio==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
# OpenVoice deps without gradio/openai/whisper stack (we bypass se_extractor)
pip install \
  "numpy>=1.24,<2" \
  librosa \
  pydub \
  wavmark \
  eng_to_ipa \
  inflect \
  unidecode \
  pypinyin \
  cn2an \
  jieba \
  langid \
  soundfile \
  scipy \
  cached_path \
  mecab-python3 \
  unidic-lite \
  nltk \
  tqdm
pip install "git+https://github.com/myshell-ai/OpenVoice.git" --no-deps
pip install "git+https://github.com/myshell-ai/MeloTTS.git"
python - <<'PY'
import nltk
for pkg in ("averaged_perceptron_tagger_eng", "averaged_perceptron_tagger", "punkt", "punkt_tab", "cmudict"):
    try:
        nltk.download(pkg, quiet=True)
    except Exception as e:
        print("nltk skip", pkg, e)
print("nltk ok")
PY

mkdir -p "$(dirname "$CKPT_DIR")"
if [[ ! -f "$CKPT_DIR/converter/checkpoint.pth" ]]; then
  tmp="$(mktemp -d)"
  echo "Downloading OpenVoice V2 checkpoints..."
  curl -L --fail --retry 3 -o "$tmp/checkpoints_v2.zip" "$CKPT_ZIP_URL"
  if command -v unzip >/dev/null 2>&1; then
    unzip -q "$tmp/checkpoints_v2.zip" -d "$tmp"
  else
    python - <<PY
import zipfile
zipfile.ZipFile(r"$tmp/checkpoints_v2.zip").extractall(r"$tmp")
PY
  fi
  # zip may contain checkpoints_v2/ at top or files directly
  if [[ -d "$tmp/checkpoints_v2" ]]; then
    rm -rf "$CKPT_DIR"
    mv "$tmp/checkpoints_v2" "$CKPT_DIR"
  else
    mkdir -p "$CKPT_DIR"
    # move whatever was extracted
    shopt -s nullglob
    entries=("$tmp"/*)
    if [[ ${#entries[@]} -eq 1 && -d "${entries[0]}" ]]; then
      rm -rf "$CKPT_DIR"
      mv "${entries[0]}" "$CKPT_DIR"
    else
      cp -a "$tmp"/. "$CKPT_DIR"/
    fi
  fi
  rm -rf "$tmp"
fi

test -f "$CKPT_DIR/converter/checkpoint.pth"
test -d "$CKPT_DIR/base_speakers/ses"
ls "$CKPT_DIR/base_speakers/ses" | head

python - <<PY
from pathlib import Path
import torch
from openvoice.api import ToneColorConverter
ckpt = Path(r"$CKPT_DIR")
c = ToneColorConverter(str(ckpt / "converter" / "config.json"), device="cpu")
c.load_ckpt(str(ckpt / "converter" / "checkpoint.pth"))
print("ToneColorConverter OK")
from melo.api import TTS
m = TTS(language="EN", device="cpu")
print("MeloTTS speakers:", list(m.hps.data.spk2id.keys()))
PY

echo "OPENVOICE_PYTHON=$VENV/bin/python"
echo "OPENVOICE_CKPT_DIR=$CKPT_DIR"
echo "Done."
