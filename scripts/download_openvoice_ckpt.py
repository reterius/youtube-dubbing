#!/usr/bin/env python3
"""Download OpenVoice V2 checkpoints from Hugging Face mirrors."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PY = ROOT / ".venv-openvoice" / "bin" / "python"
CKPT_DIR = ROOT / "models" / "openvoice" / "checkpoints_v2"


def main() -> None:
    py = str(VENV_PY if VENV_PY.exists() else sys.executable)
    subprocess.check_call(
        [py, "-m", "pip", "install", "huggingface_hub>=0.34,<1"]
    )
    code = r"""
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download
import zipfile, tempfile, shutil, os

ckpt = Path(r"%s")
marker = ckpt / "converter" / "checkpoint.pth"
if marker.exists():
    print("already present", marker)
    raise SystemExit(0)

# Prefer structured mirror
try:
    snapshot_download(
        repo_id="CoastalDigitalResearch/OpenVoiceRemix",
        allow_patterns=["checkpoints_v2/**"],
        local_dir=str(ckpt.parent.parent / "_hf_remix"),
    )
    src = Path(r"%s") / "_hf_remix" / "checkpoints_v2"
    if (src / "converter" / "checkpoint.pth").exists():
        if ckpt.exists():
            shutil.rmtree(ckpt)
        shutil.move(str(src), str(ckpt))
        print("downloaded CoastalDigitalResearch mirror")
        raise SystemExit(0)
except Exception as e:
    print("remix mirror failed:", e)

# Zip mirror
zip_path = hf_hub_download(
    repo_id="kevinwang676/OpenVoice-v2",
    filename="checkpoints_v2_0417.zip",
)
print("zip", zip_path)
with tempfile.TemporaryDirectory() as td:
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(td)
    extracted = Path(td) / "checkpoints_v2"
    if not extracted.exists():
        found = list(Path(td).rglob("converter/checkpoint.pth"))
        if not found:
            raise SystemExit("no converter/checkpoint.pth in zip")
        extracted = found[0].parents[1]
    if ckpt.exists():
        shutil.rmtree(ckpt)
    shutil.move(str(extracted), str(ckpt))
print("ok", marker.exists())
""" % (
        CKPT_DIR.as_posix(),
        (CKPT_DIR.parent.parent).as_posix(),
    )
    subprocess.check_call([py, "-c", code])
    # smoke
    smoke = r"""
from pathlib import Path
from openvoice.api import ToneColorConverter
from melo.api import TTS
ckpt = Path(r"%s")
c = ToneColorConverter(str(ckpt/"converter"/"config.json"), device="cpu")
c.load_ckpt(str(ckpt/"converter"/"checkpoint.pth"))
print("ToneColorConverter OK")
m = TTS(language="EN", device="cpu")
print("MeloTTS speakers:", list(m.hps.data.spk2id.keys()))
""" % (
        CKPT_DIR.as_posix(),
    )
    subprocess.check_call([py, "-c", smoke])
    print("SUCCESS")


if __name__ == "__main__":
    main()
