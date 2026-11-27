#!/usr/bin/env python3
"""Finish MeloTTS deps + download OpenVoice checkpoints + smoke test."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
VENV_PY = ROOT / ".venv-openvoice" / "bin" / "python"
CKPT_DIR = ROOT / "models" / "openvoice" / "checkpoints_v2"
CKPT_URL = "https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip"


def pip_install(args: list[str]) -> None:
    cmd = [str(VENV_PY), "-m", "pip", "install", *args]
    print("+", " ".join(cmd))
    subprocess.check_call(cmd)


def main() -> None:
    if not VENV_PY.exists():
        raise SystemExit(f"missing {VENV_PY}")

    pip_install(
        [
            "num2words==0.5.12",
            "pykakasi==2.2.1",
            "fugashi==1.3.0",
            "unidic==1.1.0",
            "g2p_en",
            "anyascii",
            "jamo",
            "gruut[de,es,fr]==2.2.3",
            "txtsplit",
            "transformers>=4.40,<5",
            "tokenizers",
            "sentencepiece",
        ]
    )

    nltk_py = (
        "import nltk\n"
        "for p in ('averaged_perceptron_tagger_eng','averaged_perceptron_tagger',"
        "'punkt','punkt_tab','cmudict'):\n"
        "    try:\n"
        "        nltk.download(p, quiet=True)\n"
        "    except Exception as e:\n"
        "        print('nltk', p, e)\n"
        "print('nltk ok')\n"
    )
    subprocess.check_call([str(VENV_PY), "-c", nltk_py])

    CKPT_DIR.parent.mkdir(parents=True, exist_ok=True)
    marker = CKPT_DIR / "converter" / "checkpoint.pth"
    if not marker.exists():
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "ckpt.zip"
            print("Downloading", CKPT_URL)
            urlretrieve(CKPT_URL, zpath)
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(td)
            extracted = Path(td) / "checkpoints_v2"
            if not extracted.exists():
                # find converter folder
                found = list(Path(td).rglob("converter/checkpoint.pth"))
                if not found:
                    raise SystemExit("checkpoint.pth not in zip")
                extracted = found[0].parents[1]
            if CKPT_DIR.exists():
                import shutil

                shutil.rmtree(CKPT_DIR)
            import shutil

            shutil.move(str(extracted), str(CKPT_DIR))
    print("ckpt ok", marker.exists())

    env = dict(os.environ)
    env["OPENVOICE_CKPT_DIR"] = str(CKPT_DIR)
    smoke = r"""
import torch
from pathlib import Path
from openvoice.api import ToneColorConverter
from melo.api import TTS
ckpt = Path(r"%s")
c = ToneColorConverter(str(ckpt / "converter" / "config.json"), device="cpu")
c.load_ckpt(str(ckpt / "converter" / "checkpoint.pth"))
print("ToneColorConverter OK")
m = TTS(language="EN", device="cpu")
print("MeloTTS speakers:", list(m.hps.data.spk2id.keys()))
""" % (
        CKPT_DIR.as_posix(),
    )
    subprocess.check_call([str(VENV_PY), "-c", smoke], env=env)
    print("SUCCESS")


if __name__ == "__main__":
    main()
