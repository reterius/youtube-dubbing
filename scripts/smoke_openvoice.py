#!/usr/bin/env python3
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ckpt = ROOT / "models" / "openvoice" / "checkpoints_v2"

# Ensure unidic dictionary exists
try:
    import unidic

    dicdir = Path(unidic.DICDIR)
    if not (dicdir / "mecabrc").exists():
        subprocess.check_call([sys.executable, "-m", "unidic", "download"])
except Exception as e:
    print("unidic check:", e)
    subprocess.call([sys.executable, "-m", "unidic", "download"])

from openvoice.api import ToneColorConverter
from melo.api import TTS

c = ToneColorConverter(str(ckpt / "converter" / "config.json"), device="cpu")
c.load_ckpt(str(ckpt / "converter" / "checkpoint.pth"))
print("ToneColorConverter OK")
m = TTS(language="EN", device="cpu")
print("speakers", list(m.hps.data.spk2id.keys()))
print("SUCCESS")
