#!/usr/bin/env python3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.assembler import assemble

vid = sys.argv[1] if len(sys.argv) > 1 else "W8JJTpYu75Y"
wav, mp3 = assemble(vid, force=True)
print(wav)
print(mp3)
