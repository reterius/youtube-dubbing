#!/usr/bin/env python3
"""Download NLLB + XTTS weights once (CPU). Safe to re-run."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("COQUI_TOS_AGREED", "1")

from src.config import (  # noqa: E402
    NLLB_MODEL_ID,
    XTTS_MODEL_ID,
    apply_torch_threads,
    bootstrap_env,
)


def main() -> int:
    bootstrap_env()
    apply_torch_threads()

    print("==> NLLB", NLLB_MODEL_ID)
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(NLLB_MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL_ID)
    del model, tok
    gc.collect()
    print("NLLB cached")

    print("==> XTTS", XTTS_MODEL_ID)
    from TTS.api import TTS

    tts = TTS(model_name=XTTS_MODEL_ID, progress_bar=True, gpu=False)
    del tts
    gc.collect()
    print("XTTS cached")
    print("preload ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
