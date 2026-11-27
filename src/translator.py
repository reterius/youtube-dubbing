"""Local NLLB-200 TR→EN translation with word-budget control + RAM teardown."""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import Any

from .dedupe import collapse_phrase_repeats
from .config import (
    NLLB_MODEL_ID,
    NLLB_SRC_LANG,
    NLLB_TGT_LANG,
    WORD_BUDGET_OVERFLOW_RATIO,
    apply_torch_threads,
    bootstrap_env,
    workspace_paths,
)

_FILLER = re.compile(
    r"\b(basically|actually|literally|just|really|very|quite|sort of|kind of)\b",
    re.IGNORECASE,
)


def _word_count(text: str) -> int:
    return len([w for w in re.split(r"\s+", (text or "").strip()) if w])


def _soft_budget_polish(text: str) -> str:
    """
    Light cleanup when NLLB exceeds the window word budget.

    Never hard-slice mid-sentence (that yields garbage like
    "… how are you."). Timing fit belongs to the TTS fit-loop + rewrite LLM.
    """
    original = (text or "").strip()
    if not original:
        return original
    cleaned = _FILLER.sub("", original)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")
    if not cleaned:
        return original
    # Keep original terminal punctuation (?, !, .)
    if original[-1] in ".!?" and cleaned[-1] not in ".!?":
        cleaned += original[-1]
    return cleaned


# Back-compat alias for older scripts/tests
def _trim_to_budget(text: str, budget: int) -> str:
    """Deprecated: polish only; budget ignored (no hard cut)."""
    del budget
    return _soft_budget_polish(text)


def translate_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bootstrap_env()
    apply_torch_threads()

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL_ID)
    model.eval()

    # transformers ≥4.21 NLLB: set src_lang on tokenizer
    if hasattr(tokenizer, "src_lang"):
        tokenizer.src_lang = NLLB_SRC_LANG

    try:
        bos_id = tokenizer.convert_tokens_to_ids(NLLB_TGT_LANG)
    except Exception:
        bos_id = tokenizer.lang_code_to_id[NLLB_TGT_LANG]  # type: ignore[attr-defined]

    out: list[dict[str, Any]] = []
    try:
        for seg in segments:
            text = str(seg.get("text") or "").strip()
            budget = int(seg.get("max_word_budget") or 8)
            if not text:
                item = dict(seg)
                item["text_en"] = ""
                out.append(item)
                continue

            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
            max_new = max(8, min(128, budget * 3))

            def _generate(length_penalty: float) -> str:
                import torch

                with torch.no_grad():
                    tokens = model.generate(
                        **enc,
                        forced_bos_token_id=bos_id,
                        max_new_tokens=max_new,
                        num_beams=4,
                        length_penalty=length_penalty,
                    )
                return tokenizer.batch_decode(tokens, skip_special_tokens=True)[0].strip()

            english = _generate(1.0)
            if _word_count(english) > budget * WORD_BUDGET_OVERFLOW_RATIO:
                english = _generate(0.7)
                if _word_count(english) > budget * WORD_BUDGET_OVERFLOW_RATIO:
                    # Soft only — do not chop words; fit-loop/rewrite handles length
                    english = _soft_budget_polish(english)

            english = collapse_phrase_repeats(english)
            item = dict(seg)
            item["text_en"] = english
            item["word_count_en"] = _word_count(english)
            out.append(item)
    finally:
        del model
        del tokenizer
        gc.collect()
        try:
            import torch

            if hasattr(torch, "cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return out


def run_translator(video_id: str) -> Path:
    paths = workspace_paths(video_id)
    out = paths["translated_segments"]
    if out.exists() and out.stat().st_size > 0:
        return out

    merged = json.loads(paths["merged_segments"].read_text(encoding="utf-8"))
    translated = translate_segments(merged)
    out.write_text(json.dumps(translated, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
