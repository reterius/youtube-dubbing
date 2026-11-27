"""Local small instruct LLM for last-resort English timing rewrites.

Loads only when needed; call unload_rewrite_llm() after a TTS job to free RAM.
"""

from __future__ import annotations

import gc
import os
import re
import threading
from pathlib import Path

_lock = threading.Lock()
_model = None
_tokenizer = None


def rewrite_model_dir() -> Path:
    from .config import PROJECT_ROOT

    raw = os.environ.get("REWRITE_MODEL_DIR", "").strip()
    if raw:
        return Path(raw)
    return PROJECT_ROOT / "models" / "qwen2.5-1.5b-instruct"


def _has_weights(d: Path) -> bool:
    if not d.is_dir() or not (d / "config.json").exists():
        return False
    return (
        any(d.glob("*.safetensors"))
        or any(d.glob("*.bin"))
        or (d / "model.safetensors.index.json").exists()
    )


def rewrite_llm_available() -> bool:
    flag = os.environ.get("REWRITE_LLM", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return _has_weights(rewrite_model_dir())


def _load():
    global _model, _tokenizer
    if _model is not None and _tokenizer is not None:
        return _tokenizer, _model
    with _lock:
        if _model is not None and _tokenizer is not None:
            return _tokenizer, _model
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = str(rewrite_model_dir())
        print(f"[rewrite_llm] loading {path} (CPU)…")
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        model.eval()
        _tokenizer = tok
        _model = model
        print("[rewrite_llm] ready")
        return tok, model


def unload_rewrite_llm() -> None:
    global _model, _tokenizer
    with _lock:
        _model = None
        _tokenizer = None
    gc.collect()
    try:
        import torch

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _extract_line(raw: str) -> str:
    t = (raw or "").strip()
    if not t:
        return ""
    t = re.sub(r"^```.*?\n|\n```$", "", t, flags=re.S).strip()
    for line in t.splitlines():
        line = line.strip().strip('"').strip("'")
        if not line:
            continue
        low = line.lower()
        if low.startswith(("rewrite:", "output:", "english:", "here")):
            continue
        return line
    return t.splitlines()[0].strip() if t.splitlines() else t


def llm_rewrite_english(
    text: str,
    max_words: int,
    source_tr: str | None = None,
) -> str | None:
    """Ask the local instruct model for a shorter complete English line."""
    if not rewrite_llm_available():
        return None
    original = (text or "").strip()
    if not original:
        return None
    max_words = max(2, int(max_words))

    user = (
        "Rewrite the English dub line so it fits a tight timing budget.\n"
        f"Hard limit: at most {max_words} English words.\n"
        "Keep the same meaning. Output ONE complete English sentence only.\n"
        "If the source is a question, keep it a question.\n"
        "Prefer short plain words. No quotes, no explanation.\n"
    )
    if source_tr:
        user += f"Turkish source (meaning reference): {source_tr}\n"
    user += f"English to rewrite: {original}\n"

    try:
        tok, model = _load()
        import torch

        messages = [
            {
                "role": "system",
                "content": (
                    "You compress English dubbing lines for timing. "
                    "Preserve meaning. Never output truncated sentences like "
                    "'how are you.' when the meaning needs a full question."
                ),
            },
            {"role": "user", "content": user},
        ]
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tok(prompt, return_tensors="pt")
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[-1] :]
        text_out = tok.decode(gen, skip_special_tokens=True)
        line = _extract_line(text_out)
        return line or None
    except Exception as exc:
        print(f"[rewrite_llm] failed: {exc}")
        return None
