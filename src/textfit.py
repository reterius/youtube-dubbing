"""Shorten / rewrite English for timing — never mid-syllable audio cuts.

Order of preference for fit-loop callers:
  1) mild atempo (handled outside)
  2) meaning-safe whole-word shorten
  3) last-resort LLM rewrite (local instruct model)
"""

from __future__ import annotations

import re

from .config import TARGET_WORDS_PER_SEC

_FILLER = re.compile(
    r"\b(basically|actually|literally|really|very|quite|simply|somehow|rather|"
    r"just|also|even|still|almost|nearly|perhaps|maybe|sort of|kind of)\b",
    re.IGNORECASE,
)
_LEAD = re.compile(r"^(and|but|so|well|now|then|also)\b[\s,]+", re.IGNORECASE)
_ADJ_ADV = {
    "big", "small", "large", "great", "huge", "tiny", "good", "bad", "new", "old",
    "long", "short", "high", "low", "many", "much", "more", "most", "some", "any",
    "important", "interesting", "possible", "natural", "special", "different",
    "quickly", "slowly", "clearly", "simply", "highly", "nearly", "almost",
    "entirely", "completely", "totally", "quite", "rather", "fairly",
}

_INCOMPLETE_END = re.compile(
    r"\b(the|a|an|to|of|for|with|and|or|but|if|are|is|was|were|do|does|did|"
    r"have|has|had|will|would|can|could|should|may|might|must|going)\s*[.!]?\s*$",
    re.I,
)
# Dependent clause + truncated question: "... how are you."
_TRUNCATED_Q = re.compile(
    r"(?:^|[,;])\s*(how|what|when|why|where|who)\s+"
    r"(are|is|was|were|do|does|did|will|can|could)\s+you\s*[.]?\s*$",
    re.I,
)


def word_list(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", (text or "").strip()) if w]


def join_words(words: list[str], punct: str = "") -> str:
    if not words:
        return ""
    out = " ".join(words).strip(" ,;")
    if punct and not out.endswith((".", "!", "?")):
        out += punct
    return out


def detect_punct(text: str) -> str:
    t = (text or "").rstrip()
    if t.endswith((".", "!", "?")):
        return t[-1]
    return ""


def is_incomplete_english(text: str, original: str | None = None) -> bool:
    """True when shortening left a hanging / truncated sentence."""
    t = (text or "").strip()
    if not t:
        return True
    words = word_list(t)
    if len(words) < 2:
        return True

    if _INCOMPLETE_END.search(t):
        return True

    if _TRUNCATED_Q.search(t) and (
        "," in t
        or t.lower().startswith(("because", "if ", "when ", "while ", "although"))
        or (original and len(word_list(original)) > len(words) + 1)
    ):
        return True

    if original and original.rstrip().endswith("?") and not t.endswith("?"):
        if re.search(r"\bhow are you\s*[.]?\s*$", t, re.I):
            return True

    # Shorten dropped the actual question ("how…") and kept only the because/if clause
    if original and re.search(r"\bhow\b", original, re.I) and not re.search(
        r"\bhow\b", t, re.I
    ):
        return True

    return False


def shorten_english(text: str, min_words: int = 2) -> str | None:
    """
    One shortening step. Prefer meaning-preserving drops:
      1) filler words
      2) leading And/But/So...
      3) trailing clause after last comma
      4) one soft adjective/adverb
      5) drop last content word
    Returns None if text cannot be shortened further.
    """
    original = (text or "").strip()
    if not original:
        return None
    punct = detect_punct(original)
    words = word_list(original)

    cleaned = _FILLER.sub("", original)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")
    w2 = word_list(cleaned)
    if len(w2) < len(words) and len(w2) >= min_words:
        return join_words(w2, punct)

    cleaned2 = _LEAD.sub("", cleaned if w2 else original).strip()
    w3 = word_list(cleaned2)
    if len(w3) < len(words) and len(w3) >= min_words:
        return join_words(w3, punct)

    body = cleaned2 if w3 else original
    words = word_list(body)

    if "," in body:
        left = body.rsplit(",", 1)[0].strip()
        w4 = word_list(left)
        if len(w4) >= min_words and len(w4) < len(words):
            return join_words(w4, punct)

    for i in range(len(words) - 1, -1, -1):
        core = words[i].strip(".,!?;:\"'").lower()
        if core in _ADJ_ADV and len(words) - 1 >= min_words:
            kept = words[:i] + words[i + 1 :]
            return join_words(kept, punct)

    if len(words) > min_words:
        return join_words(words[:-1], punct)

    return None


def rewrite_english_for_budget(
    text: str,
    max_words: int,
    source_tr: str | None = None,
) -> str | None:
    """
    Last-resort rewrite via local instruct LLM only (no phrase rule list).
    Returns None if the model is unavailable or output is unusable.
    """
    original = (text or "").strip()
    if not original:
        return None
    max_words = max(2, int(max_words))

    try:
        from .rewrite_llm import llm_rewrite_english
    except Exception:
        return None

    out = llm_rewrite_english(original, max_words=max_words, source_tr=source_tr)
    if not out:
        return None
    out = out.strip().strip('"').strip("'")
    if out == original:
        return None
    if is_incomplete_english(out, original=original):
        return None
    # Soft budget: good meaning beats exact count; allow small overflow
    if len(word_list(out)) > max_words + 3:
        # One stricter retry
        out2 = llm_rewrite_english(
            original, max_words=max(2, max_words - 1), source_tr=source_tr
        )
        if out2:
            out2 = out2.strip().strip('"').strip("'")
            if (
                out2 != original
                and not is_incomplete_english(out2, original=original)
                and len(word_list(out2)) <= max_words + 3
            ):
                return out2
        return None
    return out


def window_word_budget(
    window_sec: float,
    *,
    max_word_budget: int | None = None,
) -> int:
    """Words that should fit the slot: JSON budget, else window × TARGET_WORDS_PER_SEC."""
    if max_word_budget is not None:
        try:
            n = int(max_word_budget)
        except (TypeError, ValueError):
            n = 0
        if n > 0:
            return max(2, n)
    return max(2, int(round(float(window_sec) * TARGET_WORDS_PER_SEC)))


def rewrite_target_words(
    word_count: int,
    *,
    min_words: int = 2,
    max_words: int | None = None,
) -> int:
    """
    Target length for one rewrite step.

    If a window budget is set and the line is over it, jump to that budget.
    If already within budget (audio still too long), peel one word.
    """
    word_count = max(0, int(word_count))
    min_words = max(1, int(min_words))
    if max_words is not None and word_count > int(max_words):
        return max(min_words, int(max_words))
    return max(min_words, word_count - 1)


def next_fit_english(
    text: str,
    *,
    min_words: int = 2,
    max_words: int | None = None,
    source_tr: str | None = None,
) -> tuple[str | None, str]:
    """
    Pick the next shorter English line for the fit-loop.

    Returns (new_text, method) where method is 'shorten' | 'rewrite' | 'none'.
    Rewrite (LLM) is last resort when shorten is impossible or would break meaning.
    Pass max_words from the segment window budget when available.
    """
    original = (text or "").strip()
    if not original:
        return None, "none"

    words = word_list(original)
    budget = rewrite_target_words(
        len(words), min_words=min_words, max_words=max_words
    )

    shortened = shorten_english(original, min_words=min_words)
    if (
        shortened
        and shortened != original
        and not is_incomplete_english(shortened, original=original)
    ):
        return shortened, "shorten"

    rewritten = rewrite_english_for_budget(
        original, max_words=budget, source_tr=source_tr
    )
    if (
        rewritten
        and rewritten != original
        and not is_incomplete_english(rewritten, original=original)
    ):
        return rewritten, "rewrite"

    return None, "none"
