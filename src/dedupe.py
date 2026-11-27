"""Collapse YouTube auto-caption / NLLB repetition artifacts."""

from __future__ import annotations

import re


def _norm_space(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def collapse_phrase_repeats(text: str) -> str:
    """
    Collapse immediate phrase repeats:
      'ekleyebilirsiniz ekleyebilirsiniz foo' -> 'ekleyebilirsiniz foo'
      'You can add you can add you can add to X' -> 'You can add to X'
    Also collapses exact consecutive word doubles.
    """
    s = _norm_space(text)
    if not s:
        return s

    # Repeated consecutive words: "foo foo" -> "foo"
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\b([^\s]+)(\s+\1\b)+", r"\1", s, flags=re.IGNORECASE)

    # Repeated multi-word phrases (2..8 tokens), greedy longest first
    words = s.split(" ")
    if len(words) < 2:
        return s
    changed = True
    while changed and len(words) >= 4:
        changed = False
        n = len(words)
        for L in range(min(8, n // 2), 1, -1):
            i = 0
            out: list[str] = []
            while i < n:
                chunk = words[i : i + L]
                if len(chunk) < L:
                    out.extend(words[i:])
                    break
                reps = 1
                while i + reps * L + L <= n and [
                    w.lower().strip(".,!?;:") for w in words[i + reps * L : i + reps * L + L]
                ] == [w.lower().strip(".,!?;:") for w in chunk]:
                    reps += 1
                out.extend(chunk)
                i += reps * L
                if reps > 1:
                    changed = True
            if changed:
                words = out
                break
        s = " ".join(words)

    return _norm_space(s)


def merge_caption_texts(cur: str, nxt: str) -> str:
    """
    YouTube auto captions often emit:
      cur='Foo bar'   nxt='Foo bar baz.'
    Concatenating would double; keep the longer extension instead.
    """
    a = _norm_space(cur)
    b = _norm_space(nxt)
    if not a:
        return b
    if not b:
        return a
    al = a.lower().rstrip(".,!?;:")
    bl = b.lower().rstrip(".,!?;:")
    if bl.startswith(al) or a in b:
        return collapse_phrase_repeats(b)
    if al.startswith(bl) or b in a:
        return collapse_phrase_repeats(a)
    # Near-duplicate with tiny timing twin
    if al == bl:
        return collapse_phrase_repeats(b if len(b) >= len(a) else a)
    return collapse_phrase_repeats(f"{a} {b}")
