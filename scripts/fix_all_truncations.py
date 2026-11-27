#!/usr/bin/env python3
"""Repair identifiers that lost a trailing 'r' during sync/write."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Order: match truncated forms that are NOT already the correct longer form.
REPLACEMENTS = [
    (r"\bAutoTokenize\b", "AutoTokenizer"),
    (r"\brun_translato\b", "run_translator"),
    (r"\brun_synthesize\b", "run_synthesizer"),
    (r"\brun_assemble\b", "run_assembler"),
    (r"\brun_segmente\b", "run_segmenter"),
    (r"\bmerged_du\b", "merged_dur"),
    (r"\btranslate_segments\b", "translate_segments"),  # no-op safety
]


def fix_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    for pat, repl in REPLACEMENTS:
        s = re.sub(pat, repl, s)
    s = s.replace("AutoTokenizerr", "AutoTokenizer")
    s = s.replace("run_translatorr", "run_translator")
    s = s.replace("run_synthesizerr", "run_synthesizer")
    s = s.replace("run_assemblerr", "run_assembler")
    s = s.replace("run_segmenterr", "run_segmenter")
    s = s.replace("merged_durr", "merged_dur")
    return s


def main() -> None:
    paths = list((ROOT / "src").glob("*.py")) + [ROOT / "main.py"]
    for path in paths:
        orig = path.read_text(encoding="utf-8")
        fixed = fix_text(orig)
        if fixed != orig:
            path.write_text(fixed, encoding="utf-8", newline="\n")
            print("FIXED", path)
        else:
            print("ok", path.name)

    # Flag remaining suspicious truncated-looking imports
    for path in paths:
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "AutoTokenize" in line and "AutoTokenizer" not in line:
                print("WARN", path, i, line.strip())
            if re.search(r"import run_[a-z]+[^r]\b", line):
                # ends without r before word end — heuristic
                if any(
                    x in line
                    for x in (
                        "run_translato",
                        "run_synthesize",
                        "run_assemble",
                        "run_segmente",
                    )
                ):
                    print("WARN", path, i, line.strip())


if __name__ == "__main__":
    main()
