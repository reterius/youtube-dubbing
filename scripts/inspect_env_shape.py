#!/usr/bin/env python3
from pathlib import Path

p = Path(__file__).resolve().parents[1] / ".env"
raw = p.read_bytes()
print("bytes", len(raw))
print("has_crlf", b"\r\n" in raw)
print("startswith_bom", raw.startswith(b"\xef\xbb\xbf"))
text = raw.decode("utf-8-sig")
lines = text.splitlines()
print("lines", len(lines))
for i, line in enumerate(lines, 1):
    s = line.strip()
    if not s:
        print(f"{i}: <empty>")
        continue
    if "=" in s:
        k, v = s.split("=", 1)
        print(f"{i}: key={k.strip()!r} val_len={len(v.strip())} prefix={v.strip()[:4]!r}")
    else:
        print(f"{i}: bare_len={len(s)} prefix={s[:4]!r}")
