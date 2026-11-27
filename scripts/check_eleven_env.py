#!/usr/bin/env python3
from pathlib import Path

root = Path(__file__).resolve().parents[1]
env = root / ".env"
text = env.read_text(encoding="utf-8") if env.exists() else ""
# strip comments/blank
vals = {}
for line in text.splitlines():
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    k, v = line.split("=", 1)
    vals[k.strip()] = v.strip().strip('"').strip("'")
key = vals.get("ELEVENLABS_API_KEY", "")
vid = vals.get("ELEVENLABS_VOICE_ID", "")
print("env_exists", env.exists())
print("api_key_set", bool(key) and len(key) > 10)
print("voice_id_set", bool(vid))
ref = root / "workspace" / "w0sdcrX_rck" / "reference_voice.wav"
refb = root / "workspace" / "w0sdcrX_rck" / "reference_voice_b.wav"
print("ref_a", ref.exists(), ref.stat().st_size if ref.exists() else 0)
print("ref_b", refb.exists(), refb.stat().st_size if refb.exists() else 0)
