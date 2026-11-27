from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "synthesizer.py"
t = p.read_text(encoding="utf-8")
old = (
    "        wav = torch.from_numpy(data).float()\n"
    "        # XTTS expects mono 1-D then unsqueezes internally in places; match torchaudio (C, T)\n"
    "        return wav.unsqueeze(0), int(sampling_rate)\n"
)
new = (
    "        wav = torch.from_numpy(data).float()\n"
    "        # XTTS load_audio returns waveform only (C, T), not (wav, sr)\n"
    "        return wav.unsqueeze(0)\n"
)
if old not in t:
    # try shorter unique replace
    t2 = t.replace(
        "return wav.unsqueeze(0), int(sampling_rate)",
        "return wav.unsqueeze(0)",
    )
    if t2 == t:
        raise SystemExit("pattern not found")
    p.write_text(t2, encoding="utf-8", newline="\n")
else:
    p.write_text(t.replace(old, new), encoding="utf-8", newline="\n")
print("ok", p)
