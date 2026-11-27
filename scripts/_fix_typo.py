from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "segmenter.py"
t = p.read_text(encoding="utf-8")
t2 = t.replace("= merged_du\n", "= merged_dur\n").replace("= merged_du\r\n", "= merged_dur\r\n")
if t == t2:
    t2 = t.replace("= merged_du", "= merged_dur")
p.write_text(t2, encoding="utf-8")
print("changed", t != t2)
for line in t2.splitlines():
    if "duration_sec" in line and "merged" in line:
        print(repr(line))
