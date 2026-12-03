"""Re-check saved answers with the current verifier (the agent is not re-run).

Usage:  python reverify.py [log_folder]     (default: logs/before_fix)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agent.verifier import verify  # noqa: E402

folder = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "logs/before_fix")
rows = []

for path in sorted(folder.iterdir()):
    if not path.is_file() or path.suffix.lower() == ".csv":
        continue
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    start = next((e for e in events if e.get("event") == "start"), None)
    answer = next((e for e in events if e.get("event") == "answer"), None)
    old = next((e for e in events if e.get("event") == "verdict"), None)
    if not (start and answer and old):
        continue

    file_path = start["payload"]["file_path"]
    if not Path(file_path).is_absolute():
        file_path = str(ROOT / file_path)

    new_verdict, _ = verify(answer["payload"], file_path)
    rows.append((path.stem[-11:], start["payload"]["question"], old["payload"]["verdict"], new_verdict))

print(f"{'run':<12} {'question':<48} {'old':<13} {'new':<13}")
print("-" * 90)
for run, q, old, new in rows:
    mark = "  <-- changed" if old != new else ""
    print(f"{run:<12} {q[:46]:<48} {old:<13} {new:<13}{mark}")


def totals(i):
    return {v: sum(1 for r in rows if r[i] == v) for v in ("PASS", "FAIL", "UNVERIFIABLE")}


b, a = totals(2), totals(3)
print("-" * 90)
print(f"before: {b['PASS']} PASS / {b['FAIL']} FAIL / {b['UNVERIFIABLE']} UNVERIFIABLE")
print(f"after:  {a['PASS']} PASS / {a['FAIL']} FAIL / {a['UNVERIFIABLE']} UNVERIFIABLE")