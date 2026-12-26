"""Recompute the main table from archived measurements."""
import csv
from pathlib import Path
from statistics import mean

for name in ("H2", "LiH"):
    path = Path(__file__).parent / "platform7" / "experiments" / name / "points.csv"
    with path.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 32 or len({float(r["r"]) for r in rows}) != 32:
        raise ValueError(name)
    errors = [abs(float(r["energy"]) - float(r["fci"])) * 1000 for r in rows]
    scores = [float(r["conditional"]) * float(r["correct_launch"]) *
              float(r["survival"]) for r in rows]
    for row, score in zip(rows, scores):
        if not (0 <= score <= 1 and abs(score - float(row["fidelity"])) < 1e-10):
            raise ValueError((name, row["id"]))
    joint = sum(e <= 1.6 and f >= .99 for e, f in zip(errors, scores))
    print(f"{name}: {mean(errors):.3f} mHa, {mean(scores):.3%}, {joint}/32")
