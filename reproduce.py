"""Reconstruct training draws and summarize the recorded simulation outcomes."""

import csv
from statistics import mean

from src.sampling import DATA, STAGES, replay


def outcomes(path=DATA / "trials.csv"):
    with path.open(encoding="utf-8", newline="") as f:
        trials = list(csv.DictReader(f))
    if len({t["seed"] for t in trials}) != len(trials):
        raise ValueError("Expected distinct random seeds in this comparison")
    result = {}
    for name in ("uniform", "focus"):
        group = [r for r in trials if r["variant"] == name]
        # Repeated contacts within one trial count as one successful call.
        calls = [r for r in group if int(r["press_events"]) > 0]
        if len(calls) != sum(int(r["call"]) for r in group):
            raise ValueError("Call labels disagree with recorded events")
        result[name] = dict(
            trials=len(group),
            calls=len(calls),
            boarded=sum(int(r["boarded"]) for r in group),
            mean_min_cm=round(mean(float(r["min_tip_cm"]) for r in group), 3),
        )
    return result


def main():
    uniform, focus, changed = replay()
    print("Training windows  |  final 1,000 updates × 32")
    print(f"{'Window':<22}{'uniform':>12}{'focus':>12}")
    for key in (
        *STAGES,
        "press",
        "contact_first5",
        "fold_first5",
        "lateral_first5",
        "forward_first5",
        "retract",
        "fold_motion",
    ):
        print(f"{key:<22}{uniform[key]:>12,}{focus[key]:>12,}")
    print(f"Changed starts: {changed:,}\n")
    print("Isaac Sim  |  separate sets of random seeds")
    for name, r in outcomes().items():
        n = r["trials"]
        print(
            f"{name:8}  call {r['calls']}/{n}   board {r['boarded']}/{n}"
            f"   mean minimum distance {r['mean_min_cm']:.3f} cm"
        )


if __name__ == "__main__":
    main()
