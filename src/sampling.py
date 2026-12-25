"""Replay the final thousand updates without images, paths, or policy weights."""

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
STAGES = ("boarding", "cabin", "corridor")
SEED = 31201
VERSION = 20261116


@dataclass(frozen=True)
class Events:
    press_first: int
    press_last: int
    contact: int
    fold: int
    folded: int
    lateral: int
    forward: int

    def transition_starts(self):
        # Place an onset within the first five actions the controller will execute.
        return [
            t + delta for t in (self.lateral, self.forward) for delta in range(-4, 1)
        ]

    def replace(self, original, update, slot):
        rng = np.random.default_rng(
            np.random.SeedSequence([SEED, update, slot, VERSION])
        )
        if rng.random() >= 0.5:
            return original
        if rng.random() < 0.5:
            return int(rng.integers(self.press_first, self.press_last + 1))
        return int(rng.choice(self.transition_starts()))

    def count(self, start, counts):
        counts["press"] += self.press_first <= start <= self.press_last
        for event in ("contact", "fold", "lateral", "forward"):
            counts[event + "_first5"] += start <= getattr(self, event) < start + 5
        counts["retract"] += self.contact <= start < self.fold
        counts["fold_motion"] += self.fold <= start < self.folded


@dataclass(frozen=True)
class Episode:
    start: int
    end: int
    events: Events | None


def read_index(path=DATA / "episodes.csv"):
    groups = {stage: {} for stage in STAGES}
    cursor = 0
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            stage = row["stage"]
            start, end = int(row["start"]), int(row["end"])
            if start != cursor or end <= start:
                raise ValueError(f"Broken episode boundary at {start}")
            cursor = end
            events = None
            if stage == "boarding":
                events = Events(**{k: int(row[k]) for k in Events.__annotations__})
                if not (
                    start
                    <= events.press_first
                    <= events.press_last
                    < events.contact
                    < events.fold
                    < events.folded
                    <= events.lateral
                    < events.forward
                    < end
                ):
                    raise ValueError(f"Inconsistent event order at {start}")
                if events.press_first < start + 15 or events.forward + 25 > end:
                    raise ValueError(f"Incomplete focused window at {start}")
            groups[stage].setdefault(row["goal"], []).append(
                Episode(start, end, events)
            )
    return {s: [goals[g] for g in sorted(goals)] for s, goals in groups.items()}


def paired_draws(groups, update):
    """Keep the original task, goal and episode RNG stream separate from replacement."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, update]))
    for slot in range(32):
        stage = STAGES[int(rng.integers(len(STAGES)))]
        goals = groups[stage]
        episodes = goals[int(rng.integers(len(goals)))]
        ep = episodes[int(rng.integers(len(episodes)))]
        uniform = int(rng.integers(ep.start, ep.end))
        focus = ep.events.replace(uniform, update, slot) if ep.events else uniform
        yield stage, ep, uniform, focus


def replay():
    groups = read_index()
    uniform, focus = Counter(), Counter()
    changed = 0
    for update in range(4000, 5000):
        for stage, ep, before, after in paired_draws(groups, update):
            changed += before != after
            for start, counts in ((before, uniform), (after, focus)):
                counts[stage] += 1
                if ep.events:
                    ep.events.count(start, counts)
    return uniform, focus, changed
