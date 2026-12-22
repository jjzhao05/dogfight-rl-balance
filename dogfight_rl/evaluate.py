"""Evaluate a trained pilot on fixed seeds with deterministic actions.

The training-window win rate mixes curriculum stages and a noisy policy, so it can't say
whether the pilot is any good. This runs the same fights every time, per condition, with a
confidence interval.
"""
from __future__ import annotations

import math

import numpy as np

# (label, opponent, start_range in m or None for the game's default)
CONDITIONS = [
    ("straight foe @2km", "none", 2000),
    ("turning foe, from astern", "turn", 2000),
    ("scripted @2km", "scripted", 2000),
    ("scripted @5km", "scripted", 5000),
    ("scripted default", "scripted", None),
]


def wilson(wins: int, n: int, z: float = 1.96):
    """95% Wilson interval for a win rate."""
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def run_fights(env, act, n, seed0=1000):
    """Fly n fights. `act(obs) -> action`. Returns counts of win / loss / draw."""
    wins = losses = draws = 0
    for i in range(n):
        obs, _ = env.reset(seed=seed0 + i)
        while True:
            obs, _, term, trunc, info = env.step(act(obs))
            if term or trunc:
                break
        w = info.get("winner", -1)
        wins += w == 0
        losses += w == 1
        draws += w not in (0, 1)
    return int(wins), int(losses), int(draws)


def evaluate(env, act, n=20, conditions=CONDITIONS, seed0=1000):
    """Returns {label: dict(wins, losses, draws, n, win_rate, lo, hi)}."""
    out = {}
    for label, opp, rng in conditions:
        env.set_stage(opp, rng)
        w, l, d = run_fights(env, act, n, seed0)
        lo, hi = wilson(w, n)
        out[label] = dict(wins=w, losses=l, draws=d, n=n, win_rate=w / n, lo=lo, hi=hi)
    return out


def format_results(res):
    lines = []
    for label, r in res.items():
        lines.append(f"{label:20s} win {r['wins']:3d}/{r['n']} = {r['win_rate']:.0%} "
                     f"(95% CI {r['lo']:.0%}-{r['hi']:.0%})  loss {r['losses']}  draw {r['draws']}")
    return "\n".join(lines)
