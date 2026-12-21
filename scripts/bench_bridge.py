"""Measure how fast fights run through the bridge.

  set DOGFIGHT_GAME=C:\\path\\to\\DogFightEngineer
  python scripts/bench_bridge.py --episodes 4 --ticks 30
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dogfight_rl import DogfightEnv  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=4)
p.add_argument("--ticks", type=int, nargs="+", default=[30])
p.add_argument("--policy", choices=["zero", "random"], default="zero")
p.add_argument("--opponent", choices=["scripted", "none"], default="scripted")
args = p.parse_args()

for ticks in args.ticks:
    env = DogfightEnv(decision_ticks=ticks, opponent=args.opponent)
    rng = np.random.default_rng(0)
    steps, game_s, wins = 0, 0.0, []
    t0 = time.perf_counter()
    for ep in range(args.episodes):
        env.reset(seed=ep + 1)
        done = False
        while not done:
            act = np.zeros(8, np.float32) if args.policy == "zero" else rng.uniform(-1, 1, 8)
            _, _, done, _, info = env.step(act)
            steps += 1
        game_s += info["time"]
        wins.append(info.get("winner", -1))
    wall = time.perf_counter() - t0
    env.close()
    print(f"ticks/decision={ticks:3d}  {steps / wall:7.0f} decisions/s  "
          f"{game_s / wall:5.1f}x real time  {args.episodes / wall * 3600:6.0f} fights/h/process  "
          f"winners={wins}")
