"""Evaluate a saved pilot (or a random one) on fixed seeds, deterministic actions.

  set DOGFIGHT_GAME=C:\\path\\to\\DogFightEngineer
  python scripts/eval_policy.py --model models/viper_mouse_v1.zip --fights 20
  python scripts/eval_policy.py --random --fights 20        # baseline
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from dogfight_rl import DogfightEnv  # noqa: E402
from dogfight_rl.evaluate import evaluate, format_results  # noqa: E402
from dogfight_rl.loading import load_ppo  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", help="path to a .zip saved by train_ppo.py")
    p.add_argument("--vecnorm", help="path to the matching _vecnormalize .pkl (default: guessed)")
    p.add_argument("--random", action="store_true", help="uniform random actions (baseline)")
    p.add_argument("--fights", type=int, default=20, help="fights per condition")
    p.add_argument("--ticks", type=int, default=10)
    args = p.parse_args()

    env = DogfightEnv(decision_ticks=args.ticks)
    if args.random or not args.model:
        rng = np.random.default_rng(0)
        act = lambda obs: rng.uniform(-1, 1, 8).astype(np.float32)  # noqa: E731
    else:
        model_path = Path(args.model)
        vn_path = Path(args.vecnorm) if args.vecnorm else Path(
            str(model_path).replace(".zip", "_vecnormalize.pkl"))
        venv = VecNormalize.load(str(vn_path), DummyVecEnv([lambda: env]))
        venv.training = False
        model = load_ppo(model_path, venv)

        def act(obs):
            a, _ = model.predict(venv.normalize_obs(obs[None]), deterministic=True)
            return a[0]

    print(format_results(evaluate(env, act, n=args.fights)))
    env.close()


if __name__ == "__main__":
    main()
