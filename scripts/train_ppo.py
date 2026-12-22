"""Train a PPO pilot (side A) against the game's scripted AI, built for long runs.

  set DOGFIGHT_GAME=C:\\path\\to\\DogFightEngineer
  python scripts/train_ppo.py --envs 4 --minutes 600 --name viper_long
  python scripts/train_ppo.py --name viper_long --resume runs/viper_long/checkpoints/viper_long_5000000_steps.zip

Outputs: runs/<name>/ (tensorboard, checkpoints, curriculum.json, eval.jsonl) and
models/<name>.zip (+ _vecnormalize.pkl, needed to run the policy), models/<name>_best.zip
(best periodic evaluation).

Curriculum: stages advance when the pilot wins enough recent fights in the current stage
(or after a step cap), and a share of the envs keeps flying the previous stage so skills
are not forgotten.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize  # noqa: E402

from dogfight_rl import DogfightEnv  # noqa: E402
from dogfight_rl.evaluate import CONDITIONS, evaluate, format_results  # noqa: E402
from dogfight_rl.loading import load_ppo  # noqa: E402

# opponent : start range (m, 0 = game default) : win rate to advance : step cap in stage
# The "turn" stage ignores the range: the pilot starts 600 m astern of the turning foe
# (see rl_server.gd). Every other stage starts head-on.
# Each stage is only left when the pilot's win rate over its last `--gate-fights` fights in
# that stage reaches the gate (or the step cap runs out, a safety net so a run cannot stall).
DEFAULT_CURRICULUM = ("none:2000:0.90:6000000,turn:2000:0.85:8000000,"
                      "scripted:2000:0.70:10000000,scripted:5000:0.60:12000000,scripted:0:1.0:0")


class WinRate(BaseCallback):
    """Logs win/loss/draw rate over the last N finished fights (all stages mixed)."""

    def __init__(self, window=200):
        super().__init__()
        self.window, self.results = window, []

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and not info.get("crashed"):
                self.results.append(info.get("winner", -1))
        self.results = self.results[-self.window:]
        if self.results and self.n_calls % 500 == 0:
            r = np.asarray(self.results)
            self.logger.record("fights/win_rate", float((r == 0).mean()))
            self.logger.record("fights/loss_rate", float((r == 1).mean()))
            self.logger.record("fights/draw_rate", float((r < 0).mean()))
        return True


class TimeLimit(BaseCallback):
    """Stops training after a wall-clock budget (minutes)."""

    def __init__(self, minutes):
        super().__init__()
        self.deadline = time.time() + minutes * 60

    def _on_step(self):
        return time.time() < self.deadline


def parse_stages(text):
    stages = []
    for part in text.split(","):
        opp, rng, thr, cap = part.strip().split(":")
        stages.append(dict(opp=opp, rng=float(rng) if float(rng) > 0 else None,
                           thr=float(thr), cap=int(cap)))
    return stages


class Curriculum(BaseCallback):
    """Performance-gated stages with replay of the previous stage on some envs."""

    def __init__(self, stages, n_envs, replay_frac, state_file, resume, window=200, min_fights=200):
        super().__init__()
        self.stages, self.n_envs = stages, n_envs
        self.n_replay = int(round(n_envs * replay_frac)) if len(stages) > 1 else 0
        self.state_file, self.window, self.min_fights = Path(state_file), window, min_fights
        self.stage = 0
        if resume and self.state_file.exists():  # a fresh run always starts at stage 0
            self.stage = int(json.loads(self.state_file.read_text())["stage"])
        self.results, self.stage_start_steps, self.applied = [], 0, None

    def _groups(self):
        """Envs [0, n - replay) fly the current stage, the rest the previous one."""
        main = list(range(self.n_envs - self.n_replay)) if self.stage > 0 else list(range(self.n_envs))
        replay = [i for i in range(self.n_envs) if i not in main]
        return main, replay

    def _apply(self):
        main, replay = self._groups()
        cur = self.stages[self.stage]
        self.training_env.env_method("set_stage", cur["opp"], cur["rng"], indices=main)
        if replay:
            prev = self.stages[self.stage - 1]
            self.training_env.env_method("set_stage", prev["opp"], prev["rng"], indices=replay)
        self.applied = self.stage
        self.state_file.write_text(json.dumps({"stage": self.stage, "steps": self.num_timesteps}))
        cur = self.stages[self.stage]
        print(f"[curriculum] stage {self.stage}: {cur['opp']} range={cur['rng']} "
              f"replay_envs={len(replay)} steps={self.num_timesteps}", flush=True)

    def _on_training_start(self):
        self.stage_start_steps = self.num_timesteps
        self._apply()

    def _on_step(self):
        main, _ = self._groups()
        for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            if done and i in main and not info.get("crashed"):
                self.results.append(1.0 if info.get("winner", -1) == 0 else 0.0)
        self.results = self.results[-self.window:]
        cur = self.stages[self.stage]
        last = self.stage >= len(self.stages) - 1
        if not last:
            ready = len(self.results) >= self.min_fights and np.mean(self.results) >= cur["thr"]
            capped = cur["cap"] and (self.num_timesteps - self.stage_start_steps) >= cur["cap"]
            if ready or capped:
                print(f"[curriculum] leaving stage {self.stage} "
                      f"({'win rate reached' if ready else 'step cap'}; "
                      f"win rate {np.mean(self.results) if self.results else 0:.2f})", flush=True)
                self.stage += 1
                self.results, self.stage_start_steps = [], self.num_timesteps
                self._apply()
        self.logger.record("curriculum/stage", self.stage)
        if self.results:
            self.logger.record("curriculum/stage_win_rate", float(np.mean(self.results)))
        return True


class PeriodicEval(BaseCallback):
    """Every `every` steps: fixed-seed deterministic fights in each condition. Saves the best."""

    def __init__(self, every, fights, args, run_dir, model_dir):
        super().__init__()
        self.every, self.fights, self.args = every, fights, args
        self.run_dir, self.model_dir = run_dir, model_dir
        self.next_at, self.best, self.env = every, -1.0, None

    def _score(self, res):
        # The goal is beating the scripted AI at the normal start; break ties on 5 km.
        return res["scripted default"]["win_rate"] + 0.01 * res["scripted @5km"]["win_rate"]

    def run(self):
        if self.env is None:
            self.env = DogfightEnv(decision_ticks=self.args.ticks)
        venv = self.training_env

        def act(obs):
            a, _ = self.model.predict(venv.normalize_obs(obs[None]), deterministic=True)
            return a[0]

        res = evaluate(self.env, act, n=self.fights)
        print(f"[eval] steps={self.num_timesteps}\n{format_results(res)}", flush=True)
        for label, r in res.items():
            self.logger.record(f"eval/{label}", r["win_rate"])
        with open(self.run_dir / "eval.jsonl", "a") as f:
            f.write(json.dumps({"steps": self.num_timesteps, "results": res}) + "\n")
        score = self._score(res)
        if score > self.best:
            self.best = score
            self.model.save(self.model_dir / f"{self.args.name}_best")
            venv.save(str(self.model_dir / f"{self.args.name}_best_vecnormalize.pkl"))
            print(f"[eval] new best (score {score:.3f}) saved", flush=True)

    def _on_step(self):
        if self.num_timesteps >= self.next_at:
            self.next_at += self.every
            try:
                self.run()
            except Exception as e:  # an eval failure must not kill a long run
                print(f"[eval] failed: {e!r}", flush=True)
                self.env = None
        return True

    def _on_training_end(self):
        if self.env is not None:
            self.env.close()


def make_env(rank, args):
    def thunk():
        st = args.stages[0]
        env = DogfightEnv(a=args.a, b=args.b, decision_ticks=args.ticks, shaping=args.shaping,
                          opponent=st["opp"], start_range=st["rng"])
        env.reset(seed=args.seed + rank)  # seeds this env's RNG stream
        return Monitor(env)
    return thunk


def vecnorm_for(model_zip):
    """Matching VecNormalize file for a final model or a checkpoint."""
    p = Path(model_zip)
    stem = p.stem
    if stem.endswith("_steps"):
        base, n = stem.rsplit("_", 2)[0], stem.rsplit("_", 2)[1]
        return p.with_name(f"{base}_vecnormalize_{n}_steps.pkl")
    return p.with_name(stem + "_vecnormalize.pkl")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="ppo_v0")
    p.add_argument("--steps", type=int, default=2_000_000_000)
    p.add_argument("--minutes", type=float, default=None, help="stop after this many minutes")
    p.add_argument("--envs", type=int, default=4, help="parallel Godot processes")
    p.add_argument("--ticks", type=int, default=10, help="sim ticks per decision (dt=1/120 s)")
    p.add_argument("--curriculum", default=DEFAULT_CURRICULUM,
                   help="stages 'opponent:start_range_m:win_rate_to_advance:step_cap'")
    p.add_argument("--gate-fights", type=int, default=200,
                   help="a stage needs this many fights, all counted, to be judged against its gate")
    p.add_argument("--replay-frac", type=float, default=0.25,
                   help="share of envs that keep flying the previous stage")
    p.add_argument("--net", default="512,512", help="hidden layer sizes (policy and value)")
    p.add_argument("--gamma", type=float, default=0.998)
    p.add_argument("--log-std-init", type=float, default=-1.0, help="initial action noise (log std)")
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--a", default="res://data/builds/viper_phase1.json")
    p.add_argument("--b", default="res://data/builds/eagle_baseline.json")
    p.add_argument("--shaping", type=float, default=1.0, help="shaping reward scale (0 = off)")
    p.add_argument("--eval-every", type=int, default=1_500_000, help="steps between evaluations (0 = off)")
    p.add_argument("--eval-fights", type=int, default=8, help="fights per condition per evaluation")
    p.add_argument("--checkpoint-every", type=int, default=250_000)
    p.add_argument("--resume", default=None, help="model .zip (final or checkpoint) to continue from")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.stages = parse_stages(args.curriculum)
    args.layers = [int(n) for n in args.net.split(",")]

    run_dir, model_dir = ROOT / "runs" / args.name, ROOT / "models"
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(exist_ok=True)

    factories = [make_env(i, args) for i in range(args.envs)]
    venv = SubprocVecEnv(factories) if args.envs > 1 else DummyVecEnv(factories)
    if args.resume:
        venv = VecNormalize.load(str(vecnorm_for(args.resume)), venv)
        venv.training, venv.norm_reward = True, True
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    hp = dict(n_steps=512, batch_size=256, n_epochs=10, gamma=args.gamma, gae_lambda=0.95,
              learning_rate=3e-4, ent_coef=args.ent_coef,
              policy_kwargs=dict(log_std_init=args.log_std_init,
                                 net_arch=dict(pi=args.layers, vf=args.layers)), seed=args.seed,
              tensorboard_log=str(run_dir), verbose=1)
    if args.resume:
        model = load_ppo(args.resume, venv, optimizer=True, **hp)
        print(f"resumed from {args.resume}", flush=True)
    else:
        model = PPO("MlpPolicy", venv, **hp)

    callbacks = [WinRate(),
                 CheckpointCallback(save_freq=max(args.checkpoint_every // args.envs, 1),
                                    save_path=str(run_dir / "checkpoints"),
                                    name_prefix=args.name, save_vecnormalize=True),
                 Curriculum(args.stages, args.envs, args.replay_frac, run_dir / "curriculum.json",
                            resume=bool(args.resume), window=args.gate_fights, min_fights=args.gate_fights)]
    if args.eval_every:
        callbacks.append(PeriodicEval(args.eval_every, args.eval_fights, args, run_dir, model_dir))
    if args.minutes:
        callbacks.append(TimeLimit(args.minutes))
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks, reset_num_timesteps=not args.resume)
    finally:
        model.save(model_dir / args.name)
        venv.save(str(model_dir / f"{args.name}_vecnormalize.pkl"))
        venv.close()
    print(f"saved models/{args.name}.zip", flush=True)


if __name__ == "__main__":
    main()
