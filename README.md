# dogfight-rl-balance

Reinforcement-learning playtester for [DogFight Engineer](../DogFightEngineer).
Trained pilots fly every aircraft class and upgrade combination in the game's
headless, deterministic combat sim, so balance problems show up as win-rate
matrices with confidence intervals.

## Status

Milestone 0 (done): a Godot-to-Python bridge and a Gymnasium environment, plus a speed benchmark.
Milestone 1 (started): PPO training with a gated curriculum, fixed-seed evaluation and resume (`scripts/train_ppo.py`, `scripts/eval_policy.py`). A 20-minute run beat a straight-flying foe but not the scripted AI; no long run yet.
Not built yet: self-play, the playtest runner, the upgrade/run policy.

## How it works

- `godot/rl_server.gd` runs inside the game project (headless) and connects to Python over a
  local TCP socket (JSON lines). Side A is flown through the game's own
  `Combatant.external_control` hook, so the agent uses the same flight model as every other
  aircraft. Side B is the game's scripted tactical AI (or flies straight).
- `dogfight_rl/env.py` is the Gymnasium wrapper: 81 game observations (what the player's HUD and view show) plus the pending actions, 8 continuous actions
  (see below).
- The agent flies as a mouse-aim player, not a free pilot. Its 8 actions are the player's inputs
  (mouse dx/dy, throttle rate, speedbrake, fire, gun, countermeasure, next weapon). They go
  through the game's own `PlayerInput` / `PlayerControl` / `FlightAssist`, and the aircraft is
  registered as a player in the sim. Mouse speed is capped (`MOUSE_PX_PER_S`) and actions take
  effect `REACTION_S` = 0.2 s late. `viper_v0` was trained on the old direct-control actions.
- The game repo is not modified. The server script is loaded from this repo with `--script`.

## Setup

This repo holds only the RL code. The game (the simulator) lives in its own **private** repo,
so you need access to it and a local clone next to this one:

```powershell
git clone https://github.com/<owner>/dogfight-rl-balance.git
git clone https://github.com/<owner>/DogFightEngineer.git     # private: ask for access
cd dogfight-rl-balance
pip install -r requirements.txt                               # Python 3.10+, installs torch
$env:DOGFIGHT_GAME  = "C:\path\to\DogFightEngineer"          # folder with project.godot
$env:DOGFIGHT_GODOT = "C:\path\to\godot.exe"                 # Godot 4.x; Steam path is the default
python scripts/bench_bridge.py --episodes 2 --ticks 10          # check the bridge works
python scripts/eval_policy.py --random --fights 5               # random-pilot baseline
```

Train and evaluate (everything runs headless; one Godot process per env):

```powershell
python scripts/train_ppo.py --envs 4 --minutes 20 --name test   # short test run
python scripts/train_ppo.py --envs 4 --minutes 600 --name long  # long run, curriculum + periodic eval
python scripts/train_ppo.py --name long --resume runs/long/checkpoints/long_5000000_steps.zip
python scripts/eval_policy.py --model models/long_best.zip --fights 20
tensorboard --logdir runs
```

### On a Linux server over SSH

Everything is headless, so no display or GPU is needed.

```bash
# Godot 4.8 Linux binary from godotengine.org (the headless sim needs no editor)
export DOGFIGHT_GODOT=/opt/godot/Godot_v4.8-stable_linux.x86_64
export DOGFIGHT_GAME=~/DogFightEngineer
pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU build first
pip install -r requirements.txt
tmux new -s train        # or: nohup python scripts/train_ppo.py ... > train.log 2>&1 &
python scripts/train_ppo.py --envs 6 --minutes 600 --name long
# detach with Ctrl-b d; check later with: tmux attach -t train   |   tensorboard --logdir runs
```

Notes: use about one env per spare core (each env is a Godot process, and the periodic
evaluation adds one more). Training saves a checkpoint every 250k steps and survives a Godot
crash, but not the machine rebooting, so use `--resume` after one.

**The game's native library is required.** The game does not parse without it, and the repo
ships no Linux build. Build it once (and again whenever `native/src` changes):

```bash
sudo apt install -y build-essential curl
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && . ~/.cargo/env
cd $DOGFIGHT_GAME/native && cargo build --release
grep -q linux.debug dogfight_native.gdextension || sed -i '/^\[libraries\]/a linux.debug.x86_64 = "res://native/target/release/libdogfight_native.so"\nlinux.release.x86_64 = "res://native/target/release/libdogfight_native.so"' dogfight_native.gdextension
```

Training needs the game checkout to contain the build files used by default
(`data/builds/viper_phase1.json`, `eagle_baseline.json`) and the player-control classes
(`PlayerInput`, `PlayerControl`, `FlightAssist`). Pass `--a` / `--b` to use other builds.

## First benchmark (one process, this machine, Godot 4.8, Viper vs Eagle, 240 s fights)

| sim ticks per decision (dt = 1/120 s) | decisions/s | x real time |
| --- | --- | --- |
| 10 (12 Hz) | ~326 | ~27 |
| 30 (4 Hz) | ~177-238 | ~44-60 |
| 60 (2 Hz) | ~105 | ~52 |

Scripted-AI-only fights without the bridge ran at ~70x. These runs used 2 episodes each and a
zero or random policy, so treat them as rough. Random-policy fights end early (the aircraft
crashes), which inflates fights per hour for that policy.

## Caveats

- The observation gives the agent ground-truth foe state. Radar and terrain occlusion are not
  modelled yet.
- The action mapping is v0 and untuned.
- Reward is integrity dealt minus integrity lost, plus 1 for a win, -1 for a loss and -0.5 for a draw.
