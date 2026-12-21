# dogfight-rl-balance

Reinforcement-learning playtester for [DogFight Engineer](../DogFightEngineer).
Trained pilots fly every aircraft class and upgrade combination in the game's
headless, deterministic combat sim, so balance problems show up as win-rate
matrices with confidence intervals.

## Status

Milestone 0 (done): a Godot-to-Python bridge and a Gymnasium environment, plus a speed benchmark.
Not built yet: training, self-play, the playtest runner, the upgrade/run policy.

## How it works

- `godot/rl_server.gd` runs inside the game project (headless) and connects to Python over a
  local TCP socket (JSON lines). Side A is flown through the game's own
  `Combatant.external_control` hook, so the agent uses the same flight model as every other
  aircraft. Side B is the game's scripted tactical AI (or flies straight).
- `dogfight_rl/env.py` is the Gymnasium wrapper: 28 observations, 8 continuous actions
  (bank, load factor, throttle, afterburner, speedbrake, gun, missile, flare).
- The game repo is not modified. The server script is loaded from this repo with `--script`.

## Setup

```powershell
pip install -r requirements.txt
$env:DOGFIGHT_GAME = "C:\path\to\DogFightEngineer"   # folder with project.godot
$env:DOGFIGHT_GODOT = "C:\path\to\godot.exe"          # optional; Steam path is the default
python scripts/bench_bridge.py --episodes 4 --ticks 10 30 60
```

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
- Reward is integrity dealt minus integrity lost, plus 1 for a win and -1 for a loss.
