"""Gymnasium environment around the DogFight Engineer headless sim.

Python listens on a local TCP port; a headless Godot process running
godot/rl_server.gd connects to it. Messages are one JSON object per line.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

GAME_OBS_SIZE = 37  # floats from the Godot server
OBS_SIZE = GAME_OBS_SIZE  # kept for callers; the env adds the pending actions on top
ACTION_SIZE = 8
SERVER_SCRIPT = Path(__file__).resolve().parent.parent / "godot" / "rl_server.gd"
DEFAULT_GODOT = r"C:\Program Files (x86)\Steam\steamapps\common\Godot Engine\godot.windows.opt.tools.64.exe"


def find_godot() -> str:
    path = os.environ.get("DOGFIGHT_GODOT") or os.environ.get("GODOT") or DEFAULT_GODOT
    if not Path(path).exists():
        raise FileNotFoundError(
            "Godot not found. Set DOGFIGHT_GODOT to the Godot 4 executable.")
    return path


def find_game() -> str:
    path = os.environ.get("DOGFIGHT_GAME")
    if not path or not (Path(path) / "project.godot").exists():
        raise FileNotFoundError(
            "Set DOGFIGHT_GAME to the DogFightEngineer project folder (contains project.godot).")
    return path


# Action vector (each -1..1): the player's mouse-aim inputs. They go through the game's
# own PlayerInput / PlayerControl / FlightAssist, so the agent has the controls a player has.
#   0 mouse dx   1 mouse dy (+ = up)   2 throttle rate   3 speedbrake
#   4 fire selected weapon   5 fire gun   6 countermeasure   7 next weapon
# Buttons are held when > 0. Mouse speed is capped at MOUSE_PX_PER_S (about 3.5 rad/s of
# aim rotation at the default sensitivity), and an action takes effect REACTION_S late.
REACTION_S = 0.2
MOUSE_PX_PER_S = 1600.0


class DogfightEnv(gym.Env):
    """One agent (side A) against the game's scripted AI (side B)."""

    metadata = {"render_modes": []}

    def __init__(self, a="res://data/builds/viper_phase1.json",
                 b="res://data/builds/eagle_baseline.json", opponent="scripted",
                 decision_ticks=30, max_time=240.0, godot=None, game=None,
                 reaction_s=REACTION_S, mouse_px_per_s=MOUSE_PX_PER_S, shaping=1.0,
                 start_range=None):
        self.a, self.b, self.opponent = a, b, opponent
        self.decision_ticks, self.max_time = decision_ticks, max_time
        self.reaction_s, self.mouse_px_per_s = reaction_s, mouse_px_per_s
        self.shaping = shaping  # scale of the aim/closing/gun-cone shaping reward; 0 = damage and result only
        self.start_range = start_range  # metres; None = the game's default (about 10 km)
        self._dt = decision_ticks / 120.0  # seconds per decision
        self._n_delay = int(round(reaction_s / self._dt))
        # Game observation + the actions that are in flight (pending) and the last one
        # applied, so the 0.2 s reaction delay is visible to the policy.
        obs_size = GAME_OBS_SIZE + ACTION_SIZE * (self._n_delay + 1)
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_size,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_SIZE,), np.float32)
        self._godot = godot or find_godot()
        self._game = game or find_game()
        self._proc = None
        self._conn = None
        self._file = None
        self._start_server()

    def _start_server(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(60.0)
        port = listener.getsockname()[1]
        cmd = [self._godot, "--headless", "--path", self._game,
               "--script", str(SERVER_SCRIPT), "--", f"--port={port}"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self._conn, _ = listener.accept()
        finally:
            listener.close()
        self._conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._conn.settimeout(120.0)  # a hung Godot becomes an error we can recover from
        self._file = self._conn.makefile("rwb", buffering=0)

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _restart(self):
        """Replace a crashed or hung Godot process (long training runs must survive this)."""
        self.close()
        self._start_server()
        self.restarts = getattr(self, "restarts", 0) + 1

    def _call(self, msg: dict) -> dict:
        self._file.write((json.dumps(msg) + "\n").encode())
        line = self._file.readline()
        if not line:
            raise RuntimeError("Godot server closed the connection")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def set_stage(self, opponent=None, start_range=None):
        """Curriculum hook: takes effect from the next reset."""
        if opponent is not None:
            self.opponent = opponent
        self.start_range = start_range

    def _full_obs(self, game_obs):
        pending = np.concatenate([self._last_sent] + self._queue)
        return np.concatenate([np.asarray(game_obs, np.float32), pending]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._queue = [np.zeros(ACTION_SIZE, np.float32) for _ in range(self._n_delay)]
        self._last_sent = np.zeros(ACTION_SIZE, np.float32)
        overrides = {}
        if self.start_range:
            overrides = {"start_range": float(self.start_range),
                         "lateral_offset": 0.15 * float(self.start_range)}
        # Without an explicit seed, draw a fresh one so training sees varied fights.
        seed = int(self.np_random.integers(1, 2**31 - 1)) if seed is None else int(seed)
        if not self._alive():
            self._restart()
        msg = ({"cmd": "reset", "seed": seed, "a": self.a, "b": self.b,
                        "opponent": self.opponent, "decision_ticks": self.decision_ticks,
                        "max_mouse_px_per_s": self.mouse_px_per_s,
                        "shaping": self.shaping, "sim_overrides": overrides,
                        "max_time": self.max_time})
        try:
            r = self._call(msg)
        except (RuntimeError, OSError, ValueError):
            self._restart()
            r = self._call(msg)
        self._last_obs = self._full_obs(r["obs"])
        return self._last_obs, {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
        self._queue.append(a)
        sent = self._queue.pop(0)  # what the pilot decided one reaction time ago
        self._last_sent = sent
        try:
            r = self._call({"cmd": "step", "action": sent.tolist()})
        except (RuntimeError, OSError, ValueError):
            # Godot died mid-fight: end this episode as a truncation; the next reset restarts it.
            self._proc and self._proc.kill()
            return self._last_obs, 0.0, False, True, {"crashed": True}
        info = r["info"]
        done = bool(r["done"])
        # Hitting the time limit is a truncation, not a real terminal state.
        truncated = done and info.get("reason") == "max_time"
        self._last_obs = self._full_obs(r["obs"])
        return (self._last_obs, float(r["reward"]),
                done and not truncated, truncated, info)

    def close(self):
        try:
            if self._file is not None:
                self._file.write(b'{"cmd":"close"}\n')
        except OSError:
            pass
        for obj in (self._file, self._conn):
            try:
                if obj is not None:
                    obj.close()
            except OSError:
                pass
        if self._proc is not None:
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
