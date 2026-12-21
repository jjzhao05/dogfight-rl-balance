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

OBS_SIZE = 28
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


class DogfightEnv(gym.Env):
    """One agent (side A) against the game's scripted AI (side B)."""

    metadata = {"render_modes": []}

    def __init__(self, a="res://data/builds/viper_phase1.json",
                 b="res://data/builds/eagle_baseline.json", opponent="scripted",
                 decision_ticks=30, max_time=240.0, godot=None, game=None):
        self.a, self.b, self.opponent = a, b, opponent
        self.decision_ticks, self.max_time = decision_ticks, max_time
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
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
        self._file = self._conn.makefile("rwb", buffering=0)

    def _call(self, msg: dict) -> dict:
        self._file.write((json.dumps(msg) + "\n").encode())
        line = self._file.readline()
        if not line:
            raise RuntimeError("Godot server closed the connection")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        seed = 1 if seed is None else int(seed)
        r = self._call({"cmd": "reset", "seed": seed, "a": self.a, "b": self.b,
                        "opponent": self.opponent, "decision_ticks": self.decision_ticks,
                        "max_time": self.max_time})
        return np.asarray(r["obs"], np.float32), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1.0, 1.0).tolist()
        r = self._call({"cmd": "step", "action": a})
        return (np.asarray(r["obs"], np.float32), float(r["reward"]),
                bool(r["done"]), False, r["info"])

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
