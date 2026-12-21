"""Load a trained PPO pilot.

`PPO.load` fails here (torch 2.4.1 on Windows cannot read a compressed zip entry
as a stream: "failed reading file .data/serialization_id"). The files are fine,
so read the weights into memory and load them into a fresh model.
"""
from __future__ import annotations

import io
import zipfile

import torch
from stable_baselines3 import PPO


def _read(z: zipfile.ZipFile, name: str):
    return torch.load(io.BytesIO(z.read(name)), map_location="cpu", weights_only=True)


def load_ppo(path, venv, optimizer=False, **ppo_kwargs) -> PPO:
    """Build a PPO model on `venv` and load the weights saved at `path` (.zip).

    With optimizer=True the Adam state is restored too, for resuming training.
    """
    model = PPO("MlpPolicy", venv, device="cpu", **ppo_kwargs)
    with zipfile.ZipFile(path) as z:
        model.policy.load_state_dict(_read(z, "policy.pth"))
        if optimizer and "policy.optimizer.pth" in z.namelist():
            model.policy.optimizer.load_state_dict(_read(z, "policy.optimizer.pth"))
    return model
