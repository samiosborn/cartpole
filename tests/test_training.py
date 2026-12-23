import csv
import json

import torch
from conftest import CONFIG_DIR

from agent import Agent, load_config
from train import train


def test_configs_differ_only_in_name_and_observation():
    two, four = (load_config(CONFIG_DIR / f"{name}.yaml") for name in ("2-state", "4-state"))
    for config in (two, four):
        del config["name"], config["observation"]
    assert two == four


def test_validation_and_evaluation_seeds_are_disjoint(config):
    validation, evaluation = config["validation"], config["evaluation"]
    assert validation["first_seed"] + validation["episodes"] <= evaluation["first_seed"]


def test_training_runs_and_is_reproducible(tiny_config, tmp_path):
    for run in ("a", "b"):
        train(tiny_config, tmp_path / run)
    first, second = (Agent.load(tmp_path / run / "final.safetensors") for run in ("a", "b"))
    for a, b in zip(first.online.parameters(), second.online.parameters(), strict=True):
        assert torch.equal(a, b)

    with open(tmp_path / "a" / "validation.csv") as file:
        assert [row["step"] for row in csv.DictReader(file)] == ["600", "1200"]
    assert load_config(tmp_path / "a" / "config.yaml") == tiny_config
    assert json.loads((tmp_path / "a" / "training.json").read_text())["best_step"] in (600, 1200)
    assert (tmp_path / "a" / "best.safetensors").exists()


def test_truncated_transitions_are_not_stored_as_terminated(tiny_config, tmp_path, monkeypatch):
    stored = []
    monkeypatch.setattr(
        "train.ReplayBuffer.push", lambda self, *transition: stored.append(transition[-1])
    )
    # Episodes of 10 steps always hit the time limit, and never fail physically
    tiny_config["training"].update(total_steps=100, horizon_s=0.1)
    train(tiny_config, tmp_path)
    assert len(stored) == 100
    assert not any(stored)
