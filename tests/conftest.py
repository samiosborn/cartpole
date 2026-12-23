from pathlib import Path

import pytest

from agent import load_config

CONFIG_DIR = Path(__file__).parent.parent / "configs"


@pytest.fixture(params=["2-state", "4-state"])
def config(request):
    return load_config(CONFIG_DIR / f"{request.param}.yaml")


@pytest.fixture
def tiny_config(config):
    """Small enough to train in about a second."""
    config["agent"]["hidden_sizes"] = [16, 8]
    config["exploration"].update(warmup_steps=200, decay_steps=500)
    config["training"].update(total_steps=1200, batch_size=32, replay_capacity=500, horizon_s=1.0)
    config["validation"].update(every_steps=600, episodes=2, horizon_s=2.0)
    return config
