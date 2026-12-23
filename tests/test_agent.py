import numpy as np
import pytest
import torch
from conftest import CONFIG_DIR

from agent import Agent, double_dqn_targets, epsilon_at, find_checkpoint, load_config
from analyse import rollout_from
from evaluate import evaluate_policy


def test_double_dqn_selects_online_evaluates_target_and_masks_termination():
    online = lambda s: torch.tensor([[1.0, 2.0], [5.0, 0.0], [1.0, 2.0]])  # noqa: E731
    target = lambda s: torch.tensor([[10.0, 3.0], [4.0, 20.0], [10.0, 3.0]])  # noqa: E731
    targets = double_dqn_targets(
        online, target, torch.tensor([1.0, 1.0, -5.0]), None, torch.tensor([0.0, 0.0, 1.0]), 0.5
    )
    # Plain DQN would give 6 and 11 for the first two
    assert targets.tolist() == [2.5, 3.0, -5.0]


def random_batch(dim, size=32):
    rng = np.random.default_rng(0)
    return (
        rng.normal(size=(size, dim)).astype(np.float32),
        rng.integers(2, size=size),
        rng.normal(size=size).astype(np.float32),
        rng.normal(size=(size, dim)).astype(np.float32),
        np.zeros(size, dtype=np.float32),
    )


def test_target_network_copies_architecture_and_updates_on_schedule(config):
    config["agent"].update(hidden_sizes=[7, 5, 3], target_update_interval=2)
    agent = Agent(config)
    assert str(agent.target) == str(agent.online)

    def synced():
        pairs = zip(agent.online.parameters(), agent.target.parameters(), strict=True)
        return all(torch.equal(a, b) for a, b in pairs)

    batch = random_batch(len(config["observation"]))
    assert synced()
    agent.train_step(batch)
    assert not synced()
    agent.train_step(batch)
    assert synced()


def test_epsilon_schedule():
    schedule = {"warmup_steps": 100, "epsilon_start": 1.0, "epsilon_end": 0.1, "decay_steps": 100}
    values = [epsilon_at(step, schedule) for step in (0, 99, 100, 150, 200, 10_000)]
    assert values == pytest.approx([1.0, 1.0, 1.0, 0.55, 0.1, 0.1])


def test_greedy_evaluation_is_deterministic_and_leaves_the_agent_unchanged(config):
    agent = Agent(config)
    before = {k: v.clone() for k, v in agent.online.state_dict().items()}
    first = evaluate_policy(agent.policy, range(3), max_steps=200)
    np.random.seed(1)  # Global random state must not matter
    torch.manual_seed(1)
    assert evaluate_policy(agent.policy, range(3), max_steps=200) == first
    assert all(torch.equal(v, before[k]) for k, v in agent.online.state_dict().items())


def test_checkpoint_round_trip(config, tmp_path):
    agent = Agent(config)
    path = tmp_path / "model.safetensors"
    agent.save(path, step=5)
    restored = Agent.load(path)
    states = np.random.default_rng(0).normal(size=(50, 4))
    np.testing.assert_array_equal(agent.q_values(states), restored.q_values(states))
    assert restored.config == config


def test_checkpoint_rejects_a_different_observation_space(config, tmp_path):
    path = tmp_path / "model.safetensors"
    Agent(config).save(path)
    with pytest.raises(ValueError, match="observes"):
        Agent({**config, "observation": ["theta"]}).load_weights(path)


def test_two_state_policy_never_corrects_initial_cart_velocity():
    """Neither its input nor the pole's motion depends on the cart, so the offset persists."""
    config = load_config(CONFIG_DIR / "2-state.yaml")
    agent = Agent(config)
    start = np.array([0.0, 0.0, 0.02, 0.0])
    still = rollout_from(agent.policy, start, max_steps=60)
    moving = rollout_from(agent.policy, start + [0, 0.05, 0, 0], max_steps=60)
    np.testing.assert_allclose(moving[:, 1] - still[:, 1], 0.05)
    np.testing.assert_allclose(moving[:, 2:], still[:, 2:])


def test_checkpoint_lookup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="--pretrained"):
        find_checkpoint("2-state")

    requested = []
    monkeypatch.setattr(
        "agent.hf_hub_download", lambda *args, **kwargs: requested.append(args) or "cached"
    )
    assert str(find_checkpoint("4-state", pretrained=True)) == "cached"
    assert requested == [("samiosborn/cartpole-ddqn", "4-state/model.safetensors")]
