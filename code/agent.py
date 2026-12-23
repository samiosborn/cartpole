"""Double DQN agent, its configuration and its checkpoints."""

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

from environment import ACTIONS, THETA_DOT_SCALE, THETA_THRESHOLD
from model import QNetwork
from observations import STATE_NAMES, observe

HUB_REPO = "samiosborn/cartpole-ddqn"
HUB_REVISION = "a05bb33af8f6ce616430d2c3008b8ed55f2037fe"  # Pinned, so results are reproducible


def find_checkpoint(name, checkpoint=None, pretrained=False):
    """An explicit checkpoint, the published weights, or this machine's own trained agent."""
    if pretrained:
        # Cached locally, so only the first call downloads
        return Path(hf_hub_download(HUB_REPO, f"{name}/model.safetensors", revision=HUB_REVISION))
    path = Path(checkpoint or f"outputs/{name}/best.safetensors")
    if not path.exists():
        raise SystemExit(f"{path} not found; train first, or pass --checkpoint or --pretrained")
    return path


def load_config(path):
    with open(path) as file:
        return yaml.safe_load(file)


def epsilon_at(step, exploration):
    """1.0 during warmup, then a linear decay to its final value."""
    progress = (step - exploration["warmup_steps"]) / exploration["decay_steps"]
    progress = min(max(progress, 0.0), 1.0)
    start, end = exploration["epsilon_start"], exploration["epsilon_end"]
    return 1.0 if step < exploration["warmup_steps"] else start + progress * (end - start)


def double_dqn_targets(online, target, rewards, next_observations, terminated, gamma):
    """r + gamma * (1 - terminated) * Q_target(s', argmax_a Q_online(s', a))"""
    with torch.no_grad():
        next_actions = online(next_observations).argmax(dim=1, keepdim=True)
        next_values = target(next_observations).gather(1, next_actions).squeeze(1)
        return rewards + gamma * (1.0 - terminated) * next_values


class Agent:
    def __init__(self, config, device="cpu"):
        self.config = config
        self.device = torch.device(device)
        self.observation_names = config["observation"]
        self.online = QNetwork(
            len(self.observation_names), config["agent"]["hidden_sizes"], len(ACTIONS)
        ).to(self.device)
        self.target = copy.deepcopy(self.online).requires_grad_(False)
        self.optimiser = torch.optim.Adam(
            self.online.parameters(),
            lr=config["agent"]["learning_rate"],
            weight_decay=config["agent"]["weight_decay"],
        )
        self.updates = 0

    def q_values(self, states):
        """Online Q-values for simulator state(s) of shape (..., 4)."""
        observation = torch.from_numpy(observe(states, self.observation_names)).to(self.device)
        with torch.no_grad():
            return self.online(observation).cpu().numpy()

    def greedy_action(self, state):
        return int(self.q_values(state).argmax())

    def policy(self, state):
        """Greedy force direction. Has no side effects, so evaluation cannot affect training."""
        return ACTIONS[self.greedy_action(state)]

    def train_step(self, batch):
        """One gradient step on a replay batch. Returns the loss."""
        settings = self.config["agent"]
        observations, actions, rewards, next_observations, terminated = (
            torch.from_numpy(array).to(self.device) for array in batch
        )
        targets = double_dqn_targets(
            self.online, self.target, rewards, next_observations, terminated, settings["gamma"]
        ).clamp(*settings["target_clip"])
        q_taken = self.online(observations).gather(1, actions.unsqueeze(1)).squeeze(1)

        loss = F.smooth_l1_loss(q_taken, targets)
        self.optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), settings["max_grad_norm"])
        self.optimiser.step()

        self.updates += 1
        if self.updates % settings["target_update_interval"] == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()

    def q_difference_grid(self, points=25):
        """Q[right] - Q[left] over theta (rows) and theta_dot (columns).

        Any other observed variable is held at zero, i.e. a stationary, centred cart.
        """
        states = np.zeros((points, points, len(STATE_NAMES)))
        states[..., 2] = np.linspace(-THETA_THRESHOLD, THETA_THRESHOLD, points)[:, None]
        states[..., 3] = np.linspace(-THETA_DOT_SCALE, THETA_DOT_SCALE, points)
        q = self.q_values(states)
        return q[..., 1] - q[..., 0]

    def save(self, path, step=0):
        """Save the online network. The configuration travels in the file's metadata."""
        weights = {k: v.detach().cpu().contiguous() for k, v in self.online.state_dict().items()}
        save_file(weights, path, metadata={"config": json.dumps(self.config), "step": str(step)})

    def load_weights(self, path):
        """Load saved weights into both networks, refusing a different observation space."""
        with safe_open(path, framework="pt") as file:
            saved = json.loads(file.metadata()["config"])
            weights = {key: file.get_tensor(key) for key in file.keys()}  # noqa: SIM118
        if saved["observation"] != self.observation_names:
            raise ValueError(
                f"{path} observes {saved['observation']}, not {self.observation_names}"
            )
        self.online.load_state_dict(weights)
        self.target.load_state_dict(weights)

    @classmethod
    def load(cls, path, device="cpu"):
        """Rebuild an agent from a checkpoint alone."""
        with safe_open(path, framework="pt") as file:
            agent = cls(json.loads(file.metadata()["config"]), device)
        agent.load_weights(path)
        return agent
