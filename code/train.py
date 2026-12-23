"""Headless Double DQN training."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from agent import Agent, epsilon_at, load_config
from environment import ACTIONS, Environment, horizon_steps
from evaluate import evaluate_policy, seed_panel, summarise, write_csv
from observations import observe
from replay_buffer import ReplayBuffer


def git_commit():
    """Current commit, marked if the working tree has uncommitted changes."""
    result = subprocess.run(
        ["git", "describe", "--always", "--abbrev=40", "--dirty", "--exclude=*"],
        cwd=Path(__file__).parent, capture_output=True, text=True,
    )
    return result.stdout.strip() or "unknown"


def validate(agent, step):
    settings = agent.config["validation"]
    seeds = seed_panel(settings["first_seed"], settings["episodes"])
    rows = evaluate_policy(agent.policy, seeds, horizon_steps(settings["horizon_s"]))
    summary = summarise(rows)
    training_horizon = agent.config["training"]["horizon_s"]
    q_difference = agent.q_difference_grid()
    return {
        "step": step,
        **{key: value["mean"] for key, value in summary.items() if key != "episodes"},
        # Greedy rollouts are deterministic, so a shorter horizon is a prefix of a longer one
        "success_at_training_horizon": float(
            np.mean([row["success"] or row["survival_s"] > training_horizon for row in rows])
        ),
        "q_difference_min": float(q_difference.min()),
        "q_difference_max": float(q_difference.max()),
        "q_difference_mean": float(q_difference.mean()),
    }


def train(config, output_dir, checkpoint=None):
    """Train one agent, writing weights and logs to output_dir. Returns the run summary."""
    settings = config["training"]
    torch.set_num_threads(1)  # The networks are too small to gain from more

    # Independent random streams, so that changing one does not disturb the others
    env_seed, action_seed, replay_seed, torch_seed = (
        np.random.SeedSequence(config["seed"]).generate_state(4).tolist()
    )
    torch.manual_seed(torch_seed)
    rng = np.random.default_rng(action_seed)
    env = Environment(horizon_steps(settings["horizon_s"]), seed=env_seed)
    agent = Agent(config, config["device"])
    if checkpoint:
        agent.load_weights(checkpoint)
    names = agent.observation_names
    buffer = ReplayBuffer(settings["replay_capacity"], len(names), seed=replay_seed)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    episodes, validations, losses = [], [], []
    best = (-1.0, -np.inf)
    best_step = 0
    episode_return = 0.0
    start = time.perf_counter()
    state = env.reset()

    for step in range(1, settings["total_steps"] + 1):
        epsilon = epsilon_at(step - 1, config["exploration"])
        if rng.random() < epsilon:
            action = int(rng.integers(len(ACTIONS)))
        else:
            action = agent.greedy_action(state)

        next_state, reward, terminated, truncated = env.step(ACTIONS[action])
        # Only `terminated` is stored: a truncated episode still bootstraps from its last state
        buffer.push(observe(state, names), action, reward, observe(next_state, names), terminated)
        episode_return += reward
        state = next_state

        if step >= config["exploration"]["warmup_steps"] and step % settings["train_every"] == 0:
            batch = buffer.sample(settings["batch_size"], settings["balance_above"])
            losses.append(agent.train_step(batch))

        if terminated or truncated:
            episodes.append({
                "step": step,
                "return": episode_return,
                "length": env.steps,
                "terminated": int(terminated),
                "epsilon": epsilon,
            })
            episode_return = 0.0
            state = env.reset()

        if step % config["validation"]["every_steps"] == 0 or step == settings["total_steps"]:
            row = validate(agent, step)
            row["loss"] = float(np.mean(losses)) if losses else float("nan")
            losses.clear()
            validations.append(row)
            # Prefer surviving for longer, then a higher return
            score = (row["survival_s"], row["return"])
            if score > best:
                best, best_step = score, step
                agent.save(output_dir / "best.safetensors", step)
            print(
                f"step {step:>7} | epsilon {epsilon:.2f} | loss {row['loss']:.4f}"
                f" | validation survival {row['survival_s']:5.2f} s"
                f" | success {row['success']:4.0%} | rms x {row['rms_displacement_m']:.2f} m",
                flush=True,
            )

    agent.save(output_dir / "final.safetensors", settings["total_steps"])
    if episodes:
        write_csv(output_dir / "training_episodes.csv", episodes)
    write_csv(output_dir / "validation.csv", validations)
    summary = {
        "name": config["name"],
        "seed": config["seed"],
        "git_commit": git_commit(),
        "torch_version": torch.__version__,
        "device": str(agent.device),
        "wall_clock_s": time.perf_counter() - start,  # Includes periodic validation
        "best_step": best_step,
        "best_validation": {"survival_s": best[0], "return": best[1]},
    }
    (output_dir / "training.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--gamma", type=float, help="override the discount factor")
    parser.add_argument("--steps", type=int, help="override the number of environment steps")
    parser.add_argument("--checkpoint", help="start from these weights instead of from scratch")
    parser.add_argument("--output-dir", help="default: outputs/<name>")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.device:
        config["device"] = args.device
    if args.gamma is not None:
        config["agent"]["gamma"] = args.gamma
    if args.steps:
        config["training"]["total_steps"] = args.steps

    output_dir = Path(args.output_dir or Path("outputs") / config["name"])
    if (output_dir / "best.safetensors").exists() and not args.overwrite:
        parser.error(f"{output_dir} already holds a run; pass --overwrite or --output-dir")

    summary = train(config, output_dir, args.checkpoint)
    print(f"Finished in {summary['wall_clock_s']:.0f} s; best step {summary['best_step']}")


if __name__ == "__main__":
    main()
