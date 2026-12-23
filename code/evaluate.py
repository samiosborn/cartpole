"""Deterministic greedy evaluation, with a random-action baseline."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from agent import Agent, find_checkpoint, load_config
from environment import ACTIONS, TIME_STEP, X_THRESHOLD, Environment, horizon_steps


def run_episode(policy, seed, max_steps):
    """Roll out policy(state) -> force direction from a seeded initial state.

    Returns the visited states, initial state included, the total reward and `terminated`.
    """
    env = Environment(max_steps=max_steps)
    states = [env.reset(seed)]
    total_reward, terminated, truncated = 0.0, False, False
    while not (terminated or truncated):
        state, reward, terminated, truncated = env.step(policy(states[-1]))
        states.append(state)
        total_reward += reward
    return np.array(states), total_reward, terminated


def evaluate_policy(policy, seeds, max_steps):
    """One row of metrics per seed. Displacement is measured from the track centre."""
    rows = []
    for seed in seeds:
        states, total_reward, terminated = run_episode(policy, seed, max_steps)
        x, theta = states[:, 0], states[:, 2]
        rows.append({
            "seed": seed,
            "return": total_reward,
            "survival_s": (len(states) - 1) * TIME_STEP,
            "success": int(not terminated),
            "left_track": int(abs(x[-1]) > X_THRESHOLD),
            "pole_fell": int(terminated and abs(x[-1]) <= X_THRESHOLD),
            "mean_abs_angle_deg": float(np.degrees(np.abs(theta).mean())),
            "rms_displacement_m": float(np.sqrt((x**2).mean())),
            "max_displacement_m": float(np.abs(x).max()),
        })
    return rows


def summarise(rows):
    """Mean and standard deviation over episodes of every metric."""
    summary = {"episodes": len(rows)}
    for key in rows[0].keys() - {"seed"}:
        values = [row[key] for row in rows]
        summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return summary


def seed_panel(first, count):
    return range(first, first + count)


def random_policy(seed):
    rng = np.random.default_rng(seed)
    return lambda state: ACTIONS[rng.integers(len(ACTIONS))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", help="default: outputs/<name>/best.safetensors")
    weights.add_argument("--pretrained", action="store_true", help="use the published weights")
    parser.add_argument("--seed", type=int, help="first seed of the evaluation panel")
    parser.add_argument("--device")
    parser.add_argument("--output-dir", help="default: outputs/<name> or outputs/pretrained/<name>")
    parser.add_argument("--render", action="store_true", help="watch one episode instead")
    args = parser.parse_args()

    config = load_config(args.config)
    settings = config["evaluation"]
    default_dir = Path("outputs/pretrained" if args.pretrained else "outputs") / config["name"]
    output_dir = Path(args.output_dir or default_dir)
    checkpoint = find_checkpoint(config["name"], args.checkpoint, args.pretrained)

    agent = Agent(config, args.device or config["device"])
    agent.load_weights(checkpoint)
    first_seed = settings["first_seed"] if args.seed is None else args.seed

    if args.render:
        from renderer import play

        play(agent.policy, config["name"], first_seed)
        return

    seeds = seed_panel(first_seed, settings["episodes"])
    summary = {
        "checkpoint": str(checkpoint),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "seeds": [seeds[0], seeds[-1]],
        "results": [],
    }
    training_log = checkpoint.parent / "training.json"
    if training_log.exists():
        summary["training"] = json.loads(training_log.read_text())
    all_rows = []
    for seconds in settings["horizons_s"]:
        for name, policy in ((config["name"], agent.policy), ("random", random_policy(first_seed))):
            rows = evaluate_policy(policy, seeds, horizon_steps(seconds))
            result = {"policy": name, "horizon_s": seconds, **summarise(rows)}
            summary["results"].append(result)
            all_rows += [{"policy": name, "horizon_s": seconds, **row} for row in rows]
            print(
                f"{name:>8} {seconds:5.1f} s | return {result['return']['mean']:8.1f}"
                f" | survival {result['survival_s']['mean']:5.2f} s"
                f" | success {result['success']['mean']:4.0%}"
                f" (left track {result['left_track']['mean']:.0%})"
                f" | |angle| {result['mean_abs_angle_deg']['mean']:5.2f} deg"
                f" | rms x {result['rms_displacement_m']['mean']:.2f} m"
                f" | max x {result['max_displacement_m']['mean']:.2f} m"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    write_csv(output_dir / "episodes.csv", all_rows)
    print(f"Wrote {output_dir / 'metrics.json'} and {output_dir / 'episodes.csv'}")


def write_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
