"""Compare evaluated runs laid out as <runs>/gamma-<gamma>/<name>/seed-<seed>."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agent import Agent
from environment import INITIAL_STATE_RANGE, TIME_STEP, X_THRESHOLD, Environment, horizon_steps
from evaluate import evaluate_policy, run_episode, seed_panel, summarise, write_csv

NAMES = ("2-state", "4-state")
COLOURS = {"2-state": "#257de0", "4-state": "#f47230", "random": "#8a8a8a"}
STYLE = {
    "axes.edgecolor": "#cccccc", "axes.grid": True, "axes.spines.right": False,
    "axes.spines.top": False, "axes.titlelocation": "left", "axes.titlesize": 11,
    "axes.labelcolor": "#666666", "font.size": 10, "grid.color": "#ececec",
    "legend.frameon": False, "lines.linewidth": 2, "text.color": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666", "figure.constrained_layout.use": True,
}


def read_csv(path):
    with open(path) as file:
        return list(csv.DictReader(file))


def load_runs(root):
    runs = []
    for path in sorted(Path(root).glob("gamma-*/*/seed-*")):
        training = json.loads((path / "training.json").read_text())
        runs.append({
            "path": path,
            "gamma": path.parts[-3].removeprefix("gamma-"),
            "name": training["name"],
            "seed": training["seed"],
            "training": training,
            "validation": read_csv(path / "validation.csv"),
            "metrics": json.loads((path / "metrics.json").read_text()),
            "episodes": read_csv(path / "episodes.csv"),
        })
    return runs


def validation_score(run):
    """Longest survival, then the most central cart. The return ignores the cart's position."""
    best_step = str(run["training"]["best_step"])
    best = next(row for row in run["validation"] if row["step"] == best_step)
    return float(best["survival_s"]), -float(best["rms_displacement_m"])


def choose(runs, gammas):
    """One discount factor for both agents, then one run each, all from validation alone."""
    def mean_survival(gamma):
        return np.mean([validation_score(run)[0] for run in runs if run["gamma"] == gamma])

    gamma = max(gammas, key=mean_survival)
    return {
        name: max((r for r in runs if (r["name"], r["gamma"]) == (name, gamma)),
                  key=validation_score)
        for name in NAMES
    }


def summary_rows(runs):
    """One row per run and horizon, plus the random baseline once per horizon."""
    rows, baselines = [], set()
    for run in runs:
        for result in run["metrics"]["results"]:
            is_random = result["policy"] == "random"
            if is_random and result["horizon_s"] in baselines:
                continue
            if is_random:
                baselines.add(result["horizon_s"])
            training = run["training"]
            rows.append({
                "policy": result["policy"],
                "gamma": "" if is_random else run["gamma"],
                "train_seed": "" if is_random else run["seed"],
                "horizon_s": result["horizon_s"],
                **{k: round(v["mean"], 4) for k, v in result.items() if isinstance(v, dict)},
                "best_step": "" if is_random else training["best_step"],
                "validation_survival_s": "" if is_random else round(validation_score(run)[0], 2),
                "train_wall_clock_s": "" if is_random else round(training["wall_clock_s"], 1),
            })
    return rows


def rollout_from(policy, state, max_steps):
    env = Environment(max_steps=max_steps)
    env.x, env.x_dot, env.theta, env.theta_dot = state
    states, terminated, truncated = [env.state], False, False
    while not (terminated or truncated):
        state, _, terminated, truncated = env.step(policy(states[-1]))
        states.append(state)
    return np.array(states)


def times(states):
    return np.arange(len(states)) * TIME_STEP


def save(figure, output_dir, name):
    for suffix in ("png", "svg"):
        figure.savefig(output_dir / f"{name}.{suffix}", dpi=180)
    plt.close(figure)


def track_limits(axis):
    for side in (-1, 1):
        axis.axhline(side * X_THRESHOLD, color="#666666", linewidth=1.5, linestyle=(0, (6, 4)))
    axis.set_ylim(-2.3, 2.3)


def plot_learning_curves(runs, gammas, output_dir):
    figure, axes = plt.subplots(
        2, len(gammas), figsize=(5.2 * len(gammas), 6.4), sharex=True, sharey="row", squeeze=False
    )
    panels = (("survival_s", "Mean survival (s, of 30)"),
              ("rms_displacement_m", "RMS cart displacement (m)"))
    for column, gamma in enumerate(gammas):
        for row, (key, label) in enumerate(panels):
            axis = axes[row, column]
            for name in NAMES:
                logs = [r["validation"] for r in runs if (r["name"], r["gamma"]) == (name, gamma)]
                steps = [int(entry["step"]) / 1000 for entry in logs[0]]
                values = np.array([[float(entry[key]) for entry in log] for log in logs])
                axis.fill_between(steps, values.min(0), values.max(0), color=COLOURS[name],
                                  alpha=0.12, linewidth=0)
                axis.plot(steps, values.mean(0), color=COLOURS[name], label=name)
            axis.set_ylim(bottom=0)
            if column == 0:
                axis.set_ylabel(label)
        axes[0, column].set_title(f"γ = {gamma}")
        axes[1, column].set_xlabel("Environment steps (thousands)")
    axes[0, 0].legend(loc="lower right")
    figure.suptitle("Greedy validation during training: mean and range over 3 training seeds",
                    x=0.01, ha="left")
    save(figure, output_dir, "learning_curves")


def plot_survival(runs, gammas, output_dir):
    figure, axes = plt.subplots(
        1, len(gammas), figsize=(5.2 * len(gammas), 3.9), sharey=True, squeeze=False
    )
    for axis, gamma in zip(axes[0], gammas, strict=True):
        selected = [run for run in runs if run["gamma"] == gamma]
        horizon = max(float(e["horizon_s"]) for e in selected[0]["episodes"])
        grid = np.linspace(0, horizon, 600)

        def surviving(run, policy, horizon=horizon, grid=grid):
            episodes = [e for e in run["episodes"]
                        if e["policy"] == policy and float(e["horizon_s"]) == horizon]
            # Episodes that reached the horizon never failed
            ends = np.array([np.inf if e["success"] == "1" else float(e["survival_s"])
                             for e in episodes])
            return 100 * (ends[:, None] > grid).mean(0)

        axis.plot(grid, surviving(selected[0], "random"), color=COLOURS["random"], label="random")
        for name in NAMES:
            curves = [surviving(run, name) for run in selected if run["name"] == name]
            for curve in curves:
                axis.plot(grid, curve, color=COLOURS[name], linewidth=1, alpha=0.45)
            axis.plot(grid, np.mean(curves, 0), color=COLOURS[name], label=name)
        axis.set_title(f"γ = {gamma}")
        axis.set_xlabel("Time (s)")
        axis.set_ylim(0, 103)
    axes[0, 0].set_ylabel("Episodes still running (%)")
    axes[0, 0].legend(loc="center left", bbox_to_anchor=(0.18, 0.4))
    figure.suptitle("Survival on 100 held-out starts (thin: each training seed, thick: mean)",
                    x=0.01, ha="left")
    save(figure, output_dir, "survival")


def plot_trajectories(agents, first_seed, output_dir, count=10, seconds=30):
    """The first evaluation seeds, so the examples are not hand-picked."""
    figure, axes = plt.subplots(2, 2, figsize=(10.4, 6.2), sharex=True, sharey="row")
    for column, name in enumerate(NAMES):
        for i in range(count):
            states, _, _ = run_episode(agents[name].policy, first_seed + i, horizon_steps(seconds))
            style = {"color": COLOURS[name], "linewidth": 2 if i == 0 else 1,
                     "alpha": 1 if i == 0 else 0.4}
            axes[0, column].plot(times(states), states[:, 0], **style)
            if i == 0:
                axes[1, column].plot(times(states), np.degrees(states[:, 2]), **{
                    **style, "linewidth": 1})
        axes[0, column].set_title(name)
        track_limits(axes[0, column])
        axes[1, column].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Cart position (m)")
    axes[1, 0].set_ylabel("Pole angle (degrees)")
    figure.suptitle(f"First {count} evaluation starts; the first is bold and its pole angle is "
                    "shown below. Dashed: track limits", x=0.01, ha="left", fontsize=11)
    save(figure, output_dir, "trajectories")


def plot_drift_probe(agents, output_dir, seconds=30):
    """Vary only the cart's initial velocity or position, with an identical pole."""
    probes = (("Initial velocity (m/s)", 1, INITIAL_STATE_RANGE[1] * np.linspace(-1, 1, 5)),
              ("Initial position (m)", 0, np.linspace(-1, 1, 5)))
    figure, axes = plt.subplots(2, 2, figsize=(10.4, 6.6), sharex=True, sharey=True)
    result = {}
    for column, name in enumerate(NAMES):
        for row, (label, index, values) in enumerate(probes):
            axis = axes[row, column]
            ends = {}
            for shade, value in zip(np.linspace(0.35, 1, len(values)), values, strict=True):
                start = np.array([0.0, 0.0, 0.02, 0.0])
                start[index] = value
                states = rollout_from(agents[name].policy, start, horizon_steps(seconds))
                axis.plot(times(states), states[:, 0], color=COLOURS[name], alpha=shade,
                          linewidth=1.5)
                last = states[-min(len(states), 500):]
                ends[f"{value:+.3f}"] = {"survival_s": round(times(states)[-1], 2),
                                         "mean_x_last_5s": round(float(last[:, 0].mean()), 3),
                                         "mean_x_dot_last_5s": round(float(last[:, 1].mean()), 4)}
            result[f"{name}: {label}"] = ends
            axis.set_title(f"{name}: {label.lower()} {values[0]:+g} to {values[-1]:+g}")
            track_limits(axis)
        axes[1, column].set_xlabel("Time (s)")
    for row in axes:
        row[0].set_ylabel("Cart position (m)")
    figure.suptitle("Does the agent correct the cart? Same pole start; darker is a larger value",
                    x=0.01, ha="left")
    save(figure, output_dir, "drift_probe")
    return result


def long_validation(run, seconds=120):
    """Four times the evaluation horizon, on the validation seeds."""
    agent = Agent.load(run["path"] / "best.safetensors")
    settings = agent.config["validation"]
    seeds = seed_panel(settings["first_seed"], settings["episodes"])
    summary = summarise(evaluate_policy(agent.policy, seeds, horizon_steps(seconds)))
    return {key: value["mean"] for key, value in summary.items() if key != "episodes"}


def fit_drift(agent, count=100, seconds=30):
    """Least-squares fit of the final cart velocity to the initial state, without x."""
    first = agent.config["validation"]["first_seed"]
    runs = [run_episode(agent.policy, seed, horizon_steps(seconds))[0]
            for seed in seed_panel(first, count)]
    starts = np.array([np.append(states[0, 1:], 1.0) for states in runs])
    velocity = np.array([(states[-1, 0] - states[-501, 0]) / (500 * TIME_STEP) for states in runs])
    fit, *_ = np.linalg.lstsq(starts, velocity, rcond=None)
    residual = velocity - starts @ fit
    return {
        **dict(zip(("x_dot", "theta", "theta_dot", "constant"), fit.tolist(), strict=True)),
        "r_squared": float(1 - residual.var() / velocity.var()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--output-dir", help="default: <runs>/analysis")
    args = parser.parse_args()
    output_dir = Path(args.output_dir or Path(args.runs) / "analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)

    runs = load_runs(args.runs)
    gammas = sorted({run["gamma"] for run in runs})
    write_csv(output_dir / "summary.csv", summary_rows(runs))

    chosen = choose(runs, gammas)
    agents = {name: Agent.load(run["path"] / "best.safetensors") for name, run in chosen.items()}
    first_seed = chosen["2-state"]["metrics"]["seeds"][0]

    plot_learning_curves(runs, gammas, output_dir)
    plot_survival(runs, gammas, output_dir)
    plot_trajectories(agents, first_seed, output_dir)
    report = {
        "chosen_by_validation": {
            name: {"path": str(run["path"]), **run["training"]} for name, run in chosen.items()
        },
        "validation_120_s": {
            str(run["path"]): long_validation(run)
            for run in runs if run["gamma"] == chosen["4-state"]["gamma"]
        },
        "two_state_final_cart_velocity_fit": fit_drift(agents["2-state"]),
        "drift_probe": plot_drift_probe(agents, output_dir),
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
