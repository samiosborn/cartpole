"""Stage trained agents and publish them to a new Hugging Face model repository.

Each run directory must hold a trained and evaluated agent. Nothing is uploaded without --upload.
"""

import argparse
import json
import shutil
from pathlib import Path

import yaml
from huggingface_hub import HfApi

from agent import HUB_REPO, Agent, load_config
from environment import ACTIONS
from observations import STATE_NAMES, STATE_SCALES

MODEL_CARD = Path("huggingface/README.md")


def stage_agent(run, evaluation, output_dir):
    """Copy one agent's best checkpoint, configuration and final evaluation."""
    config = load_config(run / "config.yaml")
    training = json.loads((run / "training.json").read_text())
    metrics = json.loads((evaluation / "metrics.json").read_text())
    agent = Agent.load(run / "best.safetensors")
    if agent.config != config:
        raise ValueError(f"{run}: the checkpoint and config.yaml disagree")

    target = output_dir / config["name"]
    target.mkdir(parents=True)
    shutil.copyfile(run / "best.safetensors", target / "model.safetensors")
    scales = dict(zip(STATE_NAMES, STATE_SCALES.tolist(), strict=True))
    config["published"] = {
        "checkpoint_step": training["best_step"],
        "training_seed": training["seed"],
        "source_commit": training["git_commit"],
        "observation_divided_by": {name: scales[name] for name in config["observation"]},
        "output_force_directions": list(ACTIONS),
    }
    (target / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    metrics["checkpoint"] = f"{config['name']}/model.safetensors"
    (target / "metrics.json").write_text(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, help="training run directories")
    parser.add_argument("--evaluations", nargs="+", required=True, help="one per run")
    parser.add_argument("--staging-dir", default="outputs/huggingface")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    staging = Path(args.staging_dir)
    staging.mkdir(parents=True)  # Fails if it exists, so a stale file is never published
    shutil.copyfile(MODEL_CARD, staging / "README.md")
    for run, evaluation in zip(args.runs, args.evaluations, strict=True):
        stage_agent(Path(run), Path(evaluation), staging)
    print("\n".join(str(path) for path in sorted(staging.rglob("*")) if path.is_file()))

    if args.upload:
        api = HfApi()
        api.create_repo(HUB_REPO)  # Fails if it exists, so nothing is ever overwritten
        parent = api.model_info(HUB_REPO).sha
        commit = api.upload_folder(
            repo_id=HUB_REPO, folder_path=staging, parent_commit=parent,
            commit_message="Add two-state and four-state CartPole Double DQN agents",
        )
        print(f"Published {HUB_REPO} at revision {commit.oid}")


if __name__ == "__main__":
    main()
