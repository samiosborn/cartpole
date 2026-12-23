"""Watch trained agents in a window, using the published weights by default."""

import argparse

from agent import Agent, find_checkpoint, load_config
from environment import horizon_steps
from record import FOUR_STATE, LABELS, TWO_STATE
from renderer import play


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scene = parser.add_mutually_exclusive_group(required=True)
    scene.add_argument("--config", help="one agent")
    scene.add_argument("--compare", action="store_true", help="two-state beside four-state")
    parser.add_argument("--checkpoint", nargs="+", help="local weights instead, one per agent")
    parser.add_argument("--seed", type=int, default=0, help="initial state, shared by all agents")
    parser.add_argument("--duration", type=float, default=30.0, help="seconds")
    args = parser.parse_args()

    paths = [TWO_STATE, FOUR_STATE] if args.compare else [args.config]
    if args.checkpoint and len(args.checkpoint) != len(paths):
        parser.error(f"expected {len(paths)} checkpoint(s)")

    players = []
    for i, config in enumerate(map(load_config, paths)):
        local = args.checkpoint and args.checkpoint[i]
        agent = Agent(config)
        agent.load_weights(find_checkpoint(config["name"], local, pretrained=not local))
        players.append((LABELS[config["name"]][0], agent.policy))
    play(players, args.seed, horizon_steps(args.duration))


if __name__ == "__main__":
    main()
