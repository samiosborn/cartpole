"""Headless recording of greedy policies at real-time speed."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
import pygame

from agent import HUB_REPO, HUB_REVISION, Agent, find_checkpoint, load_config
from environment import TIME_STEP, X_THRESHOLD, horizon_steps
from evaluate import random_policy, run_episode
from renderer import draw_panel

FPS = 30
SIZE = (1920, 1080)
SUPERSAMPLE = 2  # Draw larger, then shrink, for smooth edges
HOLD = 2.0  # Seconds to show the final state once every episode has failed

TWO_STATE, FOUR_STATE = "configs/2-state.yaml", "configs/4-state.yaml"
LABELS = {
    "2-state": ("2-state agent", "Sees the pole only"),
    "4-state": ("4-state agent", "Sees the pole and the cart"),
    "random": ("Random policy", "Pushes left or right by chance"),
}

# Browsers assume BT.709 colours for HD video
COLOUR = [
    "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
    "-color_primaries", "bt709", "-color_trc", "bt709",
]
X264 = ["-preset", "slow", "-movflags", "+faststart", *COLOUR]
FORMATS = (  # File suffix, codec, options
    (".mp4", "libx264", ["-crf", "14", *X264]),
    ("-web.mp4", "libx264", ["-crf", "27", *X264]),
    (".webm", "libvpx-vp9",
     ["-crf", "36", "-b:v", "0", "-row-mt", "1", "-cpu-used", "3", *COLOUR]),
)


class Panel(NamedTuple):
    title: str
    subtitle: str
    states: np.ndarray
    ending: str  # How the episode failed, or empty if it did not

    @property
    def end(self):
        return (len(self.states) - 1) * TIME_STEP


def make_panel(name, policy, seed, max_steps):
    states, _, terminated = run_episode(policy, seed, max_steps)
    left_track = abs(states[-1, 0]) > X_THRESHOLD
    ending = ("Left the track" if left_track else "Pole fell") if terminated else ""
    return Panel(*LABELS[name], states, ending)


def clip_length(panels, longest):
    """Stop early only if every episode has failed."""
    if all(panel.ending for panel in panels):
        return min(longest, max(panel.end for panel in panels) + HOLD)
    return longest


def state_at(states, seconds):
    """Interpolate a trajectory between simulation steps, holding its last state."""
    times = np.arange(len(states)) * TIME_STEP
    return np.array([np.interp(seconds, times, column) for column in states.T])


def render_frame(panels, seconds, size=SIZE):
    """Draw the panels side by side at one moment."""
    width, height = size[0] * SUPERSAMPLE, size[1] * SUPERSAMPLE
    frame = pygame.Surface((width, height))
    panel_width = width // len(panels)
    for i, panel in enumerate(panels):
        surface = frame.subsurface((i * panel_width, 0, panel_width, height))
        failed = panel.ending and seconds >= panel.end
        draw_panel(
            surface, state_at(panel.states, seconds), panel.title,
            panel.end if failed else seconds, panel.subtitle, panel.ending if failed else "",
        )
    return pygame.surfarray.array3d(pygame.transform.smoothscale(frame, size)).swapaxes(0, 1)


def record(stem, panels, duration, size=SIZE):
    """Render once and encode every format. Returns the paths written."""
    paths = [Path(f"{stem}{suffix}") for suffix, _, _ in FORMATS]
    writers = [
        imageio_ffmpeg.write_frames(
            str(path), size, fps=FPS, codec=codec, macro_block_size=1, output_params=options
        )
        for path, (_, codec, options) in zip(paths, FORMATS, strict=True)
    ]
    for writer in writers:
        writer.send(None)
    for i in range(round(duration * FPS)):
        frame = np.ascontiguousarray(render_frame(panels, i / FPS, size))
        for writer in writers:
            writer.send(frame)
    for writer in writers:
        writer.close()
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scene = parser.add_mutually_exclusive_group(required=True)
    scene.add_argument("--config", help="one agent")
    scene.add_argument("--compare", action="store_true", help="two-state beside four-state")
    scene.add_argument(
        "--compare-random", action="store_true", help="random policy beside four-state"
    )
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument(
        "--checkpoint", nargs="+", help="one per agent; default: outputs/<name>/best.safetensors"
    )
    weights.add_argument("--pretrained", action="store_true", help="use the published weights")
    parser.add_argument("--seed", type=int, default=0, help="initial state, shared by all panels")
    parser.add_argument("--device")
    parser.add_argument("--duration", type=float, default=30.0, help="seconds, at most")
    parser.add_argument("--output-dir", default="outputs/videos")
    args = parser.parse_args()

    if args.compare:
        clip, paths = "comparison", [TWO_STATE, FOUR_STATE]
    elif args.compare_random:
        clip, paths = "random-vs-4-state", [FOUR_STATE]
    else:
        clip, paths = None, [args.config]
    configs = [load_config(path) for path in paths]
    clip = clip or configs[0]["name"]
    if args.checkpoint and len(args.checkpoint) != len(configs):
        parser.error(f"expected {len(configs)} checkpoint(s)")

    policies, checkpoints = [], {}
    if args.compare_random:
        policies.append(("random", random_policy(args.seed)))
    for i, config in enumerate(configs):
        name = config["name"]
        path = find_checkpoint(name, args.checkpoint and args.checkpoint[i], args.pretrained)
        agent = Agent(config, args.device or config["device"])
        agent.load_weights(path)
        policies.append((name, agent.policy))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        source = f"{HUB_REPO}@{HUB_REVISION}" if args.pretrained else str(path)
        checkpoints[name] = {"source": source, "sha256": digest}

    panels = [make_panel(name, policy, args.seed, horizon_steps(args.duration))
              for name, policy in policies]
    duration = clip_length(panels, args.duration)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"cartpole-{clip}"
    files = record(stem, panels, duration)

    details = {
        "seed": args.seed,
        "duration_s": duration,
        "checkpoints": checkpoints,
        "outcomes": {p.title: f"{p.ending or 'Still running'} at {p.end:.2f} s" for p in panels},
        "files": [path.name for path in files],
    }
    Path(f"{stem}.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
