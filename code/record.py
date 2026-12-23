"""Headless MP4 recording of greedy policies at real-time speed."""

import argparse
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pygame

from agent import Agent, load_config
from environment import TIME_STEP, horizon_steps
from evaluate import run_episode
from renderer import draw_panel

FPS = 30
SIZE = (1920, 1080)
SUPERSAMPLE = 2  # Draw larger, then shrink, for smooth edges
CONFIGS = ("configs/2-state.yaml", "configs/4-state.yaml")


def state_at(states, seconds):
    """Interpolate a trajectory between simulation steps, holding its last state."""
    times = np.arange(len(states)) * TIME_STEP
    return np.array([np.interp(seconds, times, column) for column in states.T])


def render_frame(panels, seconds, size=SIZE):
    """Draw (title, states) trajectories side by side at one moment."""
    width, height = size[0] * SUPERSAMPLE, size[1] * SUPERSAMPLE
    frame = pygame.Surface((width, height))
    panel_width = width // len(panels)
    for i, (title, states) in enumerate(panels):
        panel = frame.subsurface((i * panel_width, 0, panel_width, height))
        # A panel's clock stops when its episode does
        elapsed = min(seconds, (len(states) - 1) * TIME_STEP)
        draw_panel(panel, state_at(states, seconds), title, elapsed)
    return pygame.surfarray.array3d(pygame.transform.smoothscale(frame, size)).swapaxes(0, 1)


def write_video(path, panels, duration, size=SIZE):
    writer = imageio_ffmpeg.write_frames(
        str(path), size, fps=FPS, codec="libx264", quality=None, macro_block_size=1,
        output_params=["-crf", "18", "-movflags", "+faststart"],
    )
    writer.send(None)
    for i in range(round(duration * FPS)):
        writer.send(np.ascontiguousarray(render_frame(panels, i / FPS, size)))
    writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="record one agent")
    source.add_argument("--compare", action="store_true", help="record both agents side by side")
    parser.add_argument(
        "--checkpoint", nargs="+", help="one per agent; default: outputs/<name>/best.safetensors"
    )
    parser.add_argument("--seed", type=int, default=0, help="initial state, shared by all agents")
    parser.add_argument("--device")
    parser.add_argument("--duration", type=float, default=10.0, help="seconds")
    parser.add_argument("--output-dir", default="outputs/videos")
    args = parser.parse_args()

    configs = [load_config(path) for path in (CONFIGS if args.compare else [args.config])]
    checkpoints = args.checkpoint or [f"outputs/{c['name']}/best.safetensors" for c in configs]
    if len(checkpoints) != len(configs):
        parser.error(f"expected {len(configs)} checkpoint(s)")

    panels = []
    for config, checkpoint in zip(configs, checkpoints, strict=True):
        if not Path(checkpoint).exists():
            parser.error(f"{checkpoint} not found; train first or pass --checkpoint")
        agent = Agent(config, args.device or config["device"])
        agent.load_weights(checkpoint)
        states, _, terminated = run_episode(agent.policy, args.seed, horizon_steps(args.duration))
        panels.append((config["name"], states))
        outcome = "fell or left the track" if terminated else "survived"
        print(
            f"{config['name']}: seed {args.seed}, checkpoint {checkpoint},"
            f" {outcome} after {(len(states) - 1) * TIME_STEP:.2f} s"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"cartpole-{'comparison' if args.compare else configs[0]['name']}.mp4"
    write_video(path, panels, args.duration)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
