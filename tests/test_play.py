import numpy as np
import pygame
import pytest

import renderer
from environment import Environment


@pytest.fixture
def run(monkeypatch):
    """Play with keys pressed after given frames. Returns each frame's drawn panels."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    def run(keys, **kwargs):
        frames, current = [], []
        draw = renderer.draw_panel

        def spy(surface, state, title, elapsed, **options):
            current.append((title, state, elapsed, options["ending"]))
            draw(surface, state, title, elapsed, **options)

        class Clock:
            def tick(self, fps):
                assert fps * renderer.STEPS_PER_FRAME * renderer.TIME_STEP == 1  # Real time
                frames.append(list(current))
                current.clear()
                if len(frames) in keys:
                    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=keys[len(frames)]))

        monkeypatch.setattr(renderer, "draw_panel", spy)
        monkeypatch.setattr(pygame.time, "Clock", Clock)
        renderer.play([("left", lambda s: -1), ("right", lambda s: 1)], **kwargs)
        return frames

    return run


def test_panels_share_each_start_and_restart_uses_the_next_seed(run):
    frames = run({3: pygame.K_r, 5: pygame.K_q}, seed=7)
    for frame, seed in ((0, 7), (3, 8)):
        for (_, state, elapsed, _), direction in zip(frames[frame], (-1, 1), strict=True):
            env = Environment()
            env.reset(seed)
            env.step(direction)
            np.testing.assert_array_equal(state, env.step(direction)[0])
            assert elapsed == pytest.approx(0.02)


def test_pause_freezes_and_resumes(run):
    frames = run({2: pygame.K_p, 5: pygame.K_p, 6: pygame.K_q})
    assert [round(frame[0][2], 2) for frame in frames] == [0.02, 0.04, 0.04, 0.04, 0.04, 0.06]


def test_episode_stops_at_the_time_limit(run):
    frames = run({5: pygame.K_q}, max_steps=6)
    assert [frame[0][3] for frame in frames] == ["", "", "Finished", "Finished", "Finished"]
    assert frames[-1][0][2] == pytest.approx(0.06)
