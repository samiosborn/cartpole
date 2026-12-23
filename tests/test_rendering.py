import imageio_ffmpeg
import numpy as np
import pygame

from record import FPS, Panel, clip_length, record, render_frame, state_at

UPRIGHT = np.zeros((101, 4))
PANEL = Panel("2-state agent", "", UPRIGHT, "")
SIZE = (320, 180)


def test_rendering_needs_no_display_and_reflects_the_state():
    leaning = UPRIGHT + [0.5, 0, 0.3, 0]
    frame = render_frame([PANEL], 0.5, SIZE)
    assert frame.shape == (180, 320, 3)
    assert frame.std() > 0
    assert not np.array_equal(frame, render_frame([PANEL._replace(states=leaning)], 0.5, SIZE))
    assert not pygame.display.get_init()


def test_playback_is_real_time_and_holds_the_last_state():
    states = np.linspace([0, 0, 0, 0], [1, 1, 1, 1], 101)  # One simulated second
    np.testing.assert_allclose(state_at(states, 0.255), 0.255)
    np.testing.assert_allclose(state_at(states, 5.0), 1.0)


def test_clip_ends_shortly_after_every_episode_has_failed():
    failed = PANEL._replace(ending="Pole fell")
    assert clip_length([failed], 10) == 3.0  # One second of motion, then a hold
    assert clip_length([failed, PANEL], 10) == 10


def test_all_formats_have_the_requested_size_rate_and_length(tmp_path):
    paths = record(tmp_path / "clip", [PANEL, PANEL], 1.0, SIZE)
    assert [path.name for path in paths] == ["clip.mp4", "clip-web.mp4", "clip.webm"]
    for path in paths:
        metadata = next(imageio_ffmpeg.read_frames(str(path)))
        assert metadata["size"] == SIZE
        assert metadata["fps"] == FPS
        assert abs(metadata["duration"] - 1.0) < 0.05
