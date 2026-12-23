import imageio_ffmpeg
import numpy as np
import pygame

from record import FPS, render_frame, state_at, write_video

UPRIGHT = np.zeros((101, 4))
SIZE = (320, 180)


def test_rendering_needs_no_display_and_reflects_the_state():
    leaning = UPRIGHT + [0.5, 0, 0.3, 0]
    frame = render_frame([("2-state", UPRIGHT)], 0.5, SIZE)
    assert frame.shape == (180, 320, 3)
    assert frame.std() > 0
    assert not np.array_equal(frame, render_frame([("2-state", leaning)], 0.5, SIZE))
    assert not pygame.display.get_init()


def test_playback_is_real_time_and_holds_the_last_state():
    states = np.linspace([0, 0, 0, 0], [1, 1, 1, 1], 101)  # One simulated second
    np.testing.assert_allclose(state_at(states, 0.255), 0.255)
    np.testing.assert_allclose(state_at(states, 5.0), 1.0)


def test_video_has_the_requested_size_rate_and_length(tmp_path):
    path = tmp_path / "clip.mp4"
    write_video(path, [("2-state", UPRIGHT), ("4-state", UPRIGHT)], 1.0, SIZE)
    metadata = next(imageio_ffmpeg.read_frames(str(path)))
    assert metadata["size"] == SIZE
    assert metadata["fps"] == FPS
    assert abs(metadata["duration"] - 1.0) < 0.05
