"""Check that desktop and exported playback use native centered field coordinates."""

from base64 import b64decode
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai.constants import action_dim
from common.constants import all_players, team_players
from data.constants import motion_frames, motion_rows, motion_steps
from visualization.motion import plot_motion
from visualization.motion_web import field_artwork, pack_paths
from visualization.plots import MARKER_AREA, TEAM_COLORS, plot_play_2


def test_playback_selects_draw_and_tracks_same_player_in_both_panels():
    origin = np.array([43., -3.4])
    truth = np.zeros((motion_frames, all_players, action_dim))
    truth[-1, 0] = [8., -1.]
    draws = np.stack((truth, truth.copy()))
    draws[1, -1, 0] = [11., 2.]
    figure, (step, draw, player, _) = plot_motion(truth, draws, origin)
    try:
        real, generated = figure.axes[:2]
        np.testing.assert_allclose(real.collections[0].get_offsets()[0], origin)
        step.set_val(motion_steps)
        draw.set_val(2)
        player.set_val(1)
        for ax, path in ((real, truth), (generated, draws[1])):
            scatter = ax.collections[0]
            np.testing.assert_allclose(scatter.get_offsets()[0], path[-1, 0] + origin)
            np.testing.assert_allclose(ax.lines[-all_players].get_xydata(), path[:, 0] + origin)
            np.testing.assert_allclose(scatter.get_alpha()[:2], [1., .28])
            assert scatter.get_sizes()[0] == MARKER_AREA
            assert ax.get_ylim()[0] > ax.get_ylim()[1]
        field = field_artwork()
        assert tuple(field["x"]) == real.get_xlim()
        assert tuple(field["y"]) == real.get_ylim()
        np.testing.assert_allclose(field["w"] / field["h"], real.bbox.width / real.bbox.height)
        assert b"#4a7c41" in b64decode(field["image"])
        np.testing.assert_allclose(real.collections[0].get_facecolors()[[0, team_players], :3],
                                   [matplotlib.colors.to_rgb(color) for color in TEAM_COLORS])
    finally:
        plt.close(figure)


def test_packing_retains_negative_centered_y_in_hundredths():
    points = np.array([[43.012, -3.402]])
    np.testing.assert_array_equal(np.frombuffer(b64decode(pack_paths(points)), dtype="<i2"), [4301, -340])


def test_legacy_slider_trails_exclude_padding_and_shrink_when_scrubbing_back():
    x = np.arange(motion_rows, dtype=float)[:, None] + np.arange(all_players)
    y = 2 - x / 10
    x[[0, -1]] = -500
    y[[0, -1]] = -500
    real = (x[:, :team_players], x[:, team_players:]), (y[:, :team_players], y[:, team_players:]), (34., 0.)
    gen = (x[:, :team_players] + 5, x[:, team_players:] + 5), real[1], real[2]
    axes, slider = plot_play_2((), real, gen, max_t=motion_rows)
    try:
        assert (slider.valmin, slider.valmax) == (1, motion_frames)
        for selected, frame in ((0, 1), (motion_rows - 1, motion_frames), (4, 4)):
            slider.set_val(selected)
            for ax, delta in zip(axes, (0, 5)):
                for player, trail in enumerate(ax.lines[-all_players:]):
                    assert trail.get_color() == TEAM_COLORS[player // team_players]
                    np.testing.assert_array_equal(trail.get_xdata(), x[1:frame + 1, player] + delta)
                    np.testing.assert_array_equal(trail.get_ydata(), y[1:frame + 1, player])
                np.testing.assert_array_equal(ax.collections[0].get_offsets()[:, 0], x[frame, :team_players] + delta)
    finally:
        plt.close(axes[0].figure)
