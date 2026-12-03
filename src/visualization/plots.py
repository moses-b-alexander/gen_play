
from matplotlib.axes import Axes
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np

from common.constants import screen_mode
from data.constants import (
    x_field_max, x_field_min, x_endzone_max, x_endzone_min,
    y_bnd, y_hash
)
from visualization.constants import clr, fig_x, fig_y


TEAM_COLORS = ("#0000FF", "#FFA500")
SNAP_COLOR = "#020402"
MARKER_AREA = 30
COMPARE_BOTTOM = 0.14


def plot_field(ax: Axes) -> Axes:
    x_extent = [
        x_endzone_min, x_endzone_min, x_endzone_min, x_endzone_max,
        x_endzone_max, x_endzone_max, x_endzone_max, x_endzone_min,
    ]
    y_extent = [
        -np.abs(y_bnd), +np.abs(y_bnd), -np.abs(y_bnd), -np.abs(y_bnd),
        +np.abs(y_bnd), +np.abs(y_bnd), +np.abs(y_bnd), +np.abs(y_bnd),
    ]

    ax.plot(x_extent, y_extent, color=clr, lw=1)
    ax.invert_yaxis()

    for b in [float(x_field_min), float(x_field_max)]:
        ax.plot(
            [b, b], [-np.abs(y_bnd), +np.abs(y_bnd)],
            color=clr, lw=2, zorder=1,
        )

    canvas = patches.Rectangle(
        (0, -np.abs(y_bnd)), x_field_max, 2 * np.abs(y_bnd),
        linewidth=0.1, edgecolor=clr, facecolor="#4a7c41", zorder=0,
    )
    ax.add_patch(canvas)

    for line in range(x_field_min, x_field_max, 10):
        ax.plot(
            [line, line], [-np.abs(y_bnd), +np.abs(y_bnd)],
            ls="-", color=clr, zorder=1, alpha=0.5,
        )

    ax.plot(
        [x_field_min, x_field_max],
        [-np.abs(y_bnd * 0.75), -np.abs(y_bnd * 0.75)],
        ls="-.", color=clr, zorder=1, alpha=0.5,
    )
    ax.plot(
        [x_field_min, x_field_max],
        [+np.abs(y_bnd * 0.75), +np.abs(y_bnd * 0.75)],
        ls="-.", color=clr, zorder=1, alpha=0.5,
    )

    for dash_line in range(5, x_field_max, 5):
        ax.plot(
            [dash_line, dash_line], [-np.abs(y_bnd), +np.abs(y_bnd)],
            ls="--", color=clr, lw=1.0, alpha=0.5, zorder=1,
        )

    for x in np.linspace(x_field_min + 1, x_field_max - 1, 98):
        ax.plot(
            [x, x], [-np.abs(y_bnd), -np.abs(y_bnd) + 0.5],
            color=clr, lw=1.0, alpha=0.5, zorder=1,
        )
        ax.plot(
            [x, x], [+np.abs(y_bnd), +np.abs(y_bnd) - 0.5],
            color=clr, lw=1.0, alpha=0.5, zorder=1,
        )
        ax.plot(
            [x, x], [+np.abs(y_hash), +np.abs(y_hash) - 0.5],
            color=clr, lw=1.0, alpha=0.5, zorder=1,
        )
        ax.plot(
            [x, x], [-np.abs(y_hash), -np.abs(y_hash) + 0.5],
            color=clr, lw=1.0, alpha=0.5, zorder=1,
        )

    coords = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    values = ["10", "20", "30", "40", "50", "60", "70", "80", "90"]
    for x, v in zip(coords, values):
        ax.annotate(
            v, (x, +np.abs(y_bnd) + 1.5),
            ha="center", va="center", color=clr,
        )
        ax.annotate(
            v, (x, -np.abs(y_bnd) - 1.5),
            ha="center", va="center", color=clr,
        )

    x_lim = x_endzone_min - 5, x_endzone_max + 5
    y_lim = +y_bnd + 10, -y_bnd - 10

    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)

    ax.axis("off")

    return ax

def plot_init(split: bool=False) -> tuple[Axes, Axes] | Axes:
    if split:
        fig, (ax_t, ax_b) = plt.subplots(
            nrows=2, ncols=1,
            figsize=(fig_x, fig_y * 2),
            sharex=True, sharey=True,
            gridspec_kw={"hspace": (0.06 + 1e-12)}
        )
        if screen_mode.lower() == "dark":
            ax_t.set_facecolor("#222222")
            ax_b.set_facecolor("#222222")
        plot_field(ax_t)
        plot_field(ax_b)
        return (ax_t, ax_b)
    else:
        fig, ax = plt.subplots(figsize=(fig_x, fig_y))
        if screen_mode.lower() == "dark":  ax.set_facecolor("#222222")
        plot_field(ax)
        return ax

def _play_artists(ax, tups, snap_color):
    xs_by_team, ys_by_team, (snap_x, _) = tups
    ax.axvline(x=snap_x, color=snap_color, linestyle="--", zorder=8)
    teams = []
    for xs, ys, color in zip(xs_by_team, ys_by_team, TEAM_COLORS):
        xs, ys = np.asarray(xs), np.asarray(ys)
        trails = ax.plot(xs[1:2], ys[1:2], color=color, lw=1, zorder=8.5)
        dots = ax.scatter(xs[1], ys[1], s=MARKER_AREA, c=color, zorder=9)
        teams.append((xs, ys, trails, dots))

    def update(frame):
        for xs, ys, trails, dots in teams:
            dots.set_offsets(np.c_[xs[frame], ys[frame]])
            for index, trail in enumerate(trails):
                trail.set_data(xs[1:frame + 1, index], ys[1:frame + 1, index])

    return update


def plot_play_1(
    ax: Axes | None,
    tups: tuple[tuple],
    max_t: int, inc: int=1, real: bool=True
) -> tuple[Axes, Slider]:
    if ax is None:  ax = plot_init(split=False)

    fig = ax.figure
    if real:  fig.suptitle("real")
    else:  fig.suptitle("generated")
    plt.subplots_adjust(bottom=0.1)

    update_play = _play_artists(ax, tups, "#008000")

    def update(i):
        update_play(max(1, min(int(i), max_t - 2)))
        fig.canvas.draw_idle()

    s_ax = fig.add_axes([0.155, 0.050, 0.720, 0.050]) # good enough
    inc_r = inc if inc >= 1 and inc <= max_t - 3 else 1
    slider = Slider(
        ax=s_ax, label="FRAME",
        valmin=1, valmax=max_t-2,
        valinit=1, valstep=inc_r
    )
    slider.on_changed(update)

    return (ax, slider)

def plot_play_2(
    axs: tuple[Axes | None, Axes | None] | None,
    tups_r: tuple[tuple], tups_g: tuple[tuple],
    max_t: int, inc: int=1,
) -> tuple[tuple[Axes], Slider]:
    if axs is None or len(axs) == 0 or axs[0] is None or axs[1] is None:
        axs = plot_init(split=True)

    fig = axs[0].figure
    axs[0].set_title("REAL", fontstyle="italic", loc="left")
    axs[1].set_title("GENERATED", fontstyle="italic", loc="right")
    fig.subplots_adjust(bottom=COMPARE_BOTTOM)

    update_real = _play_artists(axs[0], tups_r, SNAP_COLOR)
    update_generated = _play_artists(axs[1], tups_g, SNAP_COLOR)

    def update(i):
        frame = max(1, min(int(i), max_t - 2))
        update_real(frame)
        update_generated(frame)
        fig.canvas.draw_idle()

    s_ax = fig.add_axes([0.155, 0.050, 0.720, 0.050]) # good enough
    inc_r = inc if inc >= 1 and inc <= max_t - 3 else 1
    slider = Slider(
        ax=s_ax, label="FRAME",
        valmin=1, valmax=max_t-2,
        valinit=1, valstep=inc_r
    )
    slider.on_changed(update)

    return (axs, slider)
