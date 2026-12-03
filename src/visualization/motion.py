"""Playback of an observed snap and sampled continuations on the native field."""

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import numpy as np

from common.constants import all_players, fps, team_players
from ai.role_reward import COHORT_ROLES
from visualization.plots import COMPARE_BOTTOM, MARKER_AREA, SNAP_COLOR, TEAM_COLORS, plot_init


ROLE_NAMES = tuple("Unknown" if role == "NA" else role for role in COHORT_ROLES)


def player_labels(roles=None):
    counts = {}
    labels = ["All players"]
    for index in range(all_players):
        side = "Defense" if index < team_players else "Offense"
        role = ROLE_NAMES[int(roles[index])] if roles is not None else "player"
        key = side, role
        counts[key] = counts.get(key, 0) + 1
        labels.append(f"{side} {role} {counts[key]}")
    return labels


def plot_motion(truth, draws, origin, roles=None):
    """Return the figure and its controls. Coordinates are in snap-relative yards."""
    axes = plot_init(split=True)
    figure = axes[0].figure
    figure.subplots_adjust(bottom=COMPARE_BOTTOM)
    players = player_labels(roles)
    truth = truth + origin
    draws = draws + origin
    last = len(truth) - 1
    colors = np.repeat(TEAM_COLORS, team_players)
    artists = []
    for ax, label, loc in zip(axes, ("REAL", "GENERATED"), ("left", "right")):
        ax.set_title(label, fontstyle="italic", loc=loc)
        ax.axvline(origin[0], color=SNAP_COLOR, linestyle="--", zorder=8)
        trails = [ax.plot([], [], color=color, lw=1, zorder=8.5)[0] for color in colors]
        dots = ax.scatter(truth[0, :, 0], truth[0, :, 1], s=MARKER_AREA, c=colors, zorder=9)
        artists.append((trails, dots))

    step = Slider(figure.add_axes([.19, .075, .55, .025]), "STEP", 0, last, valinit=0, valstep=1)
    draw = None
    if len(draws) > 1:
        draw = Slider(figure.add_axes([.19, .035, .19, .025]), "SAMPLE", 1, len(draws), valinit=1, valstep=1)
        draw.valtext.set_text("1")
    player = Slider(figure.add_axes([.52, .035, .19, .025]), "PLAYER", 0, all_players, valinit=0, valstep=1)
    play = Button(figure.add_axes([.89, .071, .08, .035]), "Play")
    timer = figure.canvas.new_timer(interval=round(1000 / fps))
    playing = False

    def update(_=None):
        index = int(step.val)
        sample_index = int(draw.val) - 1 if draw is not None else 0
        focus = int(player.val) - 1
        step.valtext.set_text(f"{index}/{last} · {index / fps:.2f} s")
        player.valtext.set_text(players[focus + 1])
        if draw is not None:
            draw.valtext.set_text(str(sample_index + 1))
        for path, (trails, dots) in zip((truth, draws[sample_index]), artists):
            dots.set_offsets(path[index])
            dots.set_alpha([1 if focus in (-1, i) else .28 for i in range(all_players)])
            for i, trail in enumerate(trails):
                trail.set_data(path[:index + 1, i].T)
                trail.set_alpha(1 if focus in (-1, i) else .23)
                trail.set_linewidth(1.7 if focus == i else 1)
        figure.canvas.draw_idle()

    def pause():
        nonlocal playing
        playing = False
        timer.stop()
        play.label.set_text("Play")
        figure.canvas.draw_idle()

    def advance():
        step.set_val(min(int(step.val) + 1, last))
        if step.val >= last:
            pause()

    def toggle(_):
        nonlocal playing
        if playing:
            pause()
            return
        if step.val >= last:
            step.set_val(0)
        playing = True
        play.label.set_text("Pause")
        timer.start()
        figure.canvas.draw_idle()

    def pause_on_scrub(event):
        if playing and event.inaxes is step.ax:
            pause()

    for slider in (step, player) if draw is None else (step, player, draw):
        slider.on_changed(update)
    play.on_clicked(toggle)
    timer.add_callback(advance)
    figure.canvas.mpl_connect("button_press_event", pause_on_scrub)
    figure.canvas.mpl_connect("close_event", lambda _: timer.stop())
    update()
    return figure, (step, draw, player, play)
