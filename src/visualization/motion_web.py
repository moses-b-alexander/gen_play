"""Export the native Matplotlib comparison field and recorded motion to HTML."""

from base64 import b64encode
from html import escape
from io import BytesIO
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common.constants import fps, team_players
from data.constants import motion_steps
from visualization.motion import player_labels
from visualization.plots import COMPARE_BOTTOM, MARKER_AREA, SNAP_COLOR, TEAM_COLORS, plot_init


def field_artwork():
    """Return the native panel SVG and the coordinate transform used by its overlays."""
    ax, other = plot_init(split=True)
    figure = ax.figure
    try:
        figure.subplots_adjust(bottom=COMPARE_BOTTOM)
        other.remove()
        bounds = ax.get_position().transformed(figure.transFigure)
        inches = bounds.transformed(figure.dpi_scale_trans.inverted())
        buffer = BytesIO()
        figure.savefig(buffer, format="svg", bbox_inches=inches, metadata={"Date": None})
        svg = buffer.getvalue()
        return dict(image=b64encode(svg).decode("ascii"), x=list(ax.get_xlim()), y=list(ax.get_ylim()),
                    w=inches.width * 72, h=inches.height * 72,
                    linewidth=plt.rcParams["lines.linewidth"],
                    radius=(MARKER_AREA ** .5 + plt.rcParams["lines.linewidth"]) / 2)
    finally:
        plt.close(figure)


def pack_paths(paths):
    """Encode absolute field yards as little-endian signed hundredths."""
    hundredths = np.rint(paths * 100)
    if not np.isfinite(hundredths).all() or np.abs(hundredths).max() > 32767:
        raise ValueError("Expected finite field coordinates within 327 yards")
    return b64encode(hundredths.astype("<i2").tobytes()).decode("ascii")


def export_motion_html(out, truth, arms, origins, ids, roles=None, games=None, initial=0):
    """Write a standalone viewer; paths are absolute after adding the centered snap origin."""
    plays = []
    for i, (uid, origin) in enumerate(zip(ids, origins, strict=True)):
        game = str(games[i]) if games is not None else ""
        game_label = (f"{game[:4]}-{game[4:6]}-{game[6:8]}" if len(game) >= 8 and game[:8].isdigit()
                      else game.replace("_", " "))
        plays.append(dict(label=" · ".join(filter(None, (f"Play {i + 1}", game_label, str(uid)[:8]))),
                          players=player_labels(None if roles is None else roles[i]),
                          snap=float(origin[0]), truth=pack_paths(truth[i] + origin),
                          draws=[pack_paths(paths[i] + origin) for paths in arms.values()]))
    write_motion_html(out, plays, [paths.shape[1] for paths in arms.values()], list(arms),
                      steps=truth.shape[1] - 1, initial=initial)


def write_motion_html(out, plays, counts, arms, steps=motion_steps, initial=0, *,
                      adapter=None, panels=("Real", "Generated")):
    """Write a viewer for inline trajectories or lazily loaded per-play JSON."""
    payload = dict(field=field_artwork(), arms=arms, counts=counts, plays=plays,
                   fps=fps, steps=steps, team=team_players, initial=initial,
                   colors=TEAM_COLORS, snapColor=SNAP_COLOR, panels=panels)
    template = Path(__file__).with_name("motion_viewer.html").read_text(encoding="utf-8")
    safe_json = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    script = f'<script src="{escape(adapter, quote=True)}"></script>' if adapter else ""
    page = template.replace("@@MOTION_ADAPTER@@", script).replace("@@MOTION_DATA@@", safe_json)
    Path(out).write_text(page, encoding="utf-8")
