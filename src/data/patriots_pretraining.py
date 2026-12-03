"""Prepare separate 2017/2019 Patriots-game tracking windows for learning a role reward."""
import argparse
import json
from pathlib import Path

import numpy as np

from data.constants import native_role_names
from data.season_windows import build


SEASONS = (2017, 2019)
MANIFEST = Path(__file__).resolve().parents[2] / "research" / "patriots-irl-splits.json"


def prepare(data, out, manifest=MANIFEST):
    build(data, manifest, out, seasons=SEASONS, write_training=False)
    rows = json.loads((out / "records.json").read_text())
    with np.load(out / "starts.npz") as starts, np.load(out / "references.npz") as reference:
        if starts["ids"].tolist() != [row["id"] for row in rows] or not np.array_equal(starts["ids"], reference["ids"]):
            raise ValueError("Inconsistent play order between starts, references and manifest")
        roles = starts["roles"]
        observed = reference["observed"]
    summary = {}
    for fold in ("train", "val", "test"):
        selected = np.array([row["split"] == fold for row in rows])
        games = sorted({row["game"] for i, row in enumerate(rows) if selected[i]})
        slots, flags = roles[selected], observed[selected]
        counts = {}
        for name in native_role_names:
            players = slots == name
            counts[name] = {
                "plays": int(players.any(axis=1).sum()),
                "player_tracks": int(players.sum()),
                "observed_player_frames": int((flags & players[:, None, :]).sum()),
                "possible_player_frames": int(players.sum() * flags.shape[1]),
            }
        summary[fold] = {
            "plays": int(selected.sum()), "games": games,
            "steps": flags.shape[1] - 1,
            "missing_snap_positions": int((~flags[:, 0]).sum()),
            "missing_final_positions": int((~flags[:, -1]).sum()),
            "roles": counts,
        }
    (out / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory containing games.json, plays and tracking")
    parser.add_argument("out", type=Path, help="Private directory for rebuilt tracking windows")
    args = parser.parse_args()
    prepare(args.data, args.out)
