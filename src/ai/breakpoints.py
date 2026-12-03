"""Position diversity and energy at evenly spaced interior steps of a rollout."""
import numpy as np


def interior_steps(horizon, count):
    if not isinstance(count, (int, np.integer)) or not 1 <= count < horizon:
        raise ValueError(f"breakpoints must be an integer between 1 and {horizon - 1}")
    return np.rint(np.linspace(0, horizon, count + 2)[1:-1]).astype(int)


def breakpoint_scores(paths, truth, observed=None, count=3, *, include_self=False):
    """Score matching players within a snap, then give each eligible play equal weight."""
    paths, truth = np.asarray(paths), np.asarray(truth)
    if paths.ndim != 5 or paths.shape[1] == 0 or paths.shape[:1] + paths.shape[2:] != truth.shape:
        raise ValueError("Expected paths [play, draw, frame, player, xy] and matching truth")
    if observed is None:
        observed = np.ones(truth.shape[:-1], dtype=bool)
    else:
        observed = np.asarray(observed, dtype=bool)
    if observed.shape != truth.shape[:-1]:
        raise ValueError("Observation mask must match the play, frame and player axes")
    steps = interior_steps(truth.shape[1] - 1, count)
    draws = paths.shape[1]
    a, b = np.triu_indices(draws, k=1)
    factor = (draws - 1) / draws if include_self else 1.
    per_frame, per_play = [], [[] for _ in paths]

    def distance(delta):
        return np.sqrt(np.square(delta).sum(axis=-1).mean(axis=-1)).mean()

    for step in steps:
        rows = []
        for i in range(len(paths)):
            valid = observed[i, step]
            if not valid.any():
                continue
            positions = paths[i, :, step][:, valid].astype(float)
            error = distance(positions - truth[i, step, valid])
            spread = distance(positions[a] - positions[b]) if draws > 1 else 0.
            row = [error - .5 * factor * spread, spread]
            rows.append(row)
            per_play[i].append(row)
        avg = np.mean(rows, axis=0).tolist() if rows else [None, None]
        per_frame.append(dict(step=int(step), energy=avg[0], spread=avg[1], plays=len(rows)))
    means = [np.mean(rows, axis=0) for rows in per_play if rows]
    energy, spread = np.mean(means, axis=0).tolist() if means else [None, None]
    return dict(count=count, per_frame=per_frame, energy=energy, spread=spread, plays=len(means),
                energy_pairs="all" if include_self else "distinct", units="yards")
