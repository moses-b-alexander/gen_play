"""Compact two-lag-per-stream GFlowNet configuration used for the experiments."""
def parameters(*, width=24, sde_width=16, heads=4, teammate_lags=(5, 10),
               opponent_lags=(10, 20), dropout=.1):
    from ai.constants import action_dim, state_dim
    from ai.hyperparameters import get_encoder_hyperparameters, get_decoder_hyperparameters
    from common.constants import fps, team_players
    from data.constants import max_deltas, motion_rows
    import run_config as rc
    if width < 1 or heads < 1 or width % heads or sde_width < 1 or not 0 <= dropout < 1:
        raise ValueError("Expected a positive width divisible by heads, positive SDE width, and dropout in [0, 1)")
    cfg = rc.DEFAULTS | dict(dim_player=str(width), dim_play=str(width), final_dim=str(width),
                            num_heads=str(heads), expansion="1", dt="0.1", pow_iters="1",
                            dropout=str(dropout), diff_eq_dim_middle=str(sde_width))
    # The encoder needs a positive lag below half the trajectory length in each stream.
    max_lag = motion_rows // 2 - 1
    for side in ("off","def"):
        for stream, lags in (("tm", teammate_lags), ("op", opponent_lags)):
            if not lags or any(not isinstance(lag, int) or lag < 1 for lag in lags):
                raise ValueError("Each lag stream needs positive frame offsets")
            cfg[f"lags_{side}_{stream}"] = ",".join(str(min(lag, max_lag) / fps) for lag in lags)
    kw = rc.build_run_config(cfg)
    shape = dict(player_count=team_players, trajectory_length=motion_rows)
    return dict(**shape, dim_start=state_dim, dim_hidden=width, dim_end=action_dim, pow_iters=1,
                encoder_hps=get_encoder_hyperparameters(**kw["encoder_kwargs"]) | shape,
                decoder_hps=get_decoder_hyperparameters(**kw["decoder_kwargs"]) | shape | {"max_deltas":max_deltas},
                diff_eq_hps=kw["diff_eq_kwargs"], total_steps=47, **kw["output_kwargs"])
