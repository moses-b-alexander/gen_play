"""Compact two-lag-per-stream GFlowNet configuration used for the experiments."""
def parameters():
    from ai.constants import action_dim, state_dim
    from ai.hyperparameters import get_encoder_hyperparameters, get_decoder_hyperparameters
    from common.constants import fps, team_players
    from data.constants import max_deltas, motion_rows
    import run_config as rc
    cfg = rc.DEFAULTS | dict(dim_player="24", dim_play="24", final_dim="24", num_heads="4",
                            expansion="1", dt="0.1", pow_iters="1", diff_eq_dim_middle="16")
    # The encoder needs a positive lag below half the trajectory length in each stream.
    max_lag = motion_rows // 2 - 1
    for side in ("off","def"):
        for stream, lags in (("tm", (5, 10)), ("op", (10, 20))):
            cfg[f"lags_{side}_{stream}"] = ",".join(str(min(lag, max_lag) / fps) for lag in lags)
    kw = rc.build_run_config(cfg)
    shape = dict(player_count=team_players, trajectory_length=motion_rows)
    return dict(**shape, dim_start=state_dim, dim_hidden=24, dim_end=action_dim, pow_iters=1,
                encoder_hps=get_encoder_hyperparameters(**kw["encoder_kwargs"]) | shape,
                decoder_hps=get_decoder_hyperparameters(**kw["decoder_kwargs"]) | shape | {"max_deltas":max_deltas},
                diff_eq_hps=kw["diff_eq_kwargs"], total_steps=47, **kw["output_kwargs"])
