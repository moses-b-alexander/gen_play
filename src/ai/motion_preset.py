"""Compact two-lag-per-stream GFlowNet configuration used for the experiments."""
def parameters():
    from ai.hyperparameters import get_encoder_hyperparameters, get_decoder_hyperparameters
    from data.constants import max_deltas
    import run_config as rc
    cfg = rc.DEFAULTS | dict(dim_player="24", dim_play="24", final_dim="24", num_heads="4",
                            expansion="1", dt="0.1", pow_iters="1", diff_eq_dim_middle="16")
    for side in ("off","def"):
        cfg[f"lags_{side}_tm"] = "0.1667,0.3334"
        cfg[f"lags_{side}_op"] = "0.3334,0.6667"
    kw = rc.build_run_config(cfg)
    shape = dict(player_count=11, trajectory_length=63)
    return dict(**shape, dim_start=48, dim_hidden=24, dim_end=2, pow_iters=1,
                encoder_hps=get_encoder_hyperparameters(**kw["encoder_kwargs"]) | shape,
                decoder_hps=get_decoder_hyperparameters(**kw["decoder_kwargs"]) | shape | {"max_deltas":max_deltas},
                diff_eq_hps=kw["diff_eq_kwargs"], total_steps=47, **kw["output_kwargs"])
