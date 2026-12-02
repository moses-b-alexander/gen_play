# Football GFlowNet at two seconds

This is a research revision of the original model at `11693016fd6c3fc850b9fe353de8e4de912093cb`. From one observed post-snap frame, the forward policy samples 60 consecutive movements for each of the 22 players. Every new frame uses the positions and velocities produced by the last draw. The original project author designed the lagged player encoder, bounded attention, global conditioning, latent SDE and football GFlowNet. Codex implemented the experimental repairs, training changes and evaluation.

## Run a trained play

In the local research bundle, use the existing project Python environment and run the following command from this directory. The slider shows the recorded play above one sampled play. Vary `--seed` for another draw and `--play` to select a different starting formation.

```powershell
python src/pipeline.py --motion-preview research/gfn_60.pt --starts research/starts_2018.npz --play 0 --seed 31
```

The same arguments work with `src/main.py` and its Run button. For headless playback, add `--save-sample play.npz`. The presentation sliders in the accompanying evaluation include four original draws per starting formation with player trails.

## Fit the model

```powershell
python src/pipeline.py --motion-fit research/training_pool.parquet --objective physical-window --reward yardage --epochs 1 --batch 4
```

This runs the existing `train_bagged_model` and `train_model` entry points. The parquet is the 191-play 2018 training pool. The native split reserves two plays for validation. Research fitting accepts complete 63-row native windows per play (source, 61 physical observations, sink), and learns the motion scale and formation features from its training split. It saves both trained policies and the fit configuration under `output`. CPU is the default. Pass `--device cuda` to train on a local GPU. The published experimental checkpoint used 48 updates of a planned three-epoch noise schedule. The ordinary entry point uses its own loader order, training schedule and validation rule, so a fresh fit is a replication with a different training run.

Choose `--reward role` to replace recorded yardage with a positive training-calibrated role reward. It measures OL–DL spacing and opponent continuity, receiver–DB spacing, and role-group movement. Choose `--objective native` to use the original balance boundary plus next-action supervision. The physical-window configuration applies balance only to real physical transitions and also penalizes motion errors that accumulate across ten frames.

## What changed

1. **Attention.** Queries and values now interact within one play and frame. The original bounded cosine kernel, learned temperatures and projections are present. A residual connection carries each player's own input through attention while the delayed observations are still empty. The global gate computes its temperature separately for each player and frame.
2. **Motion.** The original decoder predicts a bounded correction to incoming velocity and a Gaussian noise scale. The action moves the player once, then updates the position, velocity and acceleration used for the next prediction. The two lag sequences (teammates at 5 and 10 frames, opponents at 10 and 20) run through the original GRU. The latent SDE remains in the live path.
3. **Training.** Forward and backward policies are both trained. The selected configuration combines trajectory balance with prediction of the recorded **outgoing** movement and the accumulated error over ten consecutive predictions. The latter two terms are supervised. The terminal reward is still recorded yardage in the selected checkpoint.

Run `python -m pytest -q tests/test_motion.py` in the bundle for the attention and playback regressions. Source-only checkouts can use the bundle's `research` directory for the tracked starts, training pool and fitted checkpoint.

Tracking data come from the [Hudl / StatsBomb American Football Open Data repository](https://github.com/hudl/amf-open-data).
