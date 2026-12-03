# Football GFlowNet at two seconds

**[How the two football GFlowNets work](research/final/how-the-models-work.md)** follows a receiver through the original architecture, revised action head and training losses. The [role-pretraining appendix](research/final/how-the-models-work.md#appendix-how-role-pretraining-builds-a-reward) follows one snap from four alternative continuations to a frozen terminal reward.

This is a research revision of the original model at `11693016fd6c3fc850b9fe353de8e4de912093cb`. The forward policy samples 60 consecutive movements for each of the 22 players. Every new frame uses the positions and velocities produced by the last draw. The original project author designed the lagged player encoder, bounded attention, global conditioning, latent SDE and football GFlowNet. Codex implemented the experimental repairs, training changes and evaluation.

## Current research checkpoints

The [yardage model](research/final/yardage.pt) and [role-reward model](research/final/role.pt) start at the last tracking instant available by the annotated snap. Both were fitted from scratch on the same 160 plays from ten 2018 Patriots games. The role coefficients were fitted separately on 2017 and 2019 Patriots games. The [review](research/final/leakage-review.md) documents the historical exposure of the 2018 test set, each correction and its verification. The [reproduction commands](research/final/role-pretraining.md) rebuild these inputs and fit both models. Earlier checkpoints and evaluations are preserved under the tag `old-model-artifacts-2026-12-03`. Their trajectory scores belong to those earlier models.

## Whole-game development split

The [data and training audit](research/season-audit.md) documents the 2018 dataset and missing-player checks. The new split contains 160 training plays from ten games, 28 validation plays from two games and 25 test plays from three games. The earlier local research bundle described below uses a different split. The native slider and standalone HTML export both support player trails.

The [paired reward experiment](research/paired-reward-results.md) compares two versions of the original GFlowNet. One learns from recorded yards gained. The other uses [40 learned coefficients covering eight positions](research/all-role-reward.md), fitted on similar 2017 and 2019 Patriots-game passes. Each reward got its own model-size, GRU-lag and training-loss search on the same 2018 games. The [experiment protocol](research/paired-reward-protocol.md) includes commands to rebuild the inputs, repeat the fits and open a side-by-side replay.

The [earlier tuning results](research/tuning-results.md) compare eight movement settings and seventeen hand-specified role rewards on the whole-game split. They include the two earlier fitted checkpoints and a validation replay on the original field.

## Run a trained play

The dashboard's **Data → Max Window** (`max_window` in the active configuration) sets how many steps a new research model generates after the snap. At 30 Hz the default of 60 gives two seconds. A window of 150 gives five seconds. For a window of *W* steps the data builder saves *W* + 1 physical frames including the snap, and training adds a source and sink for *W* + 3 rows. After changing the setting, rebuild the season inputs and fit a matching checkpoint in a fresh output directory. Playback of an existing checkpoint uses its saved window and matching starts. The published fits and scores below used 60.

In the local research bundle, use the existing project Python environment and run the following command from this directory. The viewer shows the recorded play above the selected GFlowNet sample. The step slider runs from the observed starting position through 60 movements. Select a player to highlight that player's trail in both panels. Vary `--seed` to change the draws, `--draws` to change the number of samples (four by default), and `--play` to select a different starting formation.

```powershell
python src/pipeline.py --motion-preview research/gfn_60.pt --starts research/starts_2018.npz --play 0 --seed 31
```

The same arguments work with `src/main.py` and its Run button. Add `--save-html play.html` for a standalone browser viewer on the same field. Add `--save-sample play.npz` to write one draw as an archive.

## Fit the model

```powershell
python src/pipeline.py --motion-fit research/training_pool.parquet --objective physical-window --reward yardage --epochs 1 --batch 4
```

This runs the existing `train_bagged_model` and `train_model` entry points. The parquet is the 191-play 2018 training pool. The native split reserves two plays for validation. This bundle uses 63 native rows per play (source, 61 physical observations, sink). Research fitting checks that the input matches the configured window and learns the motion scale and formation features from its training split. It saves both trained policies and the fit configuration under `output`. CPU is the default. Pass `--device cuda` to train on a local GPU. The published experimental checkpoint used 48 updates of a planned three-epoch noise schedule. The ordinary entry point uses its own loader order, training schedule and validation rule, so a fresh fit is a replication with a different training run.

Choose `--reward role` to replace recorded yardage with a positive training-calibrated role reward. It measures OL–DL spacing and opponent continuity, receiver–DB spacing, and role-group movement. Choose `--objective native` to use the original balance boundary plus next-action supervision. The physical-window configuration applies balance only to real physical transitions and also penalizes motion errors that accumulate across ten frames.

## What changed

1. **Attention.** Queries and values now interact within one play and frame. The original bounded cosine kernel, learned temperatures and projections are present. A residual connection carries each player's own input through attention while the delayed observations are still empty. The global gate computes its temperature separately for each player and frame.
2. **Motion.** The original decoder predicts a bounded correction to incoming velocity and a Gaussian noise scale. The action moves the player once, then updates the position, velocity and acceleration used for the next prediction. The two lag sequences (teammates at 5 and 10 frames, opponents at 10 and 20) run through the original GRU. The latent SDE remains in the live path.
3. **Training.** Forward and backward policies are both trained. The selected configuration combines trajectory balance with prediction of the recorded **outgoing** movement and the accumulated error over ten consecutive predictions. The latter two terms are supervised. The terminal reward is still recorded yardage in the selected checkpoint.

Run `python -m pytest -q tests/test_motion.py` in the bundle for the attention and playback regressions. Source-only checkouts can use the bundle's `research` directory for the tracked starts, training pool and fitted checkpoint.

Tracking data come from the [Hudl / StatsBomb American Football Open Data repository](https://github.com/hudl/amf-open-data).
