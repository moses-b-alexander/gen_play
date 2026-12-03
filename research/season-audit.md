# What the two-second football model can see

At generation time the model gets 22 players at the first tracked instant at or after the snap, their roles, incoming motion and pre-play context. Every subsequent position, velocity and acceleration comes from its own sampled action. The input archive and the recorded future are separate files. The sample exporter opens only the input archive. The native comparison slider reads that separate reference for its recorded panel.

## Cohort and split

The frozen list contains 213 charted pass plays from 15 New England games in the 2018 season. New England had possession on 108 plays and its opponent on 105. The raw pass outcome was positive on 136 plays, negative on 60, and missing on 17 charted sacks. Earlier curation used outcomes, game situation and recording quality. This is a conditional sample of pass plays with enough tracking to inspect two seconds.

| Use | Games | Plays | Player-frames with a missing position out of 61 × 22 per play |
|---|---:|---:|---:|
| Training | 10 | 160 | 109 of 214,720 |
| Reserved validation | 2 | 28 | 14 of 37,576 |
| Test | 3 | 25 | 12 of 33,550 |

The three test games were NYJ at NE, LAC at NE and NE at KC. No game crosses splits. The 22-play historical benchmark used a different split, and each of its 11 games also appeared in its training data. These games and this cohort have been used in earlier project experiments. Both initial comparison fits used a fixed one-epoch schedule, batch size four, seed 31, and exactly 40 updates. The tuning stage uses validation games for selection. Test targets are excluded from tuning.

## Audit by operation

| Operation | What we found and how the audited run handles it |
|---|---|
| Raw snap and player identity | The ball's snap location is fixed for a play. A play-wide forward fill of that known value is causal. The old slot builder could consult the first nonmissing value for each column over an entire player track. The audited fit freezes each side's lineup at the snap, sorts by visible x/y and uses player ID only to break ties. Coordinates are oriented in the offense's direction and centered on the same field used by the plot. |
| Missing player observations | The local cache producer interpolated short gaps with observations on both sides to repair malformed tracking. Changing just the next x in a missing-snap fixture changed snap x, velocity and acceleration while both records passed its motion checks. The released 2017–2019 comparison archives had complete snap positions on all 395 plays. Three training starts in the new 160-play split have a missing player position at the snap. The new input builder carries the last measured point forward within that player's play and records the missingness. |
| Completeness rule | In these 213 plays, 135 have at least one missing player position anywhere in the recording, 122 during post-snap tracking, and 78 in the snap-plus-60-frame window. Only one fails the historic full-play 11-on-11 row-presence check in isolation. A recorded row can lack x/y. These figures concern the frozen cohort and do not estimate how many plays the entire old pipeline rejected. |
| Derivatives and target construction | The legacy loader assumed chronological input when differencing. The release indexes timestamps on the 30 Hz grid before differencing. Incoming motion uses current and earlier frames. Targets use outgoing displacement. One-step likelihood and physical balance require visible endpoints. A ten-step loss window requires all ten valid transitions for that player. Motion scale also checks the preceding position when it lies within the window. At the first transition it uses the supplied, causally constructed incoming velocity. |
| Play context | The historical drive/play counters could count later qualifying plays because they were constructed after outcome filtering with remaining quarter time in ascending order. A 15:00 play had a larger count than a later 9:40 play in the same drive. The season fits neutralize those six counters. They take week from the play chart, including its shared playoff-week convention, and use known quarter, time remaining, down, distance, snap location, possession, timeouts and score. The old exact terminal length and file-based split flag carry no varying signal in this release. |
| Fitted statistics | Personnel clusters, feature scaling, motion scale, optional role-reward medians and spreads, and the GFlowNet reward partition use only the effective fitting plays. Sampling applies the fitted personnel transform from the checkpoint. The former ordinary preprocessing path could fit clusters over validation or test members and compute a reverse-ordered drive average. Mixed-cohort preprocessing now clears those features. The dormant expected-receiving-yardage regression requires an explicitly isolated training set. It is unused in the release. Its fitted values on the same training examples would be in-sample. |
| Rewards | Yardage is transformed into a positive terminal reward using sigmoid(yards gained / 10). Role geometry compares OL–DL and receiver–DB spacing, opponent continuity and group travel with the training distribution. Role summaries use the past-filled paths, including sparse gaps. Neither outcome, future coordinates nor reward is a field in the sampled state. |
| Forward and backward model | The backward policy may use later states during offline balance training. The forward policy uses lagged and current observations during training and its own generated history during playback. On a trained checkpoint, changing future frames of one example or positions in its batch peer produced zero change in its early Gaussian parameters. Changing the relevant inputs changed the outputs. The season experiment uses only the 60 physical transitions in the balance loss. |
| Evaluation and playback | The ordinary historical diagnostic in `pipeline.py` predicts each step from recorded states and averages draws. The season sampler runs all 60 steps closed loop. Offline error uses the observation mask for recorded positions. The local slider displays recorded and generated tracks on the project's original field. |

The active normalizers compute statistics per feature vector or on model weights. The optional batch-normalization mode mixes examples and frames when states are packed together, including at evaluation. These fits do not use it. The offline dataset passes reward separately. The unused random-state initializer has a device/signature mismatch and mishandles Boolean field kinds. It is unsuitable for generating football starts. The separate joint-model experiment fits its residual whitening and calibration on the bag's training trajectories and scores validation separately.

As a direct check of the tuning code, we replaced every future track in the 25 test plays with extreme synthetic coordinates and cleared their observation masks in a temporary copy. We rescored the reference checkpoint on the 28 validation plays with four draws and seed 8063. All 54 numeric outputs matched exactly, including both game breakdowns and the training-derived role scales and counts.

## Reproduce

From the repository root in the project's Python environment, prepare the raw files from [StatsBomb](https://github.com/hudl/amf-open-data). The manifest lists play IDs and game splits. The input directory below should contain `games.json`, `plays` and `tracking`.

```powershell
$env:PYTHONPATH = "src"
python -m data.season_windows amf_open_data research/season2018.json season_run
python src/pipeline.py --motion-fit season_run/train.parquet --validation-ratio 0 --epochs 1 --batch 4 --reward yardage --device cuda
python src/pipeline.py --motion-fit season_run/train.parquet --validation-ratio 0 --epochs 1 --batch 4 --reward role --device cuda
python src/tune_season.py season_run tuning_runs --device cuda
```

The tuning runner uses the fixed game manifest. It compares eight settings for learning rate, the weight of the ten-frame motion error, and the weight of trajectory balance. It then compares the original role reward and 16 named alternatives using the chosen setting. The selected fits and reference controls receive two additional training seeds. Outputs include the candidate specifications, checkpoints, validation scores and selection.

The ordinary fit command accepts `--role-profile`, `--lr`, `--window-weight` and `--balance-weight`. For example, `--reward role --role-profile line_and_release` puts more emphasis on early line engagement and late receiver separation. A role reward is a geometry proxy. The data do not identify each blocker's assignment or coverage call.

Tracking data come from [StatsBomb](https://github.com/hudl/amf-open-data).
