# Final training boundary and Patriots game audit

The 2017/2019 role reward and both 2018 policies were fitted from scratch after correcting the starting frame and the source of generated alternatives. The final coefficients have no learned dependency on a 2018 policy, play or validation choice. The downstream policy configurations were inherited from the earlier 2018 validation search. [Verified raw inputs, game list and hashes](verified-inputs.json) · [Reproduction commands](role-pretraining.md)

## Which games and plays entered each stage?

| Stage | Fitting | Choosing settings | Reserved |
|---|---|---|---|
| 2017 and 2019 role pretraining | 254 plays, 22 games | 71 plays, 4 games | 48 plays, 4 games for the reward audit |
| 2018 yardage and role policies | 160 plays, 10 games | 28 plays, 2 games in the historical search | 25 plays, 3 games for retrospective evaluation |

All 586 play IDs and all 45 games were checked against the charts, game catalog and tracking. The seasons contributed 179, 213 and 194 plays, respectively, from 15 games apiece. Every game had Tom Brady tracked for New England. Bill Belichick coached the Patriots in all three seasons. New England had possession on 341 plays and its opponents on 245. Two of the New England possessions were Brian Hoyer snaps against the Jets in 2017. Eight plays were from New England's 2017 visit to Tampa, four on each team's offense. No Tampa-tenure game entered either cohort. [Game records](verified-inputs.json) · [Belichick coaching history](https://goheels.com/sports/football/roster/coaches/bill-belichick/4644)

The 2018 validation games were New England at Pittsburgh and Buffalo at New England. The test games were the Jets at New England, the Chargers at New England and New England at Kansas City. All stages are game-disjoint within this experiment. Earlier work used a different 191-play pool containing 24 of today's 25 test plays. Replaying its deterministic 189-play training split places 23 of the 25 in that older fit. Prior paired reports also scored these 25. Future scores on them describe performance on a previously inspected benchmark. [Historical split and evaluation](../season-audit.md)

## What the committees found

Three pretraining pairs reviewed inputs, the proposal policy, and the coefficient objective. Two training pairs covered the optimizer inputs and configuration selection. One post-training pair covered the boundary between checkpoint verification and evaluation. Each reviewer sealed a first reading. Each pair exchanged evidence, then every Elephant answered a Goldfish from another stage using a draw fixed before the first findings (seed 12032026).

| Original pair | Mixed challenger | Challenge and resolution |
|---|---|---|
| Pretraining inputs | Training fit | The legacy builder used a camera frame 1–33 ms after the annotated snap on 567 plays. A second raw replay removed every positive-time observation, reversed track order and reproduced all 586 strict starts. All 12,892 roster slots agreed. Five carried positions came from observations 36–90 ms before the snap and had their missing-observation flag set. |
| Pretraining proposal | Post-training boundary | The old yardage proposer trained on the 160 and was selected with the 28. Its negatives carried 3/8 of the coefficient objective. The replacement trains on the external 254 only. The verifier matched its training table to the raw reconstruction, checked both policy counters at 64 updates and bound the exact checkpoint to its receipt. Strict fitting regenerates its proposals. |
| Pretraining objective | Training selection | A shared random stream had allowed audit cohort composition to change training donors. Removing one audit play changed donors for 144 of 254 fitting plays under the old rule and zero under the new rule. Model draws now have separate streams by split and donors are keyed by play. Perturbing audit futures left fitting and development unchanged in a controlled test. Two full real-proposal runs reproduced all 27 development losses and all 40 selected coefficients and their calibration exactly. |
| Training fit | Pretraining proposal | Changing a future target left all preceding forward-policy parameters identical in a fixed-randomness probe. Training receives a temporary directory with just the 160 trajectories, their manifest and, for the role fit, frozen numeric reward parameters. The loader rejects duplicate IDs across splits and malformed frame indices. A separate digest comparison binds the coefficients actually delivered to the role checkpoint. |
| Training selection | Pretraining objective | Replaying 64 historical validation results reproduced both per-arm configuration locks. The final runner pins that search, trains both arms, and prevents resuming an existing trial. Changing audit diagnostics left the staged reward bytes unchanged. Changing cadence, strength or a selected weight broke agreement with the independent fit. The best configuration for the corrected reward has not been independently reselected. |
| Post-training boundary | Pretraining inputs | The old and new test sets have identical IDs. On 24 of 25 plays both the starting tensor and future reference changed. The comparator now records all three input archive hashes and can require the raw verification receipt before loading a policy. The final fitting procedure performs checkpoint checks using training rows only. It produces no held-out trajectories or scores. |

The source replay validated every row of both training tables, including terminal yardage, and reconstructed every anchor without any future tracking. Filling within a player and play remains causal. During fitting a measured transition can still be conditioned on earlier carried positions. A recorded training future is an offline target for the forward loss and an input to the backward policy. At generation time the forward policy has only the starting state and the history it has generated.

## Current coefficients by position

Each number is a percentage of the **whole** role reward. Gap means distance to the nearest opponent of a relevant position group. The two gap terms measure its change from the starting distance during the first and second seconds. A large coefficient increases the penalty for departing from that feature's typical recorded value in either direction. The fitted minimum weight was 0.125% per feature. [Full precision, scales, opponent-feature definitions and leave-one-game-out ranges](all-role-fit.json) · [Opponent groups and measurement code](../../src/ai/all_role_reward.py)

| Position | Downfield | Lateral | Travel | Early gap | Late gap | Total |
|---|---:|---:|---:|---:|---:|---:|
| QB | 0.125 | 8.139 | 0.125 | 1.171 | 0.403 | 9.96 |
| WR | 0.125 | 0.125 | 9.371 | 2.786 | 16.283 | 28.69 |
| TE | 0.125 | 0.125 | 0.125 | 6.525 | 6.343 | 13.24 |
| RB | 0.125 | 0.125 | 0.125 | 2.750 | 0.125 | 3.25 |
| OL | 0.125 | 1.905 | 0.125 | 4.116 | 6.478 | 12.75 |
| DB | 0.125 | 0.125 | 0.125 | 0.459 | 5.849 | 6.68 |
| LB | 0.125 | 0.125 | 0.125 | 2.356 | 4.500 | 7.23 |
| DL | 0.125 | 0.125 | 0.125 | 4.776 | 13.042 | 18.19 |

The external development games selected the 10-frame interval, preference temperature 3 and shrinkage 0.015. On the 48 external audit plays, the reward ranked the recorded continuation above a generated yardage-policy alternative in 94.1% of pairwise comparisons and above a whole-play donor in 70.0%, averaging within game first. These measure how the reward ranks the alternatives used in this experiment. They do not score the trajectories of the final 2018 role model.

The [primary fit](all-role-fit.json) and [independent repeat](repeated-role-fit.json) were written by separate executions. The primary report also contains the hash of each source-verified external input. Both runs produced the same selected reward payload, including medians, scales and missing-value penalties. The [final training receipts](fit-receipts.json) identify the two full reports, the smaller reward input passed to training, and the exact forward and backward checkpoint files. The yardage fit used three epochs and the role fit used six, with seed 31 and batches of four in both runs. Every final checkpoint was reopened on CPU and its motion calibration, formation transform and reward partition were recomputed from the training rows.
