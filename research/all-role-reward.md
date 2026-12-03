# What the fitted football reward measures

From the same snap, would a scoring rule prefer the recorded continuation to a plausible alternative? The side experiment asked that question with three adjustable weights for blocking, receiver spacing and travel. Here the GFlowNet still receives one reward for the joint play. The scoring rule has five adjustable weights for each of eight football positions. Role averages give a quarterback and the offensive line comparable opportunities to contribute despite their different headcounts.

For each position group, measure signed downfield displacement, absolute lateral displacement, distance traveled, and the change in distance to its nearest relevant opponents. At each sampled frame, subtract the gap at the snap. Average these changes once for the first second and again for the rest of the window. The targets are typical values from real training plays. For example, a receiver earns more reward when its change in separation resembles the training distribution. Block, route and coverage assignments are unobserved.

Each measurement is centered on its external-training median and divided by its external-training spread. Turn that deviation into a capped penalty, multiply by its fitted coefficient and add across the forty measurements. The policy receives **exp(−0.5 × total penalty)**. A measurement missing from tracking receives its mean training penalty in every candidate continuation for that snap. The scalar 0.5 fixes the overall reward strength. A separate preference temperature controls how confidently the ranking model predicts the recorded choice.

## Where the signal came from

The fitting data were 254 snaps from 22 games in the 2017 and 2019 Patriots seasons. Each snap supplied several kinds of alternatives: draws from a frozen yardage policy, coordinated movements transplanted from other training games with similar formations, and versions where just one role group's movement was transplanted. The frozen half-strength role policy supplied a separate check of transfer to a proposal excluded from fitting. Four more games supplied validation and four supplied the audit. The 2018 trajectory model's own fitting, validation and test games were separate. [Cohort and game splits](patriots-irl-cohort.md)

The table gives each position's share of the total penalty at the selected reward cadence of ten frames. The range shows how much that share changed when omitting one of the 22 reward-training games at a time. These are relative weights for distinguishing demonstrations from the sampled alternatives. They do not measure the positions' strategic importance.

| Role | Share | Range across omitted games | Largest individual signal |
|---|---:|---:|---|
| QB | 16.8% | 15.5–19.2% | Lateral displacement |
| WR | 20.6% | 19.5–22.9% | Late change in DB spacing |
| TE | 8.6% | 7.5–10.3% | Late change in DB/LB spacing |
| RB | 2.2% | 1.3–3.4% | Early change in LB spacing |
| OL | 15.9% | 14.2–19.4% | Late change in DL spacing |
| DB | 4.0% | 2.7–6.0% | Late change in receiver spacing |
| LB | 10.4% | 8.6–12.0% | Late change in RB/TE spacing |
| DL | 21.4% | 18.5–22.7% | Late change in OL spacing |

The ten-frame fit converged in 18 optimizer iterations. Changing the starting weights moved the largest final coefficient by 0.0000012 or less. Twenty-two of the forty coefficients reached the imposed lower bound of 0.125% each. The table emphasizes role totals because movement and opponent-spacing measurements can explain some of the same contrasts. [All coefficients, scales, solver diagnostics and game-level rankings](paired-reward/all-role-fit.json)

An independent numerical check found that the unregularized choice loss had curvature in all 39 directions allowed by the sum-to-one constraint. Its analytic gradient agreed with finite differences to within 2.4 × 10⁻¹⁰. Replacing unmeasured positions by extreme coordinates left the feature values unchanged. Changing future positions outside the fitting games left the training donor bank unchanged.

## Did the weights transfer?

These percentages are the recorded trajectory's pairwise win rate over the indicated alternatives, averaged equally across the four audit games (48 plays). The equal-weight rule uses the same forty measurements with uniform coefficients. The pilot uses its original three weights, with centers and scales recalibrated on external fitting plays.

| Alternative continuation | Equal weights | Side-chat pilot | All-role fit |
|---|---:|---:|---:|
| Frozen yardage policy | 93.5% | 94.2% | **95.1%** |
| Real movements from another training game | 60.3% | 55.6% | **68.3%** |
| Frozen role policy, excluded from fitting | 92.5% | 93.2% | **94.5%** |

The real-movement comparison was the harder one and had the largest gain. The donor pool held 184 fully tracked training plays from other games. Matching lineups by side, role and starting position left an average of 0.84 role-label mismatches among 22 players per donor, with a maximum of three. Wins varied when only one role was swapped. Fitted weights favored the recorded play over an RB swap 58.0% of the time and over an LB swap 55.6%. The equal-weight rule did better for isolated QB, TE and OL swaps. A high ranking rate on full generated plays therefore gives limited evidence about any individual assignment. The separate whole-model experiment tests whether using the frozen reward actually improves newly generated plays.

## How strongly does a changed reward move the policy?

On the 160 recorded 2018 training plays, the all-role score and yardage gave almost unrelated rankings (Spearman −0.019). At the earlier yardage checkpoint after 40 updates, switching the reward changed the slope of the trajectory-balance loss with respect to the forward-minus-backward log probability by 2.26% RMS. Each calculation recomputed its own reward normalizer. [All 160-play training-signal summaries](paired-reward/training-signal.json)

The optimizer receives the gradient of the *combined* loss, which also teaches recorded movement directly. We measured that gradient for all 515,945 forward-policy parameters across eight predetermined batches covering 32 training plays. The difference between the two gradients was only **0.023%** of the yardage gradient's size, pooling Euclidean norms across batches before clipping or Adam. Repeating the yardage calculation with identical random draws reproduced its gradient exactly. This measures sensitivity at one checkpoint. The retraining comparison tests how much those small changes accumulate over a run. [Per-batch gradients and checks](paired-reward/forward-gradient.json)

To reproduce both diagnostics from the repository root after preparing the 2018 inputs:

```powershell
python src/reward_training_signal.py season_run research/checkpoints/balance_high_seed31.pt research/paired-reward/all-role-fit.json research/role-coefficients.json signal.json --gradients forward-gradient.json --gradient-batches 8
```
