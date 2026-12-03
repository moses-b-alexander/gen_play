# Comparing two football rewards

## Learn the role coefficients

Freeze the 2017 and 2019 Patriots-game cohort before fitting. Use 22 games for reward training, four for tuning and four for a final ranking check. Each training example starts from a recorded snap. Compare its actual continuation with alternative continuations from that same snap. Use all eight known position groups. All alternatives in a choice set share the same visibility mask. Calibrate positions, scales and missing-feature penalties on the reward-training games. Choose shrinkage, preference temperature and feature sampling cadence on the four development games. Inspect convergence from two starting points and sensitivity to leaving out each training game. [Cohort and split](patriots-irl-cohort.md)

## Tune each GFlowNet

Use the chronological 2018 split and 60 generated frames. Fit on 160 plays from ten games. Use the next two games (28 plays) to choose model settings for each reward separately. Apply the same shortlist rule to both rewards. The screen covers encoder and latent SDE width, attention heads, teammate and opponent lag sequences, learning rate, loss coefficients and how often a displacement loss is measured. Every new configuration retains the recurrent lags, bounded attention, player gate and latent SDE. Compare one epoch and three epochs for the leading configurations and confirm the finalists across initialization seeds 31, 53 and 79. Each GPU fit uses one process and batches of four.

The primary model-selection statistic is whole-path energy, measured from a closed-loop rollout. It is the average RMS distance from a draw to the measured play minus half the average distance between distinct draws. Both distances use the same future frames and players. The lower-scoring configurations advance. All candidates in a stage use the same validation starts and sampling settings. The search uses four draws for screening and eight draws for finalist confirmation. Save the two winners, their optimizer schedules and the opposite reward at each winning configuration before running the final comparison.

If the best three-epoch configuration improves by at least 1% over its own one-epoch score and stays within 1% of the best one-epoch score or improves it, extend that configuration to six epochs. Continue in three-epoch increments while each extension improves by at least 1%. Include the tested schedules in finalist ranking. A separate sensitivity check holds the training displacement-loss stride at six frames and changes only the role-reward measurement cadence. That check does not select the winner.

The model uses two kinds of training feedback and a separate score for choosing checkpoints. Their meaning depends on which trajectories enter the calculation.

| Calculation | What actually happens |
|---|---|
| Training displacement loss | On the recorded history, sum the policy's Gaussian movement means and variances over each block of 3, 6 or 10 frames. For each player and coordinate, compare this predicted displacement distribution with the measured block displacement using Gaussian CRPS, E\|X − y\| − ½E\|X − X′\|. Divide by the learned action scale times the square root of the block length. Average over fully measured blocks. |
| Role reward | Measure position-group motion and opponent spacing at the specified frame interval. The weighted deviation from typical recorded values gives one terminal reward per play. This enters the forward/backward trajectory-balance loss. |
| Validation and test path energy | Generate the full two seconds from each starting position. Compare the resulting distribution of paths with the actual play across all measured future frames. This score chooses model settings. |

The training loss also contains one-step Gaussian negative log likelihood and a penalty on signed prediction errors accumulated over overlapping ten-frame windows. Each epoch visits 160 demonstrations in batches of four. A longer schedule starts from the same initialization with the native training-noise schedule scaled to its total update count. The yardage arm retains the original sigmoid(recorded yards gained / 10) reward. The main role arm keeps the pilot strength of 0.5 multiplying the learned terminal penalty. A separate validation diagnostic increases it to 2 and 8 at the same reference model settings, after a training-only check showed the standard strength had little effect on the balance-loss slope. This diagnostic has no role in model selection.

A direct measurement of the forward-policy gradient on training batches also motivated testing trajectory-balance coefficients 8 and 64 for each reward. These validation-only fits keep the one-epoch reference configuration fixed and compare it with its ordinary coefficient of 0.5. Both sensitivity experiments were specified while the main role search was in progress and before opening the combined test set.

## Compare the frozen fits

Use initialization 31 as the designated deployable checkpoint regardless of its rank among the three seeds. Sample 16 continuations from each of the 25 reserved 2018 test starts at seed 12091, in identical order and batches of four. A separate generator for physical action noise gives every model the same per-player innovations even when latent widths differ. Compare the best yardage and role policies, the reward crossover at the winning settings, and the two published seed-31 checkpoints from the earlier search. An earlier project experiment inspected these three games. They are held out from this search and constitute a retrospective comparison.

Use two simple controls on the same starts. One carries each player's incoming velocity for the full window. The other adds independent Gaussian acceleration on each frame, using the two axis scales estimated from the 2018 training movements and the same physical noise draws as the policies. Both controls use only information available at the snap.

For each measured player endpoint, count how often the recording falls between the smallest and largest of the 16 sampled coordinates. Compute downfield and lateral coverage separately and average by play. For exchangeable continuous draws, the recording is equally likely to take any of 17 ranks, so this envelope should cover 15/17, or 88.2%, on each axis. This is a marginal check of uncertainty at two seconds.

Report path energy, mean endpoint error, endpoint spread, intermediate path scores, per-position movement and team-center drift. Repeat the two winning configurations at all three already-trained initialization seeds to measure how often the differences change direction. Use this repeat as a robustness check with the winners frozen. For a common all-role geometry score, measure all five features at a fixed six-frame cadence, standardize with the external reward-training scales, average squared differences equally within each present position group and equally across groups, then take the square root. Apply the energy-score formula to those distances. The learned reward weights do not enter that metric. Give each test play equal weight, retain both policies' paired differences and break them down by game. Three games limit conclusions about new opponents.

## Reproduce the comparison

From the repository root, use the project Python environment and a directory named `amf_open_data` containing the game charts and tracking. These commands build the season inputs, fit the external reward and run the matched model search with the frozen play manifests and a 60-step Max Window.

```powershell
$env:PYTHONPATH = "src"
python -m data.patriots_pretraining amf_open_data patriots_irl/data
python -m data.season_windows amf_open_data research/season2018.json season_run
python src/fit_all_role_irl.py patriots_irl/data research/checkpoints patriots_irl/all-role-fit.json --cache patriots_irl/proposals --pilot research/role-coefficients.json --batch 16 --draws 4 --seed 41731
python src/paired_reward_search.py search season_run patriots_irl/all-role-fit.json patriots_irl/sweep --device cuda
python src/paired_reward_search.py sensitivity season_run patriots_irl/all-role-fit.json patriots_irl/sweep --device cuda
```

To score the two published policies on the reserved games with the physical noise paired and export an interactive comparison, run the following. The regular pipeline can also open one of those plays directly.

```powershell
python src/compare_reward_policies.py season_run comparison.json --policy Yardage research/checkpoints/yardage_winner_seed31.pt --policy Roles research/checkpoints/role_winner_seed31.pt --geometry-fit research/paired-reward/all-role-fit.json --velocity-controls --viewer comparison.html
python src/pipeline.py --motion-preview research/checkpoints/role_winner_seed31.pt --starts season_run/starts.npz --play 188 --draws 4
```
