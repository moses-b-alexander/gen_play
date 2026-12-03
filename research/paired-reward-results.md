# How a learned football reward changes two-second plays

**The native GFlowNet can generate varied, two-second plays that follow the recordings more closely than simple motion rules. Use the tuned yardage checkpoint as the default.** On the 25 reserved 2018 plays, its whole-path score improved 4.1% over the earlier yardage checkpoint and 22.5% over carrying each player's velocity with fitted random acceleration. The tuned role model also improved on its earlier counterpart, by 3.2%. Both produce roughly four yards of separation between repeated draws at two seconds. The choice of terminal reward made a much smaller difference than the gain over the earlier checkpoints. [Yardage checkpoint](checkpoints/yardage_winner_seed31.pt) · [Role checkpoint](checkpoints/role_winner_seed31.pt) · [Same-snap comparison](paired-reward/test.json)

## What the generated players do

Some positions move convincingly different distances. A tuned yardage wide receiver moves an average of 6.56 yards along the field, close to the recorded 6.34, while an offensive lineman moves 2.59 yards compared with 2.69 recorded. Sideways movement is less position-specific. Both policies move quarterbacks about two yards sideways where the recordings average 0.65, and running backs about 2.7 yards where the recordings average 4.85. The table gives mean absolute movement from the snap to two seconds, in **downfield / sideways yards**. It uses the two designated seed-31 checkpoints. [All position groups and measured frames](paired-reward/test.json)

| Position | Recorded | Yardage | Learned role reward |
|---|---:|---:|---:|
| Quarterback | 3.32 / 0.65 | 3.62 / 2.09 | 3.24 / 2.07 |
| Wide receiver | 6.34 / 3.54 | 6.56 / 2.60 | 6.01 / 2.65 |
| Tight end | 4.33 / 3.06 | 5.60 / 2.51 | 5.11 / 2.41 |
| Running back | 2.82 / 4.85 | 3.23 / 2.73 | 3.75 / 2.70 |
| Offensive line | 2.69 / 1.41 | 2.59 / 2.16 | 3.03 / 2.11 |
| Defensive line | 4.16 / 1.45 | 4.28 / 2.15 | 3.88 / 2.08 |
| Linebacker | 2.69 / 2.46 | 2.90 / 2.19 | 2.59 / 2.15 |
| Defensive back | 3.04 / 2.49 | 3.20 / 2.37 | 2.90 / 2.29 |

The offense's center moved 0.81 yards along the downfield axis in the recordings. The tuned models produced 1.17 yards with yardage and 0.85 with the role reward, closer than the earlier models' 1.53 and 1.44. Both produced 0.79 yards of sideways team movement against 1.04 recorded. Both also left too much space between opposing lines. The nearest OL–DL gap averaged 2.26 and 2.33 yards against 1.79 recorded. A realistic team average can still hide unrealistic movement by an individual position. [Team motion and opponent gaps](paired-reward/test.json)

## What a distribution of 16 plays gets right

The **path score** measures the typical distance from a draw to the tracked play across measured players and future frames, then subtracts half the typical distance between two separate draws. It rewards a set of plausible alternatives that stays near the recording. The eight-role geometry score applies the same calculation to standardized movement and opponent-spacing measurements, giving each position equal weight. Lower is better for both scores and endpoint error. Endpoint spread measures how far apart two sampled versions of the same player finish, in yards. [Metric definitions and evaluation protocol](paired-reward-protocol.md)

| Same starting snaps, 16 draws | Path score (yd) | Eight-role geometry | Mean endpoint error (yd) | Endpoint spread (yd) |
|---|---:|---:|---:|---:|
| Tuned yardage | 1.221 | 0.872 | 4.20 | 4.03 |
| Tuned learned role reward | 1.235 | 0.901 | 4.17 | 3.93 |
| Earlier yardage | 1.274 | 0.912 | 4.33 | 4.09 |
| Earlier three-group role reward | 1.276 | 0.924 | 4.31 | 4.05 |
| Carry incoming velocity unchanged | 2.204 | 2.126 | **4.02** | 0.00 |
| Carry velocity with fitted random acceleration | 1.577 | 1.274 | 4.92 | 4.09 |

The deterministic velocity rule gave the lowest average distance to the recorded endpoint. It produces just one continuation. Adding random acceleration produced about as much endpoint spread as the GFlowNet but worse paths and role geometry. The native models' draws had already separated by frame 30, when the across-player RMS distance between two draws was 1.62 yards for yardage and 1.58 for the role model. Across five intermediate frames the mean position score was 0.870 and 0.880 respectively, compared with 1.122 for the noisy control. [Common draws, baselines and intermediate frames](paired-reward/test.json)

With 16 draws, a well-calibrated model would put the recorded coordinate inside its sampled endpoint range about 88.2% of the time on each axis. For yardage, coverage was 88.4% downfield and 83.1% sideways. For the role model it was 85.6% and 82.2%. Both produce meaningful variation and miss more sideways outcomes than expected. One recorded future per snap provides limited evidence about the variety of valid routes, blocks and coverage assignments.

## Does the learned reward help?

At the designated seed 31, the yardage policy had lower whole-path score on 16 of 25 individual plays. The role policy improved on the Jets game (11 plays, −0.013 yards on path score) and did worse against the Chargers and Chiefs (seven plays each, +0.026 and +0.041). Across training seeds, the difference changed sign. Each row below compares the two independently tuned configurations on the same 25 plays and the same physical noise draws. Negative values favor the learned reward. The older three-group role score measures line spacing, receiver spacing and travel. [Paired games](paired-reward/test.json) · [Paired training seeds](paired-reward/test-by-training-seed.json)

| Training seed | Role minus yardage, path (yd) | Eight-role geometry | Three-group geometry | Mean endpoint error (yd) |
|---|---:|---:|---:|---:|
| 31 | +0.0132 | +0.0289 | +0.0716 | −0.0269 |
| 53 | −0.0053 | −0.0480 | −0.0955 | −0.0314 |
| 79 | +0.0004 | +0.0045 | +0.0043 | −0.0051 |
| Mean | +0.0028 | −0.0049 | −0.0065 | −0.0211 |

The role model had a slightly lower mean endpoint error in all three comparisons. Its advantage averaged two hundredths of a yard. For a more direct test, each winning configuration was also trained with the opposite reward at seed 31. Holding the yardage settings fixed, switching to the role reward moved the path score from 1.221 to 1.242 and the eight-role geometry score from 0.872 to 0.942. Holding the role settings fixed, the same switch moved path from 1.222 to 1.235 and geometry from 0.879 to 0.901. Yardage won both fixed-configuration comparisons. Across the three independently tuned seeds, neither reward consistently won on whole-path or position-group geometry. [Fixed-configuration comparison](paired-reward/test.json)

## What changed in the model

Both experiments use the author's native forward and backward GFlowNet. At the snap, the forward policy gets the formation, roles, incoming motion and game situation. Its lagged GRUs, bounded attention, global-to-player gate and latent SDE predict movements for all 22 players. Each player's movement starts from their current velocity. The decoder predicts a bounded correction and how much random variation to add. The policy samples a movement, updates every position and repeats from its own generated history for 60 frames.

The two experiments give that model different feedback during training. The yardage version gives the recorded trajectory a terminal reward based on the yards gained. The role version gives the joint trajectory a terminal reward for movement and changes in opponent spacing typical of eight position groups. Both train on the same 160 passes from ten Patriots games in 2018. The next two games (28 plays) select the settings separately for each reward. The final comparison uses 25 plays from three other games, with 16 generated continuations from each snap. These three games were used in earlier project work, so this is a retrospective comparison. [2018 data and tracking audit](season-audit.md) · [Protocol and reproduction commands](paired-reward-protocol.md)

## Settings selected on validation games

| Setting | Yardage | Learned role reward |
|---|---:|---:|
| Player/play representation width | 32 | 24 |
| Latent SDE network width | 24 | 16 |
| Teammate history offsets, frames | 3, 6 | 3, 6, 9 |
| Opponent history offsets, frames | 3, 6 | 3, 6, 12 |
| Forward-policy parameters | 911,009 | 745,705 |
| Epochs / optimizer updates (batch of four) | 3 / 120 | 6 / 240 |
| Validation path score, mean over three training seeds | 1.282 | 1.266 |

Each reward screened 22 configurations. There were **69 distinct GFlowNet fits** in total, including 61 for selection and matched reward comparisons, two additional reward cadences, two additional reward strengths and four fits testing larger balance weights. Both winners used four attention heads, dropout 0.10, a learning rate of 0.001, weight decay 0.00001, a ten-frame error weight of 0.30 and a trajectory-balance weight of 0.50. The displacement loss had weight 0.25 and used six-frame blocks. The learned reward measured role features every ten frames at strength 0.5. Six epochs gave the best role result across the three initializations, and extending to nine scored worse on the screen. The three-epoch yardage run gained 0.62% on its one-epoch screen, below the 1% threshold for an extension. [Model settings, training receipts and validation scores](paired-reward/search.json)

The short-lag hypothesis held up in the single-seed screen. With the displacement loss switched off, moving from the historical offsets (5 and 10 frames for teammates, 10 and 20 for opponents) to 3 and 6 for both improved path from 1.367 to 1.346 with yardage and from 1.383 to 1.370 with role rewards. At the regular displacement-loss weight, including all six consecutive offsets scored worse than the three-offset configuration for both rewards. Width 16 was the weakest setting in both screens. Width 48 scored worse than width 32. The width candidates also changed SDE network width, so this evidence applies to those paired settings. [Single-seed screens](paired-reward/search.json)

## From ranking plays to changing the generator

The role coefficients came from 2017 and 2019. On 48 snaps from four separate audit games, the learned reward preferred the recorded continuation to real movements transplanted from another game **68.3%** of the time. The same measurements with equal weights scored 60.3%, and the earlier three-weight pilot scored 55.6%. Some positions remained hard to distinguish in isolation, including RB and LB. Tracking supplies the positions of players but leaves their assignments unknown. [Eight-role reward measurements, coefficients and audit](all-role-reward.md)

On the 160 plays used to fit the 2018 GFlowNet, yardage and the learned reward ranked the recordings quite differently (Spearman correlation −0.019). Within the GFlowNet, a terminal reward influences the balance between a path's forward and backward probabilities. Swapping rewards changed the slope of that loss by 2.26% RMS at an earlier yardage checkpoint. The policy also learns directly from recorded movement. Across eight matched batches of four plays, switching rewards changed the gradient of the full forward-policy training loss by **0.023%** of the yardage gradient's size, measured before clipping or an optimizer update. This is a measurement at one checkpoint. [Reward and balance measurements](paired-reward/training-signal.json) · [Full training-gradient measurement](paired-reward/forward-gradient.json)

## Giving the reward more influence

Three checks used the same one-epoch reference settings and seed 31 on the 28 validation plays. First, measuring role features every 3, 6 or 10 frames gave path scores of 1.346, 1.363 and 1.318. Ten-frame measurements performed best while the training displacement loss kept its six-frame blocks. Second, raising the role reward strength changes how steeply it penalizes the very same movements. Strengths of 0.5, 2 and 8 gave path scores of 1.318, 1.305 and 1.356. The middle strength modestly improved path fit in this run, while the three-group geometry score worsened from 0.859 to 0.950. The strongest penalty worsened both. [Cadence comparison](paired-reward/search.json) · [Reward-strength comparison](https://github.com/moses-b-alexander/gen_play/blob/704d884bbd5be11ad2c9efb943900ba6a89b17bf/research/paired-reward/strength_sensitivity.json)

Third, increasing the weight of trajectory balance gives that entire loss more influence relative to direct movement learning. Increasing its weight from 0.5 to 8 to 64 worsened the path score from 1.346 to 1.384 to 1.578 for yardage and from 1.318 to 1.353 to 1.555 for the role reward. The three-group geometry scores worsened in the same order. These checks support keeping the ordinary balance weight in this training setup. Reporting the stronger rewards separately preserves the original model-selection comparison. [Balance-weight comparison](https://github.com/moses-b-alexander/gen_play/blob/704d884bbd5be11ad2c9efb943900ba6a89b17bf/research/paired-reward/balance_sensitivity.json)

The 400 sampled continuations per policy represent 25 distinct test snaps from just three games. They support a demonstration of varied short-horizon motion conditional on a curated pass situation. The missing lateral specialization, residual line spacing and inconsistent effect of switching rewards across seeds limit claims about tactical realism or generalization to new opponents.
