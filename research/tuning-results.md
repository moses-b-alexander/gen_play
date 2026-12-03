# What tuning changed in the two-second football GFlowNet

**Keep the original architecture and raise the trajectory-balance weight from 0.15 to 0.50.** With the yardage reward, that single change improved whole-path and role-geometry scores at all three initializations. On the eight-draw check, average path score fell from 1.430 to 1.327 and average two-second endpoint error fell from 4.57 to 4.37 yards. The learning rate stayed at 0.001 and the ten-frame error weight at 0.30.

**Use the tuned yardage model for overall motion and keep the half-strength role reward as a comparison.** The latter improved agreement with recorded line and receiver spacing and group travel on both validation opponents at all three initializations. Its whole-path score was 1.5% worse on average. These two policies make a meaningful reward toggle in local playback.

## The experiment

All 33 fits used the author's GFlowNet at `1169301` with the repaired bounded attention, lagged GRUs, global-to-player gate, latent SDE, and forward and backward policies. At the snap, the forward policy sees the formation, roles, incoming motion and game situation. It samples a change to each player's motion and repeats from its own new state for 60 steps. One training run saw the same 160 plays once, in 40 batches of four. The familiar `train_bagged_model` and `train_model` calls ran each fit.

First we trained eight settings with yardage as the terminal reward. We varied the learning rate, the weight on ten-frame position error, and the weight on trajectory balance. Then we fixed the movement settings and trained seventeen role rewards. We repeated four finalists from two additional initializations with the data order held fixed. We selected on 28 plays from two games and reserved the other 25 test plays throughout. The [selection protocol](tuning-protocol.md) and [complete scores, including both games](tuning-scores.json) give the individual comparisons.

## What a role reward pays for

Consider one recorded two-second play. For each offensive lineman, measure the distance to his nearest defensive lineman several times. Average those distances in the first second, then the second. Also record how often the nearest defender at one second is still the nearest at two seconds. Repeat the spacing calculation for receivers and tight ends against defensive backs. Finally measure how far linemen, receivers and defensive backs actually traveled.

The original role reward compares those measurements with the medians from the 160 training plays. A deviation gets divided by its training spread and assigned a capped penalty that grows gently near the median. Average the penalties within three groups (line play, receiver spacing and travel), then average the available groups to get one number, **E**. The whole 22-player trajectory gets one positive terminal reward, **exp(−E)**. For example, the training median early OL–DL gap was about 1.95 yards and the late gap was about 1.60. The half-strength profile uses **exp(−E/2)**. It ranks the same plays in the same order and makes the differences between them smaller. A separate yardage arm uses **sigmoid(recorded yards gained / 10)** as its terminal reward.

During fitting the GFlowNet compares the forward and reverse probabilities of **recorded** transitions with that play's terminal reward. The same training run also learns the recorded next action and penalizes error accumulated over ten steps. At playback it draws each next action from the learned forward policy. The geometry rewards capture typical distances and movement. The available labels do not tell us which defender a lineman was assigned to block.

## Validation

The **path energy score** asks whether the generated paths track the recording while still allowing different continuations. Start with the mean distance from a draw to the recording, then subtract half the mean distance between distinct draws. Path distance uses position errors in yards across measured players and frames. The **role energy score** uses the same calculation on the role measurements above, expressed in units of training spread. Lower is better for both scores. These are evaluation statistics across draws. The training penalty E applies to one trajectory.

Each row averages the three initializations with eight draws per validation play and a fresh sampling seed. Endpoint error measures distance to the recorded player at two seconds. Draw separation measures the distance between that player's locations in different draws.

| Training configuration | Path score (yd) ↓ | Role score ↓ | Endpoint error (yd) ↓ | Draw separation (yd) | OL–DL gap (yd) |
|---|---:|---:|---:|---:|---:|
| Yardage, balance weight 0.15 | 1.430 | 1.295 | 4.57 | 4.11 | 3.04 |
| Yardage, balance weight 0.50 | **1.327** | 0.992 | **4.37** | 4.13 | 2.60 |
| Original role reward, balance weight 0.50 | 1.404 | 1.194 | 4.51 | 4.11 | 2.80 |
| Half-strength role reward, balance weight 0.50 | 1.347 | **0.906** | 4.41 | 4.12 | **2.47** |

Tracked OL–DL spacing was 1.82 yards. The half-strength reward narrowed the gap by 0.13 yards relative to tuned yardage. WR/TE–DB spacing changed less (4.81 to 4.79 yards, versus 4.16 measured). Comparing the same two fits at seeds 31, 53 and 79, the role score improved by 7.2%, 14.2% and 4.5%. The path score worsened by 0.02%, 3.38% and 1.21%. Seed 53 exceeded the 2% development tolerance on both games in the eight-draw check.

In the initial screen, 12 of 17 role rewards stayed within 2% of the tuned yardage model's path score or improved it. Among those, the half-strength reward scored best on role geometry (0.862), followed by tighter late OL–DL gaps (0.912) and closing receiver coverage (0.918). Penalizing below-median travel scored best on whole paths (1.348) and ranked lower on role geometry (0.993). These rankings used four draws and one initialization.

For a basic movement check, freezing each player's incoming velocity produced a path score of 2.477 and no diversity. Adding the yardage reference's calibrated Gaussian noise to incoming velocity gave 1.823. Enabling both learned action heads on that reference gave 1.377 on the same four draws at seed 31. Its mean two-second endpoint error was 4.43 yards, nearly the same as constant velocity. The clearest improvement over that simple control was in the distribution of whole paths.

The same 28 plays informed selection and all repeat checks. The overall average gives equal weight to each play, with 11 from Pittsburgh and 17 from Buffalo. Changing the sampling seed and draw count checks sensitivity to the draws on those games. Role scoring also emphasizes the same kinds of distances used in the reward. The results demonstrate a training effect and diverse two-second continuations within this curated cohort. Generalization to new games and longer training schedules remain open.

## Do the players still drift together?

The two downloadable checkpoints produce individual sideways movement close to tracking. Both still push the offense downfield too uniformly. The table shows absolute displacement from snap to two seconds in yards, averaged over plays. For an individual it measures movement along one axis. For the offensive team it first averages signed movement across its players, so players moving in opposite directions cancel. We included the same 615 measured player endpoints for tracking and all four draws on each validation play.

| Two-second movement | Tracking | Tuned yardage | Half-strength role |
|---|---:|---:|---:|
| Downfield displacement per player | 4.32 | 3.84 | 4.22 |
| Lateral displacement per player | 2.22 | 2.28 | 2.26 |
| Downfield displacement of the offensive team center | 0.86 | 1.42 | 1.33 |
| Lateral displacement of the offensive team center | 0.95 | 0.81 | 0.72 |

The role checkpoint gets closer on individual downfield travel. Its defensive team center also moves farther toward the offense along the length of the field than recorded (signed −0.85 yards versus −0.26). These directional checks use training seed 31. They explain what to look for when moving the slider.

## Replay and reproduction

Prepare `season_run` following the [data and training audit](season-audit.md). The two downloadable seed-31 fits use the [tuned yardage checkpoint](checkpoints/balance_high_seed31.pt) and the [half-strength role checkpoint](checkpoints/role_reward_soft_seed31.pt). These commands open the first Pittsburgh validation play from the repository root.

```powershell
python src/pipeline.py --motion-preview research/checkpoints/balance_high_seed31.pt --starts season_run/starts.npz --play 160 --draws 4 --seed 8063
python src/pipeline.py --motion-preview research/checkpoints/role_reward_soft_seed31.pt --starts season_run/starts.npz --play 160 --draws 4 --seed 8063
```

For the paired scores, run the sweep on all 28 validation plays in manifest order. Sampling seeds depend on batch position. A single-play preview supplies fresh draws from the same fitted policy. Use a fresh output directory when reproducing the sweep on different code or inputs because the runner reuses completed fits and scores. The runs used Python 3.12.7, PyTorch 2.6.0 with CUDA 12.4 on an RTX 4060 for training, NumPy 1.26.4, scikit-learn 1.5.1, pandas 2.2.2, and CPU for scoring.

```powershell
python src/tune_season.py season_run tuning_reproduction --device cuda
```

To fit just the tuned yardage model, use the command below. For its paired role version, replace `--reward yardage` with `--reward role --role-profile reward_soft`.

```powershell
python src/pipeline.py --motion-fit season_run/train.parquet --validation-ratio 0 --epochs 1 --batch 4 --lr 0.001 --window-weight 0.30 --balance-weight 0.50 --reward yardage --device cuda
```
