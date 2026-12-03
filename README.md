# Football GFlowNet for player tracking

Given a formation at the snap and the game situation, this model samples how all 22 players move. Running the forward policy several times from the same formation produces different continuations. The research question is whether those samples capture both the movement of each position group and the variation seen across football plays.

## How a play is generated

At each tracking tick, a player's encoder reads lagged teammate and opponent states through bounded attention and GRUs. A learned gate combines the player representation with game context. A latent stochastic differential equation (SDE) evolves that representation, and the action head predicts a correction to the incoming velocity and a Gaussian scale for each coordinate. The sampled move updates position, velocity and acceleration before the next tick. The original project author designed the lagged encoder, bounded attention, global conditioning, latent SDE and GFlowNet. Codex contributed the attention and motion repairs, training changes and evaluation. [Original design](https://github.com/moses-b-alexander/gen_play/tree/11693016fd6c3fc850b9fe353de8e4de912093cb) · [Worked example following one receiver](research/final/how-the-models-work.md)

Training uses recorded trajectories. The forward and backward policies learn from trajectory balance, which compares their probabilities for a recorded path with its terminal reward. The forward policy also learns from the recorded next movement and short intervals of movement. At generation time, it feeds its own sampled movements back into the encoder. [Training losses and gradient paths](research/final/how-the-models-work.md#7-how-a-recorded-play-trains-the-policies)

## Two terminal rewards

| Reward | What gives a recorded play a high score? |
|---|---|
| Yardage | More recorded yards gained, transformed by `sigmoid(yards / 10)`. |
| Role | Movement and spacing close to the patterns learned for that position. Five measurements per position cover signed downfield displacement, absolute lateral displacement, distance traveled, and early and late changes in nearest-opponent distance. |

The role-reward fit compares the recorded continuation with alternatives from the same starting formation to learn 40 coefficients across eight positions. In the published strict fit, the examples and the generator supplying alternatives came from the 2017 and 2019 Patriots games. The downstream policies trained separately on 2018 plays. [Worked role-pretraining example](research/final/how-the-models-work.md#appendix-how-role-pretraining-builds-a-reward) · [Coefficient file](research/final/all-role-fit.json)

The published checkpoints cover both teams’ possessions. Each used the same 160 training plays from ten games. The development and test sets contain 28 and 25 plays, respectively, grouped by game. Older experiments had already used some of the later test plays. The historical comparisons also selected model size, lags and training length separately for each reward, so their results describe the two fitted systems. [Yardage checkpoint](research/final/yardage.pt) · [Role checkpoint](research/final/role.pt) · [Data and leakage audit](research/final/leakage-review.md) · [Historical results and limitations](research/paired-reward-results.md)

The earlier hand-specified reward sweep and its full score tables are available in the [archived tuning report](https://github.com/moses-b-alexander/gen_play/blob/704d884bbd5be11ad2c9efb943900ba6a89b17bf/research/tuning-results.md).

## Fit and replay

Run commands from the repository root in the project's Python environment. The dashboard’s **Data → Max Window** (`max_window`) sets the number of generated transitions. For a window of *W*, each play contains the observed start and *W* following tracking frames. The native training table adds a source and a sink. When changing the window, rebuild the inputs and fit a checkpoint with that window. Playback uses the window stored in the checkpoint.

To replay a published checkpoint with the corresponding Starts and References archives, first build its 2018 inputs from the StatsBomb data. In the viewer, select a player to follow the recorded and sampled trails. Use `--draws` for additional continuations and `--save-html play.html` to export the field and slider.

```powershell
$env:PYTHONPATH = "src"
python -m data.season_windows amf_open_data research/season2018.json season_run --snap-cutoff
python src/pipeline.py --motion-preview research/final/yardage.pt --starts season_run/starts.npz --play 0 --seed 12345
```

Supply the official play charts, game index and tracking files under `amf_open_data`. The builder writes `references.npz` beside `starts.npz` and the viewer finds it there. The same motion arguments work with `src/main.py` and its **Run** button.

A one-epoch fit on the prepared training partition uses the following command.

```powershell
python src/pipeline.py --motion-fit season_run/train.parquet --validation-ratio 0 --reward yardage --epochs 1 --batch 4 --seed 12345
```

The dashboard, pipeline, motion fit and playback all default to seed **31**. Use `--seed 12345` on either entry point to override it, including `python src/main.py --seed 12345` for an ordinary dashboard run. The ordinary flag sets the existing Python, NumPy and PyTorch random seeds. The research fit uses the project's `train_bagged_model` and `train_model` entry points. [Full published fit and verification commands](research/final/role-pretraining.md)

## Data credit

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/HudlStatsbomb_Python_Dark.svg">
  <img src="assets/HudlStatsbomb_Python_Light.svg" alt="Hudl StatsBomb" width="320">
</picture>

StatsBomb supplied the play charts and player-tracking data used in this project. **Citation** — StatsBomb. *StatsBomb American Football Open Data*. Hudl. [Official dataset and attribution guidance](https://github.com/hudl/amf-open-data)
