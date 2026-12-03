# Patriots seasons used to fit the role reward

The role-pretraining cohort contains 373 charted pass plays across 30 Patriots games in the 2017 and 2019 NFL seasons. It uses the exact play IDs from the project's earlier transfer cohorts. Those cohorts came from the same native preprocessing used to select the 2018 pass sample, including its personnel and tracking checks, a snap between the 20- and 80-yard lines, a pre-play score margin of at most 21 points and the two-minute-drill exclusion. Membership also required a two-second post-snap window. Both teams' possessions are included. Earlier experiments inspected these seasons, so the comparisons are retrospective. [Frozen play IDs by split](patriots-irl-splits.json)

Within each season, the first eleven eligible games by date supply demonstrations. The next two games are used for development. The final two games are reserved for the reward audit. These splits refer only to role pretraining. All games and plays in the 2018 whole-model experiment are disjoint.

| Season | Fit | Development | Audit |
|---|---:|---:|---:|
| 2017 | 109 | 34 | 36 |
| 2019 | 145 | 37 | 12 |
| Both | 254 | 71 | 48 |

The 254 reward-fitting snaps averaged 8.48 yards to go, a 47.01-yard snap location in offense-oriented coordinates and an absolute 8.02-point score margin. The 160 whole-model training snaps in 2018 averaged 9.10, 45.80 and 6.98, respectively. New England possessed the ball on 63% of reward-fitting snaps and 51% of the 2018 training snaps. The fits therefore include different opponent and offensive-personnel mixtures.

| Fitting role | Plays containing role | Player tracks |
|---|---:|---:|
| Quarterback | 254 | 254 |
| Running back | 252 | 294 |
| Wide receiver | 254 | 717 |
| Tight end | 230 | 259 |
| Offensive line | 254 | 1,270 |
| Defensive line | 254 | 789 |
| Linebacker | 254 | 660 |
| Defensive back | 254 | 1,345 |

Every roster slot had a known role and a measured position at the snap. Across all 61 frames in the reward-fitting plays, 127 of 340,868 player positions were missing. The references retain each observation flag. The input builder reconstructs player slots and incoming motion from snap-time and earlier tracking. It carries positions forward within the same player's play. The measured paths, observation flags and held-out future coordinates are stored separately from the starting states.

From the repository root, prepare the private arrays from the official source. The configured Max Window was 60 when these counts were produced. [StatsBomb tracking and charts](https://github.com/hudl/amf-open-data)

```powershell
$env:PYTHONPATH = "src"
python -m data.patriots_pretraining amf_open_data patriots_irl/data
```

The output directory contains `starts.npz`, `references.npz`, `records.json` and `coverage.json`. The coverage file reports each role's denominator and measured player-frames by split.
