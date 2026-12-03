# Comparing movement and football role rewards

Each fit uses the same 160 training plays, model architecture, one epoch and batch size four. Every comparison uses all 28 validation plays. There are 11 against Pittsburgh and 17 against Buffalo. Test trajectories do not enter tuning.

**Choose the motion settings.** Compare eight configurations. The reference uses learning rate 0.001, ten-frame error weight 0.30 and trajectory-balance weight 0.15. Six runs vary one setting at a time. The eighth uses a lower learning rate and balance weight with a stronger ten-frame penalty. Select the lowest validation path energy at training seed 31. All models use the same four draw indices and sampling seed 8063.

**Choose a role reward.** Hold those motion settings fixed and train the original role reward plus 16 alternatives. Compare early and late line spacing, nearest-opponent continuity, receiver separation, coverage closing, travel, directional motion, combinations, and reward strength. Every profile is calibrated on training plays. Rank by validation role energy among fits whose path energy is within 2% of the matched yardage model or better. This threshold is a development choice.

**Check repeatability.** Refit the motion reference, selected motion setting, original role reward and leading alternative at initialization seeds 53 and 79. Identical configurations need only one fit per seed. Check both games and repeat finalist playback with a new sampling seed, 9209, and eight draws. A small advantage that reverses across seeds or opponents is insufficient evidence for preferring a role model.

**How to read the scores.** Path energy is the average distance of a sample from the recorded play, minus half the average distance between distinct samples. Distance is the root-mean-square player position error over measured future frames, in yards. Role energy uses the same arithmetic on line spacing, receiver separation and travel, standardized with training-only scales. Lower is better for both. The subtraction rewards diversity when the distribution also stays close to real plays. We report plain endpoint error, draw separation and football distances alongside them.

These comparisons address free-running movement after a known snap. The role proxies cannot identify the assigned blocker, coverage scheme or route on an individual play.
