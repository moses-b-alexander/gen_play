# Football GFlowNet

This project uses a football GFlowNet to generate the first two seconds of movement for all 22 players from the snap.

**[How the two football GFlowNets work](https://github.com/moses-b-alexander/gen_play/blob/research/gfn-1169301-60f/research/final/how-the-models-work.md)** follows one receiver through the encoder, attention, latent SDE and action decoder, then explains how the yardage and role models train.

The **[role-pretraining appendix](https://github.com/moses-b-alexander/gen_play/blob/research/gfn-1169301-60f/research/final/how-the-models-work.md#appendix-how-role-pretraining-builds-a-reward)** follows a recorded snap through generated paths, whole-play donor transfers and receiver-only swaps. It shows how those comparisons become one terminal reward.
