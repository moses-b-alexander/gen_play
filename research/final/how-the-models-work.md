# How the two football GFlowNets work

This guide follows the released checkpoints at `9382961` and compares them with the author's original `1169301`. Both models generate two seconds of motion for all 22 players from one starting formation. The central change is the meaning of a decoder output. If a receiver just moved three inches upfield, the forward policy starts its next prediction at another three inches upfield. It reads the formation and recent movements, predicts how much to adjust that displacement, predicts how uncertain the adjustment is, and takes a draw. The resulting motion becomes part of the history used on subsequent ticks.

The one-step Gaussian negative log likelihood teaches this prediction. The code also uses a six-frame distribution score, a ten-frame signed-error loss, and a GFlowNet trajectory-balance loss. Only the last of these sees the terminal football reward.

**Reading path.** Sections 1–3 follow one receiver through both checkpoints in yards. Sections 4–6 open the encoder, attention and SDE. Sections 7–9 follow the rewards and gradients through a real training batch. Sections 10–11 compare the original design with the revision and explain what the experiments establish. The [role-pretraining appendix](#appendix-how-role-pretraining-builds-a-reward) follows one recorded snap through all three kinds of alternatives and into the GFlowNet's terminal reward.

## 1. What “the two models” means

There are two experiments, two policy directions in each experiment, and two Python classes worth knowing.

| Name | What it does | When it runs |
|---|---|---|
| Yardage checkpoint | A GFlowNet with a positive terminal reward derived from recorded yards gained | Training and generation |
| Role checkpoint | A separately initialized GFlowNet with a positive terminal reward measuring how typical players' movements and spacing are | Training and generation |
| Forward policy, $P_F$ | Produces the distribution of the next displacement for every player | Training and every generated tick |
| Backward policy, $P_B$ | Scores the recorded displacement from the successor state's perspective | Training the balance objective |
| `ResearchPF(PF)` | Uses the original encoder → latent SDE → decoder, then converts its raw outputs to a velocity-centered Gaussian | Both policy directions, with separate weights |
| `MotionBalance(TBGFlowNet)` | Calls the policies on recorded plays and constructs the scalar training loss | Training |

Each checkpoint holds a complete forward and backward network. Each network covers all 22 players. Offense and defense have separate branches and output heads. Players on a side share the heads. A tackle and a receiver can receive different distributions because their own features and interactions produce different latent vectors. At generation a checkpoint uses its forward network alone. The “role proposer” is another saved checkpoint with an earlier job in coefficient fitting. It finishes that job before either final generator trains.

```mermaid
flowchart TD
    A["Current 22-player state and earlier frames"] --> B["Bounded attention and GRUs over lag offsets"]
    B --> C["Combine teammate and opponent information"]
    G["Play context and frame clock"] --> D["Global/player gate"]
    C --> D
    D --> E["Per-player latent SDE"]
    E --> F["Offense or defense decoder head"]
    F --> H["Mean correction and standard deviation"]
    A --> V["Incoming movement of this player"]
    V --> J["Velocity-centered Gaussian"]
    H --> J
    J --> K["Draw one displacement per player"]
    K --> L["Update positions, velocities and accelerations"]
    L --> A
```

| Fitted setting | Yardage | Role |
|---|---:|---:|
| Forward parameters | 911,009 | 745,705 |
| Player, play and final latent width | 32 | 24 |
| Attention heads × features per head | 4 × 8 | 4 × 6 |
| Teammate lag offsets in frames | 3, 6 | 3, 6, 9 |
| Opponent lag offsets in frames | 3, 6 | 3, 6, 12 |
| SDE hidden layer width | 24 | 16 |
| Epochs and optimizer updates | 3 and 120 | 6 and 240 |
| Fixed training $\log Z$ | 4.57671 | 4.80805 |

Both fits used the same 160 training plays, 30 Hz, 60 movement steps, batch size four, seed 31, learning rate 0.001 and four loss weights. Their network sizes and schedules were selected separately in the earlier validation search. A difference between the two checkpoints therefore combines the reward, architecture settings and amount of training. [Fit receipts](fit-receipts.json) · [Policy subclass](../../src/ai/research_policy.py) · [Training entry points](../../src/ai/train.py)

## 2. What a state and an action mean

Index the 61 physical observations by $t=0,\ldots,60$. Frame 0 is the latest tracking instant available by the annotated snap. There are 60 gaps between those observations. The training container adds a source row before them and a sink row after them, giving 63 rows. Neither boundary is a football movement.

For a player, write $p_t=(x_t,y_t)$ for position. The physical state contains two backward differences:

$$
v_t=p_t-p_{t-1},\qquad b_t=v_t-v_{t-1}.
$$

The target at this state is the **outgoing** displacement $a_t=p_{t+1}-p_t$. Both $v_t$ and $a_t$ represent movement over one tracking tick. The code calls $b_t$ acceleration. It is the change in that movement from tick to tick. Multiply a displacement in yards per tick by 30 to get yards per second. There is no additional factor of 30 in the position update.

A training batch has physical state shape `[61, 4, 22, 48]`. Each row has 28 play-level fields and 20 player fields. The play fields include down, yards needed, game clock, score, timeouts, field location and personnel-derived formation features. The player fields include role, position, velocity, acceleration and side. Incoming motion at frame 0 comes from tracking available by the snap. The 22 players have stable slots for the continuation, with defense first and offense second. Missing positions carry the last available measurement and retain an observation flag for training. The forward sampler receives the anchor, without the eventual yardage or future recording.

The offense moves toward positive $x$. Positions are relative to the snap origin. Internally $x$ is divided by 100 yards and $y$ by $80/3$ yards. A numeric change of 0.001 therefore means 0.100 yard in $x$ and about 0.0267 yard in $y$. The worked examples convert both axes back to yards. [Window construction](../../src/data/season_windows.py) · [State and action fields](../../src/ai/constants.py) · [Verified inputs](verified-inputs.json)

## 3. The Gaussian head, with a real receiver

### What the network gets for free

For each axis $j$, preparation computes a fixed scale $s_j$ on the training plays. It takes the root mean square of $a_{t,j}-v_{t,j}$ over eligible players and ticks. This measures how much the next movement typically differs from the incoming movement. It is pooled across positions and teams, with a separate value per axis. Both checkpoints store the same scales.

| Per-tick quantity in yards | Downfield $x$ | Lateral $y$ |
|---|---:|---:|
| Fitted scale $s$ | 0.007855 | 0.009159 |
| Maximum magnitude of learned mean correction, $4s$ | 0.03142 | 0.03664 |
| Range of predicted standard deviation, $0.4s$ to $1.6s$ | 0.00314–0.01257 | 0.00366–0.01465 |

The decoder takes a player's latent vector and emits two mean logits $m=(m_x,m_y)$ and two scale logits $q=(q_x,q_y)$. The original decoder applies its tanh displacement limits and sigmoid standard-deviation limits. The wrapper divides out the former and rescales the latter. Composing the two code blocks gives the actual forward law. Products are coordinatewise, and $\epsilon$ is a standard-normal action draw:

$$
\mu_t=v_t+4s\tanh(m_t),\qquad
\sigma_t=s\,[0.4+1.2\operatorname{sigmoid}(q_t)],\qquad
a_t=\mu_t+\sigma_t\epsilon_t.
$$

The original head's linear weights start tiny and its biases start at zero. Near that initialization, $\tanh(m)\simeq0$ and $\operatorname{sigmoid}(q)\simeq0.5$. The policy begins near “continue moving as you were, with typical variation in the change.” If $v_t$ is large, the predicted movement can be large. The bound applies to the correction to its mean. The sampled action has Gaussian tails. The bound also limits how strongly the head can deliberately predict a sudden cut in one tick.

### One actual calculation

Consider the receiver in zero-based slot 20 of training play `3167f371-5117-4806-9389-e72c24b9d65a`, Houston at New England in 2018. At the start his snap-relative position was $(-0.9000,+10.7100)$ yards. His incoming motion was $(+0.0300,-0.0100)$ yards per tick. The next *recorded* move was $(+0.0300,0.0000)$. The recording supplies the training label.

Each saved forward policy was evaluated on that start on CPU, with dropout disabled and seed 31 for the latent SDE. The yardage model gave $\tanh(m)=(0.10553,0.00112)$ and $\operatorname{sigmoid}(q)=(0.48043,0.47793)$. Its downfield calculation is small enough to do by hand:

$$
\mu_x=0.0300+4(0.0078546)(0.10553)=0.033316,\qquad
\sigma_x=0.0078546[0.4+1.2(0.48043)]=0.007670.
$$

Choose an illustrative action-noise vector $(+0.5,-1.0)$ for both heads. The head outputs below were measured. The noise vector was chosen to make the arithmetic visible.

| Yards per tick | Yardage checkpoint | Role checkpoint |
|---|---:|---:|
| Incoming motion | $(0.03000,-0.01000)$ | $(0.03000,-0.01000)$ |
| Predicted mean | $(0.03332,-0.00996)$ | $(0.03296,-0.01049)$ |
| Predicted standard deviation | $(0.00767,0.00892)$ | $(0.00766,0.00867)$ |
| Illustrative sampled movement | $(0.03715,-0.01888)$ | $(0.03679,-0.01915)$ |

Under the yardage draw his new position becomes $(-0.86285,+10.69112)$. His new velocity field becomes $(0.03715,-0.01888)$. His new acceleration field becomes $(0.00715,-0.00888)$, the draw minus the incoming movement. **The sampled action moves him exactly once.** Those new fields enter the next prediction.

Small corrections can bend a route. If a mean correction of 0.01 yard per tick persists in one direction for ten generated ticks, velocity changes by 0.10 yard per tick by the tenth tick. Relative to continuing the original velocity, the position difference sums to $0.01(1+2+\cdots+10)=0.55$ yard. The interesting learned decision is when to sustain, reverse or stop a correction. [Original decoder](../../src/ai/decoder.py) · [Action parameterization](../../src/ai/research_policy.py) · [Sampling loop](../../src/ai/motion_sampling.py)

## 4. What the encoder reads at one football tick

Imagine the role model predicting a receiver at tick 12, roughly 0.4 seconds after the start. Its offensive-teammate branch uses the 11 current offensive players as queries. It reads those same 11 players at ticks 9, 6 and 3 as three separate sets of keys and values. Its offensive-opponent branch again queries with current offensive players and reads the defense at ticks 9, 6 and 0. A defender has the analogous defensive branches. The most recent opponent information here is three frames old. Later self-attention can mix current-side information. This is the specific information asymmetry in the forward architecture.

For each side, relationship and lag, the encoder constructs six views of the player state:

| View | Values used |
|---|---|
| Role | One-hot position code |
| Acceleration | Downfield and lateral change in movement |
| Velocity | Incoming downfield and lateral movement |
| Position | Snap-relative downfield and lateral position |
| Downfield channel | Downfield acceleration, velocity and position |
| Lateral channel | Lateral acceleration, velocity, position and absolute lateral position |

Each view has learned projections and feature processing around its own attention call. The same receiver can participate differently in role, velocity and position comparisons. Each branch's eleven candidate players supply keys and values. There is no preassigned receiver–corner or guard–tackle pairing.

**At the snap**, every requested lag precedes the first model frame. The code supplies a zero raw lag tensor. Learned projections can map the zeros to a common vector. If all eleven values are identical, changing the query gives almost the same weighted average whatever weights it chooses. Carrying the player's projected query through a residual connection preserves a route for his current role and kinematics. His incoming velocity also reaches the Gaussian center directly. Pre-snap tracking thus supplies initial velocity and acceleration even though the lag bank starts empty. [Encoder blocks and lag assembly](../../src/ai/encoder.py) · [Single-frame implementation](../../src/ai/motion_sampling.py)

## 5. Inside the attention, GRU and global gate

**The bounded attention is the author's kernel.** For one head, let $Q_i$ be the projection of query player $i$, and $K_j,V_j$ the projections of candidate player $j$. The feature map is coordinatewise $\phi_T(u)=1+\cos(u/T)$. The query and key have separate learned per-head temperatures. Each is $0.8[1.5+\operatorname{sigmoid}(\tau)\tanh(t_h)]$, where $t_h$ is trainable and configured $\tau$ is 0.2. Each feature-map coordinate lies in $[0,2]$. This is a cosine applied coordinate by coordinate before a dot product.

At evaluation, set $c_{ij}=\phi_{T_q}(Q_i)\cdot\phi_{T_k}(K_j)$. The head returns

$$
h_i=\sum_j \frac{c_{ij}/\sqrt{d_h}}{\sum_\ell c_{i\ell}+10^{-6}}\,V_j .
$$

During training dropout acts on the numerator. The denominator uses the unscaled affinities, so the evaluation weights sum to approximately $1/\sqrt{d_h}$. That matters for the size of the aggregate relative to the residual. Heads are concatenated and projected by $W_o$. The current **input query embedding** is added to this result. The query, key and output projections use spectral normalization. Bounded affinity is a property of the formula. Whether fitted affinities distinguish particular opponents is a separate empirical question.

**The tensor repair was independent of the kernel.** A single attention problem must contain eleven queries and eleven keys for *one play at one tick*. At training there can be 61 times and four plays packed together. The original code reshaped adjacent memory as if side/player and time/batch already appeared in a different order. The output also needed a true permutation when reassembling the heads. A reshape can give the expected dimensions while assigning the wrong player to a row. The revised encoder explicitly groups `[frame × batch, side, player, feature]`, transposes to the attention API's order, and restores the identities on output. The isolation test compares one call on six packed fields with six separate calls and checks that corresponding results agree. [Attention implementation](../../src/ai/attender.py) · [Encoder routing](../../src/ai/encoder.py) · [Isolation test](../../tests/test_motion.py)

**From six views to one vector per lag.** After feature attention, the encoder sums acceleration, velocity and position embeddings. It separately sums the downfield and lateral embeddings, concatenates the two results, and passes them through kinematic projections. It adds a sigmoid-transformed role embedding. Inside `apply_role_gate`, the combining operation is addition of a role-dependent vector. A second self-attention mixes the resulting vectors across the current side's eleven players.

**What the GRU remembers.** There are four recurrent branches per policy: offensive teammate, offensive opponent, defensive teammate and defensive opponent. For a fixed frame and player, a GRU processes lag vectors in order of increasing offset. In the role-model opponent example that is the evidence from 3, then 6, then 12 ticks back. Its hidden state carries information from one lag into processing the next. The readout projects *all* GRU outputs, computes a featurewise softmax over lags, mixes those weights with a learned uniform component, and pools the outputs. The GRU starts afresh at the next football frame. Across football frames the persistent memory is the physical state history. This is where the implementation differs from a recurrent state-space model that carries a learned hidden state through an entire play.

**How context changes a player's prediction.** The projected teammate and opponent summaries are multiplied coordinatewise, given a small $10^{-6}$ offset, and processed into a local vector $w$. A separate play encoder reads context once from the start. It includes game situation and formation descriptors learned from counts of players at each position in the training set. Those descriptors are distance to the nearest personnel cluster and entropy of cluster affinities. The play MLP excludes exact snap-$y$ and retains hash-location flags. A sinusoidal frame encoding and a post-snap embedding join the play embedding to make $g$. The optional player-slot identity embedding is disabled.

In the global/player gate, $u=\operatorname{sigmoid}(U_{\rm side}(g))$ filters the coordinates of $w$. The branch output before its final projection is

$$
w+W_1(g)+W_{2,\mathrm{side}}\!\left(\tanh\!\left[T\, V_{\mathrm{side}}(w\odot u)\right]\right).
$$

There are three paths: local player information, shared play context, and their interaction. The research version computes $T$ using the norm of **this player's vector at this frame**. The original gate used one norm over the packed tensor, so an unrelated play or time could change its temperature. Its floor is now $F=2\operatorname{sigmoid}(d/\max(\|w\|_2,10^{-8}))$ and $T=F+(2-F)\operatorname{sigmoid}(\tau_{\rm gate})$. Each player's output is a 32- or 24-dimensional vector ready for the SDE. [Encoder stages](../../src/ai/encoder.py) · [Play features](../../src/ai/play_encoder.py) · [Research switches](../../src/ai/research_policy.py)

## 6. What the SDE integrates, and where diversity enters

Take the vector for one player at one football tick. Call it $h_0$. It is the initial condition of a short stochastic differential equation in **latent time** $u\in[0,1]$:

$$
dh=f_\theta(h)\,du+g_\theta(h)\odot dW_u .
$$

The drift $f$ and diagonal diffusion $g$ are separate learned networks. In both final configurations each consists of a linear layer, GELU, another linear layer, then tanh. The final layer of each starts at zero, so initially the transformation acts like the identity. The functions take the latent vector as input and have no explicit dependence on $u$. Training uses the adjoint implementation of an Euler solver. It requests outputs at $u=0$ and $u=1$, with nominal internal step 0.1. An Euler substep adds $f(h)\,\Delta u + g(h)\odot\sqrt{\Delta u}\,\xi$ with standard-normal $\xi$. The decoder reads the endpoint. The SDE's internal step size is independent of the camera's 1/30-second tick.

The SDE integrates each encoded player row separately. Players have already interacted in the encoder. The SDE can stochastically modify a receiver's representation, which can change his predicted correction and spread. It does not advance his field coordinates. At the next football frame his new physical history is encoded again and a new latent integration begins. The backward policy has separately learned dynamics and uses the same solver interval. It does not analytically invert the forward Brownian path. The original `DiffEq` and `Dynamics` source is unchanged between the two commits. The fitted widths and integration settings are configuration choices. [Latent integrator](../../src/ai/diff_eq.py) · [Learned drift and diffusion](../../src/ai/dynamics.py)

Three sources of randomness are easy to conflate:

| Source | Training | Generation | What it can change |
|---|---|---|---|
| Latent Brownian motion | On | On | Which latent reaches the head, hence both mean and scale |
| Dropout and extra latent-endpoint perturbation | On | Off | Regularization during fitting. The extra Gaussian perturbation scales with the row's latent standard deviation and anneals from roughly 0.1 to $10^{-6}$ over the scheduled updates. |
| Physical action Gaussian | The recorded action is scored under it | A fresh action is drawn from it | The actual movement that enters the next state |

Conditional on the particular latent endpoint, action noise is diagonal in $x,y$ and sampled independently across players. Marginalizing over latent Brownian paths can give a mixture of such Gaussians. Coupling also develops over time because players respond to a shared evolving field. The code evaluates densities conditional on a sampled latent realization. It does not compute an exact likelihood integral over all SDE paths. There is no explicit shared route assignment, collision solver, sideline clamp or discrete direction choice in the sampler. [Native policy](../../src/ai/pf.py) · [Autoregressive sampler](../../src/ai/motion_sampling.py)

**How much variation can momentum alone produce?** In the control with mean correction removed and $\sigma=s$, the next velocity is the previous velocity plus independent noise. A noise draw on the first tick affects the position on every remaining tick. For $T$ ticks the endpoint standard deviation per coordinate is $s\sqrt{T(T+1)(2T+1)/6}$. At $T=60$ this is about **2.13 yards downfield and 2.49 yards laterally** using the fitted scales. This is an analytic property of the control. It explains why visibly diverse samples alone cannot establish that the model learned diverse football routes. The learned feedback in the actual model changes this calculation.

## 7. How a recorded play trains the policies

### Two different passes through time

**During training**, each batch contains complete recorded plays. The forward policy sees the recorded state and its allowed earlier lags for each prediction. If it makes a bad prediction at tick 12, tick 13 still uses the recorded state. This is **teacher forcing**. Training can compute many ticks together without giving the forward policy the future as input. **During generation**, tick 13 uses the sampled state produced at tick 12. An early mistake changes later inputs. This difference matters even when the fitting code and sampler use the same action law.

The backward policy looks at the transition from its destination. For a recorded edge $t\to t+1$, both policies score the same signed displacement $a_t$. The forward baseline is $v_t$. The backward baseline in the successor state is $v_{t+1}-b_{t+1}$, which equals $v_t$ by construction. This avoids centering the backward Gaussian directly on the recorded answer $v_{t+1}=a_t$. Its **encoder** can still see the destination velocity and uses reverse-direction lags toward later recorded frames. It has genuine hindsight. That richer conditioning changes the balance training signal. The forward sampler has no call to the backward policy.

### Four terms produce one optimizer step

| Term | Question it asks | Which networks receive its gradient? |
|---|---|---|
| One-step likelihood | How much density did the predicted Gaussian assign to the next recorded movement? | Forward mean and scale, and the encoder/SDE feeding them |
| Ten-frame signed error | Did small mean errors keep pushing in the same direction? | Forward mean and shared upstream layers |
| Six-frame Gaussian CRPS | Is the distribution of accumulated movement calibrated over a short interval? | Forward mean and scale, and shared upstream layers |
| Physical trajectory balance | Is the recorded path's forward/backward log-density ratio consistent with its terminal reward and partition constant? | Both forward and backward networks |

**1. One-step likelihood.** For each observed coordinate of each physical transition the code averages

$$
L_{\rm step}=\tfrac12\left((a-\mu)/\sigma\right)^2+\log(\sigma/s).
$$

This is Gaussian negative log likelihood with constants removed. Subtracting $\log s$ changes the displayed value and leaves the gradients unchanged because $s$ is fixed. Two derivatives explain what is learned:

$$
\frac{\partial L}{\partial\mu}=\frac{\mu-a}{\sigma^2},\qquad
\frac{\partial L}{\partial\log\sigma}=1-\left((a-\mu)/\sigma\right)^2.
$$

A miss pushes the mean toward the observation. A miss wider than the predicted sigma pushes the scale upward. A smaller miss pushes it downward. The log term makes an indiscriminately broad Gaussian expensive. The head's bounds limit both responses. The model shares parameters across many training examples, so it must learn where wider uncertainty is repeatably warranted.

**2. Ten-frame signed error.** For a given player's coordinate and each overlapping ten-step window, sum $(\mu_t-a_t)/s$ across the window, square the result, and divide by 20. Average the valid terms and weight by **0.30**. Suppose each of ten means is high by $0.2s$. Their sum is 2, so this window contributes $2^2/20=0.2$ before its weight. Alternating errors of $+0.2s,-0.2s$ cancel in this term. The one-step likelihood still sees every miss. This is how the optimizer can distinguish a persistent directional bias from equally large errors that cancel. All ten means were computed on *recorded* histories.

**3. Six-frame displacement energy.** The code name is `displacement_energy`. The statistic is the **continuous ranked probability score (CRPS)** for one coordinate. For each nonoverlapping block of six transitions, define a predicted mean $M=\sum_t\mu_t$, a predicted standard deviation $S=(\sum_t\sigma_t^2)^{1/2}$ and an observed displacement $Y=\sum_t a_t$. The approximation treats the action innovations as independent conditional on the supplied recorded histories. For two independent draws $X,X'$ from $\mathcal N(M,S^2)$ the score is

$$
\operatorname{CRPS}=\mathbb E|X-Y|-\tfrac12\mathbb E|X-X'|.
$$

The first term wants draws close to the recording. The second accounts for the distribution's own spread. Together they penalize a distribution that is too narrow or too broad. The implementation uses the exact Gaussian expression, divides by $s\sqrt{6}$, averages eligible coordinates, and weights by **0.25**. It needs no Monte Carlo draws. “Stride 6” partitions the 60 moves into ten blocks *on every update*. It is independent of the role reward's 10-frame measurement cadence and the ten-step sliding mean-error term. It does not model how a sampled error at step one would change the predicted means at steps two through six.

**4. Physical trajectory balance.** For one recorded play let $R$ be its scalar terminal football reward. For each measured player-transition the two spatial log densities are added. Over the 60 physical moves sum the forward log densities and subtract the backward ones. The residual for a fixed-length play is

$$
r=\log Z+\sum_{t,i\;\mathrm{valid}}\big[\log P_F(a_{t,i}\mid\text{forward history})-\log P_B(a_{t,i}\mid\text{backward history})\big]-\log R.
$$

If the residual is positive, reducing it can lower forward density or raise backward density for the path. Raising the path reward lowers the residual at fixed policies. This is the mechanism by which reward changes the update. No step tells an individual guard which direction to move. All 22 players and all 60 steps contribute to the same play-level balance residual.

This exposes a credit-assignment problem in the original objective. Suppose the forward log density assigned to one receiver's recorded move rises by 0.4 and the density for a different player's move falls by 0.4 in log units. Their changes cancel in the summed path residual. A corresponding change in the backward scores can also offset a forward change. The balance equation constrains a path ratio, but offers little guidance about which individual Gaussian should improve on this example. The direct forward loss gives the receiver's actual outgoing displacement its own gradient even when changes elsewhere cancel in balance.

The original GFlowNet infrastructure supplies a Huber loss on $r$, quadratic near zero and linear for a large discrepancy. The research adapter excludes moves to/from sentinel rows and unobserved player transitions. For these equal-length, four-play batches the Huber threshold is $4\times63+1=253$. The term in the total loss is **0.50** times the mean Huber value divided by $253\times60\times22$, up to a numerical epsilon. Thus 0.50 is a multiplier on a heavily normalized term. It does **not** denote 50% of training. $\log Z$ is fixed as the log of the sum of terminal rewards on the 160 training trajectories. It is one empirical training constant shared across snaps. Multiplying every training reward by the same positive number shifts both $\log Z$ and $\log R$ equally and leaves the residual unchanged. Relative differences between the plays' rewards are what this term can transmit.

The one-step and balance masks require observed movement endpoints. The short-interval losses require an intact block for that player. Training-scale calibration also checks the predecessor where it is available in the window. A measured target can still be conditioned on previously carried positions. One AdamW update backpropagates the total loss, clipping the full forward and backward parameter gradients separately to norm 1. The frozen role coefficients and fitted motion scales receive no optimizer updates. [Exact four-term implementation](../../src/ai/motion_training.py) · [Huber normalization](../../src/gflownet/base.py) · [Forward/backward density indexing](../../src/gflownet/prob_calculations.py) · [Optimizer](../../src/ai/train.py)

### What the four terms actually added up to

A CPU replay used the first four UUIDs in sorted order from the strict training split, calibrating on all 160 as in the fits. The saved networks ran in evaluation mode, with latent randomness seeded at 123 per arm and no optimizer update. The table gives each term's **weighted contribution**. An independent sum agreed with the actual loss to within $5\times10^{-8}$ for both checkpoints.

| Four-play training batch | One-step likelihood | Ten-frame error | Six-frame CRPS | Trajectory balance | Total |
|---|---:|---:|---:|---:|---:|
| Yardage | 0.549538 | 0.148621 | 0.118591 | 0.000142 | 0.816892 |
| Role | 0.551490 | 0.148320 | 0.118343 | 0.000050 | 0.818203 |

The small balance value describes this batch at these fitted weights. It does not measure the size of its gradient, its cumulative influence during training, or which generator produces better plays. The values do show concretely why reading the four nominal loss weights as percentages would give a misleading picture.

## 8. What makes the yardage and role rewards different

### Yardage

Let $G$ be the charted yards gained on the **entire recorded play**. The native terminal value for these windows is $R_{\rm yards}=\operatorname{sigmoid}(G/10)$. A zero-yard play receives 0.5, a ten-yard gain about 0.731, and a ten-yard loss about 0.269. Longer gains continue to increase reward with diminishing sensitivity. All four motion-loss computations operate on the first two seconds. A completion or tackle several seconds later can therefore help determine the terminal label of an early window. The same opening could have led to different outcomes.

Yardage is meaningful football supervision, but it gives one outcome to a whole recorded path. A hypothetical sampled continuation has no charted yardage. This implementation has no ball flight, completion model or outcome predictor to manufacture one. During generation the forward policy draws from its trained head at each tick.

### Role reward

The role version can give a value to any path with the required positions and roles. It measures five things for each of QB, WR, TE, RB, OL, DB, LB and DL. They are mean signed downfield displacement, mean absolute net lateral displacement, mean travel distance along sampled points, and early and late changes in distance to the nearest relevant opponent. The early interval covers the first second and the late interval the second second. Both gap changes use the starting distance as their reference. With the chosen cadence the measured frames are 0, 10, 20, 30, 40, 50 and 60. For OL the opponents are DL. For WR they are DB. The nearest eligible opponent may change during a play.

For feature $j$, fit a typical value $m_j$ (median), a scale $d_j=\max(\mathrm{IQR}_j/1.349,0.25\text{ yard})$, and a neutral cost for missing measurements using external fitting plays. Compute $z_j=|f_j-m_j|/d_j$. Its cost is Huber-shaped: $z_j^2/2$ up to 1, $z_j-1/2$ above 1, capped at 5. Missing features use their external-training expected cost. With 40 nonnegative weights summing to one, the frozen football reward is

$$
R_{\rm role}=\exp\!\left[-0.5\sum_{j=1}^{40}w_j C_j\right].
$$

A receiver who gains much more separation than typical can incur a penalty just as one who gains far too little can. Offensive-line gap weight measures typical spacing change among the recorded examples. It does not identify whom a guard was assigned to block. The code produces **one positive terminal reward per play**, including for the role model.

**Where the weights came from.** For the published checkpoints, 254 eligible 2017/2019 plays from 22 Patriots games supplied the external training demonstrations. A small native yardage proposer trained from scratch on those plays generated alternatives. In each comparison the fitter saw the real continuation and four alternatives. It estimated which feature costs helped identify the real one. The objective gave 3/8 of its mass to alternatives from the external proposer, 3/8 to complete continuations borrowed from other external training games, and 1/4 to swaps of one role group at a time. The historical 2018 yardage generator had supplied alternatives in an earlier experiment. The corrected published coefficients use the separate external proposer.

In a comparison the relative probability of selecting candidate $k$ is proportional to $\exp[-\beta\sum_j w_j C_{kj}]$. Regularization pulls weights toward uniform; each has a minimum of 0.125% of the total. The 71 external development plays selected stride 10, preference temperature $\beta=3$ and shrinkage 0.015. The 48 audit plays were used after selection. The preference temperature belongs to the comparison fit. The downstream reward strength is the separate factor 0.5 in $R_{\rm role}$. The resulting 40 weights are frozen before the 2018 role policy trains. The largest is late WR–DB separation change at 16.28%, followed by late DL–OL spacing change at 13.04%. Their meaning depends on the fitted medians and scales as well as the coefficient values. [Reward measurements and opponent groups](../../src/ai/all_role_reward.py) · [Preference fitting](../../src/fit_all_role_irl.py) · [All weights by position](leakage-review.md) · [Exact medians, scales and weights](all-role-fit.json)

For the four plays in section 7, the yardage rewards were 0.579, 0.596, 0.500 and 0.310. The role rewards on those same recordings were 0.502, 0.821, 0.869 and 0.810. The fourth play is a good example: an unfavorable yardage label can coexist with typical early geometry. The direct movement targets are identical under both labels. Only the terminal balance target and its training-set normalization change directly with the reward. The independently chosen widths and lags add further differences between the released arms.

**Study version.** The checkpoints described here are the published Patriots-*game* fits with 160 downstream training plays, covering both offenses. A separate Brady-at-quarterback study has prepared 154 external fitting plays and 79 downstream training plays. Its plan calls for a fresh external proposer using only the 154 and fresh coefficients. Neither the old 160-play yardage generator nor a 79-play downstream generator belongs in that pretraining path. The numerical examples in this guide belong to the published checkpoints.

## 9. Three meanings of “energy”

| Quantity | Object being scored | Units and interpretation |
|---|---|---|
| Gaussian negative log likelihood | One recorded action coordinate, given its predicted mean and scale | A log-density loss. Its training gradient teaches accuracy and uncertainty at the next tick. |
| Training `displacement_energy` | A marginal distribution for accumulated displacement over a six-step teacher-forced block | Gaussian CRPS divided by a training scale. It contributes gradients every optimizer step. |
| Evaluation `path_energy` | A set of complete, independently generated continuations from the same snap | Yards. It compares whole simulated paths with the recorded future and with one another. It was used in historical evaluation and model selection. |

For the path score take draws $X_1,\ldots,X_K$, one recording $y$, and a distance $D$ defined as the root mean square of the 2-D positional errors over measured future player-frames. Compute the mean of $D(X_i,y)$ and subtract half the mean of $D(X_i,X_j)$ over distinct pairs. A deterministic model's pairwise term is zero. Very dispersed but implausible draws also tend to increase the first term. This is the multivariate relative of the six-frame CRPS. It operates on genuinely free-running trajectories where early draws influence later predictions. **Reading an evaluation energy of 1.2 yards as a Gaussian negative log likelihood would give it the wrong meaning and units.** [Training score](../../src/ai/motion_training.py) · [Whole-path evaluation score](../../src/ai/tuning_metrics.py)

## 10. What changed from the original, and why it mattered

| Part | At `1169301` | In the released research fits | Practical consequence |
|---|---|---|---|
| Model family | Custom football PF/PB, lag streams, bounded attention, GRU, context gating, latent SDE, Gaussian decoder | Same family. `PF`, `Decoder`, `DiffEq` and `Dynamics` have identical source at the two revisions. | The comparison concerns how the original model is wired, parameterized, trained and run. |
| Tensor routing | Flattening and reshaping could reassign fields/players on the way into and out of attention. | Explicit field/side grouping and an actual axis permutation. | A player's attention can be interpreted within one play and frame. |
| Early-frame identity | Current observations queried delayed values. With only padding, the values a player could retrieve were identical. | An own-query residual carries current-player information past attention. | Two receivers can retain different signals before any lag exists. |
| Global gate | One norm over a packed player/time/batch tensor affected temperature. | A norm per player and frame. | A different batch neighbor cannot alter that gate temperature. |
| Physical action target | Raw positive-period position differences were attached to their arrival row. | Explicitly construct the displacement **leaving** each state. | A forward prediction is scored on what happened next. |
| Action head | Small, nearly zero, directly parameterized displacement mean. | Same linear heads, interpreted as a bounded correction to incoming motion and a scale relative to observed residual motion. | Smooth movement is available at initialization. The fit can spend capacity on turns, braking and acceleration. |
| Objective | Trajectory balance tied a whole-path density ratio to terminal reward. | Balance on physical measured transitions, plus one-step likelihood, ten-step error and six-step CRPS. | A model can receive specific feedback for a receiver's lateral move 0.4 seconds into a play. |
| Visualization and generation | The historical slider evaluated a tensor of recorded states, sampled actions on it, then accumulated them for display. | The research sampler starts at the anchor, samples once, updates all physical state fields, and repeats 60 times. | A smooth displayed path can now be tested as an actual autonomous continuation. |

The conspicuous **whole-team drift in the later `ee3c27e` rework** had a separate cause. That rework used a gain based on the pooled dispersion of a side's initial decoder outputs. It amplified a small signed mean along with the variation. In one matched reproduction the gains were about 286 for offense and 278 for defense. This mechanism belongs to that later rework. The original parent's weak lateral motion, the later rework's team-wide translation, and the appearance of nearly stationary players after rollback need different explanations. Removing the pooled gain addressed the collective motion. It could not, by itself, align the training target, supply persistence, or turn the old slider into a feedback loop. [Original model revision](https://github.com/moses-b-alexander/gen_play/tree/11693016fd6c3fc850b9fe353de8e4de912093cb) · [Later rework](https://github.com/moses-b-alexander/gen_play/commit/ee3c27ed5f39279a6ab323e6c456950ec0b5eff7)

## 11. What you can learn from the results

**The strongest design lesson is to test the contract around the network.** Pick one actual player and three consecutive positions. Write down what the network knows at the middle frame, which two positions define the target, and which state will be fed back if it draws a different movement. You can catch the incoming/outgoing target error, a doubled displacement, or teacher-forced playback with a single example. Width, extra decoder layers and hyperparameter tuning cannot repair those contracts.

**Smoothness, individuality and tactical interaction are three different achievements.** The momentum control explains how smooth and varied paths can emerge from the physical recurrence alone. The query residual lets an individual player's observations influence his prediction at frame 0. To establish tactical interaction, perturb only the relevant opponent, preserve the receiver's own state and the noise draws, and check whether the predicted reaction changes appropriately. Those are three different experiments.

There is evidence for that distinction. In an **earlier revised checkpoint** on 22 historical starts, suppressing the learned mean correction moved sampled endpoints by 2.63 yards RMS. Removing the query residual moved them by 2.66 yards. Replacing the learned attention weights with uniform weights moved endpoints by only 0.009 yard. Disabling Brownian diffusion also moved them by 0.009 yard, while bypassing the entire SDE moved them by 0.077 yard. These were fixed-weight interventions on an older network. They show how much *that fitted network* used each component under those interventions. They do not establish that attention or diffusion is intrinsically unhelpful, or quantify their contribution in either current checkpoint.

**A football reward can rank plays differently and still have modest leverage over local actions.** One scalar reward enters a balance residual summed over up to 1,320 player-transitions. The other three losses see observed movements directly. In an earlier checkpoint diagnostic, swapping the entire reward changed the full forward-policy gradient by about 0.023% of its norm across eight matched training batches. That is a gradient measurement at the older weights. Section 7's table, by contrast, measures loss values at the two final checkpoints. Neither measurement establishes a reward-only effect on generated routes. Such an experiment would hold the widths, lags, epochs, initialization seeds and sampling conditions fixed and change only the terminal reward. [Historical gradient diagnostic](../paired-reward/forward-gradient.json)

**The most consequential repairs concerned action semantics and training signal.** The original design already supplied a way for recent players, opponents and play context to influence the output. A more expressive decoder could still help represent multimodal choices, but a deeper head would have faced the same row alignment, padding, credit assignment and rollout issues. One recording per snap supplies only one realized future. Multiple draws and a role reward can demonstrate variation and typicality. Identifying actual assignments or the range of valid alternative plays would require additional evidence.

The two published final checkpoints have verified weights and training provenance. The worked examples above use only training data. Whole-play quality numbers in the earlier reports belong to their earlier checkpoints. The author's native PF/PB pair remains the training architecture. At generation the forward policy runs the lagged GRUs, bounded attention, global/player gate, latent SDE and revised physical action head. Whether these particular final fits produce better tactical behavior remains an evaluation question. [Final fit and data audit](leakage-review.md) · [Historical paired results](../paired-reward-results.md)

## Appendix: How role pretraining builds a reward

The pretraining question is **“Given this starting formation and five candidate continuations, which one was recorded?”** The downstream training question is **“How much terminal reward should this entire recorded path receive?”** Pretraining turns the first question into a scoring rule that can answer the second one on a new play.

### A. What exactly is the target?

Take one external two-second snap, one family of alternatives, and a box containing five continuations. Each continuation has the same 22 starting positions and contains 60 movements. Candidate 0 is the recording. Candidates 1–4 come from the construction for that family. The target is the index **0**, equivalently the five-entry label $(1,0,0,0,0)$. The fitter computes 40 costs for every candidate using the same feature definitions. The values vary with the path. Every candidate is scored by the same weight vector. There is no coefficient for being first in the box.

A snap enters several separate boxes. There is one for generated alternatives, one for whole-play donor alternatives, and one for each eligible position group. A snap with all eight groups eligible therefore yields ten five-way comparisons. The recording is the positive in every box. A group qualifies when at least one of its players was observed at both endpoints. Over the whole fit, each training game has equal weight and each snap within that game has equal weight. Within a snap, 3/8 goes to generated alternatives, 3/8 to whole-play donors, and 1/4 is divided across the eligible role groups.

The label says **which continuation occurred**. No coach labeled the other four as bad plays. A donor might have been the right call, a generated path might be typical, and the recorded pass might have failed. The modeling assumption is narrower: features that repeatedly help distinguish the demonstrations from these particular alternatives are useful ingredients for a movement-based reward.

### B. How the alternatives are constructed

The following three examples use the **same fitting snap**, UUID `015898bb-ca7c-45c0-90b8-a2fa8528d01f`, Chargers at New England in 2017. All 22 players were observed throughout this window. Coordinates are in yards relative to the recipient's snap origin unless the donor's origin is specified. Receiver slot 13 started at $(-1.48,-11.24)$ and finished the recording at $(7.99,-14.21)$.

**1. Generate a new continuation for all 22 players.** A separate native yardage GFlowNet trained on the 254 external fitting snaps supplies four draws from the recipient's anchor. It starts with the recipient's measured roles, positions, incoming motion and game context. At each tick it samples a displacement for every player, updates the generated state, and uses that state for the next tick. In the four published-seed draws the receiver finished at $(-2.68,-14.88)$, $(4.41,-17.08)$, $(1.29,-13.05)$ and $(5.88,-12.09)$. Each option includes a full generated offense and defense. The coefficient fitter receives the paths. It does not receive proposed yards gained or a target score from the proposer.

The proposer can have encountered a **fitting** snap during its own training, as it did here. Its development and audit starts come from games excluded from its training. Draws are generated in stable play-ID order with a separate random stream for each split. Both published 2018 downstream policies are outside this process. [External proposer recipe](../../src/fit_external_role_proposal.py) · [Exact training membership and checkpoint](role-proposal-provenance.json)

**2. Borrow a coordinated movement from a different game.** The donor pool contains 185 fully observed external **training** plays. For each recipient, exclude its entire game. Rank the remaining donors by differences in personnel counts, with seeded random tie-breaking, and keep up to 64. For each shortlisted donor, solve a one-to-one player assignment separately within offense and defense. The pairing cost is snap-position distance in yards plus 25 for a position-code mismatch. A role mismatch is allowed at that cost. Sum the assignment costs, retain the best 16 if available, and draw four distinct donors from them. Only the starting formation and personnel enter the alignment cost. Being a donor also requires complete tracking of the ensuing window.

Let $p_i(0)$ be recipient player $i$'s start and $q_{j(i)}(t)$ the assigned donor player's path. The alternative uses

$$
\tilde p_i(t)=p_i(0)+[q_{j(i)}(t)-q_{j(i)}(0)].
$$

The first draw for this snap was donor `299e4bdf-d92e-451c-ade9-b73b28bf34b0` from New England at Buffalo. Its matched receiver started at $(-2.03,-10.56)$ and ended at $(7.31,-9.92)$ in the donor's coordinates. His displacement was $(+9.34,+0.64)$. Add that displacement to the **recipient's** $(-1.48,-11.24)$ and he finishes at **$(7.86,-10.60)$**. The same translation is performed at every frame for each of the 22 matched paths. The recipient's roles and initial locations stay fixed. Its formation can differ from the donor's, and the donor's first movement need not continue the recipient's incoming velocity. This is a constructed continuation with movements borrowed together from one real play.

**3. Borrow just one position group's movement.** Reuse the same four whole-play donor draws. For a WR choice, replace the recorded paths of **all** recipient WRs with the corresponding transferred paths. Keep every other recipient player's recorded path at every tick. In this snap the replaced slots were 13, 14 and 18. With donor draw 1, receiver 13 still finishes at $(7.86,-10.60)$. This time his defenders follow the recipient recording.

| Candidate at frame 60 | Receiver 13 endpoint | Nearest DB endpoint | Gap |
|---|---:|---:|---:|
| Recorded continuation | $(7.99,-14.21)$ | $(7.06,-16.37)$ | 2.35 yd |
| Whole-play donor draw 1 | $(7.86,-10.60)$ | $(9.60,-13.48)$ | 3.36 yd |
| WR-only swap using donor draw 1 | $(7.86,-10.60)$ | $(7.06,-16.37)$ | 5.83 yd |

That last row explains why the isolated swaps are informative. The borrowed receiver motion is identical in the last two rows, yet the spacing changes because the defender follows a different path. The fitter recomputes **all 40 features** on each hybrid. Changing WR paths can change the DB group's nearest-receiver measurement even though every DB coordinate stayed fixed. The endpoint gaps in the table concern one receiver at one instant. The actual late WR gap feature averages changes from the snap over eligible WRs at frames 40, 50 and 60. Its values for these three candidates were −1.080, −1.069 and −0.650 yards, respectively. [Donor selection, translation and role swaps](../../src/fit_all_role_irl.py) · [Feature measurements](../../src/ai/all_role_reward.py)

**What happens when tracking is missing?** Constructing an alternative fills a box with a hypothetical continuation. Filling a camera gap is a different operation. The data builder carries a player's last available position forward within that play and keeps the missing-observation flag. For comparisons, the real path and every alternative use the **recipient recording's observation mask**. For example, travel requires measured positions at the sampled instants. If a role-feature has insufficient observed support, all five candidates receive the same neutral cost for that feature, estimated on external fitting demonstrations. That common term cancels in the five-way choice. A fully visible donor cannot win merely because its camera saw more players. Recorded futures used for role swaps serve only to construct offline comparison examples. The final forward sampler still has to start at the snap and generate its own future.

### C. How a five-way label becomes a standalone scalar

For each candidate $k$, take its 40 measurements, convert them to the standardized, capped costs from section 8, and compute the weighted cost $D_k=\sum_j w_j C_{kj}$. Lower cost corresponds to movement closer to the learned external norms. Within a box, the fitted probability and loss are

$$
P(k\mid\text{box})=\frac{\exp(-3D_k)}{\sum_{m=0}^{4}\exp(-3D_m)},\qquad
L_{\rm choice}=-\log P(0\mid\text{box}).
$$

The table uses all 40 features, the published coefficients, and the three boxes above. The 3 in the formula is the **selected preference temperature** for this fit.

| Box for this one snap | Recorded cost $D_0$ | Four alternative costs, in draw order | Probability assigned to the recording |
|---|---:|---|---:|
| Generated team paths | 0.49051 | 1.88128, 0.40820, 0.83734, 0.71486 | 0.31656 |
| Whole-play donors | 0.49051 | 0.42020, 0.64802, 0.19878, 0.68049 | 0.17173 |
| WR-only donor swaps | 0.49051 | 0.58028, 0.75706, 0.65240, 0.79571 | 0.30970 |

In the whole-play donor box, two alternatives score more favorably than the actual recording. The target stays at index 0. If the recorded candidate repeatedly has lower cost on a particular feature than its plausible alternatives, increasing that feature's weight can reduce the training loss. Identical feature costs across a box convey no preference. The optimizer trades evidence across games and families, keeps the weights positive and summing to one, and penalizes large deviations from equal weights. Calibration uses 254 fitting plays. The 71 development plays choose the cadence, temperature and regularization. The 48 audit plays are reserved for checking the selected fit.

For downstream training, **discard the box**. Freeze the 40 weights, medians, scales, missing-feature costs, selected cadence and reward strength. A single path with cost $D$ now has terminal reward $R=\exp(-0.5D)$. For this recording that is $\exp(-0.5\times0.490513)=\mathbf{0.78250}$, whichever four alternatives surrounded it during fitting. The classification probability depends on its competitors; the terminal value depends only on the path, roles, measurement mask and frozen parameters. The two functions preserve the same within-box ordering. Their numerical values have different meanings.

### D. In what sense is this comparable to the yardage model?

| Setup question | Yardage arm | Role arm |
|---|---|---|
| What data does the final GFlowNet fit? | The 160 recorded 2018 trajectories and their masks | The same 160 trajectories and masks. The external alternatives do not become policy-training targets. |
| What supplies the terminal value on a recorded trajectory? | Charted whole-play yards $G$, transformed to $\operatorname{sigmoid}(G/10)$ | First-two-second player paths and roles, transformed to $\exp(-0.5D)$ by the frozen external fit |
| Where does the value enter? | Once per trajectory as $-\log R$ in balance, with $\log Z$ computed from its own training rewards | The same place, with $\log Z$ computed from the role rewards on those same plays |
| What supplies the other losses? | Recorded outgoing displacements and observation masks | Identical targets, masks and loss definitions |
| What is learned or used at generation? | Fresh forward and backward policies train; the forward policy generates from the snap | Fresh forward and backward policies train; the forward policy generates from the snap. The 40 coefficients are neither policy initialization nor a sampling-time filter. |

The logical bridge is the native GFlowNet's requirement for a positive scalar terminal value. Both constructions meet it. The architecture and balance equation can consume either value without assigning separate per-player rewards or changing the definition of an action. A uniform rescaling of all fitting rewards cancels between $\log Z$ and $\log R$. Differences in the **relative** values assigned to the plays can change the balance gradients.

The two sources encode different information. Yardage uses an observed event that may occur well after the window ends and has no known label for an unplayed continuation. The role rule learns a notion of typical motion from other seasons and can be evaluated on a hypothetical two-second path. Its meaning is conditional on the demonstrations, feature choices and alternatives used in fitting. Using a yardage-trained **external** proposer makes some contrasts football-specific. The proposer contributes neither its weights nor a yardage label to the final role policy. Both downstream arms start from scratch.

This establishes comparability **at the training interface**. The released checkpoints are two separately tuned systems: they share the data and loss recipe, while their widths, lags and epoch counts differ. A controlled reward-only comparison would use the same widths, lags, step counts, initialization seeds, batches and optimizer settings in both arms and switch the terminal-value function, including its corresponding $\log Z$. The examples in this appendix explain the construction without making a performance comparison. [Final training adapter](../../src/ai/motion_training.py) · [Fitting procedure](../../src/final_reward_fits.py) · [Published configurations](fit-receipts.json)
