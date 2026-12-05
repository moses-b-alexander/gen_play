# How the two football GFlowNets work

**The Yardage and Role models in the live viewer generate three seconds of motion for all 22 players from the snap.** Both use the author’s football GFlowNet from `1169301`, with the revised attention routing, action head and training losses described below. The central change is the meaning of a decoder output. If a receiver just moved three inches upfield, the forward policy starts its next prediction at another three inches upfield. It reads the formation and recent movements, predicts how much to adjust that displacement, predicts how uncertain the adjustment is, and takes a draw. The resulting motion becomes part of the history used on subsequent ticks.

The one-step Gaussian negative log likelihood teaches this prediction. The code also uses a six-frame distribution score, a ten-frame signed-error loss, and a GFlowNet trajectory-balance loss. Only the last of these sees the terminal football reward.

**Reading path.** Sections 1–3 follow one receiver through both checkpoints in yards. Sections 4–6 open the encoder, attention and SDE. Sections 7–9 follow the rewards and gradients through a real training batch. Sections 10–11 compare the original design with the revision and explain what the experiments establish. The [role-pretraining appendix](#appendix-how-role-pretraining-builds-a-reward) follows one recorded snap through both kinds of measured alternatives and into the GFlowNet's terminal reward.

## 1. What “the two models” means

There are two experiments, two policy directions in each experiment, and two Python classes worth knowing.

| Name | What it does | When it runs |
|---|---|---|
| Yardage checkpoint | A GFlowNet with a positive terminal reward derived from recorded yards gained | Training and generation |
| Role checkpoint | A separately initialized GFlowNet with a positive terminal reward measuring how typical players' movements and spacing are | Training and generation |
| Forward policy, $`P_F`$ | Produces the distribution of the next displacement for every player | Training and every generated tick |
| Backward policy, $`P_B`$ | Scores the recorded displacement from the successor state's perspective | Training the balance objective |
| `ResearchPF(PF)` | Uses the original encoder → latent SDE → decoder, then converts its raw outputs to a velocity-centered Gaussian | Both policy directions, with separate weights |
| `MotionBalance(TBGFlowNet)` | Calls the policies on recorded plays and constructs the scalar training loss | Training |

Each checkpoint holds a complete forward and backward network. Each network covers all 22 players. Offense and defense have separate branches and output heads. Players on a side share the heads. A tackle and a receiver can receive different distributions because their own features and interactions produce different latent vectors. At generation a checkpoint uses its forward network alone. The Role model’s reward coefficients are fitted separately from recorded player movements and frozen before policy training. Both policies start from scratch.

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
| Epochs and updates per policy direction | 3 and 57 | 6 and 114 |
| Fixed training $`\log Z`$ | 3.85297 | 4.05845 |
| Three-second checkpoint, SHA-256 prefix | `80b4152769ce` | `554c39921c26` |

Both fits used the same **74 Tom Brady / New England Patriots training plays** from ten 2018 games, batch size four, seed 31, learning rate 0.001 and the same four loss weights. Each epoch used 18 full batches and a final two-play batch. Whole games were held apart: 12 plays were reserved for development and 10 for testing. The viewer scores the eight test plays still live with the pass released by three seconds. The two arms use separately selected widths, lags and epoch counts. A difference in their scores therefore describes the configured systems. [Three-second training and sampling](https://moses-b-alexander.github.io/projects/football-play-generation/design.html#training) · [Policy subclass](../../src/ai/research_policy.py) · [Training entry points](../../src/ai/train.py)

## 2. What a state and an action mean

Let $`H`$ be the configured window length (`max_window`), counted in **movement intervals**. For these fits $`H=90`$ at 30 Hz. Frame 0 is the last measured instant before the annotated snap. Frames 1 through 90 are the future. This gives $`H+1=91`$ physical positions and $`H+3=93`$ stored rows per play when the training container adds its source and sink. Only the 90 gaps between physical positions are movement targets.

For a player, write $`p_t=(x_t,y_t)`$ for position. The physical state contains two backward differences:

```math
v_t=p_t-p_{t-1},\qquad b_t=v_t-v_{t-1}.
```

The target at this state is the **outgoing** displacement $`a_t=p_{t+1}-p_t`$. Both $`v_t`$ and $`a_t`$ represent movement over one tracking tick. The code calls $`b_t`$ acceleration. It is the change in that movement from tick to tick. Multiply a displacement in yards per tick by 30 to get yards per second. There is no additional factor of 30 in the position update.

For batch size $`B`$, the physical state tensor has shape `[H + 1, B, 22, 48]`, or `[91, 4, 22, 48]` in a full batch here. Each row has 28 play-level fields and 20 player fields. The play fields include down, yards needed, game clock, score, timeouts, field location and personnel-derived formation features. The player fields include role, position, velocity, acceleration and side. Incoming motion at frame 0 comes from tracking available by the snap. The 22 players have stable slots for the continuation, with defense first and offense second. Missing positions carry the last available measurement and retain an observation flag for training. The forward sampler receives the anchor, without the eventual yardage or future recording.

The offense moves toward positive $`x`$. Positions are relative to the snap origin. Internally $`x`$ is divided by 100 yards and $`y`$ by $`80/3`$ yards. A numeric change of 0.001 therefore means 0.100 yard in $`x`$ and about 0.0267 yard in $`y`$. The worked examples convert both axes back to yards. [Window construction](../../src/data/season_windows.py) · [State and action fields](../../src/ai/constants.py) · [Current model card](https://moses-b-alexander.github.io/projects/football-play-generation/design.html#model-card)

## 3. The Gaussian head, with a real receiver

### What the network gets for free

For each axis $`j`$, preparation computes a fixed scale $`s_j`$ on the training plays. It takes the root mean square of $`a_{t,j}-v_{t,j}`$ over eligible players and ticks. This measures how much the next movement typically differs from the incoming movement. It is pooled across positions and teams, with a separate value per axis. Both checkpoints store the same scales.

| Per-tick quantity in yards | Downfield $`x`$ | Lateral $`y`$ |
|---|---:|---:|
| Fitted scale $`s`$ | 0.007925 | 0.009294 |
| Maximum magnitude of learned mean correction, $`4s`$ | 0.03170 | 0.03718 |
| Range of predicted standard deviation, $`0.4s`$ to $`1.6s`$ | 0.00317–0.01268 | 0.00372–0.01487 |

The decoder takes a player's latent vector and emits two mean logits $`m=(m_x,m_y)`$ and two scale logits $`q=(q_x,q_y)`$. The original decoder applies its tanh displacement limits and sigmoid standard-deviation limits. The wrapper divides out the former and rescales the latter. Composing the two code blocks gives the actual forward law. Products are coordinatewise, and $`\epsilon`$ is a standard-normal action draw:

```math
\begin{aligned}
\mu_t &= v_t+4s\tanh(m_t),\\
\sigma_t &= s\,[0.4+1.2\mathrm{sigmoid}(q_t)],\\
a_t &= \mu_t+\sigma_t\epsilon_t.
\end{aligned}
```

The original head's linear weights start tiny and its biases start at zero. Near that initialization, $`\tanh(m)\simeq0`$ and $`\mathrm{sigmoid}(q)\simeq0.5`$. The policy begins near “continue moving as you were, with typical variation in the change.” If $`v_t`$ is large, the predicted movement can be large. The bound applies to the correction to its mean. The sampled action has Gaussian tails. The bound also limits how strongly the head can deliberately predict a sudden cut in one tick.

### One actual calculation

Consider the receiver in zero-based slot 20 of training play `3167f371-5117-4806-9389-e72c24b9d65a`, Houston at New England in 2018. At the start his snap-relative position was $`(-0.9000,+10.7100)`$ yards. His incoming motion was $`(+0.0300,-0.0100)`$ yards per tick. The next *recorded* move was $`(+0.0300,0.0000)`$. The recording supplies the training label.

Each saved forward policy was evaluated on that start on CPU, with dropout disabled and seed 31 for the latent SDE. The yardage model gave $`\tanh(m)=(0.05225,-0.00891)`$ and $`\mathrm{sigmoid}(q)=(0.50425,0.47832)`$. Its downfield calculation is small enough to do by hand:

```math
\mu_x=0.0300+4(0.0079253)(0.052247)=0.031656,\qquad
\sigma_x=0.0079253[0.4+1.2(0.504251)]=0.007966.
```

Choose an illustrative action-noise vector $`(+0.5,-1.0)`$ for both heads. The head outputs below were measured. The noise vector was chosen to make the arithmetic visible.

| Yards per tick | Yardage checkpoint | Role checkpoint |
|---|---:|---:|
| Incoming motion | $`(0.03000,-0.01000)`$ | $`(0.03000,-0.01000)`$ |
| Predicted mean | $`(0.03166,-0.01033)`$ | $`(0.03330,-0.01035)`$ |
| Predicted standard deviation | $`(0.00797,0.00905)`$ | $`(0.00801,0.00900)`$ |
| Illustrative sampled movement | $`(0.03564,-0.01938)`$ | $`(0.03731,-0.01935)`$ |

Under the yardage draw his new position becomes $`(-0.86436,+10.69062)`$. His new velocity field becomes $`(0.03564,-0.01938)`$. His new acceleration field becomes $`(0.00564,-0.00938)`$, the draw minus the incoming movement. **The sampled action moves him exactly once.** Those new fields enter the next prediction.

Small corrections can bend a route. If a mean correction of 0.01 yard per tick persists in one direction for ten generated ticks, velocity changes by 0.10 yard per tick by the tenth tick. Relative to continuing the original velocity, the position difference sums to $`0.01(1+2+\cdots+10)=0.55`$ yard. The interesting learned decision is when to sustain, reverse or stop a correction. [Original decoder](../../src/ai/decoder.py) · [Action parameterization](../../src/ai/research_policy.py) · [Sampling loop](../../src/ai/motion_sampling.py)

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

**The bounded attention is the author's kernel.** For one head, let $`Q_i`$ be the projection of query player $`i`$, and $`K_j,V_j`$ the projections of candidate player $`j`$. The feature map is coordinatewise $`\phi_T(u)=1+\cos(u/T)`$. The query and key have separate learned per-head temperatures. Each is $`0.8[1.5+\mathrm{sigmoid}(\tau)\tanh(t_h)]`$, where $`t_h`$ is trainable and configured $`\tau`$ is 0.2. Each feature-map coordinate lies in $`[0,2]`$. This is a cosine applied coordinate by coordinate before a dot product.

At evaluation, set $`c_{ij}=\phi_{T_q}(Q_i)\cdot\phi_{T_k}(K_j)`$. The head returns

```math
h_i=\sum_j \frac{c_{ij}/\sqrt{d_h}}{\sum_\ell c_{i\ell}+10^{-6}}\,V_j .
```

During training dropout acts on the numerator. The denominator uses the unscaled affinities, so the evaluation weights sum to approximately $`1/\sqrt{d_h}`$. That matters for the size of the aggregate relative to the residual. Heads are concatenated and projected by $`W_o`$. The current **input query embedding** is added to this result. The query, key and output projections use spectral normalization. Bounded affinity is a property of the formula. Whether fitted affinities distinguish particular opponents is a separate empirical question.

**The tensor repair was independent of the kernel.** A single attention problem must contain eleven queries and eleven keys for *one play at one tick*. In a full training batch here, 91 physical times and four plays can be packed together. The original code reshaped adjacent memory as if side/player and time/batch already appeared in a different order. The output also needed a true permutation when reassembling the heads. A reshape can give the expected dimensions while assigning the wrong player to a row. The revised encoder explicitly groups `[frame × batch, side, player, feature]`, transposes to the attention API's order, and restores the identities on output. The isolation test compares one call on six packed fields with six separate calls and checks that corresponding results agree. [Attention implementation](../../src/ai/attender.py) · [Encoder routing](../../src/ai/encoder.py) · [Isolation test](../../tests/test_motion.py)

**From six views to one vector per lag.** After feature attention, the encoder sums acceleration, velocity and position embeddings. It separately sums the downfield and lateral embeddings, concatenates the two results, and passes them through kinematic projections. It adds a sigmoid-transformed role embedding. Inside `apply_role_gate`, the combining operation is addition of a role-dependent vector. A second self-attention mixes the resulting vectors across the current side's eleven players.

**What the GRU remembers.** There are four recurrent branches per policy: offensive teammate, offensive opponent, defensive teammate and defensive opponent. For a fixed frame and player, a GRU processes lag vectors in order of increasing offset. In the role-model opponent example that is the evidence from 3, then 6, then 12 ticks back. Its hidden state carries information from one lag into processing the next. The readout projects *all* GRU outputs, computes a featurewise softmax over lags, mixes those weights with a learned uniform component, and pools the outputs. The GRU starts afresh at the next football frame. Across football frames the persistent memory is the physical state history. This is where the implementation differs from a recurrent state-space model that carries a learned hidden state through an entire play.

**How context changes a player's prediction.** The projected teammate and opponent summaries are multiplied coordinatewise, given a small $`10^{-6}`$ offset, and processed into a local vector $`w`$. A separate play encoder reads context once from the start. It includes game situation and formation descriptors learned from counts of players at each position in the training set. Those descriptors are distance to the nearest personnel cluster and entropy of cluster affinities. The play MLP excludes the exact lateral snap coordinate and retains hash-location flags. A sinusoidal frame encoding and a post-snap embedding join the play embedding to make $`g`$. The optional player-slot identity embedding is disabled.

In the global/player gate, $`u=\mathrm{sigmoid}(U_{\rm side}(g))`$ filters the coordinates of $`w`$. The branch output before its final projection is

```math
w+W_1(g)+W_{2,\mathrm{side}}\!\left(\tanh\!\left[T\, V_{\mathrm{side}}(w\odot u)\right]\right).
```

There are three paths: local player information, shared play context, and their interaction. The research version computes $`T`$ using the norm of **this player's vector at this frame**. The original gate used one norm over the packed tensor, so an unrelated play or time could change its temperature. With $`d`$ latent coordinates, the floor is $`F=2\mathrm{sigmoid}(d/\max(\lVert w\rVert_2,10^{-8}))`$ and $`T=F+(2-F)\mathrm{sigmoid}(\tau_{\rm gate})`$. Each player's output is a 32- or 24-dimensional vector ready for the SDE. [Encoder stages](../../src/ai/encoder.py) · [Play features](../../src/ai/play_encoder.py) · [Research switches](../../src/ai/research_policy.py)

## 6. What the SDE integrates, and where diversity enters

Take the vector for one player at one football tick. Call it $`h_0`$. It is the initial condition of a short stochastic differential equation in **latent time** $`u\in[0,1]`$:

```math
dh=f_\theta(h)\,du+g_\theta(h)\odot dW_u .
```

The drift $`f`$ and diagonal diffusion $`g`$ are separate learned networks. In both final configurations each consists of a linear layer, GELU, another linear layer, then tanh. The final layer of each starts at zero, so initially the transformation acts like the identity. The functions take the latent vector as input and have no explicit dependence on $`u`$. Training uses the adjoint implementation of an Euler solver. It requests outputs at $`u=0`$ and $`u=1`$, with nominal internal step 0.1. An Euler substep adds $`f(h)\,\Delta u + g(h)\odot\sqrt{\Delta u}\,\xi`$ with standard-normal $`\xi`$. The decoder reads the endpoint. The SDE's internal step size is independent of the camera's 1/30-second tick.

The SDE integrates each encoded player row separately. Players have already interacted in the encoder. The SDE can stochastically modify a receiver's representation, which can change his predicted correction and spread. It does not advance his field coordinates. At the next football frame his new physical history is encoded again and a new latent integration begins. The backward policy has separately learned dynamics and uses the same solver interval. It does not analytically invert the forward Brownian path. The original `DiffEq` and `Dynamics` source is unchanged between the two commits. The fitted widths and integration settings are configuration choices. [Latent integrator](../../src/ai/diff_eq.py) · [Learned drift and diffusion](../../src/ai/dynamics.py)

Three sources of randomness are easy to conflate:

| Source | Training | Generation | What it can change |
|---|---|---|---|
| Latent Brownian motion | On | On | Which latent reaches the head, hence both mean and scale |
| Dropout and extra latent-endpoint perturbation | On | Off | Regularization during fitting. The extra Gaussian perturbation scales with the row's latent standard deviation and anneals from roughly 0.1 to $`10^{-6}`$ over the scheduled updates. |
| Physical action Gaussian | The recorded action is scored under it | A fresh action is drawn from it | The actual movement that enters the next state |

Conditional on the particular latent endpoint, action noise is diagonal in $`x,y`$ and sampled independently across players. Marginalizing over latent Brownian paths can give a mixture of such Gaussians. Coupling also develops over time because players respond to a shared evolving field. The code evaluates densities conditional on a sampled latent realization. It does not compute an exact likelihood integral over all SDE paths. There is no explicit shared route assignment, collision solver, sideline clamp or discrete direction choice in the sampler. [Native policy](../../src/ai/pf.py) · [Autoregressive sampler](../../src/ai/motion_sampling.py)

**How much variation can momentum alone produce?** In the control with mean correction removed and $`\sigma=s`$, the next velocity is the previous velocity plus independent noise. A noise draw on the first tick affects the position on every remaining tick. For $`T`$ ticks the endpoint standard deviation per coordinate is $`s\sqrt{T(T+1)(2T+1)/6}`$. At $`T=H=90`$ this is about **3.94 yards downfield and 4.62 yards laterally** using the fitted scales. This is an analytic property of the control. It explains why visibly diverse samples alone cannot establish that the model learned diverse football routes. The learned feedback in the actual model changes this calculation.

## 7. How a recorded play trains the policies

### Two different passes through time

**During training**, each batch contains complete recorded plays. The forward policy sees the recorded state and its allowed earlier lags for each prediction. If it makes a bad prediction at tick 12, tick 13 still uses the recorded state. This is **teacher forcing**. Training can compute many ticks together without giving the forward policy the future as input. **During generation**, tick 13 uses the sampled state produced at tick 12. An early mistake changes later inputs. This difference matters even when the fitting code and sampler use the same action law.

The backward policy looks at the transition from its destination. For a recorded edge $`t\to t+1`$, both policies score the same signed displacement $`a_t`$. The forward baseline is $`v_t`$. The backward baseline in the successor state is $`v_{t+1}-b_{t+1}`$, which equals $`v_t`$ by construction. This avoids centering the backward Gaussian directly on the recorded answer $`v_{t+1}=a_t`$. Its **encoder** can still see the destination velocity and uses reverse-direction lags toward later recorded frames. It has genuine hindsight. That richer conditioning changes the balance training signal. The forward sampler has no call to the backward policy.

### Four terms produce one optimizer step

| Term | Question it asks | Which networks receive its gradient? |
|---|---|---|
| One-step likelihood | How much density did the predicted Gaussian assign to the next recorded movement? | Forward mean and scale, and the encoder/SDE feeding them |
| Ten-frame signed error | Did small mean errors keep pushing in the same direction? | Forward mean and shared upstream layers |
| Six-frame Gaussian CRPS | Is the distribution of accumulated movement calibrated over a short interval? | Forward mean and scale, and shared upstream layers |
| Physical trajectory balance | Is the recorded path's forward/backward log-density ratio consistent with its terminal reward and partition constant? | Both forward and backward networks |

**1. One-step likelihood.** For each observed coordinate of each physical transition the code averages

```math
L_{\rm step}=\tfrac12\left((a-\mu)/\sigma\right)^2+\log(\sigma/s).
```

This is Gaussian negative log likelihood with constants removed. Subtracting $`\log s`$ changes the displayed value and leaves the gradients unchanged because $`s`$ is fixed. Two derivatives explain what is learned:

```math
\frac{\partial L}{\partial\mu}=\frac{\mu-a}{\sigma^2},\qquad
\frac{\partial L}{\partial\log\sigma}=1-\left((a-\mu)/\sigma\right)^2.
```

A miss pushes the mean toward the observation. A miss wider than the predicted sigma pushes the scale upward. A smaller miss pushes it downward. The log term makes an indiscriminately broad Gaussian expensive. The head's bounds limit both responses. The model shares parameters across many training examples, so it must learn where wider uncertainty is repeatably warranted.

**2. Ten-frame signed error.** For a given player's coordinate and each overlapping ten-step window (81 per coordinate before masking here), sum $`(\mu_t-a_t)/s`$ across the window, square the result, and divide by 20. Average the valid terms and weight by **0.30**. Suppose each of ten means is high by $`0.2s`$. Their sum is 2, so this window contributes $`2^2/20=0.2`$ before its weight. Alternating errors of $`+0.2s,-0.2s`$ cancel in this term. The one-step likelihood still sees every miss. This is how the optimizer can distinguish a persistent directional bias from equally large errors that cancel. All ten means were computed on *recorded* histories.

**3. Six-frame displacement energy.** The code name is `displacement_energy`. The statistic is the **continuous ranked probability score (CRPS)** for one coordinate. For each nonoverlapping block of six transitions, define a predicted mean $`M=\sum_t\mu_t`$, a predicted standard deviation $`S=(\sum_t\sigma_t^2)^{1/2}`$ and an observed displacement $`Y=\sum_t a_t`$. The approximation treats the action innovations as independent conditional on the supplied recorded histories. For two independent draws $`X,X'`$ from $`\mathcal N(M,S^2)`$ the score is

```math
\mathrm{CRPS}=\mathbb E|X-Y|-\tfrac12\mathbb E|X-X'|.
```

The first term wants draws close to the recording. The second accounts for the distribution's own spread. Together they penalize a distribution that is too narrow or too broad. The implementation uses the exact Gaussian expression, divides by $`s\sqrt{6}`$, averages eligible coordinates, and weights by **0.25**. It needs no Monte Carlo draws. “Stride 6” partitions the 90 moves into 15 blocks *on every update*. It is independent of the role reward's 10-frame measurement cadence and the ten-step sliding mean-error term. It does not model how a sampled error at step one would change the predicted means at steps two through six.

**4. Physical trajectory balance.** For one recorded play let $`R`$ be its scalar terminal football reward. For each measured player-transition the two spatial log densities are added. Over the $`H`$ physical moves sum the forward log densities and subtract the backward ones. The residual for a fixed-length play is

```math
r=\log Z-\log R+\sum_{(t,i)\in\mathcal V}\left(\ell^F_{t,i}-\ell^B_{t,i}\right).
```

Here $`\mathcal V`$ contains each player and time with measured transition endpoints. The two log densities $`\ell^F_{t,i}`$ and $`\ell^B_{t,i}`$ score the same recorded movement under the forward and backward histories, respectively.

If the residual is positive, reducing it can lower forward density or raise backward density for the path. Raising the path reward lowers the residual at fixed policies. This is the mechanism by which reward changes the update. No step tells an individual guard which direction to move. Measured movements across all 22 players and all $`H`$ steps contribute to the same play-level balance residual.

This exposes a credit-assignment problem in the original objective. Suppose the forward log density assigned to one receiver's recorded move rises by 0.4 and the density for a different player's move falls by 0.4 in log units. Their changes cancel in the summed path residual. A corresponding change in the backward scores can also offset a forward change. The balance equation constrains a path ratio, but offers little guidance about which individual Gaussian should improve on this example. The direct forward loss gives the receiver's actual outgoing displacement its own gradient even when changes elsewhere cancel in balance.

The native GFlowNet applies a Huber loss to the residual, quadratic near zero and linear for a large discrepancy. The research adapter excludes the boundary rows and masks unobserved player transitions. With $`B`$ plays, the Huber threshold is $`\delta=B(H+3)+1`$. The balance contribution is 0.50 times the mean Huber value divided by $`\delta H\,22`$, up to a numerical epsilon. For the current run the threshold is 373 in a full batch and 187 in the final two-play batch. The nominal multiplier describes one already-normalized term. The training constant $`\log Z`$ is the log of the sum of terminal rewards on the 74 training plays. Multiplying every reward by the same positive factor shifts both $`\log Z`$ and $`\log R`$ equally. Relative differences between plays are what this term can transmit.

The one-step and balance masks require observed movement endpoints. The short-interval losses require an intact block for that player. Training-scale calibration also checks the predecessor where it is available in the window. A measured target can still be conditioned on previously carried positions. One AdamW update backpropagates the total loss, clipping the full forward and backward parameter gradients separately to norm 1. The frozen role coefficients and fitted motion scales receive no optimizer updates. [Exact four-term implementation](../../src/ai/motion_training.py) · [Huber normalization](../../src/gflownet/base.py) · [Forward/backward density indexing](../../src/gflownet/prob_calculations.py) · [Optimizer](../../src/ai/train.py)

### What the four terms actually added up to

A CPU replay used the first four 2018 training UUIDs in sorted order (starting `0403df09`, `09003ff1`, `0ab0b775` and `0cc00dce`). Each arm used calibration fitted on all 74 training plays. The saved networks ran in evaluation mode with latent seed 123 per arm and no optimizer step. Both endpoints were measured for 7,918 of the 7,920 player movements. The table gives each **weighted contribution**, rounded independently. Before rounding their sum reproduced the native loss within $`2\times10^{-8}`$.

| Four-play training batch | One-step likelihood | Ten-frame error | Six-frame CRPS | Trajectory balance | Total |
|---|---:|---:|---:|---:|---:|
| Yardage | 0.505545 | 0.173704 | 0.131861 | 0.000160 | 0.811269 |
| Role | 0.500081 | 0.161817 | 0.127596 | 0.000092 | 0.789585 |

The small balance value describes this batch at these fitted weights. It does not measure the size of its gradient, its cumulative influence during training, or which generator produces better plays. The values do show concretely why reading the four nominal loss weights as percentages would give a misleading picture.

## 8. What makes the yardage and role rewards different

### Yardage

Let $`G`$ be the charted yards gained on the **entire recorded play**. The native terminal value for these windows is $`R_{\rm yards}=\mathrm{sigmoid}(G/10)`$. A zero-yard play receives 0.5, a ten-yard gain about 0.731, and a ten-yard loss about 0.269. Longer gains continue to increase reward with diminishing sensitivity. The policy losses score the first three seconds of movement. A completion or tackle several seconds later can therefore help determine the terminal label of an early window. The same opening could have led to different outcomes.

Yardage is meaningful football supervision, but it gives one outcome to a whole recorded path. A hypothetical sampled continuation has no charted yardage. This implementation has no ball flight, completion model or outcome predictor to manufacture one. During generation the forward policy draws from its trained head at each tick.

### Role reward

The role version can give a value to any path with the required positions and roles. It measures five things for each of QB, WR, TE, RB, OL, DB, LB and DL. They are mean signed downfield displacement, mean absolute net lateral displacement, mean travel distance along sampled points, and early and late changes in distance to the nearest relevant opponent. The early interval covers the first second and the late interval spans the remainder of the three-second window. Both gap changes use the starting distance as their reference. With the chosen cadence the measured frames are every tenth frame from 0 through 90, inclusive. For OL the opponents are DL. For WR they are DB. The nearest eligible opponent may change during a play.

For feature $`j`$, fit a typical value $`m_j`$ (median), a scale $`d_j=\max(\mathrm{IQR}_j/1.349,0.25\text{ yard})`$, and a neutral cost for missing measurements using external fitting plays. Compute $`z_j=|f_j-m_j|/d_j`$. Its cost is Huber-shaped: $`z_j^2/2`$ up to 1, $`z_j-1/2`$ above 1, capped at 5. Missing features use their external-training expected cost. With 40 nonnegative weights summing to one, the frozen football reward is

```math
R_{\rm role}=\exp\!\left[-0.5\sum_{j=1}^{40}w_j C_j\right].
```

A receiver who gains much more separation than typical can incur a penalty just as one who gains far too little can. Offensive-line gap weight measures typical spacing change among the recorded examples. It does not identify whom a guard was assigned to block. The code produces **one positive terminal reward per play**, including for the role model.

**Where the weights came from.** The role fit used 148 recorded Brady plays from 22 external 2017 and 2019 Patriots games. Each comparison presents the recording alongside four alternatives built from fully measured movements in other external training games. Whole-play transplants receive 70% of the objective weight. Single-position swaps share 30%. All 2018 plays and games are disjoint from this stage. The use of 2019 demonstrations makes the 2018 study retrospective.

The preference fit uses fixed stride 10, inverse temperature $`\beta=6`$ in the choice logits, shrinkage 0.015 toward equal weights, and a 0.125% floor per coefficient. The 39 external development plays and 26 audit plays supplied checks. The audit had been inspected in earlier project work. Two independent fits reproduced the same frozen coefficients. Downstream terminal strength is a separate factor of 0.5. For example, late WR–DB spacing accounts for 11.73% of the total weight. A feature’s effect also depends on its fitted median and scale. [Reward measurements and opponent groups](../../src/ai/all_role_reward.py) · [Current coefficients by position](https://moses-b-alexander.github.io/projects/football-play-generation/design.html#rewards)

On the four plays in section 7, the yardage rewards were 0.500, 0.647, 0.829 and 0.500. The role rewards on the same recordings were 0.855, 0.711, 0.785 and 0.863. The first and fourth plays have the same yardage label but different movement and spacing. The targets for the three direct movement losses are identical across arms. The terminal balance target and its training-set normalization depend on the reward.



## 9. Three meanings of “energy”

| Quantity | Object being scored | Units and interpretation |
|---|---|---|
| Gaussian negative log likelihood | One recorded action coordinate, given its predicted mean and scale | A log-density loss. Its training gradient teaches accuracy and uncertainty at the next tick. |
| Training `displacement_energy` | A marginal distribution for accumulated displacement over a six-step teacher-forced block | Gaussian CRPS divided by a training scale. It contributes gradients every optimizer step. |
| Evaluation `path_energy` | A set of complete, independently generated continuations from the same snap | Yards. It compares whole simulated paths with the recorded future and with one another. The viewer reports it over the eight eligible held-out snaps. |

For the path score take draws $`X_1,\ldots,X_K`$, one recording $`y`$, and a distance $`D`$ defined as the root mean square of the 2-D positional errors over measured future player-frames. Compute the mean of $`D(X_i,y)`$ and subtract half the mean of $`D(X_i,X_j)`$ over distinct pairs. A deterministic model's pairwise term is zero. Very dispersed but implausible draws also tend to increase the first term. This is the multivariate relative of the six-frame CRPS. It operates on genuinely free-running trajectories where early draws influence later predictions. **Reading an evaluation energy of 1.2 yards as a Gaussian negative log likelihood would give it the wrong meaning and units.** [Training score](../../src/ai/motion_training.py) · [Whole-path evaluation score](../../src/ai/tuning_metrics.py)

## 10. What changed from the original, and why it mattered

| Part | At `1169301` | In the released research fits | Practical consequence |
|---|---|---|---|
| Model family | Custom football PF/PB, lag streams, bounded attention, GRU, context gating, latent SDE, Gaussian decoder | Same family. `PF`, `Decoder`, `DiffEq` and `Dynamics` have identical source between the original and the research policy implementation. | The comparison concerns how the original model is wired, parameterized, trained and run. |
| Tensor routing | Flattening and reshaping could reassign fields/players on the way into and out of attention. | Explicit field/side grouping and an actual axis permutation. | A player's attention can be interpreted within one play and frame. |
| Early-frame identity | Current observations queried delayed values. With only padding, the values a player could retrieve were identical. | An own-query residual carries current-player information past attention. | Two receivers can retain different signals before any lag exists. |
| Global gate | One norm over a packed player/time/batch tensor affected temperature. | A norm per player and frame. | A different batch neighbor cannot alter that gate temperature. |
| Physical action target | Raw positive-period position differences were attached to their arrival row. | Explicitly construct the displacement **leaving** each state. | A forward prediction is scored on what happened next. |
| Action head | Small, nearly zero, directly parameterized displacement mean. | Same linear heads, interpreted as a bounded correction to incoming motion and a scale relative to observed residual motion. | Smooth movement is available at initialization. The fit can spend capacity on turns, braking and acceleration. |
| Objective | Trajectory balance tied a whole-path density ratio to terminal reward. | Balance on physical measured transitions, plus one-step likelihood, ten-step error and six-step CRPS. | A model can receive specific feedback for a receiver's lateral move 0.4 seconds into a play. |
| Visualization and generation | The historical slider evaluated a tensor of recorded states, sampled actions on it, then accumulated them for display. | The research sampler starts at the anchor, samples once, updates all physical state fields, and repeats once per configured transition (90 here). | A smooth displayed path can now be tested as an actual autonomous continuation. |

The conspicuous **whole-team drift in the later `ee3c27e` rework** had a separate cause. That rework used a gain based on the pooled dispersion of a side's initial decoder outputs. It amplified a small signed mean along with the variation. In one matched reproduction the gains were about 286 for offense and 278 for defense. This mechanism belongs to that later rework. The original parent's weak lateral motion, the later rework's team-wide translation, and the appearance of nearly stationary players after rollback need different explanations. Removing the pooled gain addressed the collective motion. It could not, by itself, align the training target, supply persistence, or turn the old slider into a feedback loop. [Original model revision](https://github.com/moses-b-alexander/gen_play/tree/11693016fd6c3fc850b9fe353de8e4de912093cb) · [Later rework](https://github.com/moses-b-alexander/gen_play/commit/ee3c27ed5f39279a6ab323e6c456950ec0b5eff7)

## 11. What you can learn from the results

**The strongest design lesson is to test the contract around the network.** Pick one actual player and three consecutive positions. Write down what the network knows at the middle frame, which two positions define the target, and which state will be fed back if it draws a different movement. You can catch the incoming/outgoing target error, a doubled displacement, or teacher-forced playback with a single example. Width, extra decoder layers and hyperparameter tuning cannot repair those contracts.

**Smoothness, individuality and tactical interaction are three different achievements.** The momentum control explains how smooth and varied paths can emerge from the physical recurrence alone. The query residual lets an individual player's observations influence his prediction at frame 0. To establish tactical interaction, perturb only the relevant opponent, preserve the receiver's own state and the noise draws, and check whether the predicted reaction changes appropriately. Those are three different experiments.

There is evidence for that distinction. In an **earlier revised checkpoint** on 22 historical starts, suppressing the learned mean correction moved sampled endpoints by 2.63 yards RMS. Removing the query residual moved them by 2.66 yards. Replacing the learned attention weights with uniform weights moved endpoints by only 0.009 yard. Disabling Brownian diffusion also moved them by 0.009 yard, while bypassing the entire SDE moved them by 0.077 yard. These were fixed-weight interventions on an older network. They show how much *that fitted network* used each component under those interventions. They do not establish that attention or diffusion is intrinsically unhelpful, or quantify their contribution in either current checkpoint.

**A football reward can rank plays differently and still have modest leverage over local actions.** One scalar reward enters a balance residual summed over up to 1,980 player-transitions per play at this horizon. The other three losses see observed movements directly. In an earlier checkpoint diagnostic, swapping the entire reward changed the full forward-policy gradient by about 0.023% of its norm across eight matched training batches. That is a gradient measurement at the older weights. Section 7's table, by contrast, measures loss values at the two final checkpoints. Neither measurement establishes a reward-only effect on generated routes. Such an experiment would hold the widths, lags, epochs, initialization seeds and sampling conditions fixed and change only the terminal reward. [Gradient diagnostic implementation](../../src/reward_training_signal.py)

**The most consequential repairs concerned action semantics and training signal.** The original design already supplied a way for recent players, opponents and play context to influence the output. A more expressive decoder could still help represent multimodal choices, but a deeper head would have faced the same row alignment, padding, credit assignment and rollout issues. One recording per snap supplies only one realized future. Multiple draws and a role reward can demonstrate variation and typicality. Identifying actual assignments or the range of valid alternative plays would require additional evidence.

On the eight qualifying held-out plays, each model generated eight continuations per snap. Mean three-second endpoint error was 8.394 yards for Yardage and 7.873 for Role. Whole-path energy was 2.822 and 2.550 yards, respectively. Each snap supplies one observed future, and the arms differ in width, lags and training duration. These scores describe the sampled systems on those eight plays. [Results and metric definitions](https://moses-b-alexander.github.io/projects/football-play-generation/design.html#comparison)

## Appendix. How role pretraining builds a reward

The role fit answers two different questions. During pretraining it asks **which of five continuations was recorded?** Once its coefficients are frozen, it can answer **what score does this one trajectory receive?** The first answer depends on the other four candidates. The second can be computed for a path in isolation.

### What the model learns from a recorded snap

Take one three-second tracking window. The first candidate is the recording, from the snap through 90 movements. The other four start all 22 players at exactly the same positions and borrow their subsequent movements from other plays. The training label is the index of the recording. A pass completion, yards gained, or a coach's judgment about the alternatives plays no part in that label.

Each snap supplies one five-way comparison for whole-team movements and one five-way comparison for each eligible role. A role qualifies if at least one player in the group was observed both at the snap and at the endpoint. The whole-team comparison receives 70% of that snap's loss. The eligible role comparisons divide the other 30% equally. For example, with eight groups, each receives 3.75%. In the fitting set, 131 snaps had eight eligible groups and 17 had seven. Snaps have equal weight within their game, and games have equal weight overall.

The camera recordings come from **Tom Brady's Patriots games in 2017 and 2019**. The 148 fitting snaps from 22 games supply the normalization statistics and the learned coefficients. The comparison settings were fixed before this fit. The 39 development snaps and 26 previously inspected audit snaps, each set from four separate games, supply checks. The external games and plays are disjoint from the 2018 policy data. Including 2019 makes the 2018 study retrospective.

### Where an alternative's coordinates come from

The donor pool consists of **97 fully observed external training snaps**. Exclude the recipient's game, shortlist up to 64 donors with the closest position-group counts, then match players within each side of the ball. The one-to-one assignment minimizes total snap-position distance in yards, adding 25 to a pairing's cost if the position labels differ. A position mismatch is possible and is recorded. Draw four distinct donors from the best 16 available assignments, using a reproducible seed. Only the initial formations and personnel determine the matching cost.

For a whole-play transplant, let `i` be a recipient slot and `j(i)` its matched donor slot. At each tick, add the donor's measured displacement since its own snap to the recipient's starting position:

```math
\widetilde{p}_i(t) = p_i(0) + \bigl(q_{j(i)}(t) - q_{j(i)}(0)\bigr).
```

Apply this calculation to all 22 players for a **whole-play transplant**. For a **single-role swap**, reuse the same four donors but replace only slots carrying the chosen recipient role. All other players follow their measured recipient paths. Every candidate is scored using the recipient's camera mask. A carried-forward coordinate cannot count as measured movement. A feature without enough observations receives the same neutral cost, calibrated on fitting recordings, for every candidate in that comparison.

**A receiver on an actual fitting snap.** On Chargers at Patriots in 2017 (play `015898bb-ca7c-45c0-90b8-a2fa8528d01f`), WR slot 13 started at (−1.48, −11.24) yards. In the first donor draw, from Patriots at Jets in 2019 (play `3d5ac1e7-82a0-44e9-97f8-5872025d493d`), donor WR slot 14 moved from (−1.79, −11.15) to (4.76, −19.90). Adding that measured displacement of (+6.55, −8.75) to the recipient receiver's start puts him at (5.07, −19.99) three seconds later. All 22 players on both snaps were observed throughout the window.

| Continuation at three seconds | Receiver 13 endpoint (yd) | Nearest DB endpoint (yd) | Gap (yd) |
|---|---:|---:|---:|
| Recording | (16.18, −15.48) | (17.32, −19.22) | 3.91 |
| Whole-play donor draw 1 | (5.07, −19.99) | (4.39, −20.37) | 0.78 |
| WR-only swap, same donor | (5.07, −19.99) | (9.37, −16.74) | 5.39 |

In the WR-only swap, receiver slots 13, 14 and 18 take donor movements while the defenders keep their recorded paths. That is enough to change the nearest-defender distance from 0.78 to 5.39 yards at the endpoint. The fitter recomputes all 40 measurements on each resulting field. Its late WR spacing feature averages changes from the initial gap across eligible receivers and ticks 40, 50, 60, 70, 80 and 90. That group average is −1.419 yards on the recording, −2.157 on the whole-play transplant, and +0.854 on the WR-only swap.

### From five-way preference to a one-path score

For candidate `k`, let its 40 calibrated feature costs be the row of values indexed by `k` in the following equation. Each feature's nonnegative weight is shared across all candidates, and the weights sum to one. The preference probability is computed within each five-candidate group:

```math
D_k = \sum_{j=1}^{40} w_j C_{kj}, \qquad
P_k = \frac{\exp(-6D_k)}{\sum_{m=0}^{4}\exp(-6D_m)}.
```

The fitter minimizes the negative log probability given to the recording (candidate 0), with the game and family weights above. A quadratic penalty with shrinkage 0.015 pulls the coefficients toward equal weights. The multiplier 6 sets how strongly a cost difference affects the five-way choice.

| Five-way comparison on the Chargers snap | Recording cost | Four alternative costs, in draw order | Probability assigned to recording |
|---|---:|---|---:|
| Whole-play transplants | 0.48090 | 0.73960, 0.60599, 0.71582, 0.89793 | 49.75% |
| WR-only swaps | 0.48090 | 0.80838, 0.70778, 0.68682, 0.84922 | 55.65% |

For downstream training the alternatives drop out. The frozen weights and calibration turn **one** recorded path into a pooled cost. Its terminal reward uses a separate fixed multiplier of 0.5. Both rows yield the same terminal reward for the recording:

```math
R = \exp(-0.5D), \qquad R_{\text{Chargers snap}} = \exp(-0.5 \times 0.48090) \approx 0.78627.
```

### How this fits the same GFlowNet as yardage

Both 2018 policies train independently from scratch on the same **74 recorded trajectories**, with the same snap anchors, 90 measured transition targets per complete player track, and camera masks. For each recording the yardage model converts the charted full-play gain in yards into a positive scalar, using a sigmoid with scale 10 yards. The role model computes its positive scalar from the first three seconds of movement and spacing. Each model uses its scalar in the same terminal term of trajectory balance and computes its own normalization constant over its 74 training rewards. The motion losses in both arms still supervise the observed outgoing displacements.

The donors and their hybrid trajectories are used only to learn the role coefficients. Both policies generate new paths from the snap using their own forward model. The two published systems have different widths, lags and training durations, so this comparison describes the two configured systems. Isolating the effect of the terminal reward would require matching those settings and changing only the reward and its normalization. [Native motion training](../../src/ai/motion_training.py) · [Role feature measurements](../../src/ai/all_role_reward.py) · [Three-second experiment and results](https://moses-b-alexander.github.io/projects/football-play-generation/design.html)
