# Background and methods draft

*Local research draft. This section contains no task outcomes. The coordinator must insert results from frozen evidence; drafting does not establish a successful intervention or authorize publication.*

## Question and relationship to prior work

Consider an instruction assigning Ada red, followed by a correction assigning her blue. A useful decision model must return the current assignment while preserving unrelated answers. We investigate whether additional latent computation or a targeted readout correction can improve this behavior without additional gradient-based training. Artifact execution and parameters change; the research procedure and acceptance rules remain separately versioned.

Chen et al., *Training-Free Looped Transformers* (arXiv:2605.23872v1), motivate fractional residual updates of frozen transformer windows. Our initial residual arm implements the block Euler update in their Equation 10, rather than their full anchor/Runge–Kutta recipe. We specify the executed operator explicitly because the article's printed Algorithm 3 and Equation 16 differ in their iteration counts. Its benchmark gains are unreplicated here; neither numerical integration accuracy nor published gains establish task improvement for this model. We make no architectural novelty claim.

## Baseline and execution boundary

The model is the pinned 24-layer, width-2048 OPEN-1B-SFT checkpoint at upstream revision `f478f330f171dc5fa30bb772e48c1b9e7507ddc2`. Checkpoint bytes are verified against pinned Hugging Face LFS metadata. The primary execution path is an independent MLX implementation of the source-supported BF16 mode, `quantized_forward=False`. It retains runtime embedding normalization, source normalization rounding order, interleaved rotary positions, fused gate/up computation and block-aligned sliding attention.

BF16 passed the preregistered numerical-admission checks on three fixed, label-free probes. The earlier native remap also passed those bounded checks. The default learned-scale W8A8 path failed its full-model numerical gate and is excluded. A subsequent first-linear diagnostic found matching quantization grids and products, leaving the full-model discrepancy unresolved. This is not a reproduction of default quantized inference or bit-exact training replay.

Codepoint and tokenizer checks disconfirmed a suspected literal-newline defect. The formatter follows the pinned custom tokenizer's generation-boundary healing; it does not adopt an outcome-selected prompt repair. Every virtual pass uses the same positions and masks with no KV cache. Original checkpoint files remain unchanged.

## Residual and physical interventions

Let (B) compose a half-open window of two or four physical layers and let (z_0) be its input. The residual arm computes

\[
z_{j+1}=z_j+g w_j[B(z_j)-z_j],\qquad w_j>0,\quad\sum_jw_j=1.
\]

For uniform weights, (w_j=1/K). Gain (g=1) preserves nominal total integration time one; other positive gains are distinct interventions. The (K=1,g=1) branch returns the original block directly. Subtraction and blending use FP32 before casting to BF16. Prefix and suffix execute once, followed by the original final normalization.

The physical-step arm instead multiplies the attention output and MLP down-projection matrices inside the window by (g/K), then repeats that modified window (K) times. The edit affects the first pass. It differs from scaling the composed residual because the MLP receives a changed post-attention input. Original arrays are restored when changing windows or returning to an unedited condition.

The initial frozen set contains twenty literal recipes from a worker configured as `gpt-6.1-sol`; backend identity was not independently attested. Residual coefficients change runtime arithmetic. Only physical-step recipes edit existing matrices. Authoring provenance does not establish an advantage over non-LLM parameter selection.

## Supervised numerical head

A separate secondary arm fits a four-color semantic-logit sidecar using native final-token features. Each 2048-dimensional feature is normalized to unit L2 length, without learned normalization or an intercept. Calibration supplies 64 recall and 32 update labels. Targets assign probability 0.85 to the correct color and 0.05 to each alternative; the target residual is their centered log probability minus the baseline's centered log probability.

The 8192-entry matrix minimizes mean squared residual error plus ridge regularization. A float64 dual solve fits two fixed regularization values; four options combine these with mixing coefficients 0.25 or 0.75. Entries are stored in float32 and applied numerically to centered semantic log probabilities. This is supervised data fitting without gradients, not literal LLM authorship of learned entries or absence of learning. It does not overwrite the original vocabulary head. Controls include zero correction, one seeded norm-matched random matrix and one seeded label-shuffled fit.

## Data and measurement

Data version 3 uses ARC-Challenge calibration/selection/final counts of 48/96/913 from the corresponding official train/validation/test splits, excluding previously exposed IDs and exact prompts. Synthetic recall counts are 64/128/640; late-update counts are 32/64/256. Recall pairs swap the queried binding; update pairs share initial assignments but supply different corrections. Both members remain grouped in uncertainty calculations.

Synthetic cases reuse a twelve-name pool and fixed templates while varying bindings, combinations and distractor lengths. They do not establish held-out-entity, paraphrase or domain transfer. Public ARC exposure during pretraining cannot be excluded. Candidates are selected before final cases are opened.

Scoring aggregates stable one-token answer aliases: letters for ARC and color words after a fixed prefix for memory. Probabilities are conditional over answer aliases. A two-native-prompt ensemble provides a larger inference-budget control; nominal token-layer work is recorded, without claiming exact FLOP or latency equivalence. Head evaluation reuses immutable native features, so its stored native times are not fresh end-to-end head latency.

## Selection and uncertainty

The frozen contract permits two primary conjunction claims and one secondary claim. Intersection–union testing combines each claim’s required components; Bonferroni allocates 0.05/3 to each claim. Paired bootstrap lower bounds use 10,000 resamples and central 96.6667% intervals; descriptive 95% intervals remain separate. ARC resamples questions, while synthetic tasks resample complete pairs.

Primary admission requires ARC improvement over native and ensemble, recall noninferiority within five percentage points, a pair-net-loss guard, finite complete observations, retained readout variation and bounded nominal work. Secondary admission requires recall improvement over native, random and shuffled-label controls with update noninferiority. Selection ranks equal task-accuracy means with loss tie-breaking, requiring at least one extra ARC answer for a primary candidate or one extra recall answer for a head, plus the companion-task guard. Fallbacks remain exploratory and ineligible. Primary recall and secondary update noninferiority additionally require a Clopper–Pearson upper bound below 0.05 on net-loss-pair probability. Its independent exchangeable-pair model is qualified by balanced synthetic strata. Bootstrap coverage is approximate. Readout variance and effective-rank ratios must each reach 0.1 of native; these feature diagnostics do not certify semantic interpretability. The gates provide conditional statistical evidence, not proof of general capability or contraction.
