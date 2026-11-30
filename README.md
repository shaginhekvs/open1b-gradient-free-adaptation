# Gradient-free adaptation of OPEN-1B

A local study of supervised readout fitting, literal output-weight edits, and repeated transformer blocks in Gensyn's OPEN-1B-SFT. The completed campaign used 60 trials on an Apple M1 Pro. This is a research artifact and manuscript, without peer review.

**The confirmed improvement is a narrow supervised readout gain. Both tested looping approaches failed their registered improvement criteria.**

[Read the paper (PDF)](research/residual-open1b/manuscript/main.pdf) · [LaTeX and bibliography](research/residual-open1b/manuscript/) · [Downloadable evidence](https://github.com/shaginhekvs/open1b-gradient-free-adaptation/releases/tag/v1.0.0)

## Findings

| Condition | Synthetic recall, 640 cases | Late corrections, 256 cases | ARC-Challenge, 913 questions |
|---|---:|---:|---:|
| Unchanged BF16 baseline | 332 (51.88%) | 256 | 235 |
| Supervised ridge readout | 409 (63.91%) | 256 | Not evaluated |
| Literal colour output-row edit | 366 (57.19%) | 256 | 235 |
| Residual looping | 317 (49.53%) | 256 | 230 |
| Physical projection looping | 315 (49.22%) | 256 | 212 |

The readout gained **12.03 percentage points** on fresh synthetic recall cases. Its registered paired interval was **8.13 to 15.94 points** at 96.67% central confidence. It used 96 labelled calibration cases and a closed-form ridge solve. No new gradient updates were used, but this is **supervised learning**, not improvement without data fitting.

The literal control used four GPT-authored colour coefficients. A fixed compiler expanded them into changes to eight existing vocabulary rows. Its 5.31-point recall gain is descriptive, not another registered success. It does not demonstrate that LLM authorship beats ordinary calibration.

Output interventions preserved the measured hidden states. They support a readout/calibration interpretation, not improved internal memory. The fitted readout repaired 116 previously incorrect recall cases and lost 39 previously correct ones. A small intervention diagnostic also showed an invariance tradeoff; there is no broad interpretability or robustness claim.

ARC uses this study's conditional answer-letter scoring protocol, not a standard leaderboard evaluation. Synthetic tasks share templates and a 12-name pool. These results do not establish general reasoning, unrestricted generation, or out-of-distribution gains.

## Inspect and verify

The default check uses Python's standard library. It verifies the copied scientific files and recomputes every reported final accuracy count from raw predictions and labels. It does not load a model, modify the ledger, or rerun experiments.

```sh
python3 tools/verify_release.py
```

The repository contains raw predictions, final labels, protocols, all trial metadata, small adapters, upstream source/tokenizer assets, and the paper. The release attachment `activation-evidence-v1.0.0.tar.gz` contains 180 larger NumPy activation archives. Download it from the release, verify its checksum against `release-manifest.json`, and extract it at the repository root. Then run:

```sh
python3 tools/verify_release.py --with-activations
```

Extraction restores the same relative paths. `release-manifest.json` records the SHA-256 and size of every copied scientific file, its Git/archive location, and all intentional omissions. Release assets also include the standalone paper and checksums.

## Reproduction and replay

See [PUBLIC-REPRODUCE.md](PUBLIC-REPRODUCE.md) before executing model code. The archived campaign is complete; its scripts are not a fresh-run launcher. Some records contain original absolute producer paths. They remain unchanged to preserve hashes. The portable verifier remaps those paths when reading predictions.

The original 6.43 GB checkpoint and 125.83 MB physical projection overlay are excluded. Download the pinned checkpoint with `python3 tools/download_checkpoint.py` only when preparing a model replay. The physical adapter manifest is retained as evidence, but that adapter cannot load until its omitted overlay is reconstructed and hash-verified. The small readout and row-program artifacts are included.

## Artifact map

- `residual_open1b/`: model port, scoring, readout fitting, row compiler, looping, replay and export implementations.
- `research/residual-open1b/manuscript/`: canonical LaTeX, PDF, offline HTML, figure generators, claims and build/visual checks.
- `research/residual-open1b/paper/`: preserved earlier report and claim records.
- `research/residual-open1b/trials/`: 60-slot ledger evidence, recipes and saved predictions.
- `research/residual-open1b/data-v3/`: final protocol's synthetic and ARC data, including evaluation labels.
- `research/residual-open1b/final-results.json`: aggregates, paired comparisons, retention and acceptance decisions.
- `tools/`: publication-only integrity checker and pinned checkpoint downloader.

This release covers the latest residual OPEN-1B campaign. Earlier synthetic, quantization and public-benchmark campaigns are outside this snapshot.

## Attribution and rights

The base model is [Gensyn/open-1b-sft](https://huggingface.co/Gensyn/open-1b-sft/tree/f478f330f171dc5fa30bb772e48c1b9e7507ddc2), pinned at `f478f330f171dc5fa30bb772e48c1b9e7507ddc2`, labelled Apache-2.0 in its model card. ARC examples come from [AllenAI's ARC dataset](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453), whose pinned card declares CC BY-SA 4.0. See [THIRD_PARTY.md](THIRD_PARTY.md) for attribution, adaptations and scope. The public repository does not grant a blanket license to new manuscript/code material; see [LICENSE.md](LICENSE.md).
