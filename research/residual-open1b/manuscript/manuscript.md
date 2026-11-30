# Gradient-Free Adaptation of OPEN-1B: Loop Refinement and Decision Readouts

**Research draft — November 30, 2026.** Experiments: November 29. No authorship or affiliation is inferred.

[Compiled PDF](main.pdf) · [LaTeX source](main.tex) · [Evidence ledger](claims.json) · [Earlier audit report](../paper/index.html)





## Abstract

Can a small pretrained language model be improved without new gradient updates, and which part of its computation should change? We compare repeated transformer windows, literal programs that edit existing output weights, and a numerically fitted decision readout on one pinned OPEN-1B-SFT checkpoint. Separate final sets contain 913 ARC questions, 640 synthetic recall cases and 256 late corrections. A supervised ridge readout is the sole method to pass its registered capability criterion: recall rises from 332/640 to 409/640, a 12.03 percentage-point gain with a predeclared 96.6667% paired component interval of [8.12, 15.94], while all 256 correction answers remain correct. Fitting uses 96 labeled calibration cases and no gradients; it remains supervised learning. A four-coefficient program that edits eight existing vocabulary-head rows reaches 366/640 recall as a descriptive control. Both selected looping variants fail their primary criteria and score below the original model on ARC. They repair failures relative to naive repetition but do not improve the unchanged baseline. Fact interventions reveal mixed behavioral selectivity. These findings support task-specific readout adaptation on this workload, not improved internal memory storage, general reasoning, or whole-model interpretability.





## Introduction


A pretrained language model offers several places to intervene. Its internal layers can run more than once, selected matrices can be rescaled, existing vocabulary rows can be edited, or a new readout can reinterpret the final hidden state. These interventions affect different objects and require different evidence. A repeated layer changes latent computation. An output-row edit can change an answer while preserving every hidden state. A closed-form fitted readout avoids backpropagation while still learning from data.

Consider a prompt that assigns Ada red and Ben blue, then corrects Ada's assignment to green. A useful four-color decision returns green. Changing the current correction to yellow should change the answer; changing an obsolete or different person's assignment should not. Better performance could arise because the model stores the facts more reliably, retrieves them differently, or simply stops favoring certain answer words. An accuracy gain alone does not identify which explanation holds.

We investigate these distinctions in OPEN-1B-SFT, using a source-supported BF16 branch as the primary baseline. The experiment compares internal loop refinement with two output interventions: a literal coefficient program compiled into existing weights and a fitted semantic-logit correction. It includes original, repeated, compute-control and numerical-readout baselines. Candidate construction and selection precede a separate final evaluation; the study does not revise its candidates after final outcomes.

The paper makes three scoped contributions. First, it gives an executable comparison of interventions that alter different parts of the same model, without additional gradient updates. Second, it demonstrates a held-out synthetic readout gain while showing why loop repair is insufficient evidence of improvement over the original model. Third, it accounts for per-class regressions, fact sensitivity and actual weight serialization, separating a useful output correction from an unsupported claim of improved internal memory. These are observations from one controlled study, not a new general adaptation algorithm.



## Background and Related Work




### Model Body, Readout and Decision


A decoder transformer maps a tokenized prompt to hidden states and then to vocabulary logits. A constrained-choice evaluator aggregates selected answer-token aliases and normalizes their masses. Here ARC uses answer letters; synthetic tasks use four color words. This is decision readout under a fixed protocol, not unrestricted text generation or a sequential policy with rewards and consequences.

The checkpoint has 24 transformer layers and hidden width 2048. Its source exposes both learned-scale W8A8 execution and a BF16 mode [Gensyn, 2026](#ref-gensyn_sft_source); [Gensyn, 2026](#ref-gensyn_modelcard). Our primary implementation retains source normalization order, interleaved rotary positions, fused gate/up computation and block-aligned attention. The prompt boundary follows the pinned tokenizer implementation [Gensyn, 2026](#ref-gensyn_tokenizer_source). Existing checkpoint files remain unchanged; adapters apply runtime graphs, matrix overlays or readout corrections.



### Related Adaptation Mechanisms


Interpretable weight-space programming constructs models and features through agent-authored computations without gradient-based training [Mehta et al., 2026](#ref-mehta2026iwsp). That work motivates explicit parameter construction. Editing an opaque pretrained transformer is a different problem: a transparent formula for an edited module does not make the whole representation interpretable. We preserve that distinction and do not treat a dense fitted classifier as literal authorship of its numerical entries.

Training-Free Looped Transformers motivates fractional updates of frozen transformer windows [Chen et al., 2026](#ref-chen2026trainingfree). Our composed-residual arm instantiates an Euler-style block update; it is not a reproduction of the complete anchored or Runge–Kutta recipe. The Recursive Self-Improving Loopers repository targets an already-looped mixture-of-experts model with memory/control components, using closed-form alignment before a separate gradient-based improvement stage [Research, 2026](#ref-eelbaz2026loopers). OPEN-1B lacks those dedicated cross-pass gates and routers. We transfer the stability question, not the complete algorithm or its reported benchmark gains.

Contextual calibration estimates answer bias using content-free inputs [Zhao et al., 2021](#ref-zhao2021calibration). Our row program instead uses aggregate outputs and a hidden-state mean from actual unlabeled calibration prompts. Both raise the possibility that answer-prior correction can improve decisions without improving fact storage. Our fitted ridge readout is a conventional closed-form learning construction; no methodological novelty or advantage from LLM authorship is asserted.



## Problem and Experimental Boundary




### What Counts as an Improvement?


The primary question is whether modifying internal computation improves public question answering without materially damaging recall. The secondary question is whether a targeted readout improves recall while preserving correction behavior. These are separate claims: a four-color readout cannot establish improved ARC reasoning, and a stable repeated state need not contain the right answer.

We use ARC-Challenge science questions [Clark et al., 2018](#ref-clark2018arc) and two synthetic tasks. Recall prompts assign four distinct names four distinct colors, insert distractor text, and query one assignment. Contrast pairs swap the queried binding while preserving the set of colors. Correction prompts add a later assignment that replaces the queried person's original value; pair members supply different corrections. Synthetic ground truth comes from the deterministic generator, not a teacher LLM.





<div class="table-scroll" id="tab:splits"><table><thead><tr><th>Task</th><th>Cal.</th><th>Select.</th><th>Final</th></tr></thead><tbody><tr><td>ARC</td><td>48</td><td>96</td><td>913</td></tr><tr><td>Recall</td><td>64</td><td>128</td><td>640</td></tr><tr><td>Corrections</td><td>32</td><td>64</td><td>256</td></tr></tbody></table><div class="caption"><strong>Table 1.</strong> <p>Disjoint splits used for construction, selection and final reporting. Synthetic uncertainty uses complete two-case pairs. ARC splits follow official train, validation and test sources after prior-exposure exclusions.</p></div></div>






Synthetic cases sample four names from a shared twelve-name pool. Distractor schedules use 0, 8, 24 or 48 sentences. Calibration, selection and final prompts are disjoint, with prior campaign IDs and exact prompts excluded; both members of a synthetic pair stay together in uncertainty calculations. Final ARC cases come from the official test split after exposure exclusions. Freshness is relative to this research campaign, not a guarantee about model pretraining. Shared names and templates mean these are new bindings and combinations, not held-out-entity, paraphrase or domain transfer.

The evaluator conditions on a fixed prefix and uses selected original BF16 vocabulary rows cast to FP32. Aliases are aggregated consistently across conditions. ARC scores therefore describe this frozen answer-letter protocol; they are not directly comparable with answer-text-likelihood harnesses or published leaderboards. Generation quality and utility-sensitive action selection are unmeasured.



### Baseline Fidelity


The primary BF16 port passed a numerical-admission gate on three label-free token probes of lengths 32, 128 and 513: relative logit error below 0.05, KL divergence below 0.01, and sufficient top-choice agreement. Passing these bounded probes does not establish universal bitwise equivalence.

The independent MLX learned-scale implementation failed its full-model numerical gate and was excluded from candidate execution. This is not evidence of a defect in the original source model. A separate original-source PyTorch CPU implementation, including its quantized body, matched saved source hidden states exactly on all three probes. It provides a contextual final reference under the common FP32 choice readout. Quantization mode and backend both differ from the primary path, so this comparison does not isolate either an edit effect or a quantization effect. It also does not reproduce complete published BF16 vocabulary-generation logits.



## Intervention Design


Figure [1](#fig:mechanism) separates changes to latent computation from changes to output interpretation. Let <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjEycHQiIGhlaWdodD0iMTBwdCIgdmlld0JveD0iMCAwIDEyIDEwIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDYuMDMxMTI2PC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMCAKTCAxMiAxMCAKTCAxMiAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICRoXzAkIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCA4KSBzY2FsZSgwLjEgLTAuMSkiPgogICAgPGRlZnM+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS00YiIgZD0iTSAzNTY2IDIxMTMgCkwgMzE1NiAwIApMIDI1NzggMCAKTCAyOTg4IDIwOTEgClEgMzAxNiAyMjM4IDMwMzEgMjM1MCAKUSAzMDQ3IDI0NjMgMzA0NyAyNTI4IApRIDMwNDcgMjc5MSAyODgxIDI5MzcgClEgMjcxNiAzMDg0IDI0MTkgMzA4NCAKUSAxOTU2IDMwODQgMTYxNyAyNzcxIApRIDEyNzggMjQ1OSAxMTc4IDE5NDEgCkwgODAwIDAgCkwgMjI1IDAgCkwgMTE3MiA0ODYzIApMIDE3NDcgNDg2MyAKTCAxMzc1IDI5NTAgClEgMTU5NCAzMjQ0IDE5MzQgMzQxNCAKUSAyMjc1IDM1ODQgMjY1MCAzNTg0IApRIDMxMTMgMzU4NCAzMzY3IDMzMzQgClEgMzYyMiAzMDg0IDM2MjIgMjYzMSAKUSAzNjIyIDI1MTkgMzYwOCAyMzkxIApRIDM1OTQgMjI2MyAzNTY2IDIxMTMgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTEzIiBkPSJNIDIwMzQgNDI1MCAKUSAxNTQ3IDQyNTAgMTMwMSAzNzcwIApRIDEwNTYgMzI5MSAxMDU2IDIzMjggClEgMTA1NiAxMzY5IDEzMDEgODg5IApRIDE1NDcgNDA5IDIwMzQgNDA5IApRIDI1MjUgNDA5IDI3NzAgODg5IApRIDMwMTYgMTM2OSAzMDE2IDIzMjggClEgMzAxNiAzMjkxIDI3NzAgMzc3MCAKUSAyNTI1IDQyNTAgMjAzNCA0MjUwIAp6Ck0gMjAzNCA0NzUwIApRIDI4MTkgNDc1MCAzMjMzIDQxMjkgClEgMzY0NyAzNTA5IDM2NDcgMjMyOCAKUSAzNjQ3IDExNTAgMzIzMyA1MjkgClEgMjgxOSAtOTEgMjAzNCAtOTEgClEgMTI1MCAtOTEgODM2IDUyOSAKUSA0MjIgMTE1MCA0MjIgMjMyOCAKUSA0MjIgMzUwOSA4MzYgNDEyOSAKUSAxMjUwIDQ3NTAgMjAzNCA0NzUwIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS00YiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDYzLjM3ODkwNiAtMTQuOTg0MzI2KSBzY2FsZSgwLjcpIi8+CiAgIDwvZz4KICA8L2c+CiA8L2c+Cjwvc3ZnPgo=" alt="h_0"> be the original normalized final-token state and <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjEycHQiIGhlaWdodD0iOXB0IiB2aWV3Qm94PSIwIDAgMTIgOSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB2ZXJzaW9uPSIxLjEiPgogPG1ldGFkYXRhPgogIDxyZGY6UkRGIHhtbG5zOmRjPSJodHRwOi8vcHVybC5vcmcvZGMvZWxlbWVudHMvMS4xLyIgeG1sbnM6Y2M9Imh0dHA6Ly9jcmVhdGl2ZWNvbW1vbnMub3JnL25zIyIgeG1sbnM6cmRmPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5LzAyLzIyLXJkZi1zeW50YXgtbnMjIj4KICAgPGNjOldvcms+CiAgICA8ZGM6dHlwZSByZGY6cmVzb3VyY2U9Imh0dHA6Ly9wdXJsLm9yZy9kYy9kY21pdHlwZS9TdGlsbEltYWdlIi8+CiAgICA8ZGM6ZGF0ZT4yMDI2LTExLTMwVDE4OjE2OjA2LjAzNDY4NzwvZGM6ZGF0ZT4KICAgIDxkYzpmb3JtYXQ+aW1hZ2Uvc3ZnK3htbDwvZGM6Zm9ybWF0PgogICAgPGRjOmNyZWF0b3I+CiAgICAgPGNjOkFnZW50PgogICAgICA8ZGM6dGl0bGU+TWF0cGxvdGxpYiB2My4xMS4yLCBodHRwczovL21hdHBsb3RsaWIub3JnLzwvZGM6dGl0bGU+CiAgICAgPC9jYzpBZ2VudD4KICAgIDwvZGM6Y3JlYXRvcj4KICAgPC9jYzpXb3JrPgogIDwvcmRmOlJERj4KIDwvbWV0YWRhdGE+CiA8ZGVmcz4KICA8c3R5bGUgdHlwZT0idGV4dC9jc3MiPip7c3Ryb2tlLWxpbmVqb2luOiByb3VuZDsgc3Ryb2tlLWxpbmVjYXA6IGJ1dHR9PC9zdHlsZT4KIDwvZGVmcz4KIDxnIGlkPSJmaWd1cmVfMSI+CiAgPGcgaWQ9InBhdGNoXzEiPgogICA8cGF0aCBkPSJNIDAgOSAKTCAxMiA5IApMIDEyIDAgCkwgMCAwIAp6CiIgc3R5bGU9ImZpbGw6ICNmZmZmZmYiLz4KICA8L2c+CiAgPGcgaWQ9InRleHRfMSI+CiAgIDwhLS0gJHBfMCQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDYpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTUzIiBkPSJNIDMxNzUgMjE1NiAKUSAzMTc1IDI2MTYgMjk3NSAyODU5IApRIDI3NzUgMzEwMyAyNDAwIDMxMDMgClEgMjE0NCAzMTAzIDE5MTEgMjk3MiAKUSAxNjc4IDI4NDEgMTQ5NyAyNTkxIApRIDEzMTkgMjM0NCAxMjEyIDE5OTQgClEgMTEwNiAxNjQ0IDExMDYgMTMwMCAKUSAxMTA2IDg2MyAxMzA2IDYyNyAKUSAxNTA2IDM5MSAxODc1IDM5MSAKUSAyMTQ3IDM5MSAyMzgwIDUxOSAKUSAyNjEzIDY0NyAyNzc4IDg5MSAKUSAyOTU2IDExNDcgMzA2NSAxNDk0IApRIDMxNzUgMTg0MSAzMTc1IDIxNTYgCnoKTSAxMzk0IDI5NjkgClEgMTYyNSAzMjcyIDE5MzkgMzQyOCAKUSAyMjUzIDM1ODQgMjYzOCAzNTg0IApRIDMxNzUgMzU4NCAzNDcyIDMyMzIgClEgMzc2OSAyODgxIDM3NjkgMjI0NyAKUSAzNzY5IDE3MjggMzU4NCAxMjU4IApRIDM0MDAgNzg4IDMwNTMgNDE2IApRIDI4MjIgMTY5IDI1MzEgMzkgClEgMjI0MSAtOTEgMTkxOSAtOTEgClEgMTU0NyAtOTEgMTI5NCA2NCAKUSAxMDQxIDIxOSA5MTYgNTI1IApMIDU1NiAtMTMzMSAKTCAtMTkgLTEzMzEgCkwgOTIyIDM1MDAgCkwgMTQ5NyAzNTAwIApMIDEzOTQgMjk2OSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMTMiIGQ9Ik0gMjAzNCA0MjUwIApRIDE1NDcgNDI1MCAxMzAxIDM3NzAgClEgMTA1NiAzMjkxIDEwNTYgMjMyOCAKUSAxMDU2IDEzNjkgMTMwMSA4ODkgClEgMTU0NyA0MDkgMjAzNCA0MDkgClEgMjUyNSA0MDkgMjc3MCA4ODkgClEgMzAxNiAxMzY5IDMwMTYgMjMyOCAKUSAzMDE2IDMyOTEgMjc3MCAzNzcwIApRIDI1MjUgNDI1MCAyMDM0IDQyNTAgCnoKTSAyMDM0IDQ3NTAgClEgMjgxOSA0NzUwIDMyMzMgNDEyOSAKUSAzNjQ3IDM1MDkgMzY0NyAyMzI4IApRIDM2NDcgMTE1MCAzMjMzIDUyOSAKUSAyODE5IC05MSAyMDM0IC05MSAKUSAxMjUwIC05MSA4MzYgNTI5IApRIDQyMiAxMTUwIDQyMiAyMzI4IApRIDQyMiAzNTA5IDgzNiA0MTI5IApRIDEyNTAgNDc1MCAyMDM0IDQ3NTAgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTUzIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTEzIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg2My40NzY1NjIgLTE0Ljk5OTk1MSkgc2NhbGUoMC43KSIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="p_0"> the conditional four-color answer distribution. Output-row and fitted-head interventions leave the transformer body unchanged. Looping instead creates a different hidden state <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjExcHQiIGhlaWdodD0iMTBwdCIgdmlld0JveD0iMCAwIDExIDEwIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDYuMDM5MDMyPC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMCAKTCAxMSAxMCAKTCAxMSAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICRoX0wkIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCA4KSBzY2FsZSgwLjEgLTAuMSkiPgogICAgPGRlZnM+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS00YiIgZD0iTSAzNTY2IDIxMTMgCkwgMzE1NiAwIApMIDI1NzggMCAKTCAyOTg4IDIwOTEgClEgMzAxNiAyMjM4IDMwMzEgMjM1MCAKUSAzMDQ3IDI0NjMgMzA0NyAyNTI4IApRIDMwNDcgMjc5MSAyODgxIDI5MzcgClEgMjcxNiAzMDg0IDI0MTkgMzA4NCAKUSAxOTU2IDMwODQgMTYxNyAyNzcxIApRIDEyNzggMjQ1OSAxMTc4IDE5NDEgCkwgODAwIDAgCkwgMjI1IDAgCkwgMTE3MiA0ODYzIApMIDE3NDcgNDg2MyAKTCAxMzc1IDI5NTAgClEgMTU5NCAzMjQ0IDE5MzQgMzQxNCAKUSAyMjc1IDM1ODQgMjY1MCAzNTg0IApRIDMxMTMgMzU4NCAzMzY3IDMzMzQgClEgMzYyMiAzMDg0IDM2MjIgMjYzMSAKUSAzNjIyIDI1MTkgMzYwOCAyMzkxIApRIDM1OTQgMjI2MyAzNTY2IDIxMTMgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLU9ibGlxdWUtMmYiIGQ9Ik0gMTA3NSA0NjY2IApMIDE3MDkgNDY2NiAKTCA5MDkgNTI1IApMIDMxODEgNTI1IApMIDMwNzggMCAKTCAxNzIgMCAKTCAxMDc1IDQ2NjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTRiIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTJmIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg2My4zNzg5MDYgLTE0Ljk4NDMyNikgc2NhbGUoMC43KSIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="h_L">.





<figure id="fig:mechanism"><svg xmlns:xlink="http://www.w3.org/1999/xlink" width="423.12pt" height="170.12021pt" viewBox="0 0 423.12 170.12021" xmlns="http://www.w3.org/2000/svg" version="1.1">
 <metadata>
  <rdf:RDF xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:cc="http://creativecommons.org/ns#" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
   <cc:Work>
    <dc:type rdf:resource="http://purl.org/dc/dcmitype/StillImage"/>
    <dc:date>2026-11-30T18:20:13.538726</dc:date>
    <dc:format>image/svg+xml</dc:format>
    <dc:creator>
     <cc:Agent>
      <dc:title>OPEN-1B manuscript asset generator</dc:title>
     </cc:Agent>
    </dc:creator>
   </cc:Work>
  </rdf:RDF>
 </metadata>
 <defs>
  <style type="text/css">*{stroke-linejoin: round; stroke-linecap: butt}</style>
 </defs>
 <g id="mechanism-figure_1">
  <g id="mechanism-patch_1">
   <path d="M 0 170.12021 
L 423.12 170.12021 
L 423.12 0 
L 0 0 
z
" style="fill: #ffffff"/>
  </g>
  <g id="mechanism-axes_1">
   <g id="mechanism-patch_2">
    <path d="M 12.4452 96.785867 
L 59.652 96.785867 
Q 61.75008 96.785867 61.75008 94.948802 
L 61.75008 67.392826 
Q 61.75008 65.555761 59.652 65.555761 
L 12.4452 65.555761 
Q 10.34712 65.555761 10.34712 67.392826 
L 10.34712 94.948802 
Q 10.34712 96.785867 12.4452 96.785867 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #edf1f5; stroke: #445366; stroke-width: 0.8; stroke-linejoin: miter"/>
   </g>
   <g id="mechanism-patch_3">
    <path d="M 83.2554 73.822554 
L 164.556 73.822554 
Q 166.65408 73.822554 166.65408 71.985488 
L 166.65408 42.133181 
Q 166.65408 40.296116 164.556 40.296116 
L 83.2554 40.296116 
Q 81.15732 40.296116 81.15732 42.133181 
L 81.15732 71.985488 
Q 81.15732 73.822554 83.2554 73.822554 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #edf1f5; stroke: #445366; stroke-width: 0.8; stroke-linejoin: miter"/>
   </g>
   <g id="mechanism-patch_4">
    <path d="M 83.2554 156.490483 
L 182.9142 156.490483 
Q 185.01228 156.490483 185.01228 154.653417 
L 185.01228 124.80111 
Q 185.01228 122.964045 182.9142 122.964045 
L 83.2554 122.964045 
Q 81.15732 122.964045 81.15732 124.80111 
L 81.15732 154.653417 
Q 81.15732 156.490483 83.2554 156.490483 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #eee7f4; stroke: #445366; stroke-width: 0.8; stroke-linejoin: miter"/>
   </g>
   <g id="mechanism-patch_5">
    <path d="M 211.7628 43.970246 
L 316.6668 43.970246 
Q 318.76488 43.970246 318.76488 42.133181 
L 318.76488 18.251335 
Q 318.76488 16.41427 316.6668 16.41427 
L 211.7628 16.41427 
Q 209.66472 16.41427 209.66472 18.251335 
L 209.66472 42.133181 
Q 209.66472 43.970246 211.7628 43.970246 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #edf1f5; stroke: #445366; stroke-width: 0.8; stroke-linejoin: miter"/>
   </g>
   <g id="mechanism-patch_6">
    <path d="M 211.7628 84.844944 
L 316.6668 84.844944 
Q 318.76488 84.844944 318.76488 83.007879 
L 318.76488 59.126033 
Q 318.76488 57.288968 316.6668 57.288968 
L 211.7628 57.288968 
Q 209.66472 57.288968 209.66472 59.126033 
L 209.66472 83.007879 
Q 209.66472 84.844944 211.7628 84.844944 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #f8ebd9; stroke: #445366; stroke-width: 0.8; stroke-linejoin: miter"/>
   </g>
   <g id="mechanism-patch_7">
    <path d="M 211.7628 125.260376 
L 316.6668 125.260376 
Q 318.76488 125.260376 318.76488 123.423311 
L 318.76488 99.541465 
Q 318.76488 97.7044 316.6668 97.7044 
L 211.7628 97.7044 
Q 209.66472 97.7044 209.66472 99.541465 
L 209.66472 123.423311 
Q 209.66472 125.260376 211.7628 125.260376 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #dff0ef; stroke: #445366; stroke-width: 0.8; stroke-linejoin: miter"/>
   </g>
   <g id="mechanism-patch_8">
    <path d="M 211.7628 160.164613 
L 316.6668 160.164613 
Q 318.76488 160.164613 318.76488 158.327548 
L 318.76488 135.364234 
Q 318.76488 133.527169 316.6668 133.527169 
L 211.7628 133.527169 
Q 209.66472 133.527169 209.66472 135.364234 
L 209.66472 158.327548 
Q 209.66472 160.164613 211.7628 160.164613 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #edf1f5; stroke: #445366; stroke-width: 0.8; stroke-linejoin: miter"/>
   </g>
   <g id="mechanism-patch_9">
    <path d="M 321.810067 30.192258 
Q 324.531132 30.192258 326.245967 30.192258 
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: none; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
    <path d="M 323.045967 28.592258 
L 326.245967 30.192258 
L 323.045967 31.792258 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #445366; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
   </g>
   <g id="mechanism-patch_10">
    <path d="M 321.810067 71.066956 
Q 324.531132 71.066956 326.245967 71.066956 
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: none; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
    <path d="M 323.045967 69.466956 
L 326.245967 71.066956 
L 323.045967 72.666956 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #445366; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
   </g>
   <g id="mechanism-patch_11">
    <path d="M 321.810067 111.482388 
Q 324.531132 111.482388 326.245967 111.482388 
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: none; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
    <path d="M 323.045967 109.882388 
L 326.245967 111.482388 
L 323.045967 113.082388 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #445366; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
   </g>
   <g id="mechanism-patch_12">
    <path d="M 321.810067 146.845891 
Q 324.531132 146.845891 326.245967 146.845891 
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: none; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
    <path d="M 323.045967 145.245891 
L 326.245967 146.845891 
L 323.045967 148.445891 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #445366; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
   </g>
   <g id="mechanism-patch_13">
    <path d="M 64.142882 75.097926 
Q 70.928259 67.623473 77.037295 60.894046 
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: none; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
    <path d="M 73.701746 62.18792 
L 77.037295 60.894046 
L 76.071065 64.33881 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #445366; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
   </g>
   <g id="mechanism-patch_14">
    <path d="M 63.437258 93.167211 
Q 70.928353 115.383699 78.097946 136.646701 
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: none; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
    <path d="M 78.59164 133.103219 
L 78.097946 136.646701 
L 75.559376 134.125656 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #445366; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
   </g>
   <g id="mechanism-patch_15">
    <path d="M 170.228653 57.288968 
Q 171.63775 57.288968 172.040616 57.288968 
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: none; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
    <path d="M 168.840616 55.688968 
L 172.040616 57.288968 
L 168.840616 58.888968 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #445366; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
   </g>
   <g id="mechanism-patch_16">
    <path d="M 186.808787 55.750941 
Q 196.550433 43.971802 205.650797 32.96807 
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: none; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
    <path d="M 202.378431 34.414314 
L 205.650797 32.96807 
L 204.844372 36.453709 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #445366; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
   </g>
   <g id="mechanism-patch_17">
    <path d="M 187.308976 60.508933 
Q 196.551288 65.325902 204.901289 69.677811 
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: none; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
    <path d="M 202.803064 66.779975 
L 204.901289 69.677811 
L 201.324085 69.617689 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #445366; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
   </g>
   <g id="mechanism-patch_18">
    <path d="M 186.387928 65.069304 
Q 196.551357 86.681238 206.286574 107.382604 
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: none; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
    <path d="M 206.372668 103.805931 
L 206.286574 107.382604 
L 203.476892 105.167726 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #445366; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
   </g>
   <g id="mechanism-patch_19">
    <path d="M 198.248599 141.018165 
Q 202.060214 143.402041 205.018711 145.252355 
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: none; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
    <path d="M 203.154045 142.198993 
L 205.018711 145.252355 
L 201.457222 144.91207 
z
" clip-path="url(#mechanism-pc8a4131ad6)" style="fill: #445366; stroke: #445366; stroke-width: 0.9; stroke-linecap: round"/>
   </g>
   <g id="mechanism-text_1">
    <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(21.699225 78.447845)">Prompt</text>
    <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(22.779225 88.050033)">tokens</text>
   </g>
   <g id="mechanism-text_2">
    <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(97.0882 54.336678)">Original body</text>
    <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(94.38945 63.938866)">24 fixed layers</text>
   </g>
   <g id="mechanism-text_3">
    <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(97.55605 137.004607)">Repeated window</text>
    <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(90.87105 146.606795)">between prefix/suffix</text>
   </g>
   <g id="mechanism-text_4">
    <!-- $h_0$ -->
    <g transform="translate(173.13756 58.2075)">
     <text>
      <tspan x="0" y="-0.640625" style="font-style: oblique; font-size: 11px; font-family: 'DejaVu Sans'">h</tspan>
      <tspan x="6.97168" y="1.00937" style="font-size: 7.7px; font-family: 'DejaVu Sans'">0</tspan>
     </text>
    </g>
   </g>
   <g id="mechanism-text_5">
    <!-- $h_L$ -->
    <g transform="translate(184.952 139.956897)">
     <text>
      <tspan x="0" y="-0.640625" style="font-style: oblique; font-size: 11px; font-family: 'DejaVu Sans'">h</tspan>
      <tspan x="6.97168" y="1.00937" style="font-style: oblique; font-size: 7.7px; font-family: 'DejaVu Sans'">L</tspan>
     </text>
    </g>
   </g>
   <g id="mechanism-text_6">
    <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: middle" x="264.2148" y="32.270695" transform="rotate(-0 264.2148 32.270695)">Original vocabulary rows</text>
   </g>
   <g id="mechanism-text_7">
    <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: middle" x="264.2148" y="73.145393" transform="rotate(-0 264.2148 73.145393)">Edited existing color rows</text>
   </g>
   <g id="mechanism-text_8">
    <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(216.986675 108.759732)">Original aliases + fitted</text>
    <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(228.4023 118.361919)">feature correction</text>
   </g>
   <g id="mechanism-text_9">
    <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: middle" x="264.2148" y="148.924328" transform="rotate(-0 264.2148 148.924328)">Original vocabulary rows</text>
   </g>
   <g id="mechanism-text_10">
    <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: start" x="335.025" y="32.270695" transform="rotate(-0 335.025 32.270695)">Native decision</text>
   </g>
   <g id="mechanism-text_11">
    <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: start" x="335.025" y="73.145393" transform="rotate(-0 335.025 73.145393)">Literal-row decision</text>
   </g>
   <g id="mechanism-text_12">
    <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: start" x="335.025" y="113.560825" transform="rotate(-0 335.025 113.560825)">Fitted-head decision</text>
   </g>
   <g id="mechanism-text_13">
    <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: start" x="335.025" y="148.924328" transform="rotate(-0 335.025 148.924328)">Loop decision</text>
   </g>
   <g id="mechanism-text_14">
    <text style="font-weight: 700; font-size: 8.5px; font-family: 'DejaVu Sans'; text-anchor: start" x="12.4452" y="13.658672" transform="rotate(-0 12.4452 13.658672)">Implemented paths (schematic; not measured timing)</text>
   </g>
  </g>
 </g>
 <defs>
  <clipPath id="mechanism-pc8a4131ad6">
   <rect x="7.2" y="7.68821" width="393.39" height="155.232"/>
  </clipPath>
 </defs>
</svg>
<figcaption><strong>Figure 1.</strong> <p>Implemented inference paths. Native, literal-row and fitted-readout decisions share the unchanged transformer body. The fitted branch includes the original alias readout plus a correction; it is not a replacement hidden representation. Internal repetition changes the executed graph and latent state. The schematic depicts functional dependencies, not measured timing or allocation.</p></figcaption></figure>







### Composed-Residual Refinement


Let <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjdwdCIgaGVpZ2h0PSI4cHQiIHZpZXdCb3g9IjAgMCA3IDgiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNi4wNDUyMDY8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDggCkwgNyA4IApMIDcgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkQiQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDgpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTI1IiBkPSJNIDEwODEgNDY2NiAKTCAyNjk0IDQ2NjYgClEgMzM1MCA0NjY2IDM2NzUgNDQyMiAKUSA0MDAwIDQxNzggNDAwMCAzNjg4IApRIDQwMDAgMzIzOCAzNzIwIDI5MTEgClEgMzQ0MSAyNTg0IDI5ODggMjUxNiAKUSAzMzc1IDI0MjggMzU2OSAyMTgxIApRIDM3NjMgMTkzNCAzNzYzIDE1MjIgClEgMzc2MyA4MTkgMzI0MiA0MDkgClEgMjcyMiAwIDE4MTkgMCAKTCAxNzIgMCAKTCAxMDgxIDQ2NjYgCnoKTSAxMjM0IDIyMjggCkwgOTAzIDUxOSAKTCAxOTE5IDUxOSAKUSAyNDkxIDUxOSAyODAwIDc4MSAKUSAzMTA5IDEwNDQgMzEwOSAxNTIyIApRIDMxMDkgMTg5MSAyOTA0IDIwNTkgClEgMjcwMCAyMjI4IDIyNDcgMjIyOCAKTCAxMjM0IDIyMjggCnoKTSAxNjA2IDQxNDcgCkwgMTMzMSAyNzQxIApMIDIyNzIgMjc0MSAKUSAyNzc1IDI3NDEgMzA1OCAyOTU5IApRIDMzNDEgMzE3OCAzMzQxIDM1NjYgClEgMzM0MSAzODY5IDMxNTAgNDAwOCAKUSAyOTU5IDQxNDcgMjU0MSA0MTQ3IApMIDE2MDYgNDE0NyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICA8L2RlZnM+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtMjUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC4wOTM3NSkiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="B"> compose a half-open window of physical layers and <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjEwcHQiIGhlaWdodD0iOHB0IiB2aWV3Qm94PSIwIDAgMTAgOCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB2ZXJzaW9uPSIxLjEiPgogPG1ldGFkYXRhPgogIDxyZGY6UkRGIHhtbG5zOmRjPSJodHRwOi8vcHVybC5vcmcvZGMvZWxlbWVudHMvMS4xLyIgeG1sbnM6Y2M9Imh0dHA6Ly9jcmVhdGl2ZWNvbW1vbnMub3JnL25zIyIgeG1sbnM6cmRmPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5LzAyLzIyLXJkZi1zeW50YXgtbnMjIj4KICAgPGNjOldvcms+CiAgICA8ZGM6dHlwZSByZGY6cmVzb3VyY2U9Imh0dHA6Ly9wdXJsLm9yZy9kYy9kY21pdHlwZS9TdGlsbEltYWdlIi8+CiAgICA8ZGM6ZGF0ZT4yMDI2LTExLTMwVDE4OjE2OjA2LjA1MzU4NTwvZGM6ZGF0ZT4KICAgIDxkYzpmb3JtYXQ+aW1hZ2Uvc3ZnK3htbDwvZGM6Zm9ybWF0PgogICAgPGRjOmNyZWF0b3I+CiAgICAgPGNjOkFnZW50PgogICAgICA8ZGM6dGl0bGU+TWF0cGxvdGxpYiB2My4xMS4yLCBodHRwczovL21hdHBsb3RsaWIub3JnLzwvZGM6dGl0bGU+CiAgICAgPC9jYzpBZ2VudD4KICAgIDwvZGM6Y3JlYXRvcj4KICAgPC9jYzpXb3JrPgogIDwvcmRmOlJERj4KIDwvbWV0YWRhdGE+CiA8ZGVmcz4KICA8c3R5bGUgdHlwZT0idGV4dC9jc3MiPip7c3Ryb2tlLWxpbmVqb2luOiByb3VuZDsgc3Ryb2tlLWxpbmVjYXA6IGJ1dHR9PC9zdHlsZT4KIDwvZGVmcz4KIDxnIGlkPSJmaWd1cmVfMSI+CiAgPGcgaWQ9InBhdGNoXzEiPgogICA8cGF0aCBkPSJNIDAgOCAKTCAxMCA4IApMIDEwIDAgCkwgMCAwIAp6CiIgc3R5bGU9ImZpbGw6ICNmZmZmZmYiLz4KICA8L2c+CiAgPGcgaWQ9InRleHRfMSI+CiAgIDwhLS0gJHpfMCQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDYpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTVkIiBkPSJNIDc0NCAzNTAwIApMIDM0NzUgMzUwMCAKTCAzMzcyIDI5NzUgCkwgNzM4IDQ1OSAKTCAyOTEzIDQ1OSAKTCAyODIyIDAgCkwgLTE5IDAgCkwgODQgNTI1IApMIDI3MTkgMzA0MSAKTCA2NTMgMzA0MSAKTCA3NDQgMzUwMCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMTMiIGQ9Ik0gMjAzNCA0MjUwIApRIDE1NDcgNDI1MCAxMzAxIDM3NzAgClEgMTA1NiAzMjkxIDEwNTYgMjMyOCAKUSAxMDU2IDEzNjkgMTMwMSA4ODkgClEgMTU0NyA0MDkgMjAzNCA0MDkgClEgMjUyNSA0MDkgMjc3MCA4ODkgClEgMzAxNiAxMzY5IDMwMTYgMjMyOCAKUSAzMDE2IDMyOTEgMjc3MCAzNzcwIApRIDI1MjUgNDI1MCAyMDM0IDQyNTAgCnoKTSAyMDM0IDQ3NTAgClEgMjgxOSA0NzUwIDMyMzMgNDEyOSAKUSAzNjQ3IDM1MDkgMzY0NyAyMzI4IApRIDM2NDcgMTE1MCAzMjMzIDUyOSAKUSAyODE5IC05MSAyMDM0IC05MSAKUSAxMjUwIC05MSA4MzYgNTI5IApRIDQyMiAxMTUwIDQyMiAyMzI4IApRIDQyMiAzNTA5IDgzNiA0MTI5IApRIDEyNTAgNDc1MCAyMDM0IDQ3NTAgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTVkIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDAuMzEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDUyLjQ5MDIzNCAtMTQuNjg3NDUxKSBzY2FsZSgwLjcpIi8+CiAgIDwvZz4KICA8L2c+CiA8L2c+Cjwvc3ZnPgo=" alt="z_0"> be its input. With <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjdwdCIgaGVpZ2h0PSI4cHQiIHZpZXdCb3g9IjAgMCA3IDgiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNi4wNzE5MTk8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDggCkwgNyA4IApMIDcgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkSyQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDgpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTJlIiBkPSJNIDEwODEgNDY2NiAKTCAxNzE2IDQ2NjYgCkwgMTMzMSAyNzAwIApMIDM3ODEgNDY2NiAKTCA0NjIyIDQ2NjYgCkwgMTg1MCAyNDM4IApMIDM4NzggMCAKTCAzMTA5IDAgCkwgMTI0NyAyMjcyIApMIDgwNiAwIApMIDE3MiAwIApMIDEwODEgNDY2NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICA8L2RlZnM+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtMmUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC4wOTM3NSkiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="K"> passes, gain <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjdwdCIgaGVpZ2h0PSI5cHQiIHZpZXdCb3g9IjAgMCA3IDkiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNi4wNzY0OTE8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDkgCkwgNyA5IApMIDcgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkZyQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDYpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTRhIiBkPSJNIDM4MTYgMzUwMCAKTCAzMjE5IDQzNCAKUSAzMDQ3IC00NTYgMjU2MSAtODkzIApRIDIwNzUgLTEzMzEgMTI1MyAtMTMzMSAKUSA5NTAgLTEzMzEgNjkwIC0xMjg2IApRIDQzMSAtMTI0MSAyMDYgLTExNDcgCkwgMzEzIC01ODggClEgNTI1IC03MjUgNzYyIC03OTAgClEgMTAwMCAtODU2IDEyNjkgLTg1NiAKUSAxODE2IC04NTYgMjE2NyAtNTU3IApRIDI1MTkgLTI1OSAyNjMxIDMwMCAKTCAyNjgxIDU2MyAKUSAyNDQxIDI4OCAyMTIyIDE0NCAKUSAxODAzIDAgMTQzNCAwIApRIDkwMyAwIDU5OCAzNTEgClEgMjk0IDcwMyAyOTQgMTMxOSAKUSAyOTQgMTgwMyA0NzggMjI2NyAKUSA2NjMgMjczMSA5OTcgMzA5MSAKUSAxMjE5IDMzMjggMTUxNCAzNDU2IApRIDE4MDkgMzU4NCAyMTMxIDM1ODQgClEgMjQ4NCAzNTg0IDI3NDYgMzQyMCAKUSAzMDA5IDMyNTYgMzEzOCAyOTU2IApMIDMyMzggMzUwMCAKTCAzODE2IDM1MDAgCnoKTSAyOTUwIDIyMTYgClEgMjk1MCAyNjQxIDI3NTAgMjg3MiAKUSAyNTUwIDMxMDMgMjE4MSAzMTAzIApRIDE5NTMgMzEwMyAxNzQ3IDMwMTIgClEgMTU0MSAyOTIyIDEzOTQgMjc1OSAKUSAxMTU2IDI0OTEgMTAyMyAyMTI3IApRIDg5MSAxNzYzIDg5MSAxMzc1IApRIDg5MSA5NDQgMTA5MiA3MTIgClEgMTI5NCA0ODEgMTY3MiA0ODEgClEgMjIxOSA0ODEgMjU4NCA5NzYgClEgMjk1MCAxNDcyIDI5NTAgMjIxNiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICA8L2RlZnM+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNGEiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="g"> and positive steps <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjExcHQiIGhlaWdodD0iOXB0IiB2aWV3Qm94PSIwIDAgMTEgOSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB2ZXJzaW9uPSIxLjEiPgogPG1ldGFkYXRhPgogIDxyZGY6UkRGIHhtbG5zOmRjPSJodHRwOi8vcHVybC5vcmcvZGMvZWxlbWVudHMvMS4xLyIgeG1sbnM6Y2M9Imh0dHA6Ly9jcmVhdGl2ZWNvbW1vbnMub3JnL25zIyIgeG1sbnM6cmRmPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5LzAyLzIyLXJkZi1zeW50YXgtbnMjIj4KICAgPGNjOldvcms+CiAgICA8ZGM6dHlwZSByZGY6cmVzb3VyY2U9Imh0dHA6Ly9wdXJsLm9yZy9kYy9kY21pdHlwZS9TdGlsbEltYWdlIi8+CiAgICA8ZGM6ZGF0ZT4yMDI2LTExLTMwVDE4OjE2OjA2LjA4NTIyMzwvZGM6ZGF0ZT4KICAgIDxkYzpmb3JtYXQ+aW1hZ2Uvc3ZnK3htbDwvZGM6Zm9ybWF0PgogICAgPGRjOmNyZWF0b3I+CiAgICAgPGNjOkFnZW50PgogICAgICA8ZGM6dGl0bGU+TWF0cGxvdGxpYiB2My4xMS4yLCBodHRwczovL21hdHBsb3RsaWIub3JnLzwvZGM6dGl0bGU+CiAgICAgPC9jYzpBZ2VudD4KICAgIDwvZGM6Y3JlYXRvcj4KICAgPC9jYzpXb3JrPgogIDwvcmRmOlJERj4KIDwvbWV0YWRhdGE+CiA8ZGVmcz4KICA8c3R5bGUgdHlwZT0idGV4dC9jc3MiPip7c3Ryb2tlLWxpbmVqb2luOiByb3VuZDsgc3Ryb2tlLWxpbmVjYXA6IGJ1dHR9PC9zdHlsZT4KIDwvZGVmcz4KIDxnIGlkPSJmaWd1cmVfMSI+CiAgPGcgaWQ9InBhdGNoXzEiPgogICA8cGF0aCBkPSJNIDAgOSAKTCAxMSA5IApMIDExIDAgCkwgMCAwIAp6CiIgc3R5bGU9ImZpbGw6ICNmZmZmZmYiLz4KICA8L2c+CiAgPGcgaWQ9InRleHRfMSI+CiAgIDwhLS0gJHdfaiQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDYpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTVhIiBkPSJNIDU0NCAzNTAwIApMIDExMTMgMzUwMCAKTCAxMjU5IDY4NCAKTCAyNTY2IDM1MDAgCkwgMzIzMSAzNTAwIApMIDM0MjUgNjg0IApMIDQ2NjYgMzUwMCAKTCA1MjQxIDM1MDAgCkwgMzY0MSAwIApMIDI5NjkgMCAKTCAyNzk3IDI5MDAgCkwgMTQ1OSAwIApMIDc4MSAwIApMIDU0NCAzNTAwIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTRkIiBkPSJNIDkyOCAzNTAwIApMIDE1MDMgMzUwMCAKTCA4MTMgLTYzIApMIDgwOSAtNzggClEgNjk0IC02NzUgNTQ0IC04OTcgClEgNDAzIC0xMTA2IDEzMiAtMTIxOCAKUSAtMTM4IC0xMzMxIC01MDYgLTEzMzEgCkwgLTcyMiAtMTMzMSAKTCAtNjI4IC04NDQgCkwgLTQ4MSAtODQ0IApRIC0xNDQgLTg0NCAtMSAtNzAzIApRIDE0MSAtNTYzIDIzOCAtNjMgCkwgOTI4IDM1MDAgCnoKTSAxMTk3IDQ4NjMgCkwgMTc3MiA0ODYzIApMIDE2MzEgNDEzNCAKTCAxMDU2IDQxMzQgCkwgMTE5NyA0ODYzIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS01YSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAwLjMxMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNGQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDgxLjc4NzEwOSAtMTQuNjg3NDUxKSBzY2FsZSgwLjcpIi8+CiAgIDwvZz4KICA8L2c+CiA8L2c+Cjwvc3ZnPgo=" alt="w_j"> summing to one, the residual update is




<div class="equation" id="eq:residual"><img class="display-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjEyNXB0IiBoZWlnaHQ9IjExcHQiIHZpZXdCb3g9IjAgMCAxMjUgMTEiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNS45MjczNTg8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDExIApMIDEyNSAxMSAKTCAxMjUgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkel97aisxfT16X2orZyB3X2pbQih6X2opLXpfal0uJCAtLT4KICAgPGcgc3R5bGU9ImZpbGw6ICMxZTI5MzUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgOCkgc2NhbGUoMC4xIC0wLjEpIj4KICAgIDxkZWZzPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLU9ibGlxdWUtNWQiIGQ9Ik0gNzQ0IDM1MDAgCkwgMzQ3NSAzNTAwIApMIDMzNzIgMjk3NSAKTCA3MzggNDU5IApMIDI5MTMgNDU5IApMIDI4MjIgMCAKTCAtMTkgMCAKTCA4NCA1MjUgCkwgMjcxOSAzMDQxIApMIDY1MyAzMDQxIApMIDc0NCAzNTAwIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTRkIiBkPSJNIDkyOCAzNTAwIApMIDE1MDMgMzUwMCAKTCA4MTMgLTYzIApMIDgwOSAtNzggClEgNjk0IC02NzUgNTQ0IC04OTcgClEgNDAzIC0xMTA2IDEzMiAtMTIxOCAKUSAtMTM4IC0xMzMxIC01MDYgLTEzMzEgCkwgLTcyMiAtMTMzMSAKTCAtNjI4IC04NDQgCkwgLTQ4MSAtODQ0IApRIC0xNDQgLTg0NCAtMSAtNzAzIApRIDE0MSAtNTYzIDIzOCAtNjMgCkwgOTI4IDM1MDAgCnoKTSAxMTk3IDQ4NjMgCkwgMTc3MiA0ODYzIApMIDE2MzEgNDEzNCAKTCAxMDU2IDQxMzQgCkwgMTE5NyA0ODYzIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1lIiBkPSJNIDI5NDQgNDAxMyAKTCAyOTQ0IDIyNzIgCkwgNDY4NCAyMjcyIApMIDQ2ODQgMTc0MSAKTCAyOTQ0IDE3NDEgCkwgMjk0NCAwIApMIDI0MTkgMCAKTCAyNDE5IDE3NDEgCkwgNjc4IDE3NDEgCkwgNjc4IDIyNzIgCkwgMjQxOSAyMjcyIApMIDI0MTkgNDAxMyAKTCAyOTQ0IDQwMTMgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTE0IiBkPSJNIDc5NCA1MzEgCkwgMTgyNSA1MzEgCkwgMTgyNSA0MDkxIApMIDcwMyAzODY2IApMIDcwMyA0NDQxIApMIDE4MTkgNDY2NiAKTCAyNDUwIDQ2NjYgCkwgMjQ1MCA1MzEgCkwgMzQ4MSA1MzEgCkwgMzQ4MSAwIApMIDc5NCAwIApMIDc5NCA1MzEgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTIwIiBkPSJNIDY3OCAyOTA2IApMIDQ2ODQgMjkwNiAKTCA0Njg0IDIzODEgCkwgNjc4IDIzODEgCkwgNjc4IDI5MDYgCnoKTSA2NzggMTYzMSAKTCA0Njg0IDE2MzEgCkwgNDY4NCAxMTAwIApMIDY3OCAxMTAwIApMIDY3OCAxNjMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTRhIiBkPSJNIDM4MTYgMzUwMCAKTCAzMjE5IDQzNCAKUSAzMDQ3IC00NTYgMjU2MSAtODkzIApRIDIwNzUgLTEzMzEgMTI1MyAtMTMzMSAKUSA5NTAgLTEzMzEgNjkwIC0xMjg2IApRIDQzMSAtMTI0MSAyMDYgLTExNDcgCkwgMzEzIC01ODggClEgNTI1IC03MjUgNzYyIC03OTAgClEgMTAwMCAtODU2IDEyNjkgLTg1NiAKUSAxODE2IC04NTYgMjE2NyAtNTU3IApRIDI1MTkgLTI1OSAyNjMxIDMwMCAKTCAyNjgxIDU2MyAKUSAyNDQxIDI4OCAyMTIyIDE0NCAKUSAxODAzIDAgMTQzNCAwIApRIDkwMyAwIDU5OCAzNTEgClEgMjk0IDcwMyAyOTQgMTMxOSAKUSAyOTQgMTgwMyA0NzggMjI2NyAKUSA2NjMgMjczMSA5OTcgMzA5MSAKUSAxMjE5IDMzMjggMTUxNCAzNDU2IApRIDE4MDkgMzU4NCAyMTMxIDM1ODQgClEgMjQ4NCAzNTg0IDI3NDYgMzQyMCAKUSAzMDA5IDMyNTYgMzEzOCAyOTU2IApMIDMyMzggMzUwMCAKTCAzODE2IDM1MDAgCnoKTSAyOTUwIDIyMTYgClEgMjk1MCAyNjQxIDI3NTAgMjg3MiAKUSAyNTUwIDMxMDMgMjE4MSAzMTAzIApRIDE5NTMgMzEwMyAxNzQ3IDMwMTIgClEgMTU0MSAyOTIyIDEzOTQgMjc1OSAKUSAxMTU2IDI0OTEgMTAyMyAyMTI3IApRIDg5MSAxNzYzIDg5MSAxMzc1IApRIDg5MSA5NDQgMTA5MiA3MTIgClEgMTI5NCA0ODEgMTY3MiA0ODEgClEgMjIxOSA0ODEgMjU4NCA5NzYgClEgMjk1MCAxNDcyIDI5NTAgMjIxNiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS01YSIgZD0iTSA1NDQgMzUwMCAKTCAxMTEzIDM1MDAgCkwgMTI1OSA2ODQgCkwgMjU2NiAzNTAwIApMIDMyMzEgMzUwMCAKTCAzNDI1IDY4NCAKTCA0NjY2IDM1MDAgCkwgNTI0MSAzNTAwIApMIDM2NDEgMCAKTCAyOTY5IDAgCkwgMjc5NyAyOTAwIApMIDE0NTkgMCAKTCA3ODEgMCAKTCA1NDQgMzUwMCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtM2UiIGQ9Ik0gNTUwIDQ4NjMgCkwgMTg3NSA0ODYzIApMIDE4NzUgNDQxNiAKTCAxMTI1IDQ0MTYgCkwgMTEyNSAtMzk3IApMIDE4NzUgLTM5NyAKTCAxODc1IC04NDQgCkwgNTUwIC04NDQgCkwgNTUwIDQ4NjMgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLU9ibGlxdWUtMjUiIGQ9Ik0gMTA4MSA0NjY2IApMIDI2OTQgNDY2NiAKUSAzMzUwIDQ2NjYgMzY3NSA0NDIyIApRIDQwMDAgNDE3OCA0MDAwIDM2ODggClEgNDAwMCAzMjM4IDM3MjAgMjkxMSAKUSAzNDQxIDI1ODQgMjk4OCAyNTE2IApRIDMzNzUgMjQyOCAzNTY5IDIxODEgClEgMzc2MyAxOTM0IDM3NjMgMTUyMiAKUSAzNzYzIDgxOSAzMjQyIDQwOSAKUSAyNzIyIDAgMTgxOSAwIApMIDE3MiAwIApMIDEwODEgNDY2NiAKegpNIDEyMzQgMjIyOCAKTCA5MDMgNTE5IApMIDE5MTkgNTE5IApRIDI0OTEgNTE5IDI4MDAgNzgxIApRIDMxMDkgMTA0NCAzMTA5IDE1MjIgClEgMzEwOSAxODkxIDI5MDQgMjA1OSAKUSAyNzAwIDIyMjggMjI0NyAyMjI4IApMIDEyMzQgMjIyOCAKegpNIDE2MDYgNDE0NyAKTCAxMzMxIDI3NDEgCkwgMjI3MiAyNzQxIApRIDI3NzUgMjc0MSAzMDU4IDI5NTkgClEgMzM0MSAzMTc4IDMzNDEgMzU2NiAKUSAzMzQxIDM4NjkgMzE1MCA0MDA4IApRIDI5NTkgNDE0NyAyNTQxIDQxNDcgCkwgMTYwNiA0MTQ3IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1iIiBkPSJNIDE5ODQgNDg1NiAKUSAxNTY2IDQxMzggMTM2MiAzNDM0IApRIDExNTkgMjczMSAxMTU5IDIwMDkgClEgMTE1OSAxMjg4IDEzNjQgNTgwIApRIDE1NjkgLTEyOCAxOTg0IC04NDQgCkwgMTQ4NCAtODQ0IApRIDEwMTYgLTEwOSA3ODMgNjAwIApRIDU1MCAxMzA5IDU1MCAyMDA5IApRIDU1MCAyNzA2IDc4MSAzNDEyIApRIDEwMTMgNDExOSAxNDg0IDQ4NTYgCkwgMTk4NCA0ODU2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1jIiBkPSJNIDUxMyA0ODU2IApMIDEwMTMgNDg1NiAKUSAxNDgxIDQxMTkgMTcxNCAzNDEyIApRIDE5NDcgMjcwNiAxOTQ3IDIwMDkgClEgMTk0NyAxMzA5IDE3MTQgNjAwIApRIDE0ODEgLTEwOSAxMDEzIC04NDQgCkwgNTEzIC04NDQgClEgOTI4IC0xMjggMTEzMyA1ODAgClEgMTMzOCAxMjg4IDEzMzggMjAwOSAKUSAxMzM4IDI3MzEgMTEzMyAzNDM0IApRIDkyOCA0MTM4IDUxMyA0ODU2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1jOWMiIGQ9Ik0gNjc4IDIyNzIgCkwgNDY4NCAyMjcyIApMIDQ2ODQgMTc0MSAKTCA2NzggMTc0MSAKTCA2NzggMjI3MiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtNDAiIGQ9Ik0gMTk0NyA0ODYzIApMIDE5NDcgLTg0NCAKTCA2MjIgLTg0NCAKTCA2MjIgLTM5NyAKTCAxMzY5IC0zOTcgCkwgMTM2OSA0NDE2IApMIDYyMiA0NDE2IApMIDYyMiA0ODYzIApMIDE5NDcgNDg2MyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMTEiIGQ9Ik0gNjg0IDc5NCAKTCAxMzQ0IDc5NCAKTCAxMzQ0IDAgCkwgNjg0IDAgCkwgNjg0IDc5NCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICA8L2RlZnM+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNWQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNGQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDUyLjQ5MDIzNCAtMTQuOTg0MzI2KSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDg1LjU3NjE3MiAtMTQuOTg0MzI2KSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE0IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxNTcuODY2MjExIC0xNC45ODQzMjYpIHNjYWxlKDAuNykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMjAiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDIyNC42MTkxNDEgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNWQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDMyNy44OTA2MjUgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNGQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDM4MC4zODA4NTkgLTE0Ljk4NDMyNikgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1lIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg0MjIuMDQ1ODk4IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTRhIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg1MjUuMzE3MzgzIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTVhIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg1ODguNzkzOTQ1IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTRkIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg2NzAuNTgxMDU1IC0xNC45ODQzMjYpIHNjYWxlKDAuNykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtM2UiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDY5Mi43NjM2NzIgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtMjUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDczMS43NzczNDQgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWIiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDgwMC4zODA4NTkgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNWQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDgzOS4zOTQ1MzEgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNGQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDg5MS44ODQ3NjYgLTE0Ljk4NDMyNikgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1jIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg5MTQuMDY3MzgzIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1jOWMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDk3Mi41NjM0NzcgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNWQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDEwNzUuODM0OTYxIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTRkIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxMTI4LjMyNTE5NSAtMTQuOTg0MzI2KSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTQwIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxMTUwLjUwNzgxMiAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTEiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDExODkuNTIxNDg0IDAuMDE1NjI1KSIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="z_{j+1}=z_j+g w_j[B(z_j)-z_j]."><span>(1)</span></div>




The selected recipe repeats layers <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjMzcHQiIGhlaWdodD0iMTBwdCIgdmlld0JveD0iMCAwIDMzIDEwIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDYuMDg5MTQ0PC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMCAKTCAzMyAxMCAKTCAzMyAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICRbOCwxMCkkIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCA4KSBzY2FsZSgwLjEgLTAuMSkiPgogICAgPGRlZnM+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtM2UiIGQ9Ik0gNTUwIDQ4NjMgCkwgMTg3NSA0ODYzIApMIDE4NzUgNDQxNiAKTCAxMTI1IDQ0MTYgCkwgMTEyNSAtMzk3IApMIDE4NzUgLTM5NyAKTCAxODc1IC04NDQgCkwgNTUwIC04NDQgCkwgNTUwIDQ4NjMgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTFiIiBkPSJNIDIwMzQgMjIxNiAKUSAxNTg0IDIyMTYgMTMyNiAxOTc1IApRIDEwNjkgMTczNCAxMDY5IDEzMTMgClEgMTA2OSA4OTEgMTMyNiA2NTAgClEgMTU4NCA0MDkgMjAzNCA0MDkgClEgMjQ4NCA0MDkgMjc0MyA2NTEgClEgMzAwMyA4OTQgMzAwMyAxMzEzIApRIDMwMDMgMTczNCAyNzQ1IDE5NzUgClEgMjQ4OCAyMjE2IDIwMzQgMjIxNiAKegpNIDE0MDMgMjQ4NCAKUSA5OTcgMjU4NCA3NzAgMjg2MiAKUSA1NDQgMzE0MSA1NDQgMzU0MSAKUSA1NDQgNDEwMCA5NDIgNDQyNSAKUSAxMzQxIDQ3NTAgMjAzNCA0NzUwIApRIDI3MzEgNDc1MCAzMTI4IDQ0MjUgClEgMzUyNSA0MTAwIDM1MjUgMzU0MSAKUSAzNTI1IDMxNDEgMzI5OCAyODYyIApRIDMwNzIgMjU4NCAyNjY5IDI0ODQgClEgMzEyNSAyMzc4IDMzNzkgMjA2OCAKUSAzNjM0IDE3NTkgMzYzNCAxMzEzIApRIDM2MzQgNjM0IDMyMjAgMjcxIApRIDI4MDYgLTkxIDIwMzQgLTkxIApRIDEyNjMgLTkxIDg0OCAyNzEgClEgNDM0IDYzNCA0MzQgMTMxMyAKUSA0MzQgMTc1OSA2OTAgMjA2OCAKUSA5NDcgMjM3OCAxNDAzIDI0ODQgCnoKTSAxMTcyIDM0ODEgClEgMTE3MiAzMTE5IDEzOTggMjkxNiAKUSAxNjI1IDI3MTMgMjAzNCAyNzEzIApRIDI0NDEgMjcxMyAyNjcwIDI5MTYgClEgMjkwMCAzMTE5IDI5MDAgMzQ4MSAKUSAyOTAwIDM4NDQgMjY3MCA0MDQ3IApRIDI0NDEgNDI1MCAyMDM0IDQyNTAgClEgMTYyNSA0MjUwIDEzOTggNDA0NyAKUSAxMTcyIDM4NDQgMTE3MiAzNDgxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1mIiBkPSJNIDc1MCA3OTQgCkwgMTQwOSA3OTQgCkwgMTQwOSAyNTYgCkwgODk3IC03NDQgCkwgNDk0IC03NDQgCkwgNzUwIDI1NiAKTCA3NTAgNzk0IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xNCIgZD0iTSA3OTQgNTMxIApMIDE4MjUgNTMxIApMIDE4MjUgNDA5MSAKTCA3MDMgMzg2NiAKTCA3MDMgNDQ0MSAKTCAxODE5IDQ2NjYgCkwgMjQ1MCA0NjY2IApMIDI0NTAgNTMxIApMIDM0ODEgNTMxIApMIDM0ODEgMCAKTCA3OTQgMCAKTCA3OTQgNTMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMyIgZD0iTSAyMDM0IDQyNTAgClEgMTU0NyA0MjUwIDEzMDEgMzc3MCAKUSAxMDU2IDMyOTEgMTA1NiAyMzI4IApRIDEwNTYgMTM2OSAxMzAxIDg4OSAKUSAxNTQ3IDQwOSAyMDM0IDQwOSAKUSAyNTI1IDQwOSAyNzcwIDg4OSAKUSAzMDE2IDEzNjkgMzAxNiAyMzI4IApRIDMwMTYgMzI5MSAyNzcwIDM3NzAgClEgMjUyNSA0MjUwIDIwMzQgNDI1MCAKegpNIDIwMzQgNDc1MCAKUSAyODE5IDQ3NTAgMzIzMyA0MTI5IApRIDM2NDcgMzUwOSAzNjQ3IDIzMjggClEgMzY0NyAxMTUwIDMyMzMgNTI5IApRIDI4MTkgLTkxIDIwMzQgLTkxIApRIDEyNTAgLTkxIDgzNiA1MjkgClEgNDIyIDExNTAgNDIyIDIzMjggClEgNDIyIDM1MDkgODM2IDQxMjkgClEgMTI1MCA0NzUwIDIwMzQgNDc1MCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtYyIgZD0iTSA1MTMgNDg1NiAKTCAxMDEzIDQ4NTYgClEgMTQ4MSA0MTE5IDE3MTQgMzQxMiAKUSAxOTQ3IDI3MDYgMTk0NyAyMDA5IApRIDE5NDcgMTMwOSAxNzE0IDYwMCAKUSAxNDgxIC0xMDkgMTAxMyAtODQ0IApMIDUxMyAtODQ0IApRIDkyOCAtMTI4IDExMzMgNTgwIApRIDEzMzggMTI4OCAxMzM4IDIwMDkgClEgMTMzOCAyNzMxIDExMzMgMzQzNCAKUSA5MjggNDEzOCA1MTMgNDg1NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICA8L2RlZnM+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTNlIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xYiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMzkuMDEzNjcyIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1mIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxMDIuNjM2NzE5IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xNCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTUzLjkwNjI1IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjE3LjUyOTI5NyAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtYyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjgxLjE1MjM0NCAwLjAxNTYyNSkiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="[8,10)"> twice with <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjI1cHQiIGhlaWdodD0iMTFwdCIgdmlld0JveD0iMCAwIDI1IDExIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDYuMDkzNjcwPC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMSAKTCAyNSAxMSAKTCAyNSAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICRnPTEkIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCA4KSBzY2FsZSgwLjEgLTAuMSkiPgogICAgPGRlZnM+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS00YSIgZD0iTSAzODE2IDM1MDAgCkwgMzIxOSA0MzQgClEgMzA0NyAtNDU2IDI1NjEgLTg5MyAKUSAyMDc1IC0xMzMxIDEyNTMgLTEzMzEgClEgOTUwIC0xMzMxIDY5MCAtMTI4NiAKUSA0MzEgLTEyNDEgMjA2IC0xMTQ3IApMIDMxMyAtNTg4IApRIDUyNSAtNzI1IDc2MiAtNzkwIApRIDEwMDAgLTg1NiAxMjY5IC04NTYgClEgMTgxNiAtODU2IDIxNjcgLTU1NyAKUSAyNTE5IC0yNTkgMjYzMSAzMDAgCkwgMjY4MSA1NjMgClEgMjQ0MSAyODggMjEyMiAxNDQgClEgMTgwMyAwIDE0MzQgMCAKUSA5MDMgMCA1OTggMzUxIApRIDI5NCA3MDMgMjk0IDEzMTkgClEgMjk0IDE4MDMgNDc4IDIyNjcgClEgNjYzIDI3MzEgOTk3IDMwOTEgClEgMTIxOSAzMzI4IDE1MTQgMzQ1NiAKUSAxODA5IDM1ODQgMjEzMSAzNTg0IApRIDI0ODQgMzU4NCAyNzQ2IDM0MjAgClEgMzAwOSAzMjU2IDMxMzggMjk1NiAKTCAzMjM4IDM1MDAgCkwgMzgxNiAzNTAwIAp6Ck0gMjk1MCAyMjE2IApRIDI5NTAgMjY0MSAyNzUwIDI4NzIgClEgMjU1MCAzMTAzIDIxODEgMzEwMyAKUSAxOTUzIDMxMDMgMTc0NyAzMDEyIApRIDE1NDEgMjkyMiAxMzk0IDI3NTkgClEgMTE1NiAyNDkxIDEwMjMgMjEyNyAKUSA4OTEgMTc2MyA4OTEgMTM3NSAKUSA4OTEgOTQ0IDEwOTIgNzEyIApRIDEyOTQgNDgxIDE2NzIgNDgxIApRIDIyMTkgNDgxIDI1ODQgOTc2IApRIDI5NTAgMTQ3MiAyOTUwIDIyMTYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTIwIiBkPSJNIDY3OCAyOTA2IApMIDQ2ODQgMjkwNiAKTCA0Njg0IDIzODEgCkwgNjc4IDIzODEgCkwgNjc4IDI5MDYgCnoKTSA2NzggMTYzMSAKTCA0Njg0IDE2MzEgCkwgNDY4NCAxMTAwIApMIDY3OCAxMTAwIApMIDY3OCAxNjMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xNCIgZD0iTSA3OTQgNTMxIApMIDE4MjUgNTMxIApMIDE4MjUgNDA5MSAKTCA3MDMgMzg2NiAKTCA3MDMgNDQ0MSAKTCAxODE5IDQ2NjYgCkwgMjQ1MCA0NjY2IApMIDI0NTAgNTMxIApMIDM0ODEgNTMxIApMIDM0ODEgMCAKTCA3OTQgMCAKTCA3OTQgNTMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS00YSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAwLjA5Mzc1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0yMCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoODIuOTU4OTg0IDAuMDkzNzUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE0IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxODYuMjMwNDY5IDAuMDkzNzUpIi8+CiAgIDwvZz4KICA8L2c+CiA8L2c+Cjwvc3ZnPgo=" alt="g=1"> and <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjY3cHQiIGhlaWdodD0iMTBwdCIgdmlld0JveD0iMCAwIDY3IDEwIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDYuMDk4OTM3PC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMCAKTCA2NyAxMCAKTCA2NyAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICR3XzA9d18xPTEvMiQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDgpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTVhIiBkPSJNIDU0NCAzNTAwIApMIDExMTMgMzUwMCAKTCAxMjU5IDY4NCAKTCAyNTY2IDM1MDAgCkwgMzIzMSAzNTAwIApMIDM0MjUgNjg0IApMIDQ2NjYgMzUwMCAKTCA1MjQxIDM1MDAgCkwgMzY0MSAwIApMIDI5NjkgMCAKTCAyNzk3IDI5MDAgCkwgMTQ1OSAwIApMIDc4MSAwIApMIDU0NCAzNTAwIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMyIgZD0iTSAyMDM0IDQyNTAgClEgMTU0NyA0MjUwIDEzMDEgMzc3MCAKUSAxMDU2IDMyOTEgMTA1NiAyMzI4IApRIDEwNTYgMTM2OSAxMzAxIDg4OSAKUSAxNTQ3IDQwOSAyMDM0IDQwOSAKUSAyNTI1IDQwOSAyNzcwIDg4OSAKUSAzMDE2IDEzNjkgMzAxNiAyMzI4IApRIDMwMTYgMzI5MSAyNzcwIDM3NzAgClEgMjUyNSA0MjUwIDIwMzQgNDI1MCAKegpNIDIwMzQgNDc1MCAKUSAyODE5IDQ3NTAgMzIzMyA0MTI5IApRIDM2NDcgMzUwOSAzNjQ3IDIzMjggClEgMzY0NyAxMTUwIDMyMzMgNTI5IApRIDI4MTkgLTkxIDIwMzQgLTkxIApRIDEyNTAgLTkxIDgzNiA1MjkgClEgNDIyIDExNTAgNDIyIDIzMjggClEgNDIyIDM1MDkgODM2IDQxMjkgClEgMTI1MCA0NzUwIDIwMzQgNDc1MCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMjAiIGQ9Ik0gNjc4IDI5MDYgCkwgNDY4NCAyOTA2IApMIDQ2ODQgMjM4MSAKTCA2NzggMjM4MSAKTCA2NzggMjkwNiAKegpNIDY3OCAxNjMxIApMIDQ2ODQgMTYzMSAKTCA0Njg0IDExMDAgCkwgNjc4IDExMDAgCkwgNjc4IDE2MzEgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTE0IiBkPSJNIDc5NCA1MzEgCkwgMTgyNSA1MzEgCkwgMTgyNSA0MDkxIApMIDcwMyAzODY2IApMIDcwMyA0NDQxIApMIDE4MTkgNDY2NiAKTCAyNDUwIDQ2NjYgCkwgMjQ1MCA1MzEgCkwgMzQ4MSA1MzEgCkwgMzQ4MSAwIApMIDc5NCAwIApMIDc5NCA1MzEgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTEyIiBkPSJNIDE2MjUgNDY2NiAKTCAyMTU2IDQ2NjYgCkwgNTMxIC01OTQgCkwgMCAtNTk0IApMIDE2MjUgNDY2NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMTUiIGQ9Ik0gMTIyOCA1MzEgCkwgMzQzMSA1MzEgCkwgMzQzMSAwIApMIDQ2OSAwIApMIDQ2OSA1MzEgClEgODI4IDkwMyAxNDQ4IDE1MjkgClEgMjA2OSAyMTU2IDIyMjggMjMzOCAKUSAyNTMxIDI2NzggMjY1MSAyOTE0IApRIDI3NzIgMzE1MCAyNzcyIDMzNzggClEgMjc3MiAzNzUwIDI1MTEgMzk4NCAKUSAyMjUwIDQyMTkgMTgzMSA0MjE5IApRIDE1MzQgNDIxOSAxMjA0IDQxMTYgClEgODc1IDQwMTMgNTAwIDM4MDMgCkwgNTAwIDQ0NDEgClEgODgxIDQ1OTQgMTIxMiA0NjcyIApRIDE1NDQgNDc1MCAxODE5IDQ3NTAgClEgMjU0NCA0NzUwIDI5NzUgNDM4NyAKUSAzNDA2IDQwMjUgMzQwNiAzNDE5IApRIDM0MDYgMzEzMSAzMjk4IDI4NzMgClEgMzE5MSAyNjE2IDI5MDYgMjI2NiAKUSAyODI4IDIxNzUgMjQwOSAxNzQyIApRIDE5OTEgMTMwOSAxMjI4IDUzMSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICA8L2RlZnM+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNWEiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC43ODEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDgxLjc4NzEwOSAtMTQuMjE4NzAxKSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTIwIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxNDguNTQwMDM5IDAuNzgxMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNWEiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDI1MS44MTE1MjMgMC43ODEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDMzMy41OTg2MzMgLTE0LjIxODcwMSkgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0yMCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNDAwLjM1MTU2MiAwLjc4MTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xNCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNTAzLjYyMzA0NyAwLjc4MTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNTY3LjI0NjA5NCAwLjc4MTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjAwLjkzNzUgMC43ODEyNSkiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="w_0=w_1=1/2">. Subtraction and blending use FP32, followed by a BF16 cast. Prefix and suffix execute once. The one-pass, unit-gain case returns the original block directly. Repetition uses the same positions and masks, with no KV cache shared across passes.

This is a change to integration arithmetic, not a literal edit to the pretrained matrices. Its 26 nominal layer applications per token exceed the native 24 but remain below a two-native-prompt control's 48. Nominal layer work is not an exact FLOP or service-latency measurement. Stability requires more than a high successive-state cosine: a fixed or collapsed state could be stable and useless.



### Physical Projection Scaling


A different operator scales each attention-output and MLP-down matrix in a window by <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjE3cHQiIGhlaWdodD0iMTFwdCIgdmlld0JveD0iMCAwIDE3IDExIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDYuMTAzNTI2PC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMSAKTCAxNyAxMSAKTCAxNyAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICRnL0skIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCA4KSBzY2FsZSgwLjEgLTAuMSkiPgogICAgPGRlZnM+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS00YSIgZD0iTSAzODE2IDM1MDAgCkwgMzIxOSA0MzQgClEgMzA0NyAtNDU2IDI1NjEgLTg5MyAKUSAyMDc1IC0xMzMxIDEyNTMgLTEzMzEgClEgOTUwIC0xMzMxIDY5MCAtMTI4NiAKUSA0MzEgLTEyNDEgMjA2IC0xMTQ3IApMIDMxMyAtNTg4IApRIDUyNSAtNzI1IDc2MiAtNzkwIApRIDEwMDAgLTg1NiAxMjY5IC04NTYgClEgMTgxNiAtODU2IDIxNjcgLTU1NyAKUSAyNTE5IC0yNTkgMjYzMSAzMDAgCkwgMjY4MSA1NjMgClEgMjQ0MSAyODggMjEyMiAxNDQgClEgMTgwMyAwIDE0MzQgMCAKUSA5MDMgMCA1OTggMzUxIApRIDI5NCA3MDMgMjk0IDEzMTkgClEgMjk0IDE4MDMgNDc4IDIyNjcgClEgNjYzIDI3MzEgOTk3IDMwOTEgClEgMTIxOSAzMzI4IDE1MTQgMzQ1NiAKUSAxODA5IDM1ODQgMjEzMSAzNTg0IApRIDI0ODQgMzU4NCAyNzQ2IDM0MjAgClEgMzAwOSAzMjU2IDMxMzggMjk1NiAKTCAzMjM4IDM1MDAgCkwgMzgxNiAzNTAwIAp6Ck0gMjk1MCAyMjE2IApRIDI5NTAgMjY0MSAyNzUwIDI4NzIgClEgMjU1MCAzMTAzIDIxODEgMzEwMyAKUSAxOTUzIDMxMDMgMTc0NyAzMDEyIApRIDE1NDEgMjkyMiAxMzk0IDI3NTkgClEgMTE1NiAyNDkxIDEwMjMgMjEyNyAKUSA4OTEgMTc2MyA4OTEgMTM3NSAKUSA4OTEgOTQ0IDEwOTIgNzEyIApRIDEyOTQgNDgxIDE2NzIgNDgxIApRIDIyMTkgNDgxIDI1ODQgOTc2IApRIDI5NTAgMTQ3MiAyOTUwIDIyMTYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTEyIiBkPSJNIDE2MjUgNDY2NiAKTCAyMTU2IDQ2NjYgCkwgNTMxIC01OTQgCkwgMCAtNTk0IApMIDE2MjUgNDY2NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS0yZSIgZD0iTSAxMDgxIDQ2NjYgCkwgMTcxNiA0NjY2IApMIDEzMzEgMjcwMCAKTCAzNzgxIDQ2NjYgCkwgNDYyMiA0NjY2IApMIDE4NTAgMjQzOCAKTCAzODc4IDAgCkwgMzEwOSAwIApMIDEyNDcgMjI3MiAKTCA4MDYgMCAKTCAxNzIgMCAKTCAxMDgxIDQ2NjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTRhIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDAuMDkzNzUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTEyIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg2My40NzY1NjIgMC4wOTM3NSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS0yZSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoOTcuMTY3OTY5IDAuMDkzNzUpIi8+CiAgIDwvZz4KICA8L2c+CiA8L2c+Cjwvc3ZnPgo=" alt="g/K">, then repeats the modified window. The selected recipe uses layers <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjMzcHQiIGhlaWdodD0iMTBwdCIgdmlld0JveD0iMCAwIDMzIDEwIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDYuMTA3NzE4PC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMCAKTCAzMyAxMCAKTCAzMyAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICRbOCwxMikkIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCA4KSBzY2FsZSgwLjEgLTAuMSkiPgogICAgPGRlZnM+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtM2UiIGQ9Ik0gNTUwIDQ4NjMgCkwgMTg3NSA0ODYzIApMIDE4NzUgNDQxNiAKTCAxMTI1IDQ0MTYgCkwgMTEyNSAtMzk3IApMIDE4NzUgLTM5NyAKTCAxODc1IC04NDQgCkwgNTUwIC04NDQgCkwgNTUwIDQ4NjMgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTFiIiBkPSJNIDIwMzQgMjIxNiAKUSAxNTg0IDIyMTYgMTMyNiAxOTc1IApRIDEwNjkgMTczNCAxMDY5IDEzMTMgClEgMTA2OSA4OTEgMTMyNiA2NTAgClEgMTU4NCA0MDkgMjAzNCA0MDkgClEgMjQ4NCA0MDkgMjc0MyA2NTEgClEgMzAwMyA4OTQgMzAwMyAxMzEzIApRIDMwMDMgMTczNCAyNzQ1IDE5NzUgClEgMjQ4OCAyMjE2IDIwMzQgMjIxNiAKegpNIDE0MDMgMjQ4NCAKUSA5OTcgMjU4NCA3NzAgMjg2MiAKUSA1NDQgMzE0MSA1NDQgMzU0MSAKUSA1NDQgNDEwMCA5NDIgNDQyNSAKUSAxMzQxIDQ3NTAgMjAzNCA0NzUwIApRIDI3MzEgNDc1MCAzMTI4IDQ0MjUgClEgMzUyNSA0MTAwIDM1MjUgMzU0MSAKUSAzNTI1IDMxNDEgMzI5OCAyODYyIApRIDMwNzIgMjU4NCAyNjY5IDI0ODQgClEgMzEyNSAyMzc4IDMzNzkgMjA2OCAKUSAzNjM0IDE3NTkgMzYzNCAxMzEzIApRIDM2MzQgNjM0IDMyMjAgMjcxIApRIDI4MDYgLTkxIDIwMzQgLTkxIApRIDEyNjMgLTkxIDg0OCAyNzEgClEgNDM0IDYzNCA0MzQgMTMxMyAKUSA0MzQgMTc1OSA2OTAgMjA2OCAKUSA5NDcgMjM3OCAxNDAzIDI0ODQgCnoKTSAxMTcyIDM0ODEgClEgMTE3MiAzMTE5IDEzOTggMjkxNiAKUSAxNjI1IDI3MTMgMjAzNCAyNzEzIApRIDI0NDEgMjcxMyAyNjcwIDI5MTYgClEgMjkwMCAzMTE5IDI5MDAgMzQ4MSAKUSAyOTAwIDM4NDQgMjY3MCA0MDQ3IApRIDI0NDEgNDI1MCAyMDM0IDQyNTAgClEgMTYyNSA0MjUwIDEzOTggNDA0NyAKUSAxMTcyIDM4NDQgMTE3MiAzNDgxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1mIiBkPSJNIDc1MCA3OTQgCkwgMTQwOSA3OTQgCkwgMTQwOSAyNTYgCkwgODk3IC03NDQgCkwgNDk0IC03NDQgCkwgNzUwIDI1NiAKTCA3NTAgNzk0IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xNCIgZD0iTSA3OTQgNTMxIApMIDE4MjUgNTMxIApMIDE4MjUgNDA5MSAKTCA3MDMgMzg2NiAKTCA3MDMgNDQ0MSAKTCAxODE5IDQ2NjYgCkwgMjQ1MCA0NjY2IApMIDI0NTAgNTMxIApMIDM0ODEgNTMxIApMIDM0ODEgMCAKTCA3OTQgMCAKTCA3OTQgNTMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xNSIgZD0iTSAxMjI4IDUzMSAKTCAzNDMxIDUzMSAKTCAzNDMxIDAgCkwgNDY5IDAgCkwgNDY5IDUzMSAKUSA4MjggOTAzIDE0NDggMTUyOSAKUSAyMDY5IDIxNTYgMjIyOCAyMzM4IApRIDI1MzEgMjY3OCAyNjUxIDI5MTQgClEgMjc3MiAzMTUwIDI3NzIgMzM3OCAKUSAyNzcyIDM3NTAgMjUxMSAzOTg0IApRIDIyNTAgNDIxOSAxODMxIDQyMTkgClEgMTUzNCA0MjE5IDEyMDQgNDExNiAKUSA4NzUgNDAxMyA1MDAgMzgwMyAKTCA1MDAgNDQ0MSAKUSA4ODEgNDU5NCAxMjEyIDQ2NzIgClEgMTU0NCA0NzUwIDE4MTkgNDc1MCAKUSAyNTQ0IDQ3NTAgMjk3NSA0Mzg3IApRIDM0MDYgNDAyNSAzNDA2IDM0MTkgClEgMzQwNiAzMTMxIDMyOTggMjg3MyAKUSAzMTkxIDI2MTYgMjkwNiAyMjY2IApRIDI4MjggMjE3NSAyNDA5IDE3NDIgClEgMTk5MSAxMzA5IDEyMjggNTMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1jIiBkPSJNIDUxMyA0ODU2IApMIDEwMTMgNDg1NiAKUSAxNDgxIDQxMTkgMTcxNCAzNDEyIApRIDE5NDcgMjcwNiAxOTQ3IDIwMDkgClEgMTk0NyAxMzA5IDE3MTQgNjAwIApRIDE0ODEgLTEwOSAxMDEzIC04NDQgCkwgNTEzIC04NDQgClEgOTI4IC0xMjggMTEzMyA1ODAgClEgMTMzOCAxMjg4IDEzMzggMjAwOSAKUSAxMzM4IDI3MzEgMTEzMyAzNDM0IApRIDkyOCA0MTM4IDUxMyA0ODU2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtM2UiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTFiIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgzOS4wMTM2NzIgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDEwMi42MzY3MTkgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE0IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxNTMuOTA2MjUgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgyMTcuNTI5Mjk3IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1jIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgyODEuMTUyMzQ0IDAuMDE1NjI1KSIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="[8,12)">, two passes and scale <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjE3cHQiIGhlaWdodD0iOXB0IiB2aWV3Qm94PSIwIDAgMTcgOSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB2ZXJzaW9uPSIxLjEiPgogPG1ldGFkYXRhPgogIDxyZGY6UkRGIHhtbG5zOmRjPSJodHRwOi8vcHVybC5vcmcvZGMvZWxlbWVudHMvMS4xLyIgeG1sbnM6Y2M9Imh0dHA6Ly9jcmVhdGl2ZWNvbW1vbnMub3JnL25zIyIgeG1sbnM6cmRmPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5LzAyLzIyLXJkZi1zeW50YXgtbnMjIj4KICAgPGNjOldvcms+CiAgICA8ZGM6dHlwZSByZGY6cmVzb3VyY2U9Imh0dHA6Ly9wdXJsLm9yZy9kYy9kY21pdHlwZS9TdGlsbEltYWdlIi8+CiAgICA8ZGM6ZGF0ZT4yMDI2LTExLTMwVDE4OjE2OjA2LjExMjIxOTwvZGM6ZGF0ZT4KICAgIDxkYzpmb3JtYXQ+aW1hZ2Uvc3ZnK3htbDwvZGM6Zm9ybWF0PgogICAgPGRjOmNyZWF0b3I+CiAgICAgPGNjOkFnZW50PgogICAgICA8ZGM6dGl0bGU+TWF0cGxvdGxpYiB2My4xMS4yLCBodHRwczovL21hdHBsb3RsaWIub3JnLzwvZGM6dGl0bGU+CiAgICAgPC9jYzpBZ2VudD4KICAgIDwvZGM6Y3JlYXRvcj4KICAgPC9jYzpXb3JrPgogIDwvcmRmOlJERj4KIDwvbWV0YWRhdGE+CiA8ZGVmcz4KICA8c3R5bGUgdHlwZT0idGV4dC9jc3MiPip7c3Ryb2tlLWxpbmVqb2luOiByb3VuZDsgc3Ryb2tlLWxpbmVjYXA6IGJ1dHR9PC9zdHlsZT4KIDwvZGVmcz4KIDxnIGlkPSJmaWd1cmVfMSI+CiAgPGcgaWQ9InBhdGNoXzEiPgogICA8cGF0aCBkPSJNIDAgOSAKTCAxNyA5IApMIDE3IDAgCkwgMCAwIAp6CiIgc3R5bGU9ImZpbGw6ICNmZmZmZmYiLz4KICA8L2c+CiAgPGcgaWQ9InRleHRfMSI+CiAgIDwhLS0gJDEvMiQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDgpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xNCIgZD0iTSA3OTQgNTMxIApMIDE4MjUgNTMxIApMIDE4MjUgNDA5MSAKTCA3MDMgMzg2NiAKTCA3MDMgNDQ0MSAKTCAxODE5IDQ2NjYgCkwgMjQ1MCA0NjY2IApMIDI0NTAgNTMxIApMIDM0ODEgNTMxIApMIDM0ODEgMCAKTCA3OTQgMCAKTCA3OTQgNTMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMiIgZD0iTSAxNjI1IDQ2NjYgCkwgMjE1NiA0NjY2IApMIDUzMSAtNTk0IApMIDAgLTU5NCAKTCAxNjI1IDQ2NjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTE1IiBkPSJNIDEyMjggNTMxIApMIDM0MzEgNTMxIApMIDM0MzEgMCAKTCA0NjkgMCAKTCA0NjkgNTMxIApRIDgyOCA5MDMgMTQ0OCAxNTI5IApRIDIwNjkgMjE1NiAyMjI4IDIzMzggClEgMjUzMSAyNjc4IDI2NTEgMjkxNCAKUSAyNzcyIDMxNTAgMjc3MiAzMzc4IApRIDI3NzIgMzc1MCAyNTExIDM5ODQgClEgMjI1MCA0MjE5IDE4MzEgNDIxOSAKUSAxNTM0IDQyMTkgMTIwNCA0MTE2IApRIDg3NSA0MDEzIDUwMCAzODAzIApMIDUwMCA0NDQxIApRIDg4MSA0NTk0IDEyMTIgNDY3MiAKUSAxNTQ0IDQ3NTAgMTgxOSA0NzUwIApRIDI1NDQgNDc1MCAyOTc1IDQzODcgClEgMzQwNiA0MDI1IDM0MDYgMzQxOSAKUSAzNDA2IDMxMzEgMzI5OCAyODczIApRIDMxOTEgMjYxNiAyOTA2IDIyNjYgClEgMjgyOCAyMTc1IDI0MDkgMTc0MiAKUSAxOTkxIDEzMDkgMTIyOCA1MzEgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xNCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAwLjc4MTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjMuNjIzMDQ3IDAuNzgxMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg5Ny4zMTQ0NTMgMC43ODEyNSkiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="1/2">, changing eight existing matrices and using 28 nominal layer applications. These edits apply from the first pass. They are not equivalent to scaling the composed residual in Equation [1](#eq:residual), because changed attention output also changes the nonlinear MLP input.

Matched naive repeats use the same window and pass count without scaling. A one-pass control uses the same half-scaled matrices without the second traversal. Original arrays are restored when switching conditions. These controls distinguish the effects of repetition, scaling and their combination; none replaces the unchanged model as the primary reference.



### A Literal Output-Row Program


For each answer class <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjZwdCIgaGVpZ2h0PSI3cHQiIHZpZXdCb3g9IjAgMCA2IDciIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNi4xMTU1NzA8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDcgCkwgNiA3IApMIDYgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkYyQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDYpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTQ2IiBkPSJNIDM0MzEgMzM2NiAKTCAzMzE2IDI3OTcgClEgMzEwOSAyOTQ3IDI4NzYgMzAyMiAKUSAyNjQ0IDMwOTcgMjM5NCAzMDk3IApRIDIxMTkgMzA5NyAxODcwIDMwMDAgClEgMTYyMiAyOTAzIDE0NTMgMjcyNSAKUSAxMTg0IDI0NTMgMTAzNyAyMDg3IApRIDg5MSAxNzIyIDg5MSAxMzMxIApRIDg5MSA4NTkgMTEyNyA2MjggClEgMTM2MyAzOTcgMTg0NCAzOTcgClEgMjA4MSAzOTcgMjM0OCA0NjkgClEgMjYxNiA1NDEgMjkwNiA2ODQgCkwgMjc5NyAxMTYgClEgMjU0NyAxMyAyMjgzIC0zOSAKUSAyMDE5IC05MSAxNzQxIC05MSAKUSAxMDQ0IC05MSA2NjkgMjU3IApRIDI5NCA2MDYgMjk0IDEyNTMgClEgMjk0IDE3OTcgNDg5IDIyNTUgClEgNjg0IDI3MTMgMTA2OSAzMDc4IApRIDEzMzEgMzMyOCAxNjg0IDM0NTYgClEgMjAzOCAzNTg0IDI0NTYgMzU4NCAKUSAyNzAwIDM1ODQgMjk0MCAzNTI5IApRIDMxODEgMzQ3NSAzNDMxIDMzNjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTQ2Ii8+CiAgIDwvZz4KICA8L2c+CiA8L2c+Cjwvc3ZnPgo=" alt="c">, a worker configured as `gpt-6.1-sol` authored a coefficient <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjExcHQiIGhlaWdodD0iMTBwdCIgdmlld0JveD0iMCAwIDExIDEwIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDYuMTMxNTI0PC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMCAKTCAxMSAxMCAKTCAxMSAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICRiX2MkIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCA4KSBzY2FsZSgwLjEgLTAuMSkiPgogICAgPGRlZnM+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS00NSIgZD0iTSAzMTY5IDIxMzggClEgMzE2OSAyNTkxIDI5NjEgMjg0NyAKUSAyNzUzIDMxMDMgMjM4OCAzMTAzIApRIDIxMjIgMzEwMyAxODg5IDI5NzMgClEgMTY1NiAyODQ0IDE0ODQgMjU5NyAKUSAxMzAzIDIzMzggMTE5OCAxOTk1IApRIDEwOTQgMTY1MyAxMDk0IDEzMTMgClEgMTA5NCA4ODEgMTI5OCA2MzYgClEgMTUwMyAzOTEgMTg2MyAzOTEgClEgMjEzNCAzOTEgMjM2NSA1MTcgClEgMjU5NyA2NDQgMjc3MiA4OTEgClEgMjk1MCAxMTQ3IDMwNTkgMTQ4NyAKUSAzMTY5IDE4MjggMzE2OSAyMTM4IAp6Ck0gMTM4MSAyOTY5IApRIDE1OTQgMzI1NiAxOTE0IDM0MjAgClEgMjIzNCAzNTg0IDI1ODQgMzU4NCAKUSAzMTIyIDM1ODQgMzQzOSAzMjIxIApRIDM3NTYgMjg1OSAzNzU2IDIyNDEgClEgMzc1NiAxNzM0IDM1NzAgMTI1OSAKUSAzMzg0IDc4NCAzMDQxIDQxNiAKUSAyODE2IDE3MiAyNTIyIDQwIApRIDIyMjggLTkxIDE5MDYgLTkxIApRIDE1NjYgLTkxIDEzMTYgNjUgClEgMTA2NiAyMjIgOTA5IDUzMSAKTCA4MDYgMCAKTCAyMzEgMCAKTCAxMTc4IDQ4NjMgCkwgMTc1MyA0ODYzIApMIDEzODEgMjk2OSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS00NiIgZD0iTSAzNDMxIDMzNjYgCkwgMzMxNiAyNzk3IApRIDMxMDkgMjk0NyAyODc2IDMwMjIgClEgMjY0NCAzMDk3IDIzOTQgMzA5NyAKUSAyMTE5IDMwOTcgMTg3MCAzMDAwIApRIDE2MjIgMjkwMyAxNDUzIDI3MjUgClEgMTE4NCAyNDUzIDEwMzcgMjA4NyAKUSA4OTEgMTcyMiA4OTEgMTMzMSAKUSA4OTEgODU5IDExMjcgNjI4IApRIDEzNjMgMzk3IDE4NDQgMzk3IApRIDIwODEgMzk3IDIzNDggNDY5IApRIDI2MTYgNTQxIDI5MDYgNjg0IApMIDI3OTcgMTE2IApRIDI1NDcgMTMgMjI4MyAtMzkgClEgMjAxOSAtOTEgMTc0MSAtOTEgClEgMTA0NCAtOTEgNjY5IDI1NyAKUSAyOTQgNjA2IDI5NCAxMjUzIApRIDI5NCAxNzk3IDQ4OSAyMjU1IApRIDY4NCAyNzEzIDEwNjkgMzA3OCAKUSAxMzMxIDMzMjggMTY4NCAzNDU2IApRIDIwMzggMzU4NCAyNDU2IDM1ODQgClEgMjcwMCAzNTg0IDI5NDAgMzUyOSAKUSAzMTgxIDM0NzUgMzQzMSAzMzY2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS00NSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS00NiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjMuNDc2NTYyIC0xNC45ODQzMjYpIHNjYWxlKDAuNykiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="b_c"> from unlabeled calibration-output summaries. The applied color coefficients, in red/blue/green/yellow order, are




<div class="equation" id="eq:coefficients"><img class="display-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjE2MXB0IiBoZWlnaHQ9IjEwcHQiIHZpZXdCb3g9IjAgMCAxNjEgMTAiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNS45NDY2ODE8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDEwIApMIDE2MSAxMCAKTCAxNjEgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkYj0oMC4xOSwtMC4zMSwtMC4yNSwwLjM3KS4kIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCA4KSBzY2FsZSgwLjEgLTAuMSkiPgogICAgPGRlZnM+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS00NSIgZD0iTSAzMTY5IDIxMzggClEgMzE2OSAyNTkxIDI5NjEgMjg0NyAKUSAyNzUzIDMxMDMgMjM4OCAzMTAzIApRIDIxMjIgMzEwMyAxODg5IDI5NzMgClEgMTY1NiAyODQ0IDE0ODQgMjU5NyAKUSAxMzAzIDIzMzggMTE5OCAxOTk1IApRIDEwOTQgMTY1MyAxMDk0IDEzMTMgClEgMTA5NCA4ODEgMTI5OCA2MzYgClEgMTUwMyAzOTEgMTg2MyAzOTEgClEgMjEzNCAzOTEgMjM2NSA1MTcgClEgMjU5NyA2NDQgMjc3MiA4OTEgClEgMjk1MCAxMTQ3IDMwNTkgMTQ4NyAKUSAzMTY5IDE4MjggMzE2OSAyMTM4IAp6Ck0gMTM4MSAyOTY5IApRIDE1OTQgMzI1NiAxOTE0IDM0MjAgClEgMjIzNCAzNTg0IDI1ODQgMzU4NCAKUSAzMTIyIDM1ODQgMzQzOSAzMjIxIApRIDM3NTYgMjg1OSAzNzU2IDIyNDEgClEgMzc1NiAxNzM0IDM1NzAgMTI1OSAKUSAzMzg0IDc4NCAzMDQxIDQxNiAKUSAyODE2IDE3MiAyNTIyIDQwIApRIDIyMjggLTkxIDE5MDYgLTkxIApRIDE1NjYgLTkxIDEzMTYgNjUgClEgMTA2NiAyMjIgOTA5IDUzMSAKTCA4MDYgMCAKTCAyMzEgMCAKTCAxMTc4IDQ4NjMgCkwgMTc1MyA0ODYzIApMIDEzODEgMjk2OSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMjAiIGQ9Ik0gNjc4IDI5MDYgCkwgNDY4NCAyOTA2IApMIDQ2ODQgMjM4MSAKTCA2NzggMjM4MSAKTCA2NzggMjkwNiAKegpNIDY3OCAxNjMxIApMIDQ2ODQgMTYzMSAKTCA0Njg0IDExMDAgCkwgNjc4IDExMDAgCkwgNjc4IDE2MzEgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLWIiIGQ9Ik0gMTk4NCA0ODU2IApRIDE1NjYgNDEzOCAxMzYyIDM0MzQgClEgMTE1OSAyNzMxIDExNTkgMjAwOSAKUSAxMTU5IDEyODggMTM2NCA1ODAgClEgMTU2OSAtMTI4IDE5ODQgLTg0NCAKTCAxNDg0IC04NDQgClEgMTAxNiAtMTA5IDc4MyA2MDAgClEgNTUwIDEzMDkgNTUwIDIwMDkgClEgNTUwIDI3MDYgNzgxIDM0MTIgClEgMTAxMyA0MTE5IDE0ODQgNDg1NiAKTCAxOTg0IDQ4NTYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTEzIiBkPSJNIDIwMzQgNDI1MCAKUSAxNTQ3IDQyNTAgMTMwMSAzNzcwIApRIDEwNTYgMzI5MSAxMDU2IDIzMjggClEgMTA1NiAxMzY5IDEzMDEgODg5IApRIDE1NDcgNDA5IDIwMzQgNDA5IApRIDI1MjUgNDA5IDI3NzAgODg5IApRIDMwMTYgMTM2OSAzMDE2IDIzMjggClEgMzAxNiAzMjkxIDI3NzAgMzc3MCAKUSAyNTI1IDQyNTAgMjAzNCA0MjUwIAp6Ck0gMjAzNCA0NzUwIApRIDI4MTkgNDc1MCAzMjMzIDQxMjkgClEgMzY0NyAzNTA5IDM2NDcgMjMyOCAKUSAzNjQ3IDExNTAgMzIzMyA1MjkgClEgMjgxOSAtOTEgMjAzNCAtOTEgClEgMTI1MCAtOTEgODM2IDUyOSAKUSA0MjIgMTE1MCA0MjIgMjMyOCAKUSA0MjIgMzUwOSA4MzYgNDEyOSAKUSAxMjUwIDQ3NTAgMjAzNCA0NzUwIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMSIgZD0iTSA2ODQgNzk0IApMIDEzNDQgNzk0IApMIDEzNDQgMCAKTCA2ODQgMCAKTCA2ODQgNzk0IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xNCIgZD0iTSA3OTQgNTMxIApMIDE4MjUgNTMxIApMIDE4MjUgNDA5MSAKTCA3MDMgMzg2NiAKTCA3MDMgNDQ0MSAKTCAxODE5IDQ2NjYgCkwgMjQ1MCA0NjY2IApMIDI0NTAgNTMxIApMIDM0ODEgNTMxIApMIDM0ODEgMCAKTCA3OTQgMCAKTCA3OTQgNTMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xYyIgZD0iTSA3MDMgOTcgCkwgNzAzIDY3MiAKUSA5NDEgNTU5IDExODQgNTAwIApRIDE0MjggNDQxIDE2NjMgNDQxIApRIDIyODggNDQxIDI2MTcgODYxIApRIDI5NDcgMTI4MSAyOTk0IDIxMzggClEgMjgxMyAxODY5IDI1MzQgMTcyNSAKUSAyMjU2IDE1ODEgMTkxOSAxNTgxIApRIDEyMTkgMTU4MSA4MTEgMjAwNCAKUSA0MDMgMjQyOCA0MDMgMzE2MyAKUSA0MDMgMzg4MSA4MjggNDMxNSAKUSAxMjUzIDQ3NTAgMTk1OSA0NzUwIApRIDI3NjkgNDc1MCAzMTk1IDQxMjkgClEgMzYyMiAzNTA5IDM2MjIgMjMyOCAKUSAzNjIyIDEyMjUgMzA5OCA1NjcgClEgMjU3NSAtOTEgMTY5MSAtOTEgClEgMTQ1MyAtOTEgMTIwOSAtNDQgClEgOTY2IDMgNzAzIDk3IAp6Ck0gMTk1OSAyMDc1IApRIDIzODQgMjA3NSAyNjMyIDIzNjUgClEgMjg4MSAyNjU2IDI4ODEgMzE2MyAKUSAyODgxIDM2NjYgMjYzMiAzOTU4IApRIDIzODQgNDI1MCAxOTU5IDQyNTAgClEgMTUzNCA0MjUwIDEyODYgMzk1OCAKUSAxMDM4IDM2NjYgMTAzOCAzMTYzIApRIDEwMzggMjY1NiAxMjg2IDIzNjUgClEgMTUzNCAyMDc1IDE5NTkgMjA3NSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtZiIgZD0iTSA3NTAgNzk0IApMIDE0MDkgNzk0IApMIDE0MDkgMjU2IApMIDg5NyAtNzQ0IApMIDQ5NCAtNzQ0IApMIDc1MCAyNTYgCkwgNzUwIDc5NCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtYzljIiBkPSJNIDY3OCAyMjcyIApMIDQ2ODQgMjI3MiAKTCA0Njg0IDE3NDEgCkwgNjc4IDE3NDEgCkwgNjc4IDIyNzIgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTE2IiBkPSJNIDI1OTcgMjUxNiAKUSAzMDUwIDI0MTkgMzMwNCAyMTEyIApRIDM1NTkgMTgwNiAzNTU5IDEzNTYgClEgMzU1OSA2NjYgMzA4NCAyODcgClEgMjYwOSAtOTEgMTczNCAtOTEgClEgMTQ0MSAtOTEgMTEzMCAtMzMgClEgODE5IDI1IDQ4OCAxNDEgCkwgNDg4IDc1MCAKUSA3NTAgNTk3IDEwNjIgNTE5IApRIDEzNzUgNDQxIDE3MTYgNDQxIApRIDIzMDkgNDQxIDI2MjAgNjc1IApRIDI5MzEgOTA5IDI5MzEgMTM1NiAKUSAyOTMxIDE3NjkgMjY0MiAyMDAxIApRIDIzNTMgMjIzNCAxODM4IDIyMzQgCkwgMTI5NCAyMjM0IApMIDEyOTQgMjc1MyAKTCAxODYzIDI3NTMgClEgMjMyOCAyNzUzIDI1NzUgMjkzOSAKUSAyODIyIDMxMjUgMjgyMiAzNDc1IApRIDI4MjIgMzgzNCAyNTY3IDQwMjYgClEgMjMxMyA0MjE5IDE4MzggNDIxOSAKUSAxNTc4IDQyMTkgMTI4MSA0MTYyIApRIDk4NCA0MTA2IDYyOCAzOTg4IApMIDYyOCA0NTUwIApRIDk4OCA0NjUwIDEzMDIgNDcwMCAKUSAxNjE2IDQ3NTAgMTg5NCA0NzUwIApRIDI2MTMgNDc1MCAzMDMxIDQ0MjMgClEgMzQ1MCA0MDk3IDM0NTAgMzU0MSAKUSAzNDUwIDMxNTMgMzIyOCAyODg2IApRIDMwMDYgMjYxOSAyNTk3IDI1MTYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTE1IiBkPSJNIDEyMjggNTMxIApMIDM0MzEgNTMxIApMIDM0MzEgMCAKTCA0NjkgMCAKTCA0NjkgNTMxIApRIDgyOCA5MDMgMTQ0OCAxNTI5IApRIDIwNjkgMjE1NiAyMjI4IDIzMzggClEgMjUzMSAyNjc4IDI2NTEgMjkxNCAKUSAyNzcyIDMxNTAgMjc3MiAzMzc4IApRIDI3NzIgMzc1MCAyNTExIDM5ODQgClEgMjI1MCA0MjE5IDE4MzEgNDIxOSAKUSAxNTM0IDQyMTkgMTIwNCA0MTE2IApRIDg3NSA0MDEzIDUwMCAzODAzIApMIDUwMCA0NDQxIApRIDg4MSA0NTk0IDEyMTIgNDY3MiAKUSAxNTQ0IDQ3NTAgMTgxOSA0NzUwIApRIDI1NDQgNDc1MCAyOTc1IDQzODcgClEgMzQwNiA0MDI1IDM0MDYgMzQxOSAKUSAzNDA2IDMxMzEgMzI5OCAyODczIApRIDMxOTEgMjYxNiAyOTA2IDIyNjYgClEgMjgyOCAyMTc1IDI0MDkgMTc0MiAKUSAxOTkxIDEzMDkgMTIyOCA1MzEgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTE4IiBkPSJNIDY5MSA0NjY2IApMIDMxNjkgNDY2NiAKTCAzMTY5IDQxMzQgCkwgMTI2OSA0MTM0IApMIDEyNjkgMjk5MSAKUSAxNDA2IDMwMzggMTU0MyAzMDYxIApRIDE2ODEgMzA4NCAxODE5IDMwODQgClEgMjYwMCAzMDg0IDMwNTYgMjY1NiAKUSAzNTEzIDIyMjggMzUxMyAxNDk3IApRIDM1MTMgNzQ0IDMwNDQgMzI2IApRIDI1NzUgLTkxIDE3MjIgLTkxIApRIDE0MjggLTkxIDExMjMgLTQxIApRIDgxOSA5IDQ5NCAxMDkgCkwgNDk0IDc0NCAKUSA3NzUgNTkxIDEwNzUgNTE2IApRIDEzNzUgNDQxIDE3MDkgNDQxIApRIDIyNTAgNDQxIDI1NjUgNzI1IApRIDI4ODEgMTAwOSAyODgxIDE0OTcgClEgMjg4MSAxOTg0IDI1NjUgMjI2OCAKUSAyMjUwIDI1NTMgMTcwOSAyNTUzIApRIDE0NTYgMjU1MyAxMjA0IDI0OTcgClEgOTUzIDI0NDEgNjkxIDIzMjIgCkwgNjkxIDQ2NjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTFhIiBkPSJNIDUyNSA0NjY2IApMIDM1MjUgNDY2NiAKTCAzNTI1IDQzOTcgCkwgMTgzMSAwIApMIDExNzIgMCAKTCAyNzY2IDQxMzQgCkwgNTI1IDQxMzQgCkwgNTI1IDQ2NjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLWMiIGQ9Ik0gNTEzIDQ4NTYgCkwgMTAxMyA0ODU2IApRIDE0ODEgNDExOSAxNzE0IDM0MTIgClEgMTk0NyAyNzA2IDE5NDcgMjAwOSAKUSAxOTQ3IDEzMDkgMTcxNCA2MDAgClEgMTQ4MSAtMTA5IDEwMTMgLTg0NCAKTCA1MTMgLTg0NCAKUSA5MjggLTEyOCAxMTMzIDU4MCAKUSAxMzM4IDEyODggMTMzOCAyMDA5IApRIDEzMzggMjczMSAxMTMzIDM0MzQgClEgOTI4IDQxMzggNTEzIDQ4NTYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTQ1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0yMCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoODIuOTU4OTg0IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1iIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxODYuMjMwNDY5IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjI1LjI0NDE0MSAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTEiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDI4OC44NjcxODggMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE0IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgzMjAuNjU0Mjk3IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xYyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMzg0LjI3NzM0NCAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtZiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNDQ3LjkwMDM5MSAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtYzljIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg1MTguNjUyMzQ0IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjIxLjkyMzgyOCAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTEiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDY4NS41NDY4NzUgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE2IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg3MTcuMzMzOTg0IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xNCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNzgwLjk1NzAzMSAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtZiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoODQ0LjU4MDA3OCAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtYzljIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg5MTUuMzMyMDMxIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTAxOC42MDM1MTYgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTExIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxMDgyLjIyNjU2MiAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDExMTQuMDEzNjcyIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xOCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTE3Ny42MzY3MTkgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDEyNDEuMjU5NzY2IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTI5Mi41MjkyOTcgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTExIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxMzU2LjE1MjM0NCAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDEzODcuOTM5NDUzIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xYSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTQ1MS41NjI1IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1jIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxNTE1LjE4NTU0NyAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTEiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDE1NTQuMTk5MjE5IDAuMDE1NjI1KSIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="b=(0.19,-0.31,-0.25,0.37)."><span>(2)</span></div>




Let <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjdwdCIgaGVpZ2h0PSI3cHQiIHZpZXdCb3g9IjAgMCA3IDciIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNi4xMzQ5NDE8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDcgCkwgNyA3IApMIDcgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkdSQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDYpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTU4IiBkPSJNIDQyOCAxMzg4IApMIDgzOCAzNTAwIApMIDE0MTYgMzUwMCAKTCAxMDA2IDE0MDkgClEgOTc1IDEyNTYgOTYxIDExNDcgClEgOTQ3IDEwMzggOTQ3IDk2NiAKUSA5NDcgNzAwIDExMDkgNTU0IApRIDEyNzIgNDA5IDE1NjkgNDA5IApRIDIwMzEgNDA5IDIzNjggNzIxIApRIDI3MDYgMTAzNCAyODA5IDE1NjMgCkwgMzE5NCAzNTAwIApMIDM3NjkgMzUwMCAKTCAzMDkxIDAgCkwgMjUxNiAwIApMIDI2MzEgNTUwIApRIDIzODggMjQ0IDIwNTIgNzYgClEgMTcxNiAtOTEgMTMzOCAtOTEgClEgODc4IC05MSA2MjIgMTYxIApRIDM2NiA0MTMgMzY2IDg2MyAKUSAzNjYgOTU2IDM4MSAxMDk3IApRIDM5NyAxMjM4IDQyOCAxMzg4IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS01OCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAwLjMxMjUpIi8+CiAgIDwvZz4KICA8L2c+CiA8L2c+Cjwvc3ZnPgo=" alt="u"> be the arithmetic mean of the 96 raw, native, final-normalized calibration states. It is not a mean of unit-L2-normalized features. For each stable alias row <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjRwdCIgaGVpZ2h0PSI4cHQiIHZpZXdCb3g9IjAgMCA0IDgiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNi4xMzc4ODg8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDggCkwgNCA4IApMIDQgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkdCQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDgpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTU3IiBkPSJNIDI3MDYgMzUwMCAKTCAyNjE5IDMwNTMgCkwgMTQ3MiAzMDUzIApMIDExMDAgMTE1MyAKUSAxMDgxIDEwNDcgMTA3MiA5NzUgClEgMTA2MyA5MDMgMTA2MyA4NjMgClEgMTA2MyA2NjMgMTE4MyA1NzIgClEgMTMwMyA0ODEgMTU2OSA0ODEgCkwgMjE1MCA0ODEgCkwgMjA1MyAwIApMIDE1MDMgMCAKUSA5OTEgMCA3MzkgMjAwIApRIDQ4OCA0MDAgNDg4IDgwNiAKUSA0ODggODc4IDQ5NyA5NjQgClEgNTA2IDEwNTAgNTI1IDExNTMgCkwgODk3IDMwNTMgCkwgNDA5IDMwNTMgCkwgNTAwIDM1MDAgCkwgOTc4IDM1MDAgCkwgMTE3MiA0NDk0IApMIDE3NDcgNDQ5NCAKTCAxNTU2IDM1MDAgCkwgMjcwNiAzNTAwIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS01NyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAwLjc4MTI1KSIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="t"> belonging to class <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjZwdCIgaGVpZ2h0PSI3cHQiIHZpZXdCb3g9IjAgMCA2IDciIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNi4xMTU1NzA8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDcgCkwgNiA3IApMIDYgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkYyQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDYpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTQ2IiBkPSJNIDM0MzEgMzM2NiAKTCAzMzE2IDI3OTcgClEgMzEwOSAyOTQ3IDI4NzYgMzAyMiAKUSAyNjQ0IDMwOTcgMjM5NCAzMDk3IApRIDIxMTkgMzA5NyAxODcwIDMwMDAgClEgMTYyMiAyOTAzIDE0NTMgMjcyNSAKUSAxMTg0IDI0NTMgMTAzNyAyMDg3IApRIDg5MSAxNzIyIDg5MSAxMzMxIApRIDg5MSA4NTkgMTEyNyA2MjggClEgMTM2MyAzOTcgMTg0NCAzOTcgClEgMjA4MSAzOTcgMjM0OCA0NjkgClEgMjYxNiA1NDEgMjkwNiA2ODQgCkwgMjc5NyAxMTYgClEgMjU0NyAxMyAyMjgzIC0zOSAKUSAyMDE5IC05MSAxNzQxIC05MSAKUSAxMDQ0IC05MSA2NjkgMjU3IApRIDI5NCA2MDYgMjk0IDEyNTMgClEgMjk0IDE3OTcgNDg5IDIyNTUgClEgNjg0IDI3MTMgMTA2OSAzMDc4IApRIDEzMzEgMzMyOCAxNjg0IDM0NTYgClEgMjAzOCAzNTg0IDI0NTYgMzU4NCAKUSAyNzAwIDM1ODQgMjk0MCAzNTI5IApRIDMxODEgMzQ3NSAzNDMxIDMzNjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTQ2Ii8+CiAgIDwvZz4KICA8L2c+CiA8L2c+Cjwvc3ZnPgo=" alt="c">, the compiler constructs




<div class="equation" id="eq:rowdelta"><img class="display-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9Ijc0cHQiIGhlaWdodD0iMTNwdCIgdmlld0JveD0iMCAwIDc0IDEzIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDUuOTYxNzE0PC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMyAKTCA3NCAxMyAKTCA3NCAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICRcRGVsdGEgV197dCw6fT1iX2NcZnJhY3t1fXt1Xlx0b3AgdX0sJCAtLT4KICAgPGcgc3R5bGU9ImZpbGw6ICMxZTI5MzUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgOCkgc2NhbGUoMC4xIC0wLjEpIj4KICAgIDxkZWZzPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTMyOSIgZD0iTSAyMTg4IDQwNDQgCkwgOTA2IDUyNSAKTCAzNDcyIDUyNSAKTCAyMTg4IDQwNDQgCnoKTSA1MCAwIApMIDE4MzEgNDY2NiAKTCAyNTQ3IDQ2NjYgCkwgNDMyNSAwIApMIDUwIDAgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLU9ibGlxdWUtM2EiIGQ9Ik0gNjE2IDQ2NjYgCkwgMTIyOCA0NjY2IApMIDE0NTMgNjk3IApMIDMyMTMgNDY2NiAKTCAzOTE2IDQ2NjYgCkwgNDE0NyA2OTcgCkwgNTg4OCA0NjY2IApMIDY1MjggNDY2NiAKTCA0NDUzIDAgCkwgMzY1OSAwIApMIDM0NDQgMzg5MSAKTCAxNjk3IDAgCkwgOTAzIDAgCkwgNjE2IDQ2NjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLU9ibGlxdWUtNTciIGQ9Ik0gMjcwNiAzNTAwIApMIDI2MTkgMzA1MyAKTCAxNDcyIDMwNTMgCkwgMTEwMCAxMTUzIApRIDEwODEgMTA0NyAxMDcyIDk3NSAKUSAxMDYzIDkwMyAxMDYzIDg2MyAKUSAxMDYzIDY2MyAxMTgzIDU3MiAKUSAxMzAzIDQ4MSAxNTY5IDQ4MSAKTCAyMTUwIDQ4MSAKTCAyMDUzIDAgCkwgMTUwMyAwIApRIDk5MSAwIDczOSAyMDAgClEgNDg4IDQwMCA0ODggODA2IApRIDQ4OCA4NzggNDk3IDk2NCAKUSA1MDYgMTA1MCA1MjUgMTE1MyAKTCA4OTcgMzA1MyAKTCA0MDkgMzA1MyAKTCA1MDAgMzUwMCAKTCA5NzggMzUwMCAKTCAxMTcyIDQ0OTQgCkwgMTc0NyA0NDk0IApMIDE1NTYgMzUwMCAKTCAyNzA2IDM1MDAgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLWYiIGQ9Ik0gNzUwIDc5NCAKTCAxNDA5IDc5NCAKTCAxNDA5IDI1NiAKTCA4OTcgLTc0NCAKTCA0OTQgLTc0NCAKTCA3NTAgMjU2IApMIDc1MCA3OTQgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTFkIiBkPSJNIDc1MCA3OTQgCkwgMTQwOSA3OTQgCkwgMTQwOSAwIApMIDc1MCAwIApMIDc1MCA3OTQgCnoKTSA3NTAgMzMwOSAKTCAxNDA5IDMzMDkgCkwgMTQwOSAyNTE2IApMIDc1MCAyNTE2IApMIDc1MCAzMzA5IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0yMCIgZD0iTSA2NzggMjkwNiAKTCA0Njg0IDI5MDYgCkwgNDY4NCAyMzgxIApMIDY3OCAyMzgxIApMIDY3OCAyOTA2IAp6Ck0gNjc4IDE2MzEgCkwgNDY4NCAxNjMxIApMIDQ2ODQgMTEwMCAKTCA2NzggMTEwMCAKTCA2NzggMTYzMSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS00NSIgZD0iTSAzMTY5IDIxMzggClEgMzE2OSAyNTkxIDI5NjEgMjg0NyAKUSAyNzUzIDMxMDMgMjM4OCAzMTAzIApRIDIxMjIgMzEwMyAxODg5IDI5NzMgClEgMTY1NiAyODQ0IDE0ODQgMjU5NyAKUSAxMzAzIDIzMzggMTE5OCAxOTk1IApRIDEwOTQgMTY1MyAxMDk0IDEzMTMgClEgMTA5NCA4ODEgMTI5OCA2MzYgClEgMTUwMyAzOTEgMTg2MyAzOTEgClEgMjEzNCAzOTEgMjM2NSA1MTcgClEgMjU5NyA2NDQgMjc3MiA4OTEgClEgMjk1MCAxMTQ3IDMwNTkgMTQ4NyAKUSAzMTY5IDE4MjggMzE2OSAyMTM4IAp6Ck0gMTM4MSAyOTY5IApRIDE1OTQgMzI1NiAxOTE0IDM0MjAgClEgMjIzNCAzNTg0IDI1ODQgMzU4NCAKUSAzMTIyIDM1ODQgMzQzOSAzMjIxIApRIDM3NTYgMjg1OSAzNzU2IDIyNDEgClEgMzc1NiAxNzM0IDM1NzAgMTI1OSAKUSAzMzg0IDc4NCAzMDQxIDQxNiAKUSAyODE2IDE3MiAyNTIyIDQwIApRIDIyMjggLTkxIDE5MDYgLTkxIApRIDE1NjYgLTkxIDEzMTYgNjUgClEgMTA2NiAyMjIgOTA5IDUzMSAKTCA4MDYgMCAKTCAyMzEgMCAKTCAxMTc4IDQ4NjMgCkwgMTc1MyA0ODYzIApMIDEzODEgMjk2OSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS00NiIgZD0iTSAzNDMxIDMzNjYgCkwgMzMxNiAyNzk3IApRIDMxMDkgMjk0NyAyODc2IDMwMjIgClEgMjY0NCAzMDk3IDIzOTQgMzA5NyAKUSAyMTE5IDMwOTcgMTg3MCAzMDAwIApRIDE2MjIgMjkwMyAxNDUzIDI3MjUgClEgMTE4NCAyNDUzIDEwMzcgMjA4NyAKUSA4OTEgMTcyMiA4OTEgMTMzMSAKUSA4OTEgODU5IDExMjcgNjI4IApRIDEzNjMgMzk3IDE4NDQgMzk3IApRIDIwODEgMzk3IDIzNDggNDY5IApRIDI2MTYgNTQxIDI5MDYgNjg0IApMIDI3OTcgMTE2IApRIDI1NDcgMTMgMjI4MyAtMzkgClEgMjAxOSAtOTEgMTc0MSAtOTEgClEgMTA0NCAtOTEgNjY5IDI1NyAKUSAyOTQgNjA2IDI5NCAxMjUzIApRIDI5NCAxNzk3IDQ4OSAyMjU1IApRIDY4NCAyNzEzIDEwNjkgMzA3OCAKUSAxMzMxIDMzMjggMTY4NCAzNDU2IApRIDIwMzggMzU4NCAyNDU2IDM1ODQgClEgMjcwMCAzNTg0IDI5NDAgMzUyOSAKUSAzMTgxIDM0NzUgMzQzMSAzMzY2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTU4IiBkPSJNIDQyOCAxMzg4IApMIDgzOCAzNTAwIApMIDE0MTYgMzUwMCAKTCAxMDA2IDE0MDkgClEgOTc1IDEyNTYgOTYxIDExNDcgClEgOTQ3IDEwMzggOTQ3IDk2NiAKUSA5NDcgNzAwIDExMDkgNTU0IApRIDEyNzIgNDA5IDE1NjkgNDA5IApRIDIwMzEgNDA5IDIzNjggNzIxIApRIDI3MDYgMTAzNCAyODA5IDE1NjMgCkwgMzE5NCAzNTAwIApMIDM3NjkgMzUwMCAKTCAzMDkxIDAgCkwgMjUxNiAwIApMIDI2MzEgNTUwIApRIDIzODggMjQ0IDIwNTIgNzYgClEgMTcxNiAtOTEgMTMzOCAtOTEgClEgODc4IC05MSA2MjIgMTYxIApRIDM2NiA0MTMgMzY2IDg2MyAKUSAzNjYgOTU2IDM4MSAxMDk3IApRIDM5NyAxMjM4IDQyOCAxMzg4IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1kMmUiIGQ9Ik0gNTAyOCA0NDgxIApMIDUwMjggNDA4NCAKTCAyOTg4IDQwODQgCkwgMjk4OCAwIApMIDI1ODggMCAKTCAyNTg4IDQwODQgCkwgNTQ3IDQwODQgCkwgNTQ3IDQ0ODEgCkwgNTAyOCA0NDgxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMzI5IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTNhIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg2OC40MDgyMDMgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNTciIHRyYW5zZm9ybT0idHJhbnNsYXRlKDE2Ny4yODUxNTYgLTE0Ljk4NDMyNikgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1mIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxOTQuNzMxNDQ1IC0xNC45ODQzMjYpIHNjYWxlKDAuNykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMWQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDI0NC4yNTc4MTIgLTE0Ljk4NDMyNikgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0yMCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMzAzLjY5NjI4OSAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS00NSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNDA2Ljk2Nzc3MyAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS00NiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNDcwLjQ0NDMzNiAtMTQuOTg0MzI2KSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNTgiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDU3My45MTUwMzkgMzUuMzg1OTM3KSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNTgiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDUxNy45MTUwMzkgLTQ3LjU3NzAzMSkgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1kMmUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDU3NC45NTI5NjIgLTE4LjY2NzAzMSkgc2NhbGUoMC40OSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS01OCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjI5LjA5NzAwNSAtNDcuNTc3MDMxKSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDY3OS43MTIyNCAwLjAxNTYyNSkiLz4KICAgIDxwYXRoIGQ9Ik0gNTE3LjkxNTAzOSAyMS44OTA2MjUgCkwgNTE3LjkxNTAzOSAyOC4xNDA2MjUgCkwgNjczLjQ2MjI0IDI4LjE0MDYyNSAKTCA2NzMuNDYyMjQgMjEuODkwNjI1IApMIDUxNy45MTUwMzkgMjEuODkwNjI1IAp6CiIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="\Delta W_{t,:}=b_c\frac{u}{u^\top u},"><span>(3)</span></div>




and stores the updated original row after FP32 addition and BF16 rounding. In the implemented arithmetic the FP64-constructed delta is cast to FP32 for addition; the final row is BF16. The rounded program changes 4576 scalar entries across eight existing rows. It introduces no new head or transformer parameters.

Before rounding, the logit shift at hidden state <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjdwdCIgaGVpZ2h0PSI4cHQiIHZpZXdCb3g9IjAgMCA3IDgiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNi4xNDEwOTU8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDggCkwgNyA4IApMIDcgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkaCQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDgpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTRiIiBkPSJNIDM1NjYgMjExMyAKTCAzMTU2IDAgCkwgMjU3OCAwIApMIDI5ODggMjA5MSAKUSAzMDE2IDIyMzggMzAzMSAyMzUwIApRIDMwNDcgMjQ2MyAzMDQ3IDI1MjggClEgMzA0NyAyNzkxIDI4ODEgMjkzNyAKUSAyNzE2IDMwODQgMjQxOSAzMDg0IApRIDE5NTYgMzA4NCAxNjE3IDI3NzEgClEgMTI3OCAyNDU5IDExNzggMTk0MSAKTCA4MDAgMCAKTCAyMjUgMCAKTCAxMTcyIDQ4NjMgCkwgMTc0NyA0ODYzIApMIDEzNzUgMjk1MCAKUSAxNTk0IDMyNDQgMTkzNCAzNDE0IApRIDIyNzUgMzU4NCAyNjUwIDM1ODQgClEgMzExMyAzNTg0IDMzNjcgMzMzNCAKUSAzNjIyIDMwODQgMzYyMiAyNjMxIApRIDM2MjIgMjUxOSAzNjA4IDIzOTEgClEgMzU5NCAyMjYzIDM1NjYgMjExMyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICA8L2RlZnM+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNGIiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC4wMTU2MjUpIi8+CiAgIDwvZz4KICA8L2c+CiA8L2c+Cjwvc3ZnPgo=" alt="h"> is <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjMxcHQiIGhlaWdodD0iMTFwdCIgdmlld0JveD0iMCAwIDMxIDExIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDYuMTQ0MzU1PC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMSAKTCAzMSAxMSAKTCAzMSAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICRiX2NccmhvKGgpJCAtLT4KICAgPGcgc3R5bGU9ImZpbGw6ICMxZTI5MzUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgOCkgc2NhbGUoMC4xIC0wLjEpIj4KICAgIDxkZWZzPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLU9ibGlxdWUtNDUiIGQ9Ik0gMzE2OSAyMTM4IApRIDMxNjkgMjU5MSAyOTYxIDI4NDcgClEgMjc1MyAzMTAzIDIzODggMzEwMyAKUSAyMTIyIDMxMDMgMTg4OSAyOTczIApRIDE2NTYgMjg0NCAxNDg0IDI1OTcgClEgMTMwMyAyMzM4IDExOTggMTk5NSAKUSAxMDk0IDE2NTMgMTA5NCAxMzEzIApRIDEwOTQgODgxIDEyOTggNjM2IApRIDE1MDMgMzkxIDE4NjMgMzkxIApRIDIxMzQgMzkxIDIzNjUgNTE3IApRIDI1OTcgNjQ0IDI3NzIgODkxIApRIDI5NTAgMTE0NyAzMDU5IDE0ODcgClEgMzE2OSAxODI4IDMxNjkgMjEzOCAKegpNIDEzODEgMjk2OSAKUSAxNTk0IDMyNTYgMTkxNCAzNDIwIApRIDIyMzQgMzU4NCAyNTg0IDM1ODQgClEgMzEyMiAzNTg0IDM0MzkgMzIyMSAKUSAzNzU2IDI4NTkgMzc1NiAyMjQxIApRIDM3NTYgMTczNCAzNTcwIDEyNTkgClEgMzM4NCA3ODQgMzA0MSA0MTYgClEgMjgxNiAxNzIgMjUyMiA0MCAKUSAyMjI4IC05MSAxOTA2IC05MSAKUSAxNTY2IC05MSAxMzE2IDY1IApRIDEwNjYgMjIyIDkwOSA1MzEgCkwgODA2IDAgCkwgMjMxIDAgCkwgMTE3OCA0ODYzIApMIDE3NTMgNDg2MyAKTCAxMzgxIDI5NjkgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLU9ibGlxdWUtNDYiIGQ9Ik0gMzQzMSAzMzY2IApMIDMzMTYgMjc5NyAKUSAzMTA5IDI5NDcgMjg3NiAzMDIyIApRIDI2NDQgMzA5NyAyMzk0IDMwOTcgClEgMjExOSAzMDk3IDE4NzAgMzAwMCAKUSAxNjIyIDI5MDMgMTQ1MyAyNzI1IApRIDExODQgMjQ1MyAxMDM3IDIwODcgClEgODkxIDE3MjIgODkxIDEzMzEgClEgODkxIDg1OSAxMTI3IDYyOCAKUSAxMzYzIDM5NyAxODQ0IDM5NyAKUSAyMDgxIDM5NyAyMzQ4IDQ2OSAKUSAyNjE2IDU0MSAyOTA2IDY4NCAKTCAyNzk3IDExNiAKUSAyNTQ3IDEzIDIyODMgLTM5IApRIDIwMTkgLTkxIDE3NDEgLTkxIApRIDEwNDQgLTkxIDY2OSAyNTcgClEgMjk0IDYwNiAyOTQgMTI1MyAKUSAyOTQgMTc5NyA0ODkgMjI1NSAKUSA2ODQgMjcxMyAxMDY5IDMwNzggClEgMTMzMSAzMzI4IDE2ODQgMzQ1NiAKUSAyMDM4IDM1ODQgMjQ1NiAzNTg0IApRIDI3MDAgMzU4NCAyOTQwIDM1MjkgClEgMzE4MSAzNDc1IDM0MzEgMzM2NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS0zNTUiIGQ9Ik0gMTIwMyAyODc1IApRIDE0NTMgMzE5NCAxOTgxIDM0NzUgClEgMjE4OCAzNTg0IDI3NTYgMzU4NCAKUSAzMzk0IDM1ODQgMzY5NCAzMDc4IApRIDM5OTQgMjU3MiAzODM0IDE3NDcgClEgMzY3MiA5MjIgMzE3NSA0MTUgClEgMjY3OCAtOTEgMjA0MSAtOTEgClEgMTY1NiAtOTEgMTQwOSA2MyAKUSAxMTYzIDIxMyAxMDQ0IDUyNSAKTCA2ODEgLTEzMzEgCkwgMTAzIC0xMzMxIApMIDY5NyAxNzE2IApRIDgzOCAyNDM4IDEyMDMgMjg3NSAKegpNIDMyMzggMTc0NyAKUSAzMzU5IDIzODEgMzE2OSAyNzQ0IApRIDI5NzggMzEwMyAyNTIyIDMxMDMgClEgMjA2NiAzMTAzIDE3MzQgMjc0NCAKUSAxNDAzIDIzODEgMTI4MSAxNzQ3IApRIDExNTYgMTExMyAxMzQ3IDc1MCAKUSAxNTM4IDM5MSAxOTk0IDM5MSAKUSAyNDUwIDM5MSAyNzgxIDc1MCAKUSAzMTEzIDExMTMgMzIzOCAxNzQ3IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1iIiBkPSJNIDE5ODQgNDg1NiAKUSAxNTY2IDQxMzggMTM2MiAzNDM0IApRIDExNTkgMjczMSAxMTU5IDIwMDkgClEgMTE1OSAxMjg4IDEzNjQgNTgwIApRIDE1NjkgLTEyOCAxOTg0IC04NDQgCkwgMTQ4NCAtODQ0IApRIDEwMTYgLTEwOSA3ODMgNjAwIApRIDU1MCAxMzA5IDU1MCAyMDA5IApRIDU1MCAyNzA2IDc4MSAzNDEyIApRIDEwMTMgNDExOSAxNDg0IDQ4NTYgCkwgMTk4NCA0ODU2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTRiIiBkPSJNIDM1NjYgMjExMyAKTCAzMTU2IDAgCkwgMjU3OCAwIApMIDI5ODggMjA5MSAKUSAzMDE2IDIyMzggMzAzMSAyMzUwIApRIDMwNDcgMjQ2MyAzMDQ3IDI1MjggClEgMzA0NyAyNzkxIDI4ODEgMjkzNyAKUSAyNzE2IDMwODQgMjQxOSAzMDg0IApRIDE5NTYgMzA4NCAxNjE3IDI3NzEgClEgMTI3OCAyNDU5IDExNzggMTk0MSAKTCA4MDAgMCAKTCAyMjUgMCAKTCAxMTcyIDQ4NjMgCkwgMTc0NyA0ODYzIApMIDEzNzUgMjk1MCAKUSAxNTk0IDMyNDQgMTkzNCAzNDE0IApRIDIyNzUgMzU4NCAyNjUwIDM1ODQgClEgMzExMyAzNTg0IDMzNjcgMzMzNCAKUSAzNjIyIDMwODQgMzYyMiAyNjMxIApRIDM2MjIgMjUxOSAzNjA4IDIzOTEgClEgMzU5NCAyMjYzIDM1NjYgMjExMyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtYyIgZD0iTSA1MTMgNDg1NiAKTCAxMDEzIDQ4NTYgClEgMTQ4MSA0MTE5IDE3MTQgMzQxMiAKUSAxOTQ3IDI3MDYgMTk0NyAyMDA5IApRIDE5NDcgMTMwOSAxNzE0IDYwMCAKUSAxNDgxIC0xMDkgMTAxMyAtODQ0IApMIDUxMyAtODQ0IApRIDkyOCAtMTI4IDExMzMgNTgwIApRIDEzMzggMTI4OCAxMzM4IDIwMDkgClEgMTMzOCAyNzMxIDExMzMgMzQzNCAKUSA5MjggNDEzOCA1MTMgNDg1NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICA8L2RlZnM+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNDUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNDYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDYzLjQ3NjU2MiAtMTQuOTg0MzI2KSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtMzU1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxMDQuNjk3MjY2IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1iIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxNjguMTczODI4IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTRiIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgyMDcuMTg3NSAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtYyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjcwLjU2NjQwNiAwLjAxNTYyNSkiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="b_c\rho(h)">, where <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9Ijg5cHQiIGhlaWdodD0iMTNwdCIgdmlld0JveD0iMCAwIDg5IDEzIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDYuMTQ5NTUxPC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMyAKTCA4OSAxMyAKTCA4OSAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICRccmhvKGgpPWheXHRvcCB1Lyh1Xlx0b3AgdSkkIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAxMCkgc2NhbGUoMC4xIC0wLjEpIj4KICAgIDxkZWZzPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLU9ibGlxdWUtMzU1IiBkPSJNIDEyMDMgMjg3NSAKUSAxNDUzIDMxOTQgMTk4MSAzNDc1IApRIDIxODggMzU4NCAyNzU2IDM1ODQgClEgMzM5NCAzNTg0IDM2OTQgMzA3OCAKUSAzOTk0IDI1NzIgMzgzNCAxNzQ3IApRIDM2NzIgOTIyIDMxNzUgNDE1IApRIDI2NzggLTkxIDIwNDEgLTkxIApRIDE2NTYgLTkxIDE0MDkgNjMgClEgMTE2MyAyMTMgMTA0NCA1MjUgCkwgNjgxIC0xMzMxIApMIDEwMyAtMTMzMSAKTCA2OTcgMTcxNiAKUSA4MzggMjQzOCAxMjAzIDI4NzUgCnoKTSAzMjM4IDE3NDcgClEgMzM1OSAyMzgxIDMxNjkgMjc0NCAKUSAyOTc4IDMxMDMgMjUyMiAzMTAzIApRIDIwNjYgMzEwMyAxNzM0IDI3NDQgClEgMTQwMyAyMzgxIDEyODEgMTc0NyAKUSAxMTU2IDExMTMgMTM0NyA3NTAgClEgMTUzOCAzOTEgMTk5NCAzOTEgClEgMjQ1MCAzOTEgMjc4MSA3NTAgClEgMzExMyAxMTEzIDMyMzggMTc0NyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtYiIgZD0iTSAxOTg0IDQ4NTYgClEgMTU2NiA0MTM4IDEzNjIgMzQzNCAKUSAxMTU5IDI3MzEgMTE1OSAyMDA5IApRIDExNTkgMTI4OCAxMzY0IDU4MCAKUSAxNTY5IC0xMjggMTk4NCAtODQ0IApMIDE0ODQgLTg0NCAKUSAxMDE2IC0xMDkgNzgzIDYwMCAKUSA1NTAgMTMwOSA1NTAgMjAwOSAKUSA1NTAgMjcwNiA3ODEgMzQxMiAKUSAxMDEzIDQxMTkgMTQ4NCA0ODU2IApMIDE5ODQgNDg1NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS00YiIgZD0iTSAzNTY2IDIxMTMgCkwgMzE1NiAwIApMIDI1NzggMCAKTCAyOTg4IDIwOTEgClEgMzAxNiAyMjM4IDMwMzEgMjM1MCAKUSAzMDQ3IDI0NjMgMzA0NyAyNTI4IApRIDMwNDcgMjc5MSAyODgxIDI5MzcgClEgMjcxNiAzMDg0IDI0MTkgMzA4NCAKUSAxOTU2IDMwODQgMTYxNyAyNzcxIApRIDEyNzggMjQ1OSAxMTc4IDE5NDEgCkwgODAwIDAgCkwgMjI1IDAgCkwgMTE3MiA0ODYzIApMIDE3NDcgNDg2MyAKTCAxMzc1IDI5NTAgClEgMTU5NCAzMjQ0IDE5MzQgMzQxNCAKUSAyMjc1IDM1ODQgMjY1MCAzNTg0IApRIDMxMTMgMzU4NCAzMzY3IDMzMzQgClEgMzYyMiAzMDg0IDM2MjIgMjYzMSAKUSAzNjIyIDI1MTkgMzYwOCAyMzkxIApRIDM1OTQgMjI2MyAzNTY2IDIxMTMgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLWMiIGQ9Ik0gNTEzIDQ4NTYgCkwgMTAxMyA0ODU2IApRIDE0ODEgNDExOSAxNzE0IDM0MTIgClEgMTk0NyAyNzA2IDE5NDcgMjAwOSAKUSAxOTQ3IDEzMDkgMTcxNCA2MDAgClEgMTQ4MSAtMTA5IDEwMTMgLTg0NCAKTCA1MTMgLTg0NCAKUSA5MjggLTEyOCAxMTMzIDU4MCAKUSAxMzM4IDEyODggMTMzOCAyMDA5IApRIDEzMzggMjczMSAxMTMzIDM0MzQgClEgOTI4IDQxMzggNTEzIDQ4NTYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTIwIiBkPSJNIDY3OCAyOTA2IApMIDQ2ODQgMjkwNiAKTCA0Njg0IDIzODEgCkwgNjc4IDIzODEgCkwgNjc4IDI5MDYgCnoKTSA2NzggMTYzMSAKTCA0Njg0IDE2MzEgCkwgNDY4NCAxMTAwIApMIDY3OCAxMTAwIApMIDY3OCAxNjMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1kMmUiIGQ9Ik0gNTAyOCA0NDgxIApMIDUwMjggNDA4NCAKTCAyOTg4IDQwODQgCkwgMjk4OCAwIApMIDI1ODggMCAKTCAyNTg4IDQwODQgCkwgNTQ3IDQwODQgCkwgNTQ3IDQ0ODEgCkwgNTAyOCA0NDgxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTU4IiBkPSJNIDQyOCAxMzg4IApMIDgzOCAzNTAwIApMIDE0MTYgMzUwMCAKTCAxMDA2IDE0MDkgClEgOTc1IDEyNTYgOTYxIDExNDcgClEgOTQ3IDEwMzggOTQ3IDk2NiAKUSA5NDcgNzAwIDExMDkgNTU0IApRIDEyNzIgNDA5IDE1NjkgNDA5IApRIDIwMzEgNDA5IDIzNjggNzIxIApRIDI3MDYgMTAzNCAyODA5IDE1NjMgCkwgMzE5NCAzNTAwIApMIDM3NjkgMzUwMCAKTCAzMDkxIDAgCkwgMjUxNiAwIApMIDI2MzEgNTUwIApRIDIzODggMjQ0IDIwNTIgNzYgClEgMTcxNiAtOTEgMTMzOCAtOTEgClEgODc4IC05MSA2MjIgMTYxIApRIDM2NiA0MTMgMzY2IDg2MyAKUSAzNjYgOTU2IDM4MSAxMDk3IApRIDM5NyAxMjM4IDQyOCAxMzg4IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMiIgZD0iTSAxNjI1IDQ2NjYgCkwgMjE1NiA0NjY2IApMIDUzMSAtNTk0IApMIDAgLTU5NCAKTCAxNjI1IDQ2NjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTM1NSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAwLjY4OTA2MykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtYiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjMuNDc2NTYyIDAuNjg5MDYzKSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTRiIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxMDIuNDkwMjM0IDAuNjg5MDYzKSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1jIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxNjUuODY5MTQxIDAuNjg5MDYzKSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0yMCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjI0LjM2NTIzNCAwLjY4OTA2MykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS00YiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMzI3LjYzNjcxOSAwLjY4OTA2MykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtZDJlIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg0MTIuMTAxMDI5IDQxLjk4OTA2Mykgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTU4IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg0ODkuNDQ5NjYxIDAuNjg5MDYzKSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNTUyLjgyODU2OCAwLjY4OTA2MykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtYiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNTg2LjUxOTk3NCAwLjY4OTA2MykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS01OCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjI1LjUzMzY0NiAwLjY4OTA2MykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtZDJlIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg3MDcuMDE2MzkzIDQxLjk4OTA2Mykgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTU4IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg3ODQuMzY1MDI2IDAuNjg5MDYzKSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1jIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg4NDcuNzQzOTMyIDAuNjg5MDYzKSIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="\rho(h)=h^\top u/(u^\top u)">. At <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjI1cHQiIGhlaWdodD0iOXB0IiB2aWV3Qm94PSIwIDAgMjUgOSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB2ZXJzaW9uPSIxLjEiPgogPG1ldGFkYXRhPgogIDxyZGY6UkRGIHhtbG5zOmRjPSJodHRwOi8vcHVybC5vcmcvZGMvZWxlbWVudHMvMS4xLyIgeG1sbnM6Y2M9Imh0dHA6Ly9jcmVhdGl2ZWNvbW1vbnMub3JnL25zIyIgeG1sbnM6cmRmPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5LzAyLzIyLXJkZi1zeW50YXgtbnMjIj4KICAgPGNjOldvcms+CiAgICA8ZGM6dHlwZSByZGY6cmVzb3VyY2U9Imh0dHA6Ly9wdXJsLm9yZy9kYy9kY21pdHlwZS9TdGlsbEltYWdlIi8+CiAgICA8ZGM6ZGF0ZT4yMDI2LTExLTMwVDE4OjE2OjA2LjE1NTcwNDwvZGM6ZGF0ZT4KICAgIDxkYzpmb3JtYXQ+aW1hZ2Uvc3ZnK3htbDwvZGM6Zm9ybWF0PgogICAgPGRjOmNyZWF0b3I+CiAgICAgPGNjOkFnZW50PgogICAgICA8ZGM6dGl0bGU+TWF0cGxvdGxpYiB2My4xMS4yLCBodHRwczovL21hdHBsb3RsaWIub3JnLzwvZGM6dGl0bGU+CiAgICAgPC9jYzpBZ2VudD4KICAgIDwvZGM6Y3JlYXRvcj4KICAgPC9jYzpXb3JrPgogIDwvcmRmOlJERj4KIDwvbWV0YWRhdGE+CiA8ZGVmcz4KICA8c3R5bGUgdHlwZT0idGV4dC9jc3MiPip7c3Ryb2tlLWxpbmVqb2luOiByb3VuZDsgc3Ryb2tlLWxpbmVjYXA6IGJ1dHR9PC9zdHlsZT4KIDwvZGVmcz4KIDxnIGlkPSJmaWd1cmVfMSI+CiAgPGcgaWQ9InBhdGNoXzEiPgogICA8cGF0aCBkPSJNIDAgOSAKTCAyNSA5IApMIDI1IDAgCkwgMCAwIAp6CiIgc3R5bGU9ImZpbGw6ICNmZmZmZmYiLz4KICA8L2c+CiAgPGcgaWQ9InRleHRfMSI+CiAgIDwhLS0gJGg9dSQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDgpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTRiIiBkPSJNIDM1NjYgMjExMyAKTCAzMTU2IDAgCkwgMjU3OCAwIApMIDI5ODggMjA5MSAKUSAzMDE2IDIyMzggMzAzMSAyMzUwIApRIDMwNDcgMjQ2MyAzMDQ3IDI1MjggClEgMzA0NyAyNzkxIDI4ODEgMjkzNyAKUSAyNzE2IDMwODQgMjQxOSAzMDg0IApRIDE5NTYgMzA4NCAxNjE3IDI3NzEgClEgMTI3OCAyNDU5IDExNzggMTk0MSAKTCA4MDAgMCAKTCAyMjUgMCAKTCAxMTcyIDQ4NjMgCkwgMTc0NyA0ODYzIApMIDEzNzUgMjk1MCAKUSAxNTk0IDMyNDQgMTkzNCAzNDE0IApRIDIyNzUgMzU4NCAyNjUwIDM1ODQgClEgMzExMyAzNTg0IDMzNjcgMzMzNCAKUSAzNjIyIDMwODQgMzYyMiAyNjMxIApRIDM2MjIgMjUxOSAzNjA4IDIzOTEgClEgMzU5NCAyMjYzIDM1NjYgMjExMyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMjAiIGQ9Ik0gNjc4IDI5MDYgCkwgNDY4NCAyOTA2IApMIDQ2ODQgMjM4MSAKTCA2NzggMjM4MSAKTCA2NzggMjkwNiAKegpNIDY3OCAxNjMxIApMIDQ2ODQgMTYzMSAKTCA0Njg0IDExMDAgCkwgNjc4IDExMDAgCkwgNjc4IDE2MzEgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLU9ibGlxdWUtNTgiIGQ9Ik0gNDI4IDEzODggCkwgODM4IDM1MDAgCkwgMTQxNiAzNTAwIApMIDEwMDYgMTQwOSAKUSA5NzUgMTI1NiA5NjEgMTE0NyAKUSA5NDcgMTAzOCA5NDcgOTY2IApRIDk0NyA3MDAgMTEwOSA1NTQgClEgMTI3MiA0MDkgMTU2OSA0MDkgClEgMjAzMSA0MDkgMjM2OCA3MjEgClEgMjcwNiAxMDM0IDI4MDkgMTU2MyAKTCAzMTk0IDM1MDAgCkwgMzc2OSAzNTAwIApMIDMwOTEgMCAKTCAyNTE2IDAgCkwgMjYzMSA1NTAgClEgMjM4OCAyNDQgMjA1MiA3NiAKUSAxNzE2IC05MSAxMzM4IC05MSAKUSA4NzggLTkxIDYyMiAxNjEgClEgMzY2IDQxMyAzNjYgODYzIApRIDM2NiA5NTYgMzgxIDEwOTcgClEgMzk3IDEyMzggNDI4IDEzODggCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTRiIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0yMCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoODIuODYxMzI4IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTU4IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxODYuMTMyODEyIDAuMDE1NjI1KSIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="h=u">, the yellow-to-blue alias odds multiply by <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjEzNHB0IiBoZWlnaHQ9IjExcHQiIHZpZXdCb3g9IjAgMCAxMzQgMTEiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNi4xNjE4MDc8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDExIApMIDEzNCAxMSAKTCAxMzQgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkXGV4cCgwLjM3LSgtMC4zMSkpPTEuOTckIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCA4KSBzY2FsZSgwLjEgLTAuMSkiPgogICAgPGRlZnM+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtNDgiIGQ9Ik0gMzU5NyAxODk0IApMIDM1OTcgMTYxMyAKTCA5NTMgMTYxMyAKUSA5OTEgMTAxOSAxMzExIDcwOCAKUSAxNjMxIDM5NyAyMjAzIDM5NyAKUSAyNTM0IDM5NyAyODQ1IDQ3OCAKUSAzMTU2IDU1OSAzNDYzIDcyMiAKTCAzNDYzIDE3OCAKUSAzMTUzIDQ3IDI4MjggLTIyIApRIDI1MDMgLTkxIDIxNjkgLTkxIApRIDEzMzEgLTkxIDg0MiAzOTYgClEgMzUzIDg4NCAzNTMgMTcxNiAKUSAzNTMgMjU3NSA4MTcgMzA3OSAKUSAxMjgxIDM1ODQgMjA2OSAzNTg0IApRIDI3NzUgMzU4NCAzMTg2IDMxMjkgClEgMzU5NyAyNjc1IDM1OTcgMTg5NCAKegpNIDMwMjIgMjA2MyAKUSAzMDE2IDI1MzQgMjc1OCAyODE1IApRIDI1MDAgMzA5NyAyMDc1IDMwOTcgClEgMTU5NCAzMDk3IDEzMDUgMjgyNSAKUSAxMDE2IDI1NTMgOTcyIDIwNTkgCkwgMzAyMiAyMDYzIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy01YiIgZD0iTSAzNTEzIDM1MDAgCkwgMjI0NyAxNzk3IApMIDM1NzggMCAKTCAyOTAwIDAgCkwgMTg4MSAxMzc1IApMIDg2MyAwIApMIDE4NCAwIApMIDE1NDQgMTgzMSAKTCAzMDAgMzUwMCAKTCA5NzggMzUwMCAKTCAxOTA2IDIyNTMgCkwgMjgzNCAzNTAwIApMIDM1MTMgMzUwMCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtNTMiIGQ9Ik0gMTE1OSA1MjUgCkwgMTE1OSAtMTMzMSAKTCA1ODEgLTEzMzEgCkwgNTgxIDM1MDAgCkwgMTE1OSAzNTAwIApMIDExNTkgMjk2OSAKUSAxMzQxIDMyODEgMTYxNyAzNDMyIApRIDE4OTQgMzU4NCAyMjc4IDM1ODQgClEgMjkxNiAzNTg0IDMzMTQgMzA3OCAKUSAzNzEzIDI1NzIgMzcxMyAxNzQ3IApRIDM3MTMgOTIyIDMzMTQgNDE1IApRIDI5MTYgLTkxIDIyNzggLTkxIApRIDE4OTQgLTkxIDE2MTcgNjEgClEgMTM0MSAyMTMgMTE1OSA1MjUgCnoKTSAzMTE2IDE3NDcgClEgMzExNiAyMzgxIDI4NTUgMjc0MiAKUSAyNTk0IDMxMDMgMjEzOCAzMTAzIApRIDE2ODEgMzEwMyAxNDIwIDI3NDIgClEgMTE1OSAyMzgxIDExNTkgMTc0NyAKUSAxMTU5IDExMTMgMTQyMCA3NTIgClEgMTY4MSAzOTEgMjEzOCAzOTEgClEgMjU5NCAzOTEgMjg1NSA3NTIgClEgMzExNiAxMTEzIDMxMTYgMTc0NyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtYiIgZD0iTSAxOTg0IDQ4NTYgClEgMTU2NiA0MTM4IDEzNjIgMzQzNCAKUSAxMTU5IDI3MzEgMTE1OSAyMDA5IApRIDExNTkgMTI4OCAxMzY0IDU4MCAKUSAxNTY5IC0xMjggMTk4NCAtODQ0IApMIDE0ODQgLTg0NCAKUSAxMDE2IC0xMDkgNzgzIDYwMCAKUSA1NTAgMTMwOSA1NTAgMjAwOSAKUSA1NTAgMjcwNiA3ODEgMzQxMiAKUSAxMDEzIDQxMTkgMTQ4NCA0ODU2IApMIDE5ODQgNDg1NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMTMiIGQ9Ik0gMjAzNCA0MjUwIApRIDE1NDcgNDI1MCAxMzAxIDM3NzAgClEgMTA1NiAzMjkxIDEwNTYgMjMyOCAKUSAxMDU2IDEzNjkgMTMwMSA4ODkgClEgMTU0NyA0MDkgMjAzNCA0MDkgClEgMjUyNSA0MDkgMjc3MCA4ODkgClEgMzAxNiAxMzY5IDMwMTYgMjMyOCAKUSAzMDE2IDMyOTEgMjc3MCAzNzcwIApRIDI1MjUgNDI1MCAyMDM0IDQyNTAgCnoKTSAyMDM0IDQ3NTAgClEgMjgxOSA0NzUwIDMyMzMgNDEyOSAKUSAzNjQ3IDM1MDkgMzY0NyAyMzI4IApRIDM2NDcgMTE1MCAzMjMzIDUyOSAKUSAyODE5IC05MSAyMDM0IC05MSAKUSAxMjUwIC05MSA4MzYgNTI5IApRIDQyMiAxMTUwIDQyMiAyMzI4IApRIDQyMiAzNTA5IDgzNiA0MTI5IApRIDEyNTAgNDc1MCAyMDM0IDQ3NTAgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTExIiBkPSJNIDY4NCA3OTQgCkwgMTM0NCA3OTQgCkwgMTM0NCAwIApMIDY4NCAwIApMIDY4NCA3OTQgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTE2IiBkPSJNIDI1OTcgMjUxNiAKUSAzMDUwIDI0MTkgMzMwNCAyMTEyIApRIDM1NTkgMTgwNiAzNTU5IDEzNTYgClEgMzU1OSA2NjYgMzA4NCAyODcgClEgMjYwOSAtOTEgMTczNCAtOTEgClEgMTQ0MSAtOTEgMTEzMCAtMzMgClEgODE5IDI1IDQ4OCAxNDEgCkwgNDg4IDc1MCAKUSA3NTAgNTk3IDEwNjIgNTE5IApRIDEzNzUgNDQxIDE3MTYgNDQxIApRIDIzMDkgNDQxIDI2MjAgNjc1IApRIDI5MzEgOTA5IDI5MzEgMTM1NiAKUSAyOTMxIDE3NjkgMjY0MiAyMDAxIApRIDIzNTMgMjIzNCAxODM4IDIyMzQgCkwgMTI5NCAyMjM0IApMIDEyOTQgMjc1MyAKTCAxODYzIDI3NTMgClEgMjMyOCAyNzUzIDI1NzUgMjkzOSAKUSAyODIyIDMxMjUgMjgyMiAzNDc1IApRIDI4MjIgMzgzNCAyNTY3IDQwMjYgClEgMjMxMyA0MjE5IDE4MzggNDIxOSAKUSAxNTc4IDQyMTkgMTI4MSA0MTYyIApRIDk4NCA0MTA2IDYyOCAzOTg4IApMIDYyOCA0NTUwIApRIDk4OCA0NjUwIDEzMDIgNDcwMCAKUSAxNjE2IDQ3NTAgMTg5NCA0NzUwIApRIDI2MTMgNDc1MCAzMDMxIDQ0MjMgClEgMzQ1MCA0MDk3IDM0NTAgMzU0MSAKUSAzNDUwIDMxNTMgMzIyOCAyODg2IApRIDMwMDYgMjYxOSAyNTk3IDI1MTYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTFhIiBkPSJNIDUyNSA0NjY2IApMIDM1MjUgNDY2NiAKTCAzNTI1IDQzOTcgCkwgMTgzMSAwIApMIDExNzIgMCAKTCAyNzY2IDQxMzQgCkwgNTI1IDQxMzQgCkwgNTI1IDQ2NjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLWM5YyIgZD0iTSA2NzggMjI3MiAKTCA0Njg0IDIyNzIgCkwgNDY4NCAxNzQxIApMIDY3OCAxNzQxIApMIDY3OCAyMjcyIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xNCIgZD0iTSA3OTQgNTMxIApMIDE4MjUgNTMxIApMIDE4MjUgNDA5MSAKTCA3MDMgMzg2NiAKTCA3MDMgNDQ0MSAKTCAxODE5IDQ2NjYgCkwgMjQ1MCA0NjY2IApMIDI0NTAgNTMxIApMIDM0ODEgNTMxIApMIDM0ODEgMCAKTCA3OTQgMCAKTCA3OTQgNTMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1jIiBkPSJNIDUxMyA0ODU2IApMIDEwMTMgNDg1NiAKUSAxNDgxIDQxMTkgMTcxNCAzNDEyIApRIDE5NDcgMjcwNiAxOTQ3IDIwMDkgClEgMTk0NyAxMzA5IDE3MTQgNjAwIApRIDE0ODEgLTEwOSAxMDEzIC04NDQgCkwgNTEzIC04NDQgClEgOTI4IC0xMjggMTEzMyA1ODAgClEgMTMzOCAxMjg4IDEzMzggMjAwOSAKUSAxMzM4IDI3MzEgMTEzMyAzNDM0IApRIDkyOCA0MTM4IDUxMyA0ODU2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0yMCIgZD0iTSA2NzggMjkwNiAKTCA0Njg0IDI5MDYgCkwgNDY4NCAyMzgxIApMIDY3OCAyMzgxIApMIDY3OCAyOTA2IAp6Ck0gNjc4IDE2MzEgCkwgNDY4NCAxNjMxIApMIDQ2ODQgMTEwMCAKTCA2NzggMTEwMCAKTCA2NzggMTYzMSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMWMiIGQ9Ik0gNzAzIDk3IApMIDcwMyA2NzIgClEgOTQxIDU1OSAxMTg0IDUwMCAKUSAxNDI4IDQ0MSAxNjYzIDQ0MSAKUSAyMjg4IDQ0MSAyNjE3IDg2MSAKUSAyOTQ3IDEyODEgMjk5NCAyMTM4IApRIDI4MTMgMTg2OSAyNTM0IDE3MjUgClEgMjI1NiAxNTgxIDE5MTkgMTU4MSAKUSAxMjE5IDE1ODEgODExIDIwMDQgClEgNDAzIDI0MjggNDAzIDMxNjMgClEgNDAzIDM4ODEgODI4IDQzMTUgClEgMTI1MyA0NzUwIDE5NTkgNDc1MCAKUSAyNzY5IDQ3NTAgMzE5NSA0MTI5IApRIDM2MjIgMzUwOSAzNjIyIDIzMjggClEgMzYyMiAxMjI1IDMwOTggNTY3IApRIDI1NzUgLTkxIDE2OTEgLTkxIApRIDE0NTMgLTkxIDEyMDkgLTQ0IApRIDk2NiAzIDcwMyA5NyAKegpNIDE5NTkgMjA3NSAKUSAyMzg0IDIwNzUgMjYzMiAyMzY1IApRIDI4ODEgMjY1NiAyODgxIDMxNjMgClEgMjg4MSAzNjY2IDI2MzIgMzk1OCAKUSAyMzg0IDQyNTAgMTk1OSA0MjUwIApRIDE1MzQgNDI1MCAxMjg2IDM5NTggClEgMTAzOCAzNjY2IDEwMzggMzE2MyAKUSAxMDM4IDI2NTYgMTI4NiAyMzY1IApRIDE1MzQgMjA3NSAxOTU5IDIwNzUgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy00OCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAwLjEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtNWIiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDU5LjUyMzQzOCAwLjEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtNTMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDExOC43MDMxMjUgMC4xMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWIiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDE4Mi4xNzk2ODggMC4xMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTEzIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgyMjEuMTkzMzU5IDAuMTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjg0LjgxNjQwNiAwLjEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDMxNi42MDM1MTYgMC4xMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTFhIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgzODAuMjI2NTYyIDAuMTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1jOWMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDQ2My4zMzIwMzEgMC4xMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWIiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDU2Ni42MDM1MTYgMC4xMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWM5YyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjA1LjYxNzE4OCAwLjEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDY4OS40MDYyNSAwLjEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTEiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDc1My4wMjkyOTcgMC4xMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE2IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg3ODQuODE2NDA2IDAuMTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xNCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoODQ4LjQzOTQ1MyAwLjEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtYyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoOTEyLjA2MjUgMC4xMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDk1MS4wNzYxNzIgMC4xMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTIwIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxMDA5LjU3MjI2NiAwLjEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDExMTIuODQzNzUgMC4xMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTExIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxMTc2LjQ2Njc5NyAwLjEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMWMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDEyMDguMjUzOTA2IDAuMTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xYSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTI3MS44NzY5NTMgMC4xMjUpIi8+CiAgIDwvZz4KICA8L2c+CiA8L2c+Cjwvc3ZnPgo=" alt="\exp(0.37-(-0.31))=1.97">. This is a worked calculation, not a measured case. It explains why a rank-one row edit can behave like a class-prior correction without adding fact knowledge.

Construction uses no correctness labels, but the overall campaign uses labels for development, selection and evaluation. Only four applied coefficients and the construction were authored; the thousands of entries were mechanically derived from a data-dependent mean and original weights. Configured routing provenance is not independent backend attestation or evidence that an LLM author is better than a human heuristic.

The same edited rows apply globally, without task gating. Unedited raw logits remain unchanged for a fixed hidden state, but full-vocabulary softmax probabilities and later autoregressive trajectories can change. Conditional ARC-letter probabilities remain unaffected by these disjoint color-row edits; that is narrower than general behavioral locality.



### A Supervised, Gradient-Free Readout


The fitted arm uses <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjExOXB0IiBoZWlnaHQ9IjEzcHQiIHZpZXdCb3g9IjAgMCAxMTkgMTMiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNi4xNzE0NDk8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDEzIApMIDExOSAxMyAKTCAxMTkgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkeF9pPWhfaS9cbWF4KFx8aF9pXHxfMiwxMF57LTEyfSkkIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAxMCkgc2NhbGUoMC4xIC0wLjEpIj4KICAgIDxkZWZzPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLU9ibGlxdWUtNWIiIGQ9Ik0gMzg0MSAzNTAwIApMIDIyMzQgMTc4NCAKTCAzMjE5IDAgCkwgMjU1OSAwIApMIDE4MTkgMTM4OCAKTCA1MzEgMCAKTCAtMTY2IDAgCkwgMTU1NiAxODQ0IApMIDY0MSAzNTAwIApMIDEzMDAgMzUwMCAKTCAxOTcyIDIyMzQgCkwgMzE0NCAzNTAwIApMIDM4NDEgMzUwMCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS00YyIgZD0iTSAxMTcyIDQ4NjMgCkwgMTc0NyA0ODYzIApMIDE2MDYgNDEzNCAKTCAxMDMxIDQxMzQgCkwgMTE3MiA0ODYzIAp6Ck0gOTA5IDM1MDAgCkwgMTQ4NCAzNTAwIApMIDgwMCAwIApMIDIyNSAwIApMIDkwOSAzNTAwIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0yMCIgZD0iTSA2NzggMjkwNiAKTCA0Njg0IDI5MDYgCkwgNDY4NCAyMzgxIApMIDY3OCAyMzgxIApMIDY3OCAyOTA2IAp6Ck0gNjc4IDE2MzEgCkwgNDY4NCAxNjMxIApMIDQ2ODQgMTEwMCAKTCA2NzggMTEwMCAKTCA2NzggMTYzMSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS00YiIgZD0iTSAzNTY2IDIxMTMgCkwgMzE1NiAwIApMIDI1NzggMCAKTCAyOTg4IDIwOTEgClEgMzAxNiAyMjM4IDMwMzEgMjM1MCAKUSAzMDQ3IDI0NjMgMzA0NyAyNTI4IApRIDMwNDcgMjc5MSAyODgxIDI5MzcgClEgMjcxNiAzMDg0IDI0MTkgMzA4NCAKUSAxOTU2IDMwODQgMTYxNyAyNzcxIApRIDEyNzggMjQ1OSAxMTc4IDE5NDEgCkwgODAwIDAgCkwgMjI1IDAgCkwgMTE3MiA0ODYzIApMIDE3NDcgNDg2MyAKTCAxMzc1IDI5NTAgClEgMTU5NCAzMjQ0IDE5MzQgMzQxNCAKUSAyMjc1IDM1ODQgMjY1MCAzNTg0IApRIDMxMTMgMzU4NCAzMzY3IDMzMzQgClEgMzYyMiAzMDg0IDM2MjIgMjYzMSAKUSAzNjIyIDI1MTkgMzYwOCAyMzkxIApRIDM1OTQgMjI2MyAzNTY2IDIxMTMgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTEyIiBkPSJNIDE2MjUgNDY2NiAKTCAyMTU2IDQ2NjYgCkwgNTMxIC01OTQgCkwgMCAtNTk0IApMIDE2MjUgNDY2NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtNTAiIGQ9Ik0gMzMyOCAyODI4IApRIDM1NDQgMzIxNiAzODQ0IDM0MDAgClEgNDE0NCAzNTg0IDQ1NTAgMzU4NCAKUSA1MDk3IDM1ODQgNTM5NCAzMjAxIApRIDU2OTEgMjgxOSA1NjkxIDIxMTMgCkwgNTY5MSAwIApMIDUxMTMgMCAKTCA1MTEzIDIwOTQgClEgNTExMyAyNTk3IDQ5MzQgMjg0MCAKUSA0NzU2IDMwODQgNDM5MSAzMDg0IApRIDM5NDQgMzA4NCAzNjg0IDI3ODcgClEgMzQyNSAyNDkxIDM0MjUgMTk3OCAKTCAzNDI1IDAgCkwgMjg0NyAwIApMIDI4NDcgMjA5NCAKUSAyODQ3IDI2MDAgMjY2OSAyODQyIApRIDI0OTEgMzA4NCAyMTE5IDMwODQgClEgMTY3OCAzMDg0IDE0MTggMjc4NiAKUSAxMTU5IDI0ODggMTE1OSAxOTc4IApMIDExNTkgMCAKTCA1ODEgMCAKTCA1ODEgMzUwMCAKTCAxMTU5IDM1MDAgCkwgMTE1OSAyOTU2IApRIDEzNTYgMzI3OCAxNjMxIDM0MzEgClEgMTkwNiAzNTg0IDIyODQgMzU4NCAKUSAyNjY2IDM1ODQgMjkzMyAzMzkwIApRIDMyMDAgMzE5NyAzMzI4IDI4MjggCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTQ0IiBkPSJNIDIxOTQgMTc1OSAKUSAxNDk3IDE3NTkgMTIyOCAxNjAwIApRIDk1OSAxNDQxIDk1OSAxMDU2IApRIDk1OSA3NTAgMTE2MSA1NzAgClEgMTM2MyAzOTEgMTcwOSAzOTEgClEgMjE4OCAzOTEgMjQ3NyA3MzAgClEgMjc2NiAxMDY5IDI3NjYgMTYzMSAKTCAyNzY2IDE3NTkgCkwgMjE5NCAxNzU5IAp6Ck0gMzM0MSAxOTk3IApMIDMzNDEgMCAKTCAyNzY2IDAgCkwgMjc2NiA1MzEgClEgMjU2OSAyMTMgMjI3NSA2MSAKUSAxOTgxIC05MSAxNTU2IC05MSAKUSAxMDE5IC05MSA3MDEgMjExIApRIDM4NCA1MTMgMzg0IDEwMTkgClEgMzg0IDE2MDkgNzc5IDE5MDkgClEgMTE3NSAyMjA5IDE5NTkgMjIwOSAKTCAyNzY2IDIyMDkgCkwgMjc2NiAyMjY2IApRIDI3NjYgMjY2MyAyNTA1IDI4ODAgClEgMjI0NCAzMDk3IDE3NzIgMzA5NyAKUSAxNDcyIDMwOTcgMTE4NyAzMDI1IApRIDkwMyAyOTUzIDY0MSAyODA5IApMIDY0MSAzMzQxIApRIDk1NiAzNDYzIDEyNTMgMzUyMyAKUSAxNTUwIDM1ODQgMTgzMSAzNTg0IApRIDI1OTEgMzU4NCAyOTY2IDMxOTAgClEgMzM0MSAyNzk3IDMzNDEgMTk5NyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtNWIiIGQ9Ik0gMzUxMyAzNTAwIApMIDIyNDcgMTc5NyAKTCAzNTc4IDAgCkwgMjkwMCAwIApMIDE4ODEgMTM3NSAKTCA4NjMgMCAKTCAxODQgMCAKTCAxNTQ0IDE4MzEgCkwgMzAwIDM1MDAgCkwgOTc4IDM1MDAgCkwgMTkwNiAyMjUzIApMIDI4MzQgMzUwMCAKTCAzNTEzIDM1MDAgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLWIiIGQ9Ik0gMTk4NCA0ODU2IApRIDE1NjYgNDEzOCAxMzYyIDM0MzQgClEgMTE1OSAyNzMxIDExNTkgMjAwOSAKUSAxMTU5IDEyODggMTM2NCA1ODAgClEgMTU2OSAtMTI4IDE5ODQgLTg0NCAKTCAxNDg0IC04NDQgClEgMTAxNiAtMTA5IDc4MyA2MDAgClEgNTUwIDEzMDkgNTUwIDIwMDkgClEgNTUwIDI3MDYgNzgxIDM0MTIgClEgMTAxMyA0MTE5IDE0ODQgNDg1NiAKTCAxOTg0IDQ4NTYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLWFmOCIgZD0iTSAxMzQ0IDQ4OTEgCkwgMTM0NCAtMTUwOSAKTCA4MTMgLTE1MDkgCkwgODEzIDQ4OTEgCkwgMTM0NCA0ODkxIAp6Ck0gMjM3NSA0ODkxIApMIDIzNzUgLTE1MDkgCkwgMTg0NCAtMTUwOSAKTCAxODQ0IDQ4OTEgCkwgMjM3NSA0ODkxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xNSIgZD0iTSAxMjI4IDUzMSAKTCAzNDMxIDUzMSAKTCAzNDMxIDAgCkwgNDY5IDAgCkwgNDY5IDUzMSAKUSA4MjggOTAzIDE0NDggMTUyOSAKUSAyMDY5IDIxNTYgMjIyOCAyMzM4IApRIDI1MzEgMjY3OCAyNjUxIDI5MTQgClEgMjc3MiAzMTUwIDI3NzIgMzM3OCAKUSAyNzcyIDM3NTAgMjUxMSAzOTg0IApRIDIyNTAgNDIxOSAxODMxIDQyMTkgClEgMTUzNCA0MjE5IDEyMDQgNDExNiAKUSA4NzUgNDAxMyA1MDAgMzgwMyAKTCA1MDAgNDQ0MSAKUSA4ODEgNDU5NCAxMjEyIDQ2NzIgClEgMTU0NCA0NzUwIDE4MTkgNDc1MCAKUSAyNTQ0IDQ3NTAgMjk3NSA0Mzg3IApRIDM0MDYgNDAyNSAzNDA2IDM0MTkgClEgMzQwNiAzMTMxIDMyOTggMjg3MyAKUSAzMTkxIDI2MTYgMjkwNiAyMjY2IApRIDI4MjggMjE3NSAyNDA5IDE3NDIgClEgMTk5MSAxMzA5IDEyMjggNTMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1mIiBkPSJNIDc1MCA3OTQgCkwgMTQwOSA3OTQgCkwgMTQwOSAyNTYgCkwgODk3IC03NDQgCkwgNDk0IC03NDQgCkwgNzUwIDI1NiAKTCA3NTAgNzk0IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xNCIgZD0iTSA3OTQgNTMxIApMIDE4MjUgNTMxIApMIDE4MjUgNDA5MSAKTCA3MDMgMzg2NiAKTCA3MDMgNDQ0MSAKTCAxODE5IDQ2NjYgCkwgMjQ1MCA0NjY2IApMIDI0NTAgNTMxIApMIDM0ODEgNTMxIApMIDM0ODEgMCAKTCA3OTQgMCAKTCA3OTQgNTMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMyIgZD0iTSAyMDM0IDQyNTAgClEgMTU0NyA0MjUwIDEzMDEgMzc3MCAKUSAxMDU2IDMyOTEgMTA1NiAyMzI4IApRIDEwNTYgMTM2OSAxMzAxIDg4OSAKUSAxNTQ3IDQwOSAyMDM0IDQwOSAKUSAyNTI1IDQwOSAyNzcwIDg4OSAKUSAzMDE2IDEzNjkgMzAxNiAyMzI4IApRIDMwMTYgMzI5MSAyNzcwIDM3NzAgClEgMjUyNSA0MjUwIDIwMzQgNDI1MCAKegpNIDIwMzQgNDc1MCAKUSAyODE5IDQ3NTAgMzIzMyA0MTI5IApRIDM2NDcgMzUwOSAzNjQ3IDIzMjggClEgMzY0NyAxMTUwIDMyMzMgNTI5IApRIDI4MTkgLTkxIDIwMzQgLTkxIApRIDEyNTAgLTkxIDgzNiA1MjkgClEgNDIyIDExNTAgNDIyIDIzMjggClEgNDIyIDM1MDkgODM2IDQxMjkgClEgMTI1MCA0NzUwIDIwMzQgNDc1MCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtYzljIiBkPSJNIDY3OCAyMjcyIApMIDQ2ODQgMjI3MiAKTCA0Njg0IDE3NDEgCkwgNjc4IDE3NDEgCkwgNjc4IDIyNzIgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLWMiIGQ9Ik0gNTEzIDQ4NTYgCkwgMTAxMyA0ODU2IApRIDE0ODEgNDExOSAxNzE0IDM0MTIgClEgMTk0NyAyNzA2IDE5NDcgMjAwOSAKUSAxOTQ3IDEzMDkgMTcxNCA2MDAgClEgMTQ4MSAtMTA5IDEwMTMgLTg0NCAKTCA1MTMgLTg0NCAKUSA5MjggLTEyOCAxMTMzIDU4MCAKUSAxMzM4IDEyODggMTMzOCAyMDA5IApRIDEzMzggMjczMSAxMTMzIDM0MzQgClEgOTI4IDQxMzggNTEzIDQ4NTYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTViIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDAuNzQ2ODc1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTRjIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg1OS4xNzk2ODggLTE0LjI1MzA3Nikgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0yMCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTAwLjg0NDcyNyAwLjc0Njg3NSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS00YiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjA0LjExNjIxMSAwLjc0Njg3NSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS00YyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjY3LjQ5NTExNyAtMTQuMjUzMDc2KSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTEyIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgyODkuNjc3NzM0IDAuNzQ2ODc1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy01MCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMzIzLjM2OTE0MSAwLjc0Njg3NSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtNDQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDQyMC43ODEyNSAwLjc0Njg3NSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtNWIiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDQ4Mi4wNjA1NDcgMC43NDY4NzUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWIiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDU0MS4yNDAyMzQgMC43NDY4NzUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWFmOCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNTgwLjI1MzkwNiAwLjc0Njg3NSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS00YiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjMwLjI1MzkwNiAwLjc0Njg3NSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS00YyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjkzLjYzMjgxMiAtMTQuMjUzMDc2KSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWFmOCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNzE1LjgxNTQzIDAuNzQ2ODc1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNzY2Ljc3MjQ2MSAtMTQuMjUzMDc2KSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDgxNC4wNDI5NjkgMC43NDY4NzUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE0IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg4NjUuMzEyNSAwLjc0Njg3NSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDkyOC45MzU1NDcgMC43NDY4NzUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWM5YyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoOTkzLjUxNTYyNSA0Mi4wNDY4NzUpIHNjYWxlKDAuNykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDEwNTIuMTY3OTY5IDQyLjA0Njg3NSkgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTA5Ni43MDQxMDIgNDIuMDQ2ODc1KSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDExNDMuOTc0NjA5IDAuNzQ2ODc1KSIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="x_i=h_i/\max(\|h_i\|_2,10^{-12})">. In semantic color order, a target assigns 0.85 probability to the correct class and 0.05 to each other class. Let <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjdwdCIgaGVpZ2h0PSI4cHQiIHZpZXdCb3g9IjAgMCA3IDgiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNi4xNzg4OTI8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDggCkwgNyA4IApMIDcgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkUiQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDgpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTM1IiBkPSJNIDE2MTMgNDE0NyAKTCAxMjk0IDI0OTEgCkwgMjEwNiAyNDkxIApRIDI1ODQgMjQ5MSAyODc5IDI3NTUgClEgMzE3NSAzMDE5IDMxNzUgMzQ0NCAKUSAzMTc1IDM3ODQgMjk3NiAzOTY1IApRIDI3NzggNDE0NyAyNDA2IDQxNDcgCkwgMTYxMyA0MTQ3IAp6Ck0gMjc3MiAyMjQxIApRIDI5NzIgMjE5NCAzMTA1IDIwMDkgClEgMzIzOCAxODI1IDM0MTMgMTI3NSAKTCAzODA5IDAgCkwgMzE0NCAwIApMIDI3NzggMTE5NyAKUSAyNjM4IDE2NTkgMjQ1MyAxODE1IApRIDIyNjkgMTk3MiAxODg4IDE5NzIgCkwgMTE5MSAxOTcyIApMIDgwNiAwIApMIDE3MiAwIApMIDEwODEgNDY2NiAKTCAyNTAzIDQ2NjYgClEgMzE1MCA0NjY2IDM0OTUgNDM3MyAKUSAzODQxIDQwODEgMzg0MSAzNTMxIApRIDM4NDEgMzA0NCAzNTQ3IDI2ODcgClEgMzI1MyAyMzMxIDI3NzIgMjI0MSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICA8L2RlZnM+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtMzUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC4wOTM3NSkiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="R"> be the row-centered target log probability minus row-centered baseline log probability. With normalized feature matrix <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjdwdCIgaGVpZ2h0PSI4cHQiIHZpZXdCb3g9IjAgMCA3IDgiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNi4xODE4MzQ8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDggCkwgNyA4IApMIDcgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkWCQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDgpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTNiIiBkPSJNIDg3OCA0NjY2IApMIDE1MTYgNDY2NiAKTCAyMzE2IDI5ODEgCkwgMzc2MyA0NjY2IApMIDQ1MDAgNDY2NiAKTCAyNTc4IDI0MzggCkwgMzczOCAwIApMIDMxMDMgMCAKTCAyMTYzIDE5NjYgCkwgNDU5IDAgCkwgLTI3NSAwIApMIDE5MDYgMjUwOSAKTCA4NzggNDY2NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICA8L2RlZnM+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtM2IiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC4wOTM3NSkiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="X">, the dual ridge solution is




<div class="equation" id="eq:ridge"><img class="display-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjEyM3B0IiBoZWlnaHQ9IjEycHQiIHZpZXdCb3g9IjAgMCAxMjMgMTIiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNS45NzM2ODY8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDEyIApMIDEyMyAxMiAKTCAxMjMgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkQz1YXlx0b3AoWFheXHRvcCtuXGxhbWJkYSBJX24pXnstMX1SLiQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDEwKSBzY2FsZSgwLjEgLTAuMSkiPgogICAgPGRlZnM+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS0yNiIgZD0iTSA0NDQ3IDQzMDYgCkwgNDMxOSAzNjQxIApRIDQwMTkgMzk0NCAzNjgzIDQwOTEgClEgMzM0NyA0MjM4IDI5NTYgNDIzOCAKUSAyNDIyIDQyMzggMjAxNyAzOTgxIApRIDE2MTMgMzcyNSAxMzE5IDMyMDAgClEgMTEzMSAyODYzIDEwMzIgMjQ4NiAKUSA5MzQgMjEwOSA5MzQgMTcyOCAKUSA5MzQgMTA5MSAxMjY0IDc1NiAKUSAxNTk0IDQyMiAyMjIyIDQyMiAKUSAyNjU2IDQyMiAzMDU2IDU2MSAKUSAzNDU2IDcwMCAzODM0IDk3OCAKTCAzNjg4IDIzMSAKUSAzMzE2IDcyIDI5MzYgLTkgClEgMjU1NiAtOTEgMjE3NSAtOTEgClEgMTI3OCAtOTEgNzczIDM5NiAKUSAyNjkgODg0IDI2OSAxNzUzIApRIDI2OSAyMzA5IDQ2MSAyODQ2IApRIDY1MyAzMzg0IDEwMTMgMzgyOCAKUSAxMzk0IDQzMDAgMTg4MyA0NTI1IApRIDIzNzIgNDc1MCAzMDIyIDQ3NTAgClEgMzQyMiA0NzUwIDM3ODAgNDYzOSAKUSA0MTM4IDQ1MjggNDQ0NyA0MzA2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0yMCIgZD0iTSA2NzggMjkwNiAKTCA0Njg0IDI5MDYgCkwgNDY4NCAyMzgxIApMIDY3OCAyMzgxIApMIDY3OCAyOTA2IAp6Ck0gNjc4IDE2MzEgCkwgNDY4NCAxNjMxIApMIDQ2ODQgMTEwMCAKTCA2NzggMTEwMCAKTCA2NzggMTYzMSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS0zYiIgZD0iTSA4NzggNDY2NiAKTCAxNTE2IDQ2NjYgCkwgMjMxNiAyOTgxIApMIDM3NjMgNDY2NiAKTCA0NTAwIDQ2NjYgCkwgMjU3OCAyNDM4IApMIDM3MzggMCAKTCAzMTAzIDAgCkwgMjE2MyAxOTY2IApMIDQ1OSAwIApMIC0yNzUgMCAKTCAxOTA2IDI1MDkgCkwgODc4IDQ2NjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLWQyZSIgZD0iTSA1MDI4IDQ0ODEgCkwgNTAyOCA0MDg0IApMIDI5ODggNDA4NCAKTCAyOTg4IDAgCkwgMjU4OCAwIApMIDI1ODggNDA4NCAKTCA1NDcgNDA4NCAKTCA1NDcgNDQ4MSAKTCA1MDI4IDQ0ODEgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLWIiIGQ9Ik0gMTk4NCA0ODU2IApRIDE1NjYgNDEzOCAxMzYyIDM0MzQgClEgMTE1OSAyNzMxIDExNTkgMjAwOSAKUSAxMTU5IDEyODggMTM2NCA1ODAgClEgMTU2OSAtMTI4IDE5ODQgLTg0NCAKTCAxNDg0IC04NDQgClEgMTAxNiAtMTA5IDc4MyA2MDAgClEgNTUwIDEzMDkgNTUwIDIwMDkgClEgNTUwIDI3MDYgNzgxIDM0MTIgClEgMTAxMyA0MTE5IDE0ODQgNDg1NiAKTCAxOTg0IDQ4NTYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLWUiIGQ9Ik0gMjk0NCA0MDEzIApMIDI5NDQgMjI3MiAKTCA0Njg0IDIyNzIgCkwgNDY4NCAxNzQxIApMIDI5NDQgMTc0MSAKTCAyOTQ0IDAgCkwgMjQxOSAwIApMIDI0MTkgMTc0MSAKTCA2NzggMTc0MSAKTCA2NzggMjI3MiAKTCAyNDE5IDIyNzIgCkwgMjQxOSA0MDEzIApMIDI5NDQgNDAxMyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS01MSIgZD0iTSAzNTY2IDIxMTMgCkwgMzE1NiAwIApMIDI1NzggMCAKTCAyOTg4IDIwOTEgClEgMzAxNiAyMjM4IDMwMzEgMjM1MCAKUSAzMDQ3IDI0NjMgMzA0NyAyNTI4IApRIDMwNDcgMjc5MSAyODgxIDI5MzcgClEgMjcxNiAzMDg0IDI0MTkgMzA4NCAKUSAxOTU2IDMwODQgMTYyMiAyNzc2IApRIDEyODggMjQ2OSAxMTg0IDE5NDEgCkwgODAwIDAgCkwgMjI1IDAgCkwgOTAzIDM1MDAgCkwgMTQ3OCAzNTAwIApMIDEzNjMgMjk1MCAKUSAxNjAzIDMyNTMgMTk0MCAzNDE4IApRIDIyNzggMzU4NCAyNjUwIDM1ODQgClEgMzExMyAzNTg0IDMzNjcgMzMzNCAKUSAzNjIyIDMwODQgMzYyMiAyNjMxIApRIDM2MjIgMjUxOSAzNjA4IDIzOTEgClEgMzU5NCAyMjYzIDM1NjYgMjExMyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS0zNGYiIGQ9Ik0gMjM1MCA0MzE2IApMIDMxMjUgMCAKTCAyNTE2IDAgCkwgMjAzOCAyNTg4IApMIDMyOCAwIApMIC0yODEgMCAKTCAxOTAzIDMzNTYgCkwgMTc5NCAzOTc1IApRIDE3MjUgNDM2OSAxMzkxIDQzNjkgCkwgMTA5MSA0MzY5IApMIDExODQgNDg2MyAKTCAxNTUwIDQ4NTYgClEgMjI1MyA0ODQ3IDIzNTAgNDMxNiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS0yYyIgZD0iTSAxMDgxIDQ2NjYgCkwgMTcxNiA0NjY2IApMIDgwNiAwIApMIDE3MiAwIApMIDEwODEgNDY2NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtYyIgZD0iTSA1MTMgNDg1NiAKTCAxMDEzIDQ4NTYgClEgMTQ4MSA0MTE5IDE3MTQgMzQxMiAKUSAxOTQ3IDI3MDYgMTk0NyAyMDA5IApRIDE5NDcgMTMwOSAxNzE0IDYwMCAKUSAxNDgxIC0xMDkgMTAxMyAtODQ0IApMIDUxMyAtODQ0IApRIDkyOCAtMTI4IDExMzMgNTgwIApRIDEzMzggMTI4OCAxMzM4IDIwMDkgClEgMTMzOCAyNzMxIDExMzMgMzQzNCAKUSA5MjggNDEzOCA1MTMgNDg1NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtYzljIiBkPSJNIDY3OCAyMjcyIApMIDQ2ODQgMjI3MiAKTCA0Njg0IDE3NDEgCkwgNjc4IDE3NDEgCkwgNjc4IDIyNzIgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTE0IiBkPSJNIDc5NCA1MzEgCkwgMTgyNSA1MzEgCkwgMTgyNSA0MDkxIApMIDcwMyAzODY2IApMIDcwMyA0NDQxIApMIDE4MTkgNDY2NiAKTCAyNDUwIDQ2NjYgCkwgMjQ1MCA1MzEgCkwgMzQ4MSA1MzEgCkwgMzQ4MSAwIApMIDc5NCAwIApMIDc5NCA1MzEgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLU9ibGlxdWUtMzUiIGQ9Ik0gMTYxMyA0MTQ3IApMIDEyOTQgMjQ5MSAKTCAyMTA2IDI0OTEgClEgMjU4NCAyNDkxIDI4NzkgMjc1NSAKUSAzMTc1IDMwMTkgMzE3NSAzNDQ0IApRIDMxNzUgMzc4NCAyOTc2IDM5NjUgClEgMjc3OCA0MTQ3IDI0MDYgNDE0NyAKTCAxNjEzIDQxNDcgCnoKTSAyNzcyIDIyNDEgClEgMjk3MiAyMTk0IDMxMDUgMjAwOSAKUSAzMjM4IDE4MjUgMzQxMyAxMjc1IApMIDM4MDkgMCAKTCAzMTQ0IDAgCkwgMjc3OCAxMTk3IApRIDI2MzggMTY1OSAyNDUzIDE4MTUgClEgMjI2OSAxOTcyIDE4ODggMTk3MiAKTCAxMTkxIDE5NzIgCkwgODA2IDAgCkwgMTcyIDAgCkwgMTA4MSA0NjY2IApMIDI1MDMgNDY2NiAKUSAzMTUwIDQ2NjYgMzQ5NSA0MzczIApRIDM4NDEgNDA4MSAzODQxIDM1MzEgClEgMzg0MSAzMDQ0IDM1NDcgMjY4NyAKUSAzMjUzIDIzMzEgMjc3MiAyMjQxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMSIgZD0iTSA2ODQgNzk0IApMIDEzNDQgNzk0IApMIDEzNDQgMCAKTCA2ODQgMCAKTCA2ODQgNzk0IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS0yNiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAwLjY2NTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMjAiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDg5LjMwNjY0MSAwLjY2NTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS0zYiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTkyLjU3ODEyNSAwLjY2NTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtZDJlIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgyODEuNzM4NDUxIDQxLjk2NTYyNSkgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1iIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgzNTkuMDg3MDgzIDAuNjY1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTNiIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgzOTguMTAwNzU1IDAuNjY1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTNiIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg0NjYuNjA2NjE1IDAuNjY1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1kMmUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDU1NS43NjY5NCA0MS45NjU2MjUpIHNjYWxlKDAuNykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtZSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjUyLjU5Nzk5NSAwLjY2NTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS01MSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNzU1Ljg2OTQ3OSAwLjY2NTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS0zNGYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDgxOS4yNDgzODUgMC42NjU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtMmMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDg3OC40MjgwNzMgMC42NjU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtNTEiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDkwNy45MjAyNiAtMTQuMzM0MzI2KSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDk1NS4wMTk4NyAwLjY2NTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtYzljIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg5OTQuOTkwNTczIDQxLjk2NTYyNSkgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xNCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTA1My42NDI5MTcgNDEuOTY1NjI1KSBzY2FsZSgwLjcpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLU9ibGlxdWUtMzUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDExMDAuOTEzNDI0IDAuNjY1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTE3MC4zOTU4NDYgMC42NjU2MjUpIi8+CiAgIDwvZz4KICA8L2c+CiA8L2c+Cjwvc3ZnPgo=" alt="C=X^\top(XX^\top+n\lambda I_n)^{-1}R."><span>(4)</span></div>




The decision readout applies




<div class="equation" id="eq:readout"><img class="display-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjE2N3B0IiBoZWlnaHQ9IjExcHQiIHZpZXdCb3g9IjAgMCAxNjcgMTEiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmVyc2lvbj0iMS4xIj4KIDxtZXRhZGF0YT4KICA8cmRmOlJERiB4bWxuczpkYz0iaHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOmNjPSJodHRwOi8vY3JlYXRpdmVjb21tb25zLm9yZy9ucyMiIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgIDxjYzpXb3JrPgogICAgPGRjOnR5cGUgcmRmOnJlc291cmNlPSJodHRwOi8vcHVybC5vcmcvZGMvZGNtaXR5cGUvU3RpbGxJbWFnZSIvPgogICAgPGRjOmRhdGU+MjAyNi0xMS0zMFQxODoxNjowNS45OTAxMTE8L2RjOmRhdGU+CiAgICA8ZGM6Zm9ybWF0PmltYWdlL3N2Zyt4bWw8L2RjOmZvcm1hdD4KICAgIDxkYzpjcmVhdG9yPgogICAgIDxjYzpBZ2VudD4KICAgICAgPGRjOnRpdGxlPk1hdHBsb3RsaWIgdjMuMTEuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy88L2RjOnRpdGxlPgogICAgIDwvY2M6QWdlbnQ+CiAgICA8L2RjOmNyZWF0b3I+CiAgIDwvY2M6V29yaz4KICA8L3JkZjpSREY+CiA8L21ldGFkYXRhPgogPGRlZnM+CiAgPHN0eWxlIHR5cGU9InRleHQvY3NzIj4qe3N0cm9rZS1saW5lam9pbjogcm91bmQ7IHN0cm9rZS1saW5lY2FwOiBidXR0fTwvc3R5bGU+CiA8L2RlZnM+CiA8ZyBpZD0iZmlndXJlXzEiPgogIDxnIGlkPSJwYXRjaF8xIj4KICAgPHBhdGggZD0iTSAwIDExIApMIDE2NyAxMSAKTCAxNjcgMCAKTCAwIDAgCnoKIiBzdHlsZT0iZmlsbDogI2ZmZmZmZiIvPgogIDwvZz4KICA8ZyBpZD0idGV4dF8xIj4KICAgPCEtLSAkcF9DPVxvcGVyYXRvcm5hbWV7c29mdG1heH0oXGxvZyBwXzArXGFscGhhXG9wZXJhdG9ybmFtZXtjZW50fSh4QykpLCQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDgpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTUzIiBkPSJNIDMxNzUgMjE1NiAKUSAzMTc1IDI2MTYgMjk3NSAyODU5IApRIDI3NzUgMzEwMyAyNDAwIDMxMDMgClEgMjE0NCAzMTAzIDE5MTEgMjk3MiAKUSAxNjc4IDI4NDEgMTQ5NyAyNTkxIApRIDEzMTkgMjM0NCAxMjEyIDE5OTQgClEgMTEwNiAxNjQ0IDExMDYgMTMwMCAKUSAxMTA2IDg2MyAxMzA2IDYyNyAKUSAxNTA2IDM5MSAxODc1IDM5MSAKUSAyMTQ3IDM5MSAyMzgwIDUxOSAKUSAyNjEzIDY0NyAyNzc4IDg5MSAKUSAyOTU2IDExNDcgMzA2NSAxNDk0IApRIDMxNzUgMTg0MSAzMTc1IDIxNTYgCnoKTSAxMzk0IDI5NjkgClEgMTYyNSAzMjcyIDE5MzkgMzQyOCAKUSAyMjUzIDM1ODQgMjYzOCAzNTg0IApRIDMxNzUgMzU4NCAzNDcyIDMyMzIgClEgMzc2OSAyODgxIDM3NjkgMjI0NyAKUSAzNzY5IDE3MjggMzU4NCAxMjU4IApRIDM0MDAgNzg4IDMwNTMgNDE2IApRIDI4MjIgMTY5IDI1MzEgMzkgClEgMjI0MSAtOTEgMTkxOSAtOTEgClEgMTU0NyAtOTEgMTI5NCA2NCAKUSAxMDQxIDIxOSA5MTYgNTI1IApMIDU1NiAtMTMzMSAKTCAtMTkgLTEzMzEgCkwgOTIyIDM1MDAgCkwgMTQ5NyAzNTAwIApMIDEzOTQgMjk2OSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS0yNiIgZD0iTSA0NDQ3IDQzMDYgCkwgNDMxOSAzNjQxIApRIDQwMTkgMzk0NCAzNjgzIDQwOTEgClEgMzM0NyA0MjM4IDI5NTYgNDIzOCAKUSAyNDIyIDQyMzggMjAxNyAzOTgxIApRIDE2MTMgMzcyNSAxMzE5IDMyMDAgClEgMTEzMSAyODYzIDEwMzIgMjQ4NiAKUSA5MzQgMjEwOSA5MzQgMTcyOCAKUSA5MzQgMTA5MSAxMjY0IDc1NiAKUSAxNTk0IDQyMiAyMjIyIDQyMiAKUSAyNjU2IDQyMiAzMDU2IDU2MSAKUSAzNDU2IDcwMCAzODM0IDk3OCAKTCAzNjg4IDIzMSAKUSAzMzE2IDcyIDI5MzYgLTkgClEgMjU1NiAtOTEgMjE3NSAtOTEgClEgMTI3OCAtOTEgNzczIDM5NiAKUSAyNjkgODg0IDI2OSAxNzUzIApRIDI2OSAyMzA5IDQ2MSAyODQ2IApRIDY1MyAzMzg0IDEwMTMgMzgyOCAKUSAxMzk0IDQzMDAgMTg4MyA0NTI1IApRIDIzNzIgNDc1MCAzMDIyIDQ3NTAgClEgMzQyMiA0NzUwIDM3ODAgNDYzOSAKUSA0MTM4IDQ1MjggNDQ0NyA0MzA2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0yMCIgZD0iTSA2NzggMjkwNiAKTCA0Njg0IDI5MDYgCkwgNDY4NCAyMzgxIApMIDY3OCAyMzgxIApMIDY3OCAyOTA2IAp6Ck0gNjc4IDE2MzEgCkwgNDY4NCAxNjMxIApMIDQ2ODQgMTEwMCAKTCA2NzggMTEwMCAKTCA2NzggMTYzMSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtNTYiIGQ9Ik0gMjgzNCAzMzk3IApMIDI4MzQgMjg1MyAKUSAyNTkxIDI5NzggMjMyOCAzMDQwIApRIDIwNjYgMzEwMyAxNzg0IDMxMDMgClEgMTM1NiAzMTAzIDExNDIgMjk3MiAKUSA5MjggMjg0MSA5MjggMjU3OCAKUSA5MjggMjM3OCAxMDgxIDIyNjQgClEgMTIzNCAyMTUwIDE2OTcgMjA0NyAKTCAxODk0IDIwMDMgClEgMjUwNiAxODcyIDI3NjQgMTYzMyAKUSAzMDIyIDEzOTQgMzAyMiA5NjYgClEgMzAyMiA0NzggMjYzNiAxOTMgClEgMjI1MCAtOTEgMTU3NSAtOTEgClEgMTI5NCAtOTEgOTg5IC0zNiAKUSA2ODQgMTkgMzQ3IDEyOCAKTCAzNDcgNzIyIApRIDY2NiA1NTYgOTc1IDQ3MyAKUSAxMjg0IDM5MSAxNTg4IDM5MSAKUSAxOTk0IDM5MSAyMjEyIDUzMCAKUSAyNDMxIDY2OSAyNDMxIDkyMiAKUSAyNDMxIDExNTYgMjI3MyAxMjgxIApRIDIxMTYgMTQwNiAxNTgxIDE1MjIgCkwgMTM4MSAxNTY5IApRIDg0NyAxNjgxIDYwOSAxOTE0IApRIDM3MiAyMTQ3IDM3MiAyNTUzIApRIDM3MiAzMDQ3IDcyMiAzMzE1IApRIDEwNzIgMzU4NCAxNzE2IDM1ODQgClEgMjAzNCAzNTg0IDIzMTUgMzUzNyAKUSAyNTk3IDM0OTEgMjgzNCAzMzk3IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy01MiIgZD0iTSAxOTU5IDMwOTcgClEgMTQ5NyAzMDk3IDEyMjggMjczNiAKUSA5NTkgMjM3NSA5NTkgMTc0NyAKUSA5NTkgMTExOSAxMjI2IDc1OCAKUSAxNDk0IDM5NyAxOTU5IDM5NyAKUSAyNDE5IDM5NyAyNjg3IDc1OSAKUSAyOTU2IDExMjIgMjk1NiAxNzQ3IApRIDI5NTYgMjM2OSAyNjg3IDI3MzMgClEgMjQxOSAzMDk3IDE5NTkgMzA5NyAKegpNIDE5NTkgMzU4NCAKUSAyNzA5IDM1ODQgMzEzNyAzMDk2IApRIDM1NjYgMjYwOSAzNTY2IDE3NDcgClEgMzU2NiA4ODggMzEzNyAzOTggClEgMjcwOSAtOTEgMTk1OSAtOTEgClEgMTIwNiAtOTEgNzc5IDM5OCAKUSAzNTMgODg4IDM1MyAxNzQ3IApRIDM1MyAyNjA5IDc3OSAzMDk2IApRIDEyMDYgMzU4NCAxOTU5IDM1ODQgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTQ5IiBkPSJNIDIzNzUgNDg2MyAKTCAyMzc1IDQzODQgCkwgMTgyNSA0Mzg0IApRIDE1MTYgNDM4NCAxMzk1IDQyNTkgClEgMTI3NSA0MTM0IDEyNzUgMzgwOSAKTCAxMjc1IDM1MDAgCkwgMjIyMiAzNTAwIApMIDIyMjIgMzA1MyAKTCAxMjc1IDMwNTMgCkwgMTI3NSAwIApMIDY5NyAwIApMIDY5NyAzMDUzIApMIDE0NyAzMDUzIApMIDE0NyAzNTAwIApMIDY5NyAzNTAwIApMIDY5NyAzNzQ0IApRIDY5NyA0MzI4IDk2OSA0NTk1IApRIDEyNDEgNDg2MyAxODMxIDQ4NjMgCkwgMjM3NSA0ODYzIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy01NyIgZD0iTSAxMTcyIDQ0OTQgCkwgMTE3MiAzNTAwIApMIDIzNTYgMzUwMCAKTCAyMzU2IDMwNTMgCkwgMTE3MiAzMDUzIApMIDExNzIgMTE1MyAKUSAxMTcyIDcyNSAxMjg5IDYwMyAKUSAxNDA2IDQ4MSAxNzY2IDQ4MSAKTCAyMzU2IDQ4MSAKTCAyMzU2IDAgCkwgMTc2NiAwIApRIDExMDAgMCA4NDcgMjQ4IApRIDU5NCA0OTcgNTk0IDExNTMgCkwgNTk0IDMwNTMgCkwgMTcyIDMwNTMgCkwgMTcyIDM1MDAgCkwgNTk0IDM1MDAgCkwgNTk0IDQ0OTQgCkwgMTE3MiA0NDk0IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy01MCIgZD0iTSAzMzI4IDI4MjggClEgMzU0NCAzMjE2IDM4NDQgMzQwMCAKUSA0MTQ0IDM1ODQgNDU1MCAzNTg0IApRIDUwOTcgMzU4NCA1Mzk0IDMyMDEgClEgNTY5MSAyODE5IDU2OTEgMjExMyAKTCA1NjkxIDAgCkwgNTExMyAwIApMIDUxMTMgMjA5NCAKUSA1MTEzIDI1OTcgNDkzNCAyODQwIApRIDQ3NTYgMzA4NCA0MzkxIDMwODQgClEgMzk0NCAzMDg0IDM2ODQgMjc4NyAKUSAzNDI1IDI0OTEgMzQyNSAxOTc4IApMIDM0MjUgMCAKTCAyODQ3IDAgCkwgMjg0NyAyMDk0IApRIDI4NDcgMjYwMCAyNjY5IDI4NDIgClEgMjQ5MSAzMDg0IDIxMTkgMzA4NCAKUSAxNjc4IDMwODQgMTQxOCAyNzg2IApRIDExNTkgMjQ4OCAxMTU5IDE5NzggCkwgMTE1OSAwIApMIDU4MSAwIApMIDU4MSAzNTAwIApMIDExNTkgMzUwMCAKTCAxMTU5IDI5NTYgClEgMTM1NiAzMjc4IDE2MzEgMzQzMSAKUSAxOTA2IDM1ODQgMjI4NCAzNTg0IApRIDI2NjYgMzU4NCAyOTMzIDMzOTAgClEgMzIwMCAzMTk3IDMzMjggMjgyOCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtNDQiIGQ9Ik0gMjE5NCAxNzU5IApRIDE0OTcgMTc1OSAxMjI4IDE2MDAgClEgOTU5IDE0NDEgOTU5IDEwNTYgClEgOTU5IDc1MCAxMTYxIDU3MCAKUSAxMzYzIDM5MSAxNzA5IDM5MSAKUSAyMTg4IDM5MSAyNDc3IDczMCAKUSAyNzY2IDEwNjkgMjc2NiAxNjMxIApMIDI3NjYgMTc1OSAKTCAyMTk0IDE3NTkgCnoKTSAzMzQxIDE5OTcgCkwgMzM0MSAwIApMIDI3NjYgMCAKTCAyNzY2IDUzMSAKUSAyNTY5IDIxMyAyMjc1IDYxIApRIDE5ODEgLTkxIDE1NTYgLTkxIApRIDEwMTkgLTkxIDcwMSAyMTEgClEgMzg0IDUxMyAzODQgMTAxOSAKUSAzODQgMTYwOSA3NzkgMTkwOSAKUSAxMTc1IDIyMDkgMTk1OSAyMjA5IApMIDI3NjYgMjIwOSAKTCAyNzY2IDIyNjYgClEgMjc2NiAyNjYzIDI1MDUgMjg4MCAKUSAyMjQ0IDMwOTcgMTc3MiAzMDk3IApRIDE0NzIgMzA5NyAxMTg3IDMwMjUgClEgOTAzIDI5NTMgNjQxIDI4MDkgCkwgNjQxIDMzNDEgClEgOTU2IDM0NjMgMTI1MyAzNTIzIApRIDE1NTAgMzU4NCAxODMxIDM1ODQgClEgMjU5MSAzNTg0IDI5NjYgMzE5MCAKUSAzMzQxIDI3OTcgMzM0MSAxOTk3IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy01YiIgZD0iTSAzNTEzIDM1MDAgCkwgMjI0NyAxNzk3IApMIDM1NzggMCAKTCAyOTAwIDAgCkwgMTg4MSAxMzc1IApMIDg2MyAwIApMIDE4NCAwIApMIDE1NDQgMTgzMSAKTCAzMDAgMzUwMCAKTCA5NzggMzUwMCAKTCAxOTA2IDIyNTMgCkwgMjgzNCAzNTAwIApMIDM1MTMgMzUwMCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtYiIgZD0iTSAxOTg0IDQ4NTYgClEgMTU2NiA0MTM4IDEzNjIgMzQzNCAKUSAxMTU5IDI3MzEgMTE1OSAyMDA5IApRIDExNTkgMTI4OCAxMzY0IDU4MCAKUSAxNTY5IC0xMjggMTk4NCAtODQ0IApMIDE0ODQgLTg0NCAKUSAxMDE2IC0xMDkgNzgzIDYwMCAKUSA1NTAgMTMwOSA1NTAgMjAwOSAKUSA1NTAgMjcwNiA3ODEgMzQxMiAKUSAxMDEzIDQxMTkgMTQ4NCA0ODU2IApMIDE5ODQgNDg1NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtNGYiIGQ9Ik0gNjAzIDQ4NjMgCkwgMTE3OCA0ODYzIApMIDExNzggMCAKTCA2MDMgMCAKTCA2MDMgNDg2MyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtNGEiIGQ9Ik0gMjkwNiAxNzkxIApRIDI5MDYgMjQxNiAyNjQ4IDI3NTkgClEgMjM5MSAzMTAzIDE5MjUgMzEwMyAKUSAxNDYzIDMxMDMgMTIwNSAyNzU5IApRIDk0NyAyNDE2IDk0NyAxNzkxIApRIDk0NyAxMTY5IDEyMDUgODI1IApRIDE0NjMgNDgxIDE5MjUgNDgxIApRIDIzOTEgNDgxIDI2NDggODI1IApRIDI5MDYgMTE2OSAyOTA2IDE3OTEgCnoKTSAzNDgxIDQzNCAKUSAzNDgxIC00NTkgMzA4NCAtODk1IApRIDI2ODggLTEzMzEgMTg2OSAtMTMzMSAKUSAxNTY2IC0xMzMxIDEyOTcgLTEyODYgClEgMTAyOCAtMTI0MSA3NzUgLTExNDcgCkwgNzc1IC01ODggClEgMTAyOCAtNzI1IDEyNzUgLTc5MCAKUSAxNTIyIC04NTYgMTc3OCAtODU2IApRIDIzNDQgLTg1NiAyNjI1IC01NjEgClEgMjkwNiAtMjY2IDI5MDYgMzMxIApMIDI5MDYgNjE2IApRIDI3MjggMzA2IDI0NTAgMTUzIApRIDIxNzIgMCAxNzg0IDAgClEgMTE0MSAwIDc0NyA0OTAgClEgMzUzIDk4MSAzNTMgMTc5MSAKUSAzNTMgMjYwMyA3NDcgMzA5MyAKUSAxMTQxIDM1ODQgMTc4NCAzNTg0IApRIDIxNzIgMzU4NCAyNDUwIDM0MzEgClEgMjcyOCAzMjc4IDI5MDYgMjk2OSAKTCAyOTA2IDM1MDAgCkwgMzQ4MSAzNTAwIApMIDM0ODEgNDM0IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMyIgZD0iTSAyMDM0IDQyNTAgClEgMTU0NyA0MjUwIDEzMDEgMzc3MCAKUSAxMDU2IDMyOTEgMTA1NiAyMzI4IApRIDEwNTYgMTM2OSAxMzAxIDg4OSAKUSAxNTQ3IDQwOSAyMDM0IDQwOSAKUSAyNTI1IDQwOSAyNzcwIDg4OSAKUSAzMDE2IDEzNjkgMzAxNiAyMzI4IApRIDMwMTYgMzI5MSAyNzcwIDM3NzAgClEgMjUyNSA0MjUwIDIwMzQgNDI1MCAKegpNIDIwMzQgNDc1MCAKUSAyODE5IDQ3NTAgMzIzMyA0MTI5IApRIDM2NDcgMzUwOSAzNjQ3IDIzMjggClEgMzY0NyAxMTUwIDMyMzMgNTI5IApRIDI4MTkgLTkxIDIwMzQgLTkxIApRIDEyNTAgLTkxIDgzNiA1MjkgClEgNDIyIDExNTAgNDIyIDIzMjggClEgNDIyIDM1MDkgODM2IDQxMjkgClEgMTI1MCA0NzUwIDIwMzQgNDc1MCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtZSIgZD0iTSAyOTQ0IDQwMTMgCkwgMjk0NCAyMjcyIApMIDQ2ODQgMjI3MiAKTCA0Njg0IDE3NDEgCkwgMjk0NCAxNzQxIApMIDI5NDQgMCAKTCAyNDE5IDAgCkwgMjQxOSAxNzQxIApMIDY3OCAxNzQxIApMIDY3OCAyMjcyIApMIDI0MTkgMjI3MiAKTCAyNDE5IDQwMTMgCkwgMjk0NCA0MDEzIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1PYmxpcXVlLTM0NSIgZD0iTSAyNjE5IDE2MjggCkwgMjYyMiAyMzUwIApRIDI2MjUgMzA4OCAyMDY5IDMwOTEgClEgMTY1MyAzMDk0IDEzOTQgMjc0NyAKUSAxMDY5IDIzMTkgOTU5IDE3NDcgClEgODI1IDEwNTkgOTk0IDczMSAKUSAxMTY5IDM5NyAxNTQ3IDM5NyAKUSAxOTY2IDM5NyAyMzE5IDEwNjMgCkwgMjYxOSAxNjI4IAp6Ck0gMjE2NiAzNTc4IApRIDMxNDEgMzU5NCAzMTI4IDI1ODQgClEgMzEyOCAyNTg0IDM2MTYgMzUwMCAKTCA0MTI4IDM1MDAgCkwgMzExOSAxNjAzIApMIDMxMDkgOTE5IApRIDMxMDkgNzY2IDMxOTQgNjM4IApRIDMyOTEgNDg4IDMzOTEgNDg4IApMIDM2NjkgNDg4IApMIDM1NzUgMCAKTCAzMjI4IDAgClEgMjkzNCAwIDI3MjIgMjYzIApRIDI2MjIgMzk0IDI2MTkgNjY5IApRIDI0MTYgMzM0IDIwNjYgNTAgClEgMTkwMCAtODEgMTQ1MyAtNzggClEgNzIyIC03MiA0NTYgMzk3IApRIDE4NCA4ODQgMzUzIDE3NDcgClEgNTM0IDI2NzUgMTAwOSAzMDk3IApRIDE1NDQgMzU2OSAyMTY2IDM1NzggCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTQ2IiBkPSJNIDMxMjIgMzM2NiAKTCAzMTIyIDI4MjggClEgMjg3OCAyOTYzIDI2MzMgMzAzMCAKUSAyMzg4IDMwOTcgMjEzOCAzMDk3IApRIDE1NzggMzA5NyAxMjY4IDI3NDIgClEgOTU5IDIzODggOTU5IDE3NDcgClEgOTU5IDExMDYgMTI2OCA3NTEgClEgMTU3OCAzOTcgMjEzOCAzOTcgClEgMjM4OCAzOTcgMjYzMyA0NjQgClEgMjg3OCA1MzEgMzEyMiA2NjYgCkwgMzEyMiAxMzQgClEgMjg4MSAyMiAyNjIzIC0zNCAKUSAyMzY2IC05MSAyMDc1IC05MSAKUSAxMjg0IC05MSA4MTggNDA2IApRIDM1MyA5MDMgMzUzIDE3NDcgClEgMzUzIDI2MDMgODIzIDMwOTMgClEgMTI5NCAzNTg0IDIxMTMgMzU4NCAKUSAyMzc4IDM1ODQgMjYzMSAzNTI5IApRIDI4ODQgMzQ3NSAzMTIyIDMzNjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTQ4IiBkPSJNIDM1OTcgMTg5NCAKTCAzNTk3IDE2MTMgCkwgOTUzIDE2MTMgClEgOTkxIDEwMTkgMTMxMSA3MDggClEgMTYzMSAzOTcgMjIwMyAzOTcgClEgMjUzNCAzOTcgMjg0NSA0NzggClEgMzE1NiA1NTkgMzQ2MyA3MjIgCkwgMzQ2MyAxNzggClEgMzE1MyA0NyAyODI4IC0yMiAKUSAyNTAzIC05MSAyMTY5IC05MSAKUSAxMzMxIC05MSA4NDIgMzk2IApRIDM1MyA4ODQgMzUzIDE3MTYgClEgMzUzIDI1NzUgODE3IDMwNzkgClEgMTI4MSAzNTg0IDIwNjkgMzU4NCAKUSAyNzc1IDM1ODQgMzE4NiAzMTI5IApRIDM1OTcgMjY3NSAzNTk3IDE4OTQgCnoKTSAzMDIyIDIwNjMgClEgMzAxNiAyNTM0IDI3NTggMjgxNSAKUSAyNTAwIDMwOTcgMjA3NSAzMDk3IApRIDE1OTQgMzA5NyAxMzA1IDI4MjUgClEgMTAxNiAyNTUzIDk3MiAyMDU5IApMIDMwMjIgMjA2MyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtNTEiIGQ9Ik0gMzUxMyAyMTEzIApMIDM1MTMgMCAKTCAyOTM4IDAgCkwgMjkzOCAyMDk0IApRIDI5MzggMjU5MSAyNzQ0IDI4MzcgClEgMjU1MCAzMDg0IDIxNjMgMzA4NCAKUSAxNjk3IDMwODQgMTQyOCAyNzg3IApRIDExNTkgMjQ5MSAxMTU5IDE5NzggCkwgMTE1OSAwIApMIDU4MSAwIApMIDU4MSAzNTAwIApMIDExNTkgMzUwMCAKTCAxMTU5IDI5NTYgClEgMTM2NiAzMjcyIDE2NDUgMzQyOCAKUSAxOTI1IDM1ODQgMjI5MSAzNTg0IApRIDI4OTQgMzU4NCAzMjAzIDMyMTEgClEgMzUxMyAyODM4IDM1MTMgMjExMyAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS01YiIgZD0iTSAzODQxIDM1MDAgCkwgMjIzNCAxNzg0IApMIDMyMTkgMCAKTCAyNTU5IDAgCkwgMTgxOSAxMzg4IApMIDUzMSAwIApMIC0xNjYgMCAKTCAxNTU2IDE4NDQgCkwgNjQxIDM1MDAgCkwgMTMwMCAzNTAwIApMIDE5NzIgMjIzNCAKTCAzMTQ0IDM1MDAgCkwgMzg0MSAzNTAwIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1jIiBkPSJNIDUxMyA0ODU2IApMIDEwMTMgNDg1NiAKUSAxNDgxIDQxMTkgMTcxNCAzNDEyIApRIDE5NDcgMjcwNiAxOTQ3IDIwMDkgClEgMTk0NyAxMzA5IDE3MTQgNjAwIApRIDE0ODEgLTEwOSAxMDEzIC04NDQgCkwgNTEzIC04NDQgClEgOTI4IC0xMjggMTEzMyA1ODAgClEgMTMzOCAxMjg4IDEzMzggMjAwOSAKUSAxMzM4IDI3MzEgMTEzMyAzNDM0IApRIDkyOCA0MTM4IDUxMyA0ODU2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy1mIiBkPSJNIDc1MCA3OTQgCkwgMTQwOSA3OTQgCkwgMTQwOSAyNTYgCkwgODk3IC03NDQgCkwgNDk0IC03NDQgCkwgNzUwIDI1NiAKTCA3NTAgNzk0IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS01MyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS0yNiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjMuNDc2NTYyIC0xNC45ODQzMjYpIHNjYWxlKDAuNykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMjAiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDEzNC41NzAzMTIgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTU2IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgyMzcuODQxNzk3IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy01MiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjg5Ljk0MTQwNiAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtNDkiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDM1MS4xMjMwNDcgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTU3IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgzODQuMzI4MTI1IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy01MCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNDIzLjUzNzEwOSAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtNDQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDUyMC45NDkyMTkgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTViIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg1ODIuMjI4NTE2IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1iIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg2NDEuNDA4MjAzIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy00ZiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNjgwLjQyMTg3NSAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtNTIiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDcwOC4yMDUwNzggMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTRhIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg3NjkuMzg2NzE5IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTUzIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg4NDkuMDk4OTU4IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoOTEyLjU3NTUyIC0xNC45ODQzMjYpIHNjYWxlKDAuNykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtZSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoOTc5LjMyODQ1IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTM0NSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTA4Mi41OTk5MzQgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTQ2IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxMTQ4LjUxNzkwMyAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtNDgiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDEyMDMuNDk4MzcyIDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy01MSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTI2NS4wMjE4MDkgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTU3IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxMzI4LjQwMDcxNSAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtYiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTM2Ny42MDk3IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1PYmxpcXVlLTViIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxNDA2LjYyMzM3MiAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS0yNiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTQ2NS44MDMwNTkgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDE1MzUuNjI3Mjc4IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1jIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxNTc0LjY0MDk1IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy1mIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxNjEzLjY1NDYyMiAwLjAxNTYyNSkiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="p_C=\operatorname{softmax}(\log p_0+\alpha\operatorname{cent}(xC)),"><span>(5)</span></div>




where <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjI0cHQiIGhlaWdodD0iOXB0IiB2aWV3Qm94PSIwIDAgMjQgOSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB2ZXJzaW9uPSIxLjEiPgogPG1ldGFkYXRhPgogIDxyZGY6UkRGIHhtbG5zOmRjPSJodHRwOi8vcHVybC5vcmcvZGMvZWxlbWVudHMvMS4xLyIgeG1sbnM6Y2M9Imh0dHA6Ly9jcmVhdGl2ZWNvbW1vbnMub3JnL25zIyIgeG1sbnM6cmRmPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5LzAyLzIyLXJkZi1zeW50YXgtbnMjIj4KICAgPGNjOldvcms+CiAgICA8ZGM6dHlwZSByZGY6cmVzb3VyY2U9Imh0dHA6Ly9wdXJsLm9yZy9kYy9kY21pdHlwZS9TdGlsbEltYWdlIi8+CiAgICA8ZGM6ZGF0ZT4yMDI2LTExLTMwVDE4OjE2OjA2LjE4NTY5NDwvZGM6ZGF0ZT4KICAgIDxkYzpmb3JtYXQ+aW1hZ2Uvc3ZnK3htbDwvZGM6Zm9ybWF0PgogICAgPGRjOmNyZWF0b3I+CiAgICAgPGNjOkFnZW50PgogICAgICA8ZGM6dGl0bGU+TWF0cGxvdGxpYiB2My4xMS4yLCBodHRwczovL21hdHBsb3RsaWIub3JnLzwvZGM6dGl0bGU+CiAgICAgPC9jYzpBZ2VudD4KICAgIDwvZGM6Y3JlYXRvcj4KICAgPC9jYzpXb3JrPgogIDwvcmRmOlJERj4KIDwvbWV0YWRhdGE+CiA8ZGVmcz4KICA8c3R5bGUgdHlwZT0idGV4dC9jc3MiPip7c3Ryb2tlLWxpbmVqb2luOiByb3VuZDsgc3Ryb2tlLWxpbmVjYXA6IGJ1dHR9PC9zdHlsZT4KIDwvZGVmcz4KIDxnIGlkPSJmaWd1cmVfMSI+CiAgPGcgaWQ9InBhdGNoXzEiPgogICA8cGF0aCBkPSJNIDAgOSAKTCAyNCA5IApMIDI0IDAgCkwgMCAwIAp6CiIgc3R5bGU9ImZpbGw6ICNmZmZmZmYiLz4KICA8L2c+CiAgPGcgaWQ9InRleHRfMSI+CiAgIDwhLS0gJFxvcGVyYXRvcm5hbWV7Y2VudH0kIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCA4KSBzY2FsZSgwLjEgLTAuMSkiPgogICAgPGRlZnM+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtNDYiIGQ9Ik0gMzEyMiAzMzY2IApMIDMxMjIgMjgyOCAKUSAyODc4IDI5NjMgMjYzMyAzMDMwIApRIDIzODggMzA5NyAyMTM4IDMwOTcgClEgMTU3OCAzMDk3IDEyNjggMjc0MiAKUSA5NTkgMjM4OCA5NTkgMTc0NyAKUSA5NTkgMTEwNiAxMjY4IDc1MSAKUSAxNTc4IDM5NyAyMTM4IDM5NyAKUSAyMzg4IDM5NyAyNjMzIDQ2NCAKUSAyODc4IDUzMSAzMTIyIDY2NiAKTCAzMTIyIDEzNCAKUSAyODgxIDIyIDI2MjMgLTM0IApRIDIzNjYgLTkxIDIwNzUgLTkxIApRIDEyODQgLTkxIDgxOCA0MDYgClEgMzUzIDkwMyAzNTMgMTc0NyAKUSAzNTMgMjYwMyA4MjMgMzA5MyAKUSAxMjk0IDM1ODQgMjExMyAzNTg0IApRIDIzNzggMzU4NCAyNjMxIDM1MjkgClEgMjg4NCAzNDc1IDMxMjIgMzM2NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtNDgiIGQ9Ik0gMzU5NyAxODk0IApMIDM1OTcgMTYxMyAKTCA5NTMgMTYxMyAKUSA5OTEgMTAxOSAxMzExIDcwOCAKUSAxNjMxIDM5NyAyMjAzIDM5NyAKUSAyNTM0IDM5NyAyODQ1IDQ3OCAKUSAzMTU2IDU1OSAzNDYzIDcyMiAKTCAzNDYzIDE3OCAKUSAzMTUzIDQ3IDI4MjggLTIyIApRIDI1MDMgLTkxIDIxNjkgLTkxIApRIDEzMzEgLTkxIDg0MiAzOTYgClEgMzUzIDg4NCAzNTMgMTcxNiAKUSAzNTMgMjU3NSA4MTcgMzA3OSAKUSAxMjgxIDM1ODQgMjA2OSAzNTg0IApRIDI3NzUgMzU4NCAzMTg2IDMxMjkgClEgMzU5NyAyNjc1IDM1OTcgMTg5NCAKegpNIDMwMjIgMjA2MyAKUSAzMDE2IDI1MzQgMjc1OCAyODE1IApRIDI1MDAgMzA5NyAyMDc1IDMwOTcgClEgMTU5NCAzMDk3IDEzMDUgMjgyNSAKUSAxMDE2IDI1NTMgOTcyIDIwNTkgCkwgMzAyMiAyMDYzIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy01MSIgZD0iTSAzNTEzIDIxMTMgCkwgMzUxMyAwIApMIDI5MzggMCAKTCAyOTM4IDIwOTQgClEgMjkzOCAyNTkxIDI3NDQgMjgzNyAKUSAyNTUwIDMwODQgMjE2MyAzMDg0IApRIDE2OTcgMzA4NCAxNDI4IDI3ODcgClEgMTE1OSAyNDkxIDExNTkgMTk3OCAKTCAxMTU5IDAgCkwgNTgxIDAgCkwgNTgxIDM1MDAgCkwgMTE1OSAzNTAwIApMIDExNTkgMjk1NiAKUSAxMzY2IDMyNzIgMTY0NSAzNDI4IApRIDE5MjUgMzU4NCAyMjkxIDM1ODQgClEgMjg5NCAzNTg0IDMyMDMgMzIxMSAKUSAzNTEzIDI4MzggMzUxMyAyMTEzIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy01NyIgZD0iTSAxMTcyIDQ0OTQgCkwgMTE3MiAzNTAwIApMIDIzNTYgMzUwMCAKTCAyMzU2IDMwNTMgCkwgMTE3MiAzMDUzIApMIDExNzIgMTE1MyAKUSAxMTcyIDcyNSAxMjg5IDYwMyAKUSAxNDA2IDQ4MSAxNzY2IDQ4MSAKTCAyMzU2IDQ4MSAKTCAyMzU2IDAgCkwgMTc2NiAwIApRIDExMDAgMCA4NDcgMjQ4IApRIDU5NCA0OTcgNTk0IDExNTMgCkwgNTk0IDMwNTMgCkwgMTcyIDMwNTMgCkwgMTcyIDM1MDAgCkwgNTk0IDM1MDAgCkwgNTk0IDQ0OTQgCkwgMTE3MiA0NDk0IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtNDYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC43ODEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtNDgiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDU0Ljk4MDQ2OSAwLjc4MTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy01MSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTE2LjUwMzkwNiAwLjc4MTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy01NyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTc5Ljg4MjgxMiAwLjc4MTI1KSIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="\operatorname{cent}"> subtracts the mean across four classes. Fitting clips baseline probabilities at <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjI0cHQiIGhlaWdodD0iMTFwdCIgdmlld0JveD0iMCAwIDI0IDExIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDYuMTkwNTM2PC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMSAKTCAyNCAxMSAKTCAyNCAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICQxMF57LTl9JCAtLT4KICAgPGcgc3R5bGU9ImZpbGw6ICMxZTI5MzUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMTApIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xNCIgZD0iTSA3OTQgNTMxIApMIDE4MjUgNTMxIApMIDE4MjUgNDA5MSAKTCA3MDMgMzg2NiAKTCA3MDMgNDQ0MSAKTCAxODE5IDQ2NjYgCkwgMjQ1MCA0NjY2IApMIDI0NTAgNTMxIApMIDM0ODEgNTMxIApMIDM0ODEgMCAKTCA3OTQgMCAKTCA3OTQgNTMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMyIgZD0iTSAyMDM0IDQyNTAgClEgMTU0NyA0MjUwIDEzMDEgMzc3MCAKUSAxMDU2IDMyOTEgMTA1NiAyMzI4IApRIDEwNTYgMTM2OSAxMzAxIDg4OSAKUSAxNTQ3IDQwOSAyMDM0IDQwOSAKUSAyNTI1IDQwOSAyNzcwIDg4OSAKUSAzMDE2IDEzNjkgMzAxNiAyMzI4IApRIDMwMTYgMzI5MSAyNzcwIDM3NzAgClEgMjUyNSA0MjUwIDIwMzQgNDI1MCAKegpNIDIwMzQgNDc1MCAKUSAyODE5IDQ3NTAgMzIzMyA0MTI5IApRIDM2NDcgMzUwOSAzNjQ3IDIzMjggClEgMzY0NyAxMTUwIDMyMzMgNTI5IApRIDI4MTkgLTkxIDIwMzQgLTkxIApRIDEyNTAgLTkxIDgzNiA1MjkgClEgNDIyIDExNTAgNDIyIDIzMjggClEgNDIyIDM1MDkgODM2IDQxMjkgClEgMTI1MCA0NzUwIDIwMzQgNDc1MCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtYzljIiBkPSJNIDY3OCAyMjcyIApMIDQ2ODQgMjI3MiAKTCA0Njg0IDE3NDEgCkwgNjc4IDE3NDEgCkwgNjc4IDIyNzIgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTFjIiBkPSJNIDcwMyA5NyAKTCA3MDMgNjcyIApRIDk0MSA1NTkgMTE4NCA1MDAgClEgMTQyOCA0NDEgMTY2MyA0NDEgClEgMjI4OCA0NDEgMjYxNyA4NjEgClEgMjk0NyAxMjgxIDI5OTQgMjEzOCAKUSAyODEzIDE4NjkgMjUzNCAxNzI1IApRIDIyNTYgMTU4MSAxOTE5IDE1ODEgClEgMTIxOSAxNTgxIDgxMSAyMDA0IApRIDQwMyAyNDI4IDQwMyAzMTYzIApRIDQwMyAzODgxIDgyOCA0MzE1IApRIDEyNTMgNDc1MCAxOTU5IDQ3NTAgClEgMjc2OSA0NzUwIDMxOTUgNDEyOSAKUSAzNjIyIDM1MDkgMzYyMiAyMzI4IApRIDM2MjIgMTIyNSAzMDk4IDU2NyAKUSAyNTc1IC05MSAxNjkxIC05MSAKUSAxNDUzIC05MSAxMjA5IC00NCAKUSA5NjYgMyA3MDMgOTcgCnoKTSAxOTU5IDIwNzUgClEgMjM4NCAyMDc1IDI2MzIgMjM2NSAKUSAyODgxIDI2NTYgMjg4MSAzMTYzIApRIDI4ODEgMzY2NiAyNjMyIDM5NTggClEgMjM4NCA0MjUwIDE5NTkgNDI1MCAKUSAxNTM0IDQyNTAgMTI4NiAzOTU4IApRIDEwMzggMzY2NiAxMDM4IDMxNjMgClEgMTAzOCAyNjU2IDEyODYgMjM2NSAKUSAxNTM0IDIwNzUgMTk1OSAyMDc1IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC43NDY4NzUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTEzIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg2My42MjMwNDcgMC43NDY4NzUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLWM5YyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTI4LjIwMzEyNSA0Mi4wNDY4NzUpIHNjYWxlKDAuNykiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMWMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDE4Ni44NTU0NjkgNDIuMDQ2ODc1KSBzY2FsZSgwLjcpIi8+CiAgIDwvZz4KICA8L2c+CiA8L2c+Cjwvc3ZnPgo=" alt="10^{-9}"> for finite log targets; inference preserves the original support. No learned normalization or intercept is added. The 8192-entry matrix is solved in FP64, stored in FP32 and applied numerically in FP64.

Calibration supplies 64 recall and 32 correction labels. Two fixed regularizers and two mixing coefficients produce four candidates. Selection chooses <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjQ3cHQiIGhlaWdodD0iOXB0IiB2aWV3Qm94PSIwIDAgNDcgOSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB2ZXJzaW9uPSIxLjEiPgogPG1ldGFkYXRhPgogIDxyZGY6UkRGIHhtbG5zOmRjPSJodHRwOi8vcHVybC5vcmcvZGMvZWxlbWVudHMvMS4xLyIgeG1sbnM6Y2M9Imh0dHA6Ly9jcmVhdGl2ZWNvbW1vbnMub3JnL25zIyIgeG1sbnM6cmRmPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5LzAyLzIyLXJkZi1zeW50YXgtbnMjIj4KICAgPGNjOldvcms+CiAgICA8ZGM6dHlwZSByZGY6cmVzb3VyY2U9Imh0dHA6Ly9wdXJsLm9yZy9kYy9kY21pdHlwZS9TdGlsbEltYWdlIi8+CiAgICA8ZGM6ZGF0ZT4yMDI2LTExLTMwVDE4OjE2OjA2LjE5NTY5ODwvZGM6ZGF0ZT4KICAgIDxkYzpmb3JtYXQ+aW1hZ2Uvc3ZnK3htbDwvZGM6Zm9ybWF0PgogICAgPGRjOmNyZWF0b3I+CiAgICAgPGNjOkFnZW50PgogICAgICA8ZGM6dGl0bGU+TWF0cGxvdGxpYiB2My4xMS4yLCBodHRwczovL21hdHBsb3RsaWIub3JnLzwvZGM6dGl0bGU+CiAgICAgPC9jYzpBZ2VudD4KICAgIDwvZGM6Y3JlYXRvcj4KICAgPC9jYzpXb3JrPgogIDwvcmRmOlJERj4KIDwvbWV0YWRhdGE+CiA8ZGVmcz4KICA8c3R5bGUgdHlwZT0idGV4dC9jc3MiPip7c3Ryb2tlLWxpbmVqb2luOiByb3VuZDsgc3Ryb2tlLWxpbmVjYXA6IGJ1dHR9PC9zdHlsZT4KIDwvZGVmcz4KIDxnIGlkPSJmaWd1cmVfMSI+CiAgPGcgaWQ9InBhdGNoXzEiPgogICA8cGF0aCBkPSJNIDAgOSAKTCA0NyA5IApMIDQ3IDAgCkwgMCAwIAp6CiIgc3R5bGU9ImZpbGw6ICNmZmZmZmYiLz4KICA8L2c+CiAgPGcgaWQ9InRleHRfMSI+CiAgIDwhLS0gJFxsYW1iZGE9MC4wMDEkIC0tPgogICA8ZyBzdHlsZT0iZmlsbDogIzFlMjkzNSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCA4KSBzY2FsZSgwLjEgLTAuMSkiPgogICAgPGRlZnM+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtT2JsaXF1ZS0zNGYiIGQ9Ik0gMjM1MCA0MzE2IApMIDMxMjUgMCAKTCAyNTE2IDAgCkwgMjAzOCAyNTg4IApMIDMyOCAwIApMIC0yODEgMCAKTCAxOTAzIDMzNTYgCkwgMTc5NCAzOTc1IApRIDE3MjUgNDM2OSAxMzkxIDQzNjkgCkwgMTA5MSA0MzY5IApMIDExODQgNDg2MyAKTCAxNTUwIDQ4NTYgClEgMjI1MyA0ODQ3IDIzNTAgNDMxNiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMjAiIGQ9Ik0gNjc4IDI5MDYgCkwgNDY4NCAyOTA2IApMIDQ2ODQgMjM4MSAKTCA2NzggMjM4MSAKTCA2NzggMjkwNiAKegpNIDY3OCAxNjMxIApMIDQ2ODQgMTYzMSAKTCA0Njg0IDExMDAgCkwgNjc4IDExMDAgCkwgNjc4IDE2MzEgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTEzIiBkPSJNIDIwMzQgNDI1MCAKUSAxNTQ3IDQyNTAgMTMwMSAzNzcwIApRIDEwNTYgMzI5MSAxMDU2IDIzMjggClEgMTA1NiAxMzY5IDEzMDEgODg5IApRIDE1NDcgNDA5IDIwMzQgNDA5IApRIDI1MjUgNDA5IDI3NzAgODg5IApRIDMwMTYgMTM2OSAzMDE2IDIzMjggClEgMzAxNiAzMjkxIDI3NzAgMzc3MCAKUSAyNTI1IDQyNTAgMjAzNCA0MjUwIAp6Ck0gMjAzNCA0NzUwIApRIDI4MTkgNDc1MCAzMjMzIDQxMjkgClEgMzY0NyAzNTA5IDM2NDcgMjMyOCAKUSAzNjQ3IDExNTAgMzIzMyA1MjkgClEgMjgxOSAtOTEgMjAzNCAtOTEgClEgMTI1MCAtOTEgODM2IDUyOSAKUSA0MjIgMTE1MCA0MjIgMjMyOCAKUSA0MjIgMzUwOSA4MzYgNDEyOSAKUSAxMjUwIDQ3NTAgMjAzNCA0NzUwIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMSIgZD0iTSA2ODQgNzk0IApMIDEzNDQgNzk0IApMIDEzNDQgMCAKTCA2ODQgMCAKTCA2ODQgNzk0IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xNCIgZD0iTSA3OTQgNTMxIApMIDE4MjUgNTMxIApMIDE4MjUgNDA5MSAKTCA3MDMgMzg2NiAKTCA3MDMgNDQ0MSAKTCAxODE5IDQ2NjYgCkwgMjQ1MCA0NjY2IApMIDI0NTAgNTMxIApMIDM0ODEgNTMxIApMIDM0ODEgMCAKTCA3OTQgMCAKTCA3OTQgNTMxIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS0zNGYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTIwIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg3OC42NjIxMDkgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTEzIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxODEuOTMzNTk0IDAuMDE1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjQ1LjU1NjY0MSAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDI3Ny4zNDM3NSAwLjAxNTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDM0MC45NjY3OTcgMC4wMTU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE0IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg0MDQuNTg5ODQ0IDAuMDE1NjI1KSIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="\lambda=0.001"> and <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjQycHQiIGhlaWdodD0iOXB0IiB2aWV3Qm94PSIwIDAgNDIgOSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB2ZXJzaW9uPSIxLjEiPgogPG1ldGFkYXRhPgogIDxyZGY6UkRGIHhtbG5zOmRjPSJodHRwOi8vcHVybC5vcmcvZGMvZWxlbWVudHMvMS4xLyIgeG1sbnM6Y2M9Imh0dHA6Ly9jcmVhdGl2ZWNvbW1vbnMub3JnL25zIyIgeG1sbnM6cmRmPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5LzAyLzIyLXJkZi1zeW50YXgtbnMjIj4KICAgPGNjOldvcms+CiAgICA8ZGM6dHlwZSByZGY6cmVzb3VyY2U9Imh0dHA6Ly9wdXJsLm9yZy9kYy9kY21pdHlwZS9TdGlsbEltYWdlIi8+CiAgICA8ZGM6ZGF0ZT4yMDI2LTExLTMwVDE4OjE2OjA2LjIwMDQ5OTwvZGM6ZGF0ZT4KICAgIDxkYzpmb3JtYXQ+aW1hZ2Uvc3ZnK3htbDwvZGM6Zm9ybWF0PgogICAgPGRjOmNyZWF0b3I+CiAgICAgPGNjOkFnZW50PgogICAgICA8ZGM6dGl0bGU+TWF0cGxvdGxpYiB2My4xMS4yLCBodHRwczovL21hdHBsb3RsaWIub3JnLzwvZGM6dGl0bGU+CiAgICAgPC9jYzpBZ2VudD4KICAgIDwvZGM6Y3JlYXRvcj4KICAgPC9jYzpXb3JrPgogIDwvcmRmOlJERj4KIDwvbWV0YWRhdGE+CiA8ZGVmcz4KICA8c3R5bGUgdHlwZT0idGV4dC9jc3MiPip7c3Ryb2tlLWxpbmVqb2luOiByb3VuZDsgc3Ryb2tlLWxpbmVjYXA6IGJ1dHR9PC9zdHlsZT4KIDwvZGVmcz4KIDxnIGlkPSJmaWd1cmVfMSI+CiAgPGcgaWQ9InBhdGNoXzEiPgogICA8cGF0aCBkPSJNIDAgOSAKTCA0MiA5IApMIDQyIDAgCkwgMCAwIAp6CiIgc3R5bGU9ImZpbGw6ICNmZmZmZmYiLz4KICA8L2c+CiAgPGcgaWQ9InRleHRfMSI+CiAgIDwhLS0gJFxhbHBoYT0wLjc1JCAtLT4KICAgPGcgc3R5bGU9ImZpbGw6ICMxZTI5MzUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgOCkgc2NhbGUoMC4xIC0wLjEpIj4KICAgIDxkZWZzPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLU9ibGlxdWUtMzQ1IiBkPSJNIDI2MTkgMTYyOCAKTCAyNjIyIDIzNTAgClEgMjYyNSAzMDg4IDIwNjkgMzA5MSAKUSAxNjUzIDMwOTQgMTM5NCAyNzQ3IApRIDEwNjkgMjMxOSA5NTkgMTc0NyAKUSA4MjUgMTA1OSA5OTQgNzMxIApRIDExNjkgMzk3IDE1NDcgMzk3IApRIDE5NjYgMzk3IDIzMTkgMTA2MyAKTCAyNjE5IDE2MjggCnoKTSAyMTY2IDM1NzggClEgMzE0MSAzNTk0IDMxMjggMjU4NCAKUSAzMTI4IDI1ODQgMzYxNiAzNTAwIApMIDQxMjggMzUwMCAKTCAzMTE5IDE2MDMgCkwgMzEwOSA5MTkgClEgMzEwOSA3NjYgMzE5NCA2MzggClEgMzI5MSA0ODggMzM5MSA0ODggCkwgMzY2OSA0ODggCkwgMzU3NSAwIApMIDMyMjggMCAKUSAyOTM0IDAgMjcyMiAyNjMgClEgMjYyMiAzOTQgMjYxOSA2NjkgClEgMjQxNiAzMzQgMjA2NiA1MCAKUSAxOTAwIC04MSAxNDUzIC03OCAKUSA3MjIgLTcyIDQ1NiAzOTcgClEgMTg0IDg4NCAzNTMgMTc0NyAKUSA1MzQgMjY3NSAxMDA5IDMwOTcgClEgMTU0NCAzNTY5IDIxNjYgMzU3OCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMjAiIGQ9Ik0gNjc4IDI5MDYgCkwgNDY4NCAyOTA2IApMIDQ2ODQgMjM4MSAKTCA2NzggMjM4MSAKTCA2NzggMjkwNiAKegpNIDY3OCAxNjMxIApMIDQ2ODQgMTYzMSAKTCA0Njg0IDExMDAgCkwgNjc4IDExMDAgCkwgNjc4IDE2MzEgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTEzIiBkPSJNIDIwMzQgNDI1MCAKUSAxNTQ3IDQyNTAgMTMwMSAzNzcwIApRIDEwNTYgMzI5MSAxMDU2IDIzMjggClEgMTA1NiAxMzY5IDEzMDEgODg5IApRIDE1NDcgNDA5IDIwMzQgNDA5IApRIDI1MjUgNDA5IDI3NzAgODg5IApRIDMwMTYgMTM2OSAzMDE2IDIzMjggClEgMzAxNiAzMjkxIDI3NzAgMzc3MCAKUSAyNTI1IDQyNTAgMjAzNCA0MjUwIAp6Ck0gMjAzNCA0NzUwIApRIDI4MTkgNDc1MCAzMjMzIDQxMjkgClEgMzY0NyAzNTA5IDM2NDcgMjMyOCAKUSAzNjQ3IDExNTAgMzIzMyA1MjkgClEgMjgxOSAtOTEgMjAzNCAtOTEgClEgMTI1MCAtOTEgODM2IDUyOSAKUSA0MjIgMTE1MCA0MjIgMjMyOCAKUSA0MjIgMzUwOSA4MzYgNDEyOSAKUSAxMjUwIDQ3NTAgMjAzNCA0NzUwIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMSIgZD0iTSA2ODQgNzk0IApMIDEzNDQgNzk0IApMIDEzNDQgMCAKTCA2ODQgMCAKTCA2ODQgNzk0IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xYSIgZD0iTSA1MjUgNDY2NiAKTCAzNTI1IDQ2NjYgCkwgMzUyNSA0Mzk3IApMIDE4MzEgMCAKTCAxMTcyIDAgCkwgMjc2NiA0MTM0IApMIDUyNSA0MTM0IApMIDUyNSA0NjY2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xOCIgZD0iTSA2OTEgNDY2NiAKTCAzMTY5IDQ2NjYgCkwgMzE2OSA0MTM0IApMIDEyNjkgNDEzNCAKTCAxMjY5IDI5OTEgClEgMTQwNiAzMDM4IDE1NDMgMzA2MSAKUSAxNjgxIDMwODQgMTgxOSAzMDg0IApRIDI2MDAgMzA4NCAzMDU2IDI2NTYgClEgMzUxMyAyMjI4IDM1MTMgMTQ5NyAKUSAzNTEzIDc0NCAzMDQ0IDMyNiAKUSAyNTc1IC05MSAxNzIyIC05MSAKUSAxNDI4IC05MSAxMTIzIC00MSAKUSA4MTkgOSA0OTQgMTA5IApMIDQ5NCA3NDQgClEgNzc1IDU5MSAxMDc1IDUxNiAKUSAxMzc1IDQ0MSAxNzA5IDQ0MSAKUSAyMjUwIDQ0MSAyNTY1IDcyNSAKUSAyODgxIDEwMDkgMjg4MSAxNDk3IApRIDI4ODEgMTk4NCAyNTY1IDIyNjggClEgMjI1MCAyNTUzIDE3MDkgMjU1MyAKUSAxNDU2IDI1NTMgMTIwNCAyNDk3IApRIDk1MyAyNDQxIDY5MSAyMzIyIApMIDY5MSA0NjY2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtT2JsaXF1ZS0zNDUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC43ODEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMjAiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDg1LjQwMDM5MSAwLjc4MTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTg4LjY3MTg3NSAwLjc4MTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjUyLjI5NDkyMiAwLjc4MTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xYSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjg0LjA4MjAzMSAwLjc4MTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xOCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMzQ3LjcwNTA3OCAwLjc4MTI1KSIvPgogICA8L2c+CiAgPC9nPgogPC9nPgo8L3N2Zz4K" alt="\alpha=0.75">. Controls use one norm-matched random matrix and one label-shuffled ridge fit with fixed seeds, plus an identity check. A uniform-target fit with no gold labels is a development-only mechanism diagnostic. No gradient updates occur, but the fitted matrix is supervised learning, not direct LLM authorship of every entry.



## Evaluation Method


The bounded campaign contains 60 charged trials: ten initial setup/diagnostic trials, 34 development trials including baselines and controls, and 16 admission/confirmation/diagnostic/export/audit trials. It ran locally on an Apple M1 Pro with 16 GiB RAM, within a six-hour ceiling. There was no paid compute provisioning; model-token and monetary telemetry are unknown. This manuscript rewrite adds no model inference.

The initial search covers twenty literal internal-window recipes. Primary selection requires at least one additional correct ARC answer on 96 selection cases and a companion recall guard; eligible candidates are ranked by the mean of ARC and recall accuracy, with loss tie-breaking. Secondary selection requires at least one additional correct recall answer on 128 cases and a correction guard, then ranks the task mean. Label-based development choices are not treated as final evidence.

After initial development, a prospective addendum introduces the output-row locus without changing the final tasks or maximum of two primary and one secondary capability claims. The answer-letter program fails the development ARC guard. The color program loses the secondary selection comparison to the fitted readout and is frozen as a descriptive final control, regardless of its eventual score. This expansion was adaptive development, not an initial hypothesis; final outcomes were not used to choose or tune candidates. The internal and output interventions are evaluated separately, not as an untested combined model.

Each primary conjunction requires ARC superiority over both native and the two-prompt ensemble, recall noninferiority within five percentage points, a conservative pair-loss guard, complete finite observations, retained input variation, and no more nominal layer work than the ensemble. The secondary conjunction requires recall superiority over native, random and shuffled-label readouts, plus correction noninferiority and its pair-loss guard. Saved normalized-readout variance and effective-rank ratios must each remain at least 0.1 of native; these are operational collapse checks, not semantic proofs.

The three registered conjunctions receive a nominal error allocation of <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjMycHQiIGhlaWdodD0iOXB0IiB2aWV3Qm94PSIwIDAgMzIgOSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB2ZXJzaW9uPSIxLjEiPgogPG1ldGFkYXRhPgogIDxyZGY6UkRGIHhtbG5zOmRjPSJodHRwOi8vcHVybC5vcmcvZGMvZWxlbWVudHMvMS4xLyIgeG1sbnM6Y2M9Imh0dHA6Ly9jcmVhdGl2ZWNvbW1vbnMub3JnL25zIyIgeG1sbnM6cmRmPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5LzAyLzIyLXJkZi1zeW50YXgtbnMjIj4KICAgPGNjOldvcms+CiAgICA8ZGM6dHlwZSByZGY6cmVzb3VyY2U9Imh0dHA6Ly9wdXJsLm9yZy9kYy9kY21pdHlwZS9TdGlsbEltYWdlIi8+CiAgICA8ZGM6ZGF0ZT4yMDI2LTExLTMwVDE4OjE2OjA2LjIxMDU5MTwvZGM6ZGF0ZT4KICAgIDxkYzpmb3JtYXQ+aW1hZ2Uvc3ZnK3htbDwvZGM6Zm9ybWF0PgogICAgPGRjOmNyZWF0b3I+CiAgICAgPGNjOkFnZW50PgogICAgICA8ZGM6dGl0bGU+TWF0cGxvdGxpYiB2My4xMS4yLCBodHRwczovL21hdHBsb3RsaWIub3JnLzwvZGM6dGl0bGU+CiAgICAgPC9jYzpBZ2VudD4KICAgIDwvZGM6Y3JlYXRvcj4KICAgPC9jYzpXb3JrPgogIDwvcmRmOlJERj4KIDwvbWV0YWRhdGE+CiA8ZGVmcz4KICA8c3R5bGUgdHlwZT0idGV4dC9jc3MiPip7c3Ryb2tlLWxpbmVqb2luOiByb3VuZDsgc3Ryb2tlLWxpbmVjYXA6IGJ1dHR9PC9zdHlsZT4KIDwvZGVmcz4KIDxnIGlkPSJmaWd1cmVfMSI+CiAgPGcgaWQ9InBhdGNoXzEiPgogICA8cGF0aCBkPSJNIDAgOSAKTCAzMiA5IApMIDMyIDAgCkwgMCAwIAp6CiIgc3R5bGU9ImZpbGw6ICNmZmZmZmYiLz4KICA8L2c+CiAgPGcgaWQ9InRleHRfMSI+CiAgIDwhLS0gJDAuMDUvMyQgLS0+CiAgIDxnIHN0eWxlPSJmaWxsOiAjMWUyOTM1IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDgpIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMyIgZD0iTSAyMDM0IDQyNTAgClEgMTU0NyA0MjUwIDEzMDEgMzc3MCAKUSAxMDU2IDMyOTEgMTA1NiAyMzI4IApRIDEwNTYgMTM2OSAxMzAxIDg4OSAKUSAxNTQ3IDQwOSAyMDM0IDQwOSAKUSAyNTI1IDQwOSAyNzcwIDg4OSAKUSAzMDE2IDEzNjkgMzAxNiAyMzI4IApRIDMwMTYgMzI5MSAyNzcwIDM3NzAgClEgMjUyNSA0MjUwIDIwMzQgNDI1MCAKegpNIDIwMzQgNDc1MCAKUSAyODE5IDQ3NTAgMzIzMyA0MTI5IApRIDM2NDcgMzUwOSAzNjQ3IDIzMjggClEgMzY0NyAxMTUwIDMyMzMgNTI5IApRIDI4MTkgLTkxIDIwMzQgLTkxIApRIDEyNTAgLTkxIDgzNiA1MjkgClEgNDIyIDExNTAgNDIyIDIzMjggClEgNDIyIDM1MDkgODM2IDQxMjkgClEgMTI1MCA0NzUwIDIwMzQgNDc1MCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMTEiIGQ9Ik0gNjg0IDc5NCAKTCAxMzQ0IDc5NCAKTCAxMzQ0IDAgCkwgNjg0IDAgCkwgNjg0IDc5NCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMTgiIGQ9Ik0gNjkxIDQ2NjYgCkwgMzE2OSA0NjY2IApMIDMxNjkgNDEzNCAKTCAxMjY5IDQxMzQgCkwgMTI2OSAyOTkxIApRIDE0MDYgMzAzOCAxNTQzIDMwNjEgClEgMTY4MSAzMDg0IDE4MTkgMzA4NCAKUSAyNjAwIDMwODQgMzA1NiAyNjU2IApRIDM1MTMgMjIyOCAzNTEzIDE0OTcgClEgMzUxMyA3NDQgMzA0NCAzMjYgClEgMjU3NSAtOTEgMTcyMiAtOTEgClEgMTQyOCAtOTEgMTEyMyAtNDEgClEgODE5IDkgNDk0IDEwOSAKTCA0OTQgNzQ0IApRIDc3NSA1OTEgMTA3NSA1MTYgClEgMTM3NSA0NDEgMTcwOSA0NDEgClEgMjI1MCA0NDEgMjU2NSA3MjUgClEgMjg4MSAxMDA5IDI4ODEgMTQ5NyAKUSAyODgxIDE5ODQgMjU2NSAyMjY4IApRIDIyNTAgMjU1MyAxNzA5IDI1NTMgClEgMTQ1NiAyNTUzIDEyMDQgMjQ5NyAKUSA5NTMgMjQ0MSA2OTEgMjMyMiAKTCA2OTEgNDY2NiAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMTIiIGQ9Ik0gMTYyNSA0NjY2IApMIDIxNTYgNDY2NiAKTCA1MzEgLTU5NCAKTCAwIC01OTQgCkwgMTYyNSA0NjY2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xNiIgZD0iTSAyNTk3IDI1MTYgClEgMzA1MCAyNDE5IDMzMDQgMjExMiAKUSAzNTU5IDE4MDYgMzU1OSAxMzU2IApRIDM1NTkgNjY2IDMwODQgMjg3IApRIDI2MDkgLTkxIDE3MzQgLTkxIApRIDE0NDEgLTkxIDExMzAgLTMzIApRIDgxOSAyNSA0ODggMTQxIApMIDQ4OCA3NTAgClEgNzUwIDU5NyAxMDYyIDUxOSAKUSAxMzc1IDQ0MSAxNzE2IDQ0MSAKUSAyMzA5IDQ0MSAyNjIwIDY3NSAKUSAyOTMxIDkwOSAyOTMxIDEzNTYgClEgMjkzMSAxNzY5IDI2NDIgMjAwMSAKUSAyMzUzIDIyMzQgMTgzOCAyMjM0IApMIDEyOTQgMjIzNCAKTCAxMjk0IDI3NTMgCkwgMTg2MyAyNzUzIApRIDIzMjggMjc1MyAyNTc1IDI5MzkgClEgMjgyMiAzMTI1IDI4MjIgMzQ3NSAKUSAyODIyIDM4MzQgMjU2NyA0MDI2IApRIDIzMTMgNDIxOSAxODM4IDQyMTkgClEgMTU3OCA0MjE5IDEyODEgNDE2MiAKUSA5ODQgNDEwNiA2MjggMzk4OCAKTCA2MjggNDU1MCAKUSA5ODggNDY1MCAxMzAyIDQ3MDAgClEgMTYxNiA0NzUwIDE4OTQgNDc1MCAKUSAyNjEzIDQ3NTAgMzAzMSA0NDIzIApRIDM0NTAgNDA5NyAzNDUwIDM1NDEgClEgMzQ1MCAzMTUzIDMyMjggMjg4NiAKUSAzMDA2IDI2MTkgMjU5NyAyNTE2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTMiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMC43ODEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTEiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDYzLjYyMzA0NyAwLjc4MTI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoOTUuNDEwMTU2IDAuNzgxMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE4IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxNTkuMDMzMjAzIDAuNzgxMjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTEyIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgyMjIuNjU2MjUgMC43ODEyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDI1Ni4zNDc2NTYgMC43ODEyNSkiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="0.05/3"> each. Mandatory components use paired percentile bootstrap bounds from 10,000 resamples and central 96.6667% intervals. ARC resamples questions; synthetic tasks resample complete pairs. The pair-loss guard uses a one-sided Clopper–Pearson construction [Clopper et al., 1934](#ref-clopper1934binomial), requiring an upper bound below 0.05 on the probability of a net-loss pair and conservatively ignoring offsetting gains. Its independent, exchangeable-pair model is qualified by balanced synthetic strata. Bootstrap coverage is approximate; this procedure is conditional evidence, not a universal finite-sample guarantee. Descriptive 95% intervals are reported separately and unused claim slots are not recycled.



## Experimental Analysis




### Does Repetition Improve the Original Model?






<div class="table-scroll" id="tab:outcomes"><table><thead><tr><th>Method</th><th>ARC / 913</th><th>Recall / 640</th><th>Corrections / 256</th></tr></thead><tbody><tr><td>Unchanged BF16</td><td>235 (25.74)</td><td>332 (51.88)</td><td>256 (100.00)</td></tr><tr><td>Two-prompt ensemble</td><td>234 (25.63)</td><td>339 (52.97)</td><td>256 (100.00)</td></tr><tr><td>Residual substeps</td><td>230 (25.19)</td><td>317 (49.53)</td><td>256 (100.00)</td></tr><tr><td>Scaled internal loop</td><td>212 (23.22)</td><td>315 (49.22)</td><td>256 (100.00)</td></tr><tr><td>Naive two-layer repeat</td><td>197 (21.58)</td><td>213 (33.28)</td><td>219 (85.55)</td></tr><tr><td>Naive four-layer repeat</td><td>211 (23.11)</td><td>225 (35.16)</td><td>193 (75.39)</td></tr><tr><td>Scaled window, one pass</td><td>202 (22.12)</td><td>174 (27.19)</td><td>188 (73.44)</td></tr><tr><td>Fitted readout</td><td>–</td><td>409 (63.91)</td><td>256 (100.00)</td></tr><tr><td>Random readout</td><td>–</td><td>336 (52.50)</td><td>256 (100.00)</td></tr><tr><td>Shuffled-label readout</td><td>–</td><td>332 (51.88)</td><td>253 (98.83)</td></tr><tr><td>Literal output rows</td><td>235 (25.74)</td><td>366 (57.19)</td><td>256 (100.00)</td></tr><tr><td>Original-source LSQ body (CPU)</td><td>224 (24.53)</td><td>298 (46.56)</td><td>239 (93.36)</td></tr></tbody></table><div class="caption"><strong>Table 2.</strong> <p>Final correct counts (accuracy in percent). The fitted and control sidecars support only four-color decisions, so ARC is not measured for them. Literal output rows are a diagnostic control, not an additional registered success. The CPU reference changes arithmetic/backend as well as quantization mode; it is contextual, not an isolated edit comparison.</p></div></div>





Neither selected internal intervention passes its registered conjunction. Residual refinement answers 230/913 ARC questions and 317/640 recall cases correctly, versus native 235/913 and 332/640. Physical scaling plus repetition answers 212 and 315 respectively. Both retain 256/256 correction answers, but neither establishes ARC superiority; the pair-loss guards also fail, and the physical arm fails its bootstrap recall-noninferiority component.

The matched controls change the interpretation. Naive two-layer repetition reaches only 213/640 recall answers; residual substeps repair 104 of that aggregate deficit, reaching 317. Naive four-layer repetition reaches 225; physical refinement reaches 315. A half-scaled single traversal reaches only 174, so repetition partly repairs the altered computation. None of these comparisons turns recovery from a damaged execution path into improvement over the original 332.

State diagnostics are consistent with milder dynamics, not a successful memory conversion. Mean final-step last-token cosine on recall is approximately 0.952 versus 0.939 for residual versus its naive control, and 0.938 versus 0.933 for the physical pair. Recorded relative changes decrease from 0.714 to 0.540 and from 0.581 to 0.537. Normalized-readout rank ratios remain higher than the matched naive variants. These summaries concern captured positions and across-case readouts, not a proven contraction of the full computation or preserved semantic content.



### Can the Same Hidden State Support Better Decisions?


The fitted readout answers 409/640 recall cases correctly, compared with native 332, random 336 and shuffled-label 332. Its registered conjunction passes. The native comparison is a 12.03 percentage-point gain with the predeclared component interval [8.12, 15.94]. All correction answers remain correct; zero net losses among 128 correction pairs give a one-sided loss upper bound of 3.1481%, below the 5% guard. A degenerate all-correct bootstrap difference is therefore not the sole preservation check.





<figure id="fig:effects"><svg xmlns:xlink="http://www.w3.org/1999/xlink" width="273.9525pt" height="187.51875pt" viewBox="0 0 273.9525 187.51875" xmlns="http://www.w3.org/2000/svg" version="1.1">
 <metadata>
  <rdf:RDF xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:cc="http://creativecommons.org/ns#" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
   <cc:Work>
    <dc:type rdf:resource="http://purl.org/dc/dcmitype/StillImage"/>
    <dc:date>2026-11-30T18:20:13.858445</dc:date>
    <dc:format>image/svg+xml</dc:format>
    <dc:creator>
     <cc:Agent>
      <dc:title>OPEN-1B manuscript asset generator</dc:title>
     </cc:Agent>
    </dc:creator>
   </cc:Work>
  </rdf:RDF>
 </metadata>
 <defs>
  <style type="text/css">*{stroke-linejoin: round; stroke-linecap: butt}</style>
 </defs>
 <g id="recall-effects-figure_1">
  <g id="recall-effects-patch_1">
   <path d="M 0 187.51875 
L 273.9525 187.51875 
L 273.9525 0 
L 0 0 
z
" style="fill: #ffffff"/>
  </g>
  <g id="recall-effects-axes_1">
   <g id="recall-effects-patch_2">
    <path d="M 103.05 153.318125 
L 233.75 153.318125 
L 233.75 7.2 
L 103.05 7.2 
z
" style="fill: #ffffff"/>
   </g>
   <g id="recall-effects-matplotlib.axis_1">
    <g id="recall-effects-xtick_1">
     <g id="recall-effects-line2d_1">
      <defs>
       <path id="recall-effects-m26983aad03" d="M 0 0 
L 0 3.5 
" style="stroke: #000000; stroke-width: 0.8"/>
      </defs>
      <g>
       <use xlink:href="#recall-effects-m26983aad03" x="113.506" y="153.318125" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="recall-effects-text_1">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: middle" x="113.506" y="166.39625" transform="rotate(-0 113.506 166.39625)">−5</text>
     </g>
    </g>
    <g id="recall-effects-xtick_2">
     <g id="recall-effects-line2d_2">
      <g>
       <use xlink:href="#recall-effects-m26983aad03" x="139.646" y="153.318125" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="recall-effects-text_2">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: middle" x="139.646" y="166.39625" transform="rotate(-0 139.646 166.39625)">0</text>
     </g>
    </g>
    <g id="recall-effects-xtick_3">
     <g id="recall-effects-line2d_3">
      <g>
       <use xlink:href="#recall-effects-m26983aad03" x="165.786" y="153.318125" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="recall-effects-text_3">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: middle" x="165.786" y="166.39625" transform="rotate(-0 165.786 166.39625)">5</text>
     </g>
    </g>
    <g id="recall-effects-xtick_4">
     <g id="recall-effects-line2d_4">
      <g>
       <use xlink:href="#recall-effects-m26983aad03" x="191.926" y="153.318125" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="recall-effects-text_4">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: middle" x="191.926" y="166.39625" transform="rotate(-0 191.926 166.39625)">10</text>
     </g>
    </g>
    <g id="recall-effects-xtick_5">
     <g id="recall-effects-line2d_5">
      <g>
       <use xlink:href="#recall-effects-m26983aad03" x="218.066" y="153.318125" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="recall-effects-text_5">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: middle" x="218.066" y="166.39625" transform="rotate(-0 218.066 166.39625)">15</text>
     </g>
    </g>
    <g id="recall-effects-text_6">
     <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: middle" x="168.4" y="178.396875" transform="rotate(-0 168.4 178.396875)">Recall difference from native (percentage points)</text>
    </g>
   </g>
   <g id="recall-effects-matplotlib.axis_2">
    <g id="recall-effects-ytick_1">
     <g id="recall-effects-line2d_6">
      <defs>
       <path id="recall-effects-mf492b422a6" d="M 0 0 
L -3.5 0 
" style="stroke: #000000; stroke-width: 0.8"/>
      </defs>
      <g>
       <use xlink:href="#recall-effects-mf492b422a6" x="103.05" y="13.841733" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="recall-effects-text_7">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: end" x="96.05" y="16.881108" transform="rotate(-0 96.05 16.881108)">Residual substeps</text>
     </g>
    </g>
    <g id="recall-effects-ytick_2">
     <g id="recall-effects-line2d_7">
      <g>
       <use xlink:href="#recall-effects-mf492b422a6" x="103.05" y="40.408665" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="recall-effects-text_8">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: end" x="96.05" y="43.44804" transform="rotate(-0 96.05 43.44804)">Scaled internal loop</text>
     </g>
    </g>
    <g id="recall-effects-ytick_3">
     <g id="recall-effects-line2d_8">
      <g>
       <use xlink:href="#recall-effects-mf492b422a6" x="103.05" y="66.975597" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="recall-effects-text_9">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: end" x="96.05" y="70.014972" transform="rotate(-0 96.05 70.014972)">Fitted readout</text>
     </g>
    </g>
    <g id="recall-effects-ytick_4">
     <g id="recall-effects-line2d_9">
      <g>
       <use xlink:href="#recall-effects-mf492b422a6" x="103.05" y="93.542528" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="recall-effects-text_10">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: end" x="96.05" y="96.581903" transform="rotate(-0 96.05 96.581903)">Random readout</text>
     </g>
    </g>
    <g id="recall-effects-ytick_5">
     <g id="recall-effects-line2d_10">
      <g>
       <use xlink:href="#recall-effects-mf492b422a6" x="103.05" y="120.10946" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="recall-effects-text_11">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: end" x="96.05" y="123.148835" transform="rotate(-0 96.05 123.148835)">Shuffled-label readout</text>
     </g>
    </g>
    <g id="recall-effects-ytick_6">
     <g id="recall-effects-line2d_11">
      <g>
       <use xlink:href="#recall-effects-mf492b422a6" x="103.05" y="146.676392" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="recall-effects-text_12">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: end" x="96.05" y="149.715767" transform="rotate(-0 96.05 149.715767)">Literal output rows</text>
     </g>
    </g>
   </g>
   <g id="recall-effects-LineCollection_1">
    <path d="M 118.40725 13.841733 
L 135.561625 13.841733 
" clip-path="url(#recall-effects-pdbe84518af)" style="fill: none; stroke: #52677b; stroke-width: 1.2"/>
   </g>
   <g id="recall-effects-line2d_12">
    <defs>
     <path id="recall-effects-m24a3b18ea8" d="M 0 3 
L 0 -3 
" style="stroke: #52677b"/>
    </defs>
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m24a3b18ea8" x="118.40725" y="13.841733" style="fill: #52677b; stroke: #52677b"/>
    </g>
   </g>
   <g id="recall-effects-line2d_13">
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m24a3b18ea8" x="135.561625" y="13.841733" style="fill: #52677b; stroke: #52677b"/>
    </g>
   </g>
   <g id="recall-effects-LineCollection_2">
    <path d="M 111.055375 40.408665 
L 140.462875 40.408665 
" clip-path="url(#recall-effects-pdbe84518af)" style="fill: none; stroke: #52677b; stroke-width: 1.2"/>
   </g>
   <g id="recall-effects-line2d_14">
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m24a3b18ea8" x="111.055375" y="40.408665" style="fill: #52677b; stroke: #52677b"/>
    </g>
   </g>
   <g id="recall-effects-line2d_15">
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m24a3b18ea8" x="140.462875" y="40.408665" style="fill: #52677b; stroke: #52677b"/>
    </g>
   </g>
   <g id="recall-effects-LineCollection_3">
    <path d="M 183.75725 66.975597 
L 221.3335 66.975597 
" clip-path="url(#recall-effects-pdbe84518af)" style="fill: none; stroke: #007c83; stroke-width: 1.2"/>
   </g>
   <g id="recall-effects-line2d_16">
    <defs>
     <path id="recall-effects-m99a5e763f4" d="M 0 3 
L 0 -3 
" style="stroke: #007c83"/>
    </defs>
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m99a5e763f4" x="183.75725" y="66.975597" style="fill: #007c83; stroke: #007c83"/>
    </g>
   </g>
   <g id="recall-effects-line2d_17">
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m99a5e763f4" x="221.3335" y="66.975597" style="fill: #007c83; stroke: #007c83"/>
    </g>
   </g>
   <g id="recall-effects-LineCollection_4">
    <path d="M 131.47725 93.542528 
L 153.532875 93.542528 
" clip-path="url(#recall-effects-pdbe84518af)" style="fill: none; stroke: #52677b; stroke-width: 1.2"/>
   </g>
   <g id="recall-effects-line2d_18">
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m24a3b18ea8" x="131.47725" y="93.542528" style="fill: #52677b; stroke: #52677b"/>
    </g>
   </g>
   <g id="recall-effects-line2d_19">
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m24a3b18ea8" x="153.532875" y="93.542528" style="fill: #52677b; stroke: #52677b"/>
    </g>
   </g>
   <g id="recall-effects-LineCollection_5">
    <path d="M 120.041 120.10946 
L 159.251 120.10946 
" clip-path="url(#recall-effects-pdbe84518af)" style="fill: none; stroke: #52677b; stroke-width: 1.2"/>
   </g>
   <g id="recall-effects-line2d_20">
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m24a3b18ea8" x="120.041" y="120.10946" style="fill: #52677b; stroke: #52677b"/>
    </g>
   </g>
   <g id="recall-effects-line2d_21">
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m24a3b18ea8" x="159.251" y="120.10946" style="fill: #52677b; stroke: #52677b"/>
    </g>
   </g>
   <g id="recall-effects-LineCollection_6">
    <path d="M 155.166625 146.676392 
L 179.672875 146.676392 
" clip-path="url(#recall-effects-pdbe84518af)" style="fill: none; stroke: #ad6327; stroke-width: 1.2"/>
   </g>
   <g id="recall-effects-line2d_22">
    <defs>
     <path id="recall-effects-m19d566bf33" d="M 0 3 
L 0 -3 
" style="stroke: #ad6327"/>
    </defs>
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m19d566bf33" x="155.166625" y="146.676392" style="fill: #ad6327; stroke: #ad6327"/>
    </g>
   </g>
   <g id="recall-effects-line2d_23">
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m19d566bf33" x="179.672875" y="146.676392" style="fill: #ad6327; stroke: #ad6327"/>
    </g>
   </g>
   <g id="recall-effects-line2d_24">
    <path d="M 139.646 153.318125 
L 139.646 7.2 
" clip-path="url(#recall-effects-pdbe84518af)" style="fill: none; stroke-dasharray: 2.96,1.28; stroke-dashoffset: 0; stroke: #666666; stroke-width: 0.8"/>
   </g>
   <g id="recall-effects-line2d_25">
    <defs>
     <path id="recall-effects-mc265d569cf" d="M 0 2 
C 0.530406 2 1.03916 1.789267 1.414214 1.414214 
C 1.789267 1.03916 2 0.530406 2 0 
C 2 -0.530406 1.789267 -1.03916 1.414214 -1.414214 
C 1.03916 -1.789267 0.530406 -2 0 -2 
C -0.530406 -2 -1.03916 -1.789267 -1.414214 -1.414214 
C -1.789267 -1.03916 -2 -0.530406 -2 0 
C -2 0.530406 -1.789267 1.03916 -1.414214 1.414214 
C -1.03916 1.789267 -0.530406 2 0 2 
z
" style="stroke: #52677b"/>
    </defs>
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-mc265d569cf" x="127.392875" y="13.841733" style="fill: #52677b; stroke: #52677b"/>
    </g>
   </g>
   <g id="recall-effects-line2d_26">
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-mc265d569cf" x="125.759125" y="40.408665" style="fill: #52677b; stroke: #52677b"/>
    </g>
   </g>
   <g id="recall-effects-line2d_27">
    <defs>
     <path id="recall-effects-m06a09d0cac" d="M 0 2 
C 0.530406 2 1.03916 1.789267 1.414214 1.414214 
C 1.789267 1.03916 2 0.530406 2 0 
C 2 -0.530406 1.789267 -1.03916 1.414214 -1.414214 
C 1.03916 -1.789267 0.530406 -2 0 -2 
C -0.530406 -2 -1.03916 -1.789267 -1.414214 -1.414214 
C -1.789267 -1.03916 -2 -0.530406 -2 0 
C -2 0.530406 -1.789267 1.03916 -1.414214 1.414214 
C -1.03916 1.789267 -0.530406 2 0 2 
z
" style="stroke: #007c83"/>
    </defs>
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m06a09d0cac" x="202.545375" y="66.975597" style="fill: #007c83; stroke: #007c83"/>
    </g>
   </g>
   <g id="recall-effects-line2d_28">
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-mc265d569cf" x="142.9135" y="93.542528" style="fill: #52677b; stroke: #52677b"/>
    </g>
   </g>
   <g id="recall-effects-line2d_29">
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-mc265d569cf" x="139.646" y="120.10946" style="fill: #52677b; stroke: #52677b"/>
    </g>
   </g>
   <g id="recall-effects-line2d_30">
    <defs>
     <path id="recall-effects-m3b5bce8e8d" d="M 0 2 
C 0.530406 2 1.03916 1.789267 1.414214 1.414214 
C 1.789267 1.03916 2 0.530406 2 0 
C 2 -0.530406 1.789267 -1.03916 1.414214 -1.414214 
C 1.03916 -1.789267 0.530406 -2 0 -2 
C -0.530406 -2 -1.03916 -1.789267 -1.414214 -1.414214 
C -1.789267 -1.03916 -2 -0.530406 -2 0 
C -2 0.530406 -1.789267 1.03916 -1.414214 1.414214 
C -1.03916 1.789267 -0.530406 2 0 2 
z
" style="stroke: #ad6327"/>
    </defs>
    <g clip-path="url(#recall-effects-pdbe84518af)">
     <use xlink:href="#recall-effects-m3b5bce8e8d" x="167.41975" y="146.676392" style="fill: #ad6327; stroke: #ad6327"/>
    </g>
   </g>
   <g id="recall-effects-patch_3">
    <path d="M 103.05 153.318125 
L 103.05 7.2 
" style="fill: none; stroke: #000000; stroke-width: 0.8; stroke-linejoin: miter; stroke-linecap: square"/>
   </g>
   <g id="recall-effects-patch_4">
    <path d="M 103.05 153.318125 
L 233.75 153.318125 
" style="fill: none; stroke: #000000; stroke-width: 0.8; stroke-linejoin: miter; stroke-linecap: square"/>
   </g>
  </g>
 </g>
 <defs>
  <clipPath id="recall-effects-pdbe84518af">
   <rect x="103.05" y="7.2" width="130.7" height="146.118125"/>
  </clipPath>
 </defs>
</svg>
<figcaption><strong>Figure 2.</strong> <p>Recall contrasts against the unchanged BF16 model on 640 cases, with paired descriptive 95% intervals. The fitted readout is the sole registered success; its formal component intervals use 96.6667% and additional mandatory controls. The literal-row contrast is descriptive even though its interval is positive.</p></figcaption></figure>





Figure [2](#fig:effects) separates the output gain from the internal interventions. The fitted head uses exactly the native features, so it cannot demonstrate better storage in the transformer body. It shows that the original features and output masses support a better task-specific decoder after a small supervised fit.

Aggregate gain also does not mean per-item preservation. The fitted readout retains 293 of the 332 previously correct recall answers, forgets 39 and repairs 116 errors. Corrections satisfy the preservation criterion; recall has a different, superiority-based criterion. Reporting only the net 77 additional correct recall cases would conceal that tradeoff.



### What Does the Literal Weight Program Achieve?


The actual existing-row program answers 366/640 recall cases correctly, versus 332 native: a descriptive 5.31 percentage-point difference with 95% interval [2.97, 7.66]. ARC remains 235/913 and corrections remain 256/256. The result does not acquire an extra registered capability claim after evaluation. It demonstrates a useful diagnostic output change in this fixed setting, not a general weight-programming solution.

The final program is applied to the model before the vocabulary rows are extracted for scoring. Its hidden readouts are bit-identical to native across all final tasks, while an independent FP64 probability reconstruction differs from the recorded FP32 route by less than <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjUycHQiIGhlaWdodD0iMTFwdCIgdmlld0JveD0iMCAwIDUyIDExIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZlcnNpb249IjEuMSI+CiA8bWV0YWRhdGE+CiAgPHJkZjpSREYgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiB4bWxuczpjYz0iaHR0cDovL2NyZWF0aXZlY29tbW9ucy5vcmcvbnMjIiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICA8Y2M6V29yaz4KICAgIDxkYzp0eXBlIHJkZjpyZXNvdXJjZT0iaHR0cDovL3B1cmwub3JnL2RjL2RjbWl0eXBlL1N0aWxsSW1hZ2UiLz4KICAgIDxkYzpkYXRlPjIwMjYtMTEtMzBUMTg6MTY6MDYuMjQ4MTU4PC9kYzpkYXRlPgogICAgPGRjOmZvcm1hdD5pbWFnZS9zdmcreG1sPC9kYzpmb3JtYXQ+CiAgICA8ZGM6Y3JlYXRvcj4KICAgICA8Y2M6QWdlbnQ+CiAgICAgIDxkYzp0aXRsZT5NYXRwbG90bGliIHYzLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvPC9kYzp0aXRsZT4KICAgICA8L2NjOkFnZW50PgogICAgPC9kYzpjcmVhdG9yPgogICA8L2NjOldvcms+CiAgPC9yZGY6UkRGPgogPC9tZXRhZGF0YT4KIDxkZWZzPgogIDxzdHlsZSB0eXBlPSJ0ZXh0L2NzcyI+KntzdHJva2UtbGluZWpvaW46IHJvdW5kOyBzdHJva2UtbGluZWNhcDogYnV0dH08L3N0eWxlPgogPC9kZWZzPgogPGcgaWQ9ImZpZ3VyZV8xIj4KICA8ZyBpZD0icGF0Y2hfMSI+CiAgIDxwYXRoIGQ9Ik0gMCAxMSAKTCA1MiAxMSAKTCA1MiAwIApMIDAgMCAKegoiIHN0eWxlPSJmaWxsOiAjZmZmZmZmIi8+CiAgPC9nPgogIDxnIGlkPSJ0ZXh0XzEiPgogICA8IS0tICQ4LjFcdGltZXMxMF57LTd9JCAtLT4KICAgPGcgc3R5bGU9ImZpbGw6ICMxZTI5MzUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgMTApIHNjYWxlKDAuMSAtMC4xKSI+CiAgICA8ZGVmcz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xYiIgZD0iTSAyMDM0IDIyMTYgClEgMTU4NCAyMjE2IDEzMjYgMTk3NSAKUSAxMDY5IDE3MzQgMTA2OSAxMzEzIApRIDEwNjkgODkxIDEzMjYgNjUwIApRIDE1ODQgNDA5IDIwMzQgNDA5IApRIDI0ODQgNDA5IDI3NDMgNjUxIApRIDMwMDMgODk0IDMwMDMgMTMxMyAKUSAzMDAzIDE3MzQgMjc0NSAxOTc1IApRIDI0ODggMjIxNiAyMDM0IDIyMTYgCnoKTSAxNDAzIDI0ODQgClEgOTk3IDI1ODQgNzcwIDI4NjIgClEgNTQ0IDMxNDEgNTQ0IDM1NDEgClEgNTQ0IDQxMDAgOTQyIDQ0MjUgClEgMTM0MSA0NzUwIDIwMzQgNDc1MCAKUSAyNzMxIDQ3NTAgMzEyOCA0NDI1IApRIDM1MjUgNDEwMCAzNTI1IDM1NDEgClEgMzUyNSAzMTQxIDMyOTggMjg2MiAKUSAzMDcyIDI1ODQgMjY2OSAyNDg0IApRIDMxMjUgMjM3OCAzMzc5IDIwNjggClEgMzYzNCAxNzU5IDM2MzQgMTMxMyAKUSAzNjM0IDYzNCAzMjIwIDI3MSAKUSAyODA2IC05MSAyMDM0IC05MSAKUSAxMjYzIC05MSA4NDggMjcxIApRIDQzNCA2MzQgNDM0IDEzMTMgClEgNDM0IDE3NTkgNjkwIDIwNjggClEgOTQ3IDIzNzggMTQwMyAyNDg0IAp6Ck0gMTE3MiAzNDgxIApRIDExNzIgMzExOSAxMzk4IDI5MTYgClEgMTYyNSAyNzEzIDIwMzQgMjcxMyAKUSAyNDQxIDI3MTMgMjY3MCAyOTE2IApRIDI5MDAgMzExOSAyOTAwIDM0ODEgClEgMjkwMCAzODQ0IDI2NzAgNDA0NyAKUSAyNDQxIDQyNTAgMjAzNCA0MjUwIApRIDE2MjUgNDI1MCAxMzk4IDQwNDcgClEgMTE3MiAzODQ0IDExNzIgMzQ4MSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMTEiIGQ9Ik0gNjg0IDc5NCAKTCAxMzQ0IDc5NCAKTCAxMzQ0IDAgCkwgNjg0IDAgCkwgNjg0IDc5NCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtMTQiIGQ9Ik0gNzk0IDUzMSAKTCAxODI1IDUzMSAKTCAxODI1IDQwOTEgCkwgNzAzIDM4NjYgCkwgNzAzIDQ0NDEgCkwgMTgxOSA0NjY2IApMIDI0NTAgNDY2NiAKTCAyNDUwIDUzMSAKTCAzNDgxIDUzMSAKTCAzNDgxIDAgCkwgNzk0IDAgCkwgNzk0IDUzMSAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtOTkiIGQ9Ik0gNDQ4OCAzNDM4IApMIDMwNTkgMjAwMyAKTCA0NDg4IDU3NSAKTCA0MTE2IDE5NyAKTCAyNjgxIDE2MzEgCkwgMTI0NyAxOTcgCkwgODc4IDU3NSAKTCAyMzAzIDIwMDMgCkwgODc4IDM0MzggCkwgMTI0NyAzODE2IApMIDI2ODEgMjM4MSAKTCA0MTE2IDM4MTYgCkwgNDQ4OCAzNDM4IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xMyIgZD0iTSAyMDM0IDQyNTAgClEgMTU0NyA0MjUwIDEzMDEgMzc3MCAKUSAxMDU2IDMyOTEgMTA1NiAyMzI4IApRIDEwNTYgMTM2OSAxMzAxIDg4OSAKUSAxNTQ3IDQwOSAyMDM0IDQwOSAKUSAyNTI1IDQwOSAyNzcwIDg4OSAKUSAzMDE2IDEzNjkgMzAxNiAyMzI4IApRIDMwMTYgMzI5MSAyNzcwIDM3NzAgClEgMjUyNSA0MjUwIDIwMzQgNDI1MCAKegpNIDIwMzQgNDc1MCAKUSAyODE5IDQ3NTAgMzIzMyA0MTI5IApRIDM2NDcgMzUwOSAzNjQ3IDIzMjggClEgMzY0NyAxMTUwIDMyMzMgNTI5IApRIDI4MTkgLTkxIDIwMzQgLTkxIApRIDEyNTAgLTkxIDgzNiA1MjkgClEgNDIyIDExNTAgNDIyIDIzMjggClEgNDIyIDM1MDkgODM2IDQxMjkgClEgMTI1MCA0NzUwIDIwMzQgNDc1MCAKegoiIHRyYW5zZm9ybT0ic2NhbGUoMC4wMTU2MjUpIi8+CiAgICAgPHBhdGggaWQ9IkRlamFWdVNhbnMtYzljIiBkPSJNIDY3OCAyMjcyIApMIDQ2ODQgMjI3MiAKTCA0Njg0IDE3NDEgCkwgNjc4IDE3NDEgCkwgNjc4IDIyNzIgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLTFhIiBkPSJNIDUyNSA0NjY2IApMIDM1MjUgNDY2NiAKTCAzNTI1IDQzOTcgCkwgMTgzMSAwIApMIDExNzIgMCAKTCAyNzY2IDQxMzQgCkwgNTI1IDQxMzQgCkwgNTI1IDQ2NjYgCnoKIiB0cmFuc2Zvcm09InNjYWxlKDAuMDE1NjI1KSIvPgogICAgPC9kZWZzPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xYiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCAwLjY2NTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTEiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDYzLjYyMzA0NyAwLjY2NTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtMTQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDk1LjQxMDE1NiAwLjY2NTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtOTkiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDE3OC41MTU2MjUgMC42NjU2MjUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE0IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgyODEuNzg3MTA5IDAuNjY1NjI1KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xMyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMzQ1LjQxMDE1NiAwLjY2NTYyNSkiLz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtYzljIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg0MDkuOTkwMjM0IDQxLjk2NTYyNSkgc2NhbGUoMC43KSIvPgogICAgPHVzZSB4bGluazpocmVmPSIjRGVqYVZ1U2Fucy0xYSIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNDY4LjY0MjU3OCA0MS45NjU2MjUpIHNjYWxlKDAuNykiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="8.1\times10^{-7}"> with no near-tie ambiguities. The observed gain therefore belongs to the output edit, not a newly improved latent representation or a substitute symbolic answer parser.

Development diagnostics support a bias-like explanation. On 128 selection recall cases, the same literal coefficients as a direct logit bias score 81, compared with 77 after actual BF16 row editing and 65 native. The row program's actual-versus-intended shift RMSE is about 0.049 on those features; rounding can attenuate small edits. A uniform-target fitted correction reaches 72/128 without gold labels in fitting. These are development-only observations, not additional held-out wins or evidence that authored coefficients are superior to ordinary calibration.



### Which Decisions Improve, and Which Regress?






<figure id="fig:classes"><svg xmlns:xlink="http://www.w3.org/1999/xlink" width="241.66875pt" height="187.51875pt" viewBox="0 0 241.66875 187.51875" xmlns="http://www.w3.org/2000/svg" version="1.1">
 <metadata>
  <rdf:RDF xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:cc="http://creativecommons.org/ns#" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
   <cc:Work>
    <dc:type rdf:resource="http://purl.org/dc/dcmitype/StillImage"/>
    <dc:date>2026-11-30T18:20:13.977342</dc:date>
    <dc:format>image/svg+xml</dc:format>
    <dc:creator>
     <cc:Agent>
      <dc:title>OPEN-1B manuscript asset generator</dc:title>
     </cc:Agent>
    </dc:creator>
   </cc:Work>
  </rdf:RDF>
 </metadata>
 <defs>
  <style type="text/css">*{stroke-linejoin: round; stroke-linecap: butt}</style>
 </defs>
 <g id="class-shifts-figure_1">
  <g id="class-shifts-patch_1">
   <path d="M 0 187.51875 
L 241.66875 187.51875 
L 241.66875 0 
L 0 0 
z
" style="fill: #ffffff"/>
  </g>
  <g id="class-shifts-axes_1">
   <g id="class-shifts-patch_2">
    <path d="M 41.470625 154.115 
L 234.46875 154.115 
L 234.46875 7.2 
L 41.470625 7.2 
z
" style="fill: #ffffff"/>
   </g>
   <g id="class-shifts-patch_3">
    <path d="M 50.243267 154.115 
L 61.120397 154.115 
L 61.120397 125.308137 
L 50.243267 125.308137 
z
" clip-path="url(#class-shifts-p3116d4475f)" style="fill: #52677b"/>
   </g>
   <g id="class-shifts-patch_4">
    <path d="M 97.535138 154.115 
L 108.412268 154.115 
L 108.412268 61.905113 
L 97.535138 61.905113 
z
" clip-path="url(#class-shifts-p3116d4475f)" style="fill: #52677b"/>
   </g>
   <g id="class-shifts-patch_5">
    <path d="M 144.827009 154.115 
L 155.704139 154.115 
L 155.704139 27.273971 
L 144.827009 27.273971 
z
" clip-path="url(#class-shifts-p3116d4475f)" style="fill: #52677b"/>
   </g>
   <g id="class-shifts-patch_6">
    <path d="M 192.11888 154.115 
L 202.99601 154.115 
L 202.99601 109.295074 
L 192.11888 109.295074 
z
" clip-path="url(#class-shifts-p3116d4475f)" style="fill: #52677b"/>
   </g>
   <g id="class-shifts-patch_7">
    <path d="M 61.593316 154.115 
L 72.470446 154.115 
L 72.470446 94.100703 
L 61.593316 94.100703 
z
" clip-path="url(#class-shifts-p3116d4475f)" style="fill: #007c83"/>
   </g>
   <g id="class-shifts-patch_8">
    <path d="M 108.885187 154.115 
L 119.762317 154.115 
L 119.762317 66.469959 
L 108.885187 66.469959 
z
" clip-path="url(#class-shifts-p3116d4475f)" style="fill: #007c83"/>
   </g>
   <g id="class-shifts-patch_9">
    <path d="M 156.177058 154.115 
L 167.054188 154.115 
L 167.054188 48.414143 
L 156.177058 48.414143 
z
" clip-path="url(#class-shifts-p3116d4475f)" style="fill: #007c83"/>
   </g>
   <g id="class-shifts-patch_10">
    <path d="M 203.468929 154.115 
L 214.346059 154.115 
L 214.346059 57.398317 
L 203.468929 57.398317 
z
" clip-path="url(#class-shifts-p3116d4475f)" style="fill: #007c83"/>
   </g>
   <g id="class-shifts-patch_11">
    <path d="M 72.943365 154.115 
L 83.820495 154.115 
L 83.820495 120.506993 
L 72.943365 120.506993 
z
" clip-path="url(#class-shifts-p3116d4475f)" style="fill: #ad6327"/>
   </g>
   <g id="class-shifts-patch_12">
    <path d="M 120.235236 154.115 
L 131.112366 154.115 
L 131.112366 71.034805 
L 120.235236 71.034805 
z
" clip-path="url(#class-shifts-p3116d4475f)" style="fill: #ad6327"/>
   </g>
   <g id="class-shifts-patch_13">
    <path d="M 167.527107 154.115 
L 178.404237 154.115 
L 178.404237 30.950523 
L 167.527107 30.950523 
z
" clip-path="url(#class-shifts-p3116d4475f)" style="fill: #ad6327"/>
   </g>
   <g id="class-shifts-patch_14">
    <path d="M 214.818978 154.115 
L 225.696108 154.115 
L 225.696108 76.269865 
L 214.818978 76.269865 
z
" clip-path="url(#class-shifts-p3116d4475f)" style="fill: #ad6327"/>
   </g>
   <g id="class-shifts-matplotlib.axis_1">
    <g id="class-shifts-xtick_1">
     <g id="class-shifts-line2d_1">
      <defs>
       <path id="class-shifts-med9a3820e7" d="M 0 0 
L 0 3.5 
" style="stroke: #000000; stroke-width: 0.8"/>
      </defs>
      <g>
       <use xlink:href="#class-shifts-med9a3820e7" x="67.031881" y="154.115" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="class-shifts-text_1">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(59.431256 167.994531)">Red</text>
      <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(53.510006 177.596094)">n=170</text>
     </g>
    </g>
    <g id="class-shifts-xtick_2">
     <g id="class-shifts-line2d_2">
      <g>
       <use xlink:href="#class-shifts-med9a3820e7" x="114.323752" y="154.115" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="class-shifts-text_2">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(105.471877 167.994531)">Blue</text>
      <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(100.801877 177.596094)">n=149</text>
     </g>
    </g>
    <g id="class-shifts-xtick_3">
     <g id="class-shifts-line2d_3">
      <g>
       <use xlink:href="#class-shifts-med9a3820e7" x="161.615623" y="154.115" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="class-shifts-text_3">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(149.502498 167.993906)">Green</text>
      <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(148.093748 177.595469)">n=148</text>
     </g>
    </g>
    <g id="class-shifts-xtick_4">
     <g id="class-shifts-line2d_4">
      <g>
       <use xlink:href="#class-shifts-med9a3820e7" x="208.907494" y="154.115" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="class-shifts-text_4">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(196.593119 167.994531)">Yellow</text>
      <text style="font-size: 8px; font-family: 'DejaVu Sans'" transform="translate(195.385619 177.596094)">n=173</text>
     </g>
    </g>
   </g>
   <g id="class-shifts-matplotlib.axis_2">
    <g id="class-shifts-ytick_1">
     <g id="class-shifts-line2d_5">
      <defs>
       <path id="class-shifts-m4d1b2bbf44" d="M 0 0 
L -3.5 0 
" style="stroke: #000000; stroke-width: 0.8"/>
      </defs>
      <g>
       <use xlink:href="#class-shifts-m4d1b2bbf44" x="41.470625" y="154.115" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="class-shifts-text_5">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: end" x="34.470625" y="157.154063" transform="rotate(-0 34.470625 157.154063)">0</text>
     </g>
    </g>
    <g id="class-shifts-ytick_2">
     <g id="class-shifts-line2d_6">
      <g>
       <use xlink:href="#class-shifts-m4d1b2bbf44" x="41.470625" y="126.908519" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="class-shifts-text_6">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: end" x="34.470625" y="129.947581" transform="rotate(-0 34.470625 129.947581)">20</text>
     </g>
    </g>
    <g id="class-shifts-ytick_3">
     <g id="class-shifts-line2d_7">
      <g>
       <use xlink:href="#class-shifts-m4d1b2bbf44" x="41.470625" y="99.702037" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="class-shifts-text_7">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: end" x="34.470625" y="102.7411" transform="rotate(-0 34.470625 102.7411)">40</text>
     </g>
    </g>
    <g id="class-shifts-ytick_4">
     <g id="class-shifts-line2d_8">
      <g>
       <use xlink:href="#class-shifts-m4d1b2bbf44" x="41.470625" y="72.495556" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="class-shifts-text_8">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: end" x="34.470625" y="75.534618" transform="rotate(-0 34.470625 75.534618)">60</text>
     </g>
    </g>
    <g id="class-shifts-ytick_5">
     <g id="class-shifts-line2d_9">
      <g>
       <use xlink:href="#class-shifts-m4d1b2bbf44" x="41.470625" y="45.289074" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="class-shifts-text_9">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: end" x="34.470625" y="48.328137" transform="rotate(-0 34.470625 48.328137)">80</text>
     </g>
    </g>
    <g id="class-shifts-ytick_6">
     <g id="class-shifts-line2d_10">
      <g>
       <use xlink:href="#class-shifts-m4d1b2bbf44" x="41.470625" y="18.082593" style="stroke: #000000; stroke-width: 0.8"/>
      </g>
     </g>
     <g id="class-shifts-text_10">
      <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: end" x="34.470625" y="21.121655" transform="rotate(-0 34.470625 21.121655)">100</text>
     </g>
    </g>
    <g id="class-shifts-text_11">
     <text style="font-size: 8px; font-family: 'DejaVu Sans'; text-anchor: middle" x="13.27875" y="80.6575" transform="rotate(-90 13.27875 80.6575)">Recall accuracy (%)</text>
    </g>
   </g>
   <g id="class-shifts-patch_15">
    <path d="M 41.470625 154.115 
L 41.470625 7.2 
" style="fill: none; stroke: #000000; stroke-width: 0.8; stroke-linejoin: miter; stroke-linecap: square"/>
   </g>
   <g id="class-shifts-patch_16">
    <path d="M 41.470625 154.115 
L 234.46875 154.115 
" style="fill: none; stroke: #000000; stroke-width: 0.8; stroke-linejoin: miter; stroke-linecap: square"/>
   </g>
   <g id="class-shifts-legend_1">
    <g id="class-shifts-patch_17">
     <path d="M 62.382266 18.818906 
L 76.382266 18.818906 
L 76.382266 13.918906 
L 62.382266 13.918906 
z
" style="fill: #52677b"/>
    </g>
    <g id="class-shifts-text_12">
     <text style="font-size: 7px; font-family: 'DejaVu Sans'; text-anchor: start" x="81.982266" y="18.818906" transform="rotate(-0 81.982266 18.818906)">Native</text>
    </g>
    <g id="class-shifts-patch_18">
     <path d="M 118.648047 18.818906 
L 132.648047 18.818906 
L 132.648047 13.918906 
L 118.648047 13.918906 
z
" style="fill: #007c83"/>
    </g>
    <g id="class-shifts-text_13">
     <text style="font-size: 7px; font-family: 'DejaVu Sans'; text-anchor: start" x="138.248047" y="18.818906" transform="rotate(-0 138.248047 18.818906)">Fitted</text>
    </g>
    <g id="class-shifts-patch_19">
     <path d="M 171.948672 18.818906 
L 185.948672 18.818906 
L 185.948672 13.918906 
L 171.948672 13.918906 
z
" style="fill: #ad6327"/>
    </g>
    <g id="class-shifts-text_14">
     <text style="font-size: 7px; font-family: 'DejaVu Sans'; text-anchor: start" x="191.548672" y="18.818906" transform="rotate(-0 191.548672 18.818906)">Literal</text>
    </g>
   </g>
  </g>
 </g>
 <defs>
  <clipPath id="class-shifts-p3116d4475f">
   <rect x="41.470625" y="7.2" width="192.998125" height="146.915"/>
  </clipPath>
 </defs>
</svg>
<figcaption><strong>Figure 3.</strong> <p>Descriptive recall accuracy by true color for the unchanged model, fitted readout and literal rows. Improvements concentrate on red and yellow, while blue and green regress. The body is unchanged for both output interventions; this redistribution is compatible with output-prior rebalancing, not a whole-model memory improvement.</p></figcaption></figure>





Figure [3](#fig:classes) exposes a material limitation of the aggregate result. The original model predicts blue or green on 542 of 640 recall cases, despite only 297 true blue/green answers. The fitted readout increases red correct answers from 36 to 75 and yellow from 57 to 123, while blue falls from 101 to 96 and green from 138 to 115. The literal program is more conservative: it repairs 52 native errors and forgets 18, yielding a smaller net gain. Neither preserves every existing correct decision.

This pattern is consistent with class-prior rebalancing. It does not isolate every learned feature used by the fitted head, whose latent coordinates remain opaque. The structured row formula is traceable at the level of four named class coefficients, a calibration-mean direction and rounding behavior. That local traceability is narrower than neuron-level or whole-transformer interpretability.



### Are Responses Selective to the Right Facts?






<div class="table-scroll" id="tab:behavior"><table><thead><tr><th>Method</th><th>Recall switch</th><th>Recall invariant</th><th>Stale update invariant</th></tr></thead><tbody><tr><td>Unchanged BF16</td><td>6</td><td>12</td><td>15</td></tr><tr><td>Fitted readout</td><td>12</td><td>10</td><td>16</td></tr><tr><td>Literal output rows</td><td>9</td><td>11</td><td>16</td></tr></tbody></table><div class="caption"><strong>Table 3.</strong> <p>Fixed behavioral diagnostics: each cell has denominator 16. Switch requires both the original and relevant-fact variant to be correct; invariance alone can include consistent mistakes. Current-fact changes and other/stale-fact changes are different interventions. These correlated, small-sample rates are descriptive.</p></div></div>





A fixed diagnostic takes the first 16 final recall and 16 correction cases, creates a current-fact color change and a nuisance change, and runs each of five frozen conditions on all three variants. This gives 96 inferences per condition. Recall nuisance edits change a different person's binding; correction nuisance edits change the queried person's obsolete binding. Expected labels follow the literal assignments, and errors count as failures.

The fitted readout increases joint original/relevant recall correctness from 6/16 to 12/16, but reduces nuisance prediction invariance from 12/16 to 10/16. Literal rows reach 9/16 and 11/16 respectively. On corrections, the fitted and literal variants are invariant to all 16 stale-binding changes, versus 15/16 native. The result is mixed: better response to a current fact does not imply universal resistance to nuisance facts.

These originals comprise eight contrast pairs per task, and their variants are correlated. Recall perturbations may duplicate colors, extending outside the original bijective generator. We report counts without a new significance or general interpretability claim. Input-fact interventions test behavior; they do not identify an internal circuit or prove that a representation is transparent.



## Discussion and Future Research




### Choose an Edit Locus with an Observable Contract


The most useful locus in this study is the decision interface. Its output classes are known, its mapping can be inspected, and the body can be held fixed. That makes it possible to attribute an observed change to a decoder rather than infer improved memory from accuracy alone. The literal program has especially few authored coefficients, but its 2048-dimensional calibration mean is still data-dependent, and the dense fitted readout is still learned.

Internal recurrence is harder to interpret because each repeated layer consumes states produced at a different physical depth. Damping and projection scaling reduce some failures relative to naive repetition, but the trained block's original behavior is not an ODE accuracy target or a guaranteed fixed-point computation. Our negative results constrain these tested windows and steps. They do not refute all anchored loops, trained recurrence or the published methods on their original architectures.



### Limits of Scope and Attribution


Only one checkpoint and a small set of task families are studied. The public task is science multiple choice, not a general sequential decision benchmark. Synthetic names and grammar are shared across splits. The output head is calibrated for a four-color interface and cannot establish gains on arbitrary choices. The fitted and loop arms are not composed into a single validated system.

Search budgets also differ across method families: twenty initial internal recipes versus four supervised-readout settings and fixed diagnostic controls. The experiment evaluates selected artifacts, not the sample efficiency of competing optimization algorithms. Only one random and one shuffle seed are used. No matched human-versus-LLM authoring experiment identifies a benefit from the author's model identity.

The source-LSQ CPU reference scores 224/913 ARC, 298/640 recall and 239/256 corrections under the common choice readout, but arithmetic/backend differences limit causal comparison. Captured-state diagnostics and instrumented timings do not establish service latency, throughput, exact FLOPs or physical memory traffic.



### Next Discriminating Tests


A useful next study would freeze the four-coefficient row program as a primary hypothesis and confirm it on new entities, paraphrases and class distributions, with matched coefficient controls. This would distinguish reusable output correction from a known-template prior adjustment. Further testing should vary label budgets and control seeds, and evaluate calibration or utility-sensitive losses alongside accuracy and per-item retention.

For loops, a separate campaign should evaluate anchor or state-alignment mechanisms with a fixed original-model reference and explicit noncollapse and fact-preservation criteria. Any combined loop-plus-readout system needs its own held-out evaluation.



## Conclusion


Gradient-free changes have different meanings depending on where they act. In this OPEN-1B study, a small supervised closed-form readout improves held-out synthetic decisions and passes its registered comparison, while literal existing-row edits provide a smaller descriptive gain. Neither selected internal-loop conversion improves the original model on ARC or satisfies its primary criterion. State refinement can repair naive-loop failures without surpassing the unlooped baseline. The defensible result is a task-specific readout improvement with visible regressions and mixed behavioral selectivity, not a demonstrated improvement in internal memory, broad reasoning or whole-model interpretability.






## Complete Statistical and Reproduction Record






<div class="table-scroll" id="tab:formal"><table><thead><tr><th>Method</th><th>Task</th><th>Comparator</th><th>Difference (pp)</th><th>Component interval (pp)</th></tr></thead><tbody><tr><td>Residual substeps</td><td>arc</td><td>Unchanged BF16</td><td>-0.55</td><td>[-2.52, +1.42]</td></tr><tr><td>Residual substeps</td><td>arc</td><td>Two-prompt ensemble</td><td>-0.44</td><td>[-4.05, +3.18]</td></tr><tr><td>Residual substeps</td><td>memory</td><td>Unchanged BF16</td><td>-2.34</td><td>[-4.22, -0.62]</td></tr><tr><td>Scaled internal loop</td><td>arc</td><td>Unchanged BF16</td><td>-2.52</td><td>[-5.91, +0.88]</td></tr><tr><td>Scaled internal loop</td><td>arc</td><td>Two-prompt ensemble</td><td>-2.41</td><td>[-6.24, +1.53]</td></tr><tr><td>Scaled internal loop</td><td>memory</td><td>Unchanged BF16</td><td>-2.66</td><td>[-5.78, +0.47]</td></tr><tr><td>Fitted readout</td><td>memory</td><td>Unchanged BF16</td><td>+12.03</td><td>[+8.12, +15.94]</td></tr><tr><td>Fitted readout</td><td>memory</td><td>Random readout</td><td>+11.41</td><td>[+7.34, +15.62]</td></tr><tr><td>Fitted readout</td><td>memory</td><td>Shuffled-label readout</td><td>+12.03</td><td>[+7.81, +16.25]</td></tr><tr><td>Fitted readout</td><td>updates</td><td>Unchanged BF16</td><td>+0.00</td><td>[+0.00, +0.00]</td></tr></tbody></table><div class="caption"><strong>Table 4.</strong> <p>All registered bootstrap components, using central 96.6667% paired intervals. ARC superiority requires a positive lower endpoint against both unchanged and ensemble controls; recall or correction noninferiority uses a <img class="inline-math" src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0idXRmLTgiIHN0YW5kYWxvbmU9Im5vIj8+CjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIKICAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KPHN2ZyB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgd2lkdGg9IjE1cHQiIGhlaWdodD0iOXB0IiB2aWV3Qm94PSIwIDAgMTUgOSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB2ZXJzaW9uPSIxLjEiPgogPG1ldGFkYXRhPgogIDxyZGY6UkRGIHhtbG5zOmRjPSJodHRwOi8vcHVybC5vcmcvZGMvZWxlbWVudHMvMS4xLyIgeG1sbnM6Y2M9Imh0dHA6Ly9jcmVhdGl2ZWNvbW1vbnMub3JnL25zIyIgeG1sbnM6cmRmPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5LzAyLzIyLXJkZi1zeW50YXgtbnMjIj4KICAgPGNjOldvcms+CiAgICA8ZGM6dHlwZSByZGY6cmVzb3VyY2U9Imh0dHA6Ly9wdXJsLm9yZy9kYy9kY21pdHlwZS9TdGlsbEltYWdlIi8+CiAgICA8ZGM6ZGF0ZT4yMDI2LTExLTMwVDE4OjE2OjA2LjAyMjA4NTwvZGM6ZGF0ZT4KICAgIDxkYzpmb3JtYXQ+aW1hZ2Uvc3ZnK3htbDwvZGM6Zm9ybWF0PgogICAgPGRjOmNyZWF0b3I+CiAgICAgPGNjOkFnZW50PgogICAgICA8ZGM6dGl0bGU+TWF0cGxvdGxpYiB2My4xMS4yLCBodHRwczovL21hdHBsb3RsaWIub3JnLzwvZGM6dGl0bGU+CiAgICAgPC9jYzpBZ2VudD4KICAgIDwvZGM6Y3JlYXRvcj4KICAgPC9jYzpXb3JrPgogIDwvcmRmOlJERj4KIDwvbWV0YWRhdGE+CiA8ZGVmcz4KICA8c3R5bGUgdHlwZT0idGV4dC9jc3MiPip7c3Ryb2tlLWxpbmVqb2luOiByb3VuZDsgc3Ryb2tlLWxpbmVjYXA6IGJ1dHR9PC9zdHlsZT4KIDwvZGVmcz4KIDxnIGlkPSJmaWd1cmVfMSI+CiAgPGcgaWQ9InBhdGNoXzEiPgogICA8cGF0aCBkPSJNIDAgOSAKTCAxNSA5IApMIDE1IDAgCkwgMCAwIAp6CiIgc3R5bGU9ImZpbGw6ICNmZmZmZmYiLz4KICA8L2c+CiAgPGcgaWQ9InRleHRfMSI+CiAgIDwhLS0gJC01JCAtLT4KICAgPGcgc3R5bGU9ImZpbGw6ICMxZTI5MzUiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAgOCkgc2NhbGUoMC4xIC0wLjEpIj4KICAgIDxkZWZzPgogICAgIDxwYXRoIGlkPSJEZWphVnVTYW5zLWM5YyIgZD0iTSA2NzggMjI3MiAKTCA0Njg0IDIyNzIgCkwgNDY4NCAxNzQxIApMIDY3OCAxNzQxIApMIDY3OCAyMjcyIAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgICA8cGF0aCBpZD0iRGVqYVZ1U2Fucy0xOCIgZD0iTSA2OTEgNDY2NiAKTCAzMTY5IDQ2NjYgCkwgMzE2OSA0MTM0IApMIDEyNjkgNDEzNCAKTCAxMjY5IDI5OTEgClEgMTQwNiAzMDM4IDE1NDMgMzA2MSAKUSAxNjgxIDMwODQgMTgxOSAzMDg0IApRIDI2MDAgMzA4NCAzMDU2IDI2NTYgClEgMzUxMyAyMjI4IDM1MTMgMTQ5NyAKUSAzNTEzIDc0NCAzMDQ0IDMyNiAKUSAyNTc1IC05MSAxNzIyIC05MSAKUSAxNDI4IC05MSAxMTIzIC00MSAKUSA4MTkgOSA0OTQgMTA5IApMIDQ5NCA3NDQgClEgNzc1IDU5MSAxMDc1IDUxNiAKUSAxMzc1IDQ0MSAxNzA5IDQ0MSAKUSAyMjUwIDQ0MSAyNTY1IDcyNSAKUSAyODgxIDEwMDkgMjg4MSAxNDk3IApRIDI4ODEgMTk4NCAyNTY1IDIyNjggClEgMjI1MCAyNTUzIDE3MDkgMjU1MyAKUSAxNDU2IDI1NTMgMTIwNCAyNDk3IApRIDk1MyAyNDQxIDY5MSAyMzIyIApMIDY5MSA0NjY2IAp6CiIgdHJhbnNmb3JtPSJzY2FsZSgwLjAxNTYyNSkiLz4KICAgIDwvZGVmcz4KICAgIDx1c2UgeGxpbms6aHJlZj0iI0RlamFWdVNhbnMtYzljIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwIDAuMDkzNzUpIi8+CiAgICA8dXNlIHhsaW5rOmhyZWY9IiNEZWphVnVTYW5zLTE4IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg4My43ODkwNjIgMC4wOTM3NSkiLz4KICAgPC9nPgogIDwvZz4KIDwvZz4KPC9zdmc+Cg==" alt="-5"> point margin plus the separate pair-loss guard. These are component intervals, not independent additional capability claims.</p></div></div>









<div class="table-scroll" id="tab:colors"><table><thead><tr><th>Color</th><th>n</th><th>Native</th><th>Fitted</th><th>Literal</th></tr></thead><tbody><tr><td>Red</td><td>170</td><td>36</td><td>75</td><td>42</td></tr><tr><td>Blue</td><td>149</td><td>101</td><td>96</td><td>91</td></tr><tr><td>Green</td><td>148</td><td>138</td><td>115</td><td>134</td></tr><tr><td>Yellow</td><td>173</td><td>57</td><td>123</td><td>99</td></tr></tbody></table><div class="caption"><strong>Table 5.</strong> <p>Recall correct counts by true color. All four subgroups are shown, including blue and green regressions. This is descriptive subgroup accounting, not four new superiority tests.</p></div></div>





Table [4](#tab:formal) reports all mandatory bootstrap components. A passing bootstrap interval alone is insufficient when a conjunction also requires pair-loss and feasibility guards. The literal-row result remains descriptive; unused formal slots do not provide a post hoc route to promotion.

The original campaign ran on November 29, 2026, and this reader-facing rewrite was prepared on November 30. The completed artifact archive retains candidate construction, data/evaluator versions, exact source and output hashes, every charged outcome, and all negative results. The source checkpoint is pinned to commit `f478f330f171dc5fa30bb772e48c1b9e7507ddc2`; checkpoint and report hashes are in the companion provenance rather than repeated in the argument.

Independent CPU checking recomputed raw scores, intervals, gates, serialized-head probabilities, row construction and source lineage. It found no arithmetic mismatches. This is an independent checking code path, not an independent full-model benchmark rerun. Actual exports include residual graph recipes, scaled-matrix overlays, a fitted sidecar and original-row replacements. Fresh model reloads reproduced pre-export probabilities exactly on eleven case pairs: three each for residual, physical and row adapters and two for the color-only fitted readout. One example per supported task is not exhaustive functional equivalence or a generation benchmark.

The companion evidence ledger maps claims to reports; generated figures and tables retain their source hashes and generators. The earlier audit-oriented report is preserved unchanged. LaTeX, BibTeX, vector figures, readable HTML and a compiled, rendered PDF form the manuscript package. No authorship or affiliation is inferred from the style reference, and preparation does not authorize external publication.







## References

<div class="reference" id="ref-gensyn_sft_source">Gensyn. <a href="https://huggingface.co/Gensyn/open-1b-sft/blob/f478f330f171dc5fa30bb772e48c1b9e7507ddc2/modeling_open1b.py">OPEN-1B-SFT pinned inference model implementation</a>. 2026. Research artifact.</div>

<div class="reference" id="ref-gensyn_modelcard">Gensyn. <a href="https://huggingface.co/Gensyn/open-1b-sft">Gensyn/open-1b-sft model card</a>. 2026. live model card accessed 2026-11-29; inference implementation separately pinned.</div>

<div class="reference" id="ref-gensyn_tokenizer_source">Gensyn. <a href="https://huggingface.co/Gensyn/open-1b-sft/blob/f478f330f171dc5fa30bb772e48c1b9e7507ddc2/tokenization_open1b.py">OPEN-1B-SFT pinned chat-aware tokenizer implementation</a>. 2026. Research artifact.</div>

<div class="reference" id="ref-mehta2026iwsp">Yash Mehta, Chandan Singh, Weijia Xu, Richard J. Antonello, Adeen Flinker, Nima Mesgarani, Michael F. Bonner, Nebojsa Jojic, Jianfeng Gao. <a href="https://arxiv.org/abs/2611.18114v1">Interpretable weight-space programming builds transparent transformers and brain encoding models</a>. 2026. Research artifact.</div>

<div class="reference" id="ref-chen2026trainingfree">Lizhang Chen, Jonathan Li, Chen Liang, Ni Lao, Qiang Liu. <a href="https://arxiv.org/abs/2605.23872v1">Training-Free Looped Transformers</a>. 2026. arXiv:2605.23872v1.</div>

<div class="reference" id="ref-eelbaz2026loopers">Eric E., Tensorbend.ai Research. <a href="https://github.com/eelbaz/Recursive-Self-Improving-Loopers">Recursive Self-Improving Loopers</a>. 2026. Live README accessed2026-11-29; original local campaign used pinned source.</div>

<div class="reference" id="ref-zhao2021calibration">Zihao Zhao, Eric Wallace, Shi Feng, Dan Klein, Sameer Singh. <a href="https://proceedings.mlr.press/v139/zhao21c.html">Calibrate Before Use: Improving Few-shot Performance of Language Models</a>. 2021. ICML, PMLR139:12697-12706.</div>

<div class="reference" id="ref-clark2018arc">Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, Oyvind Tafjord. <a href="https://arxiv.org/abs/1803.05457v1">Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge</a>. 2018. arXiv:1803.05457v1.</div>

<div class="reference" id="ref-clopper1934binomial">C. J. Clopper, E. S. Pearson. <a href="https://doi.org/10.1093/biomet/26.4.404">The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial</a>. 1934. Biometrika.</div>