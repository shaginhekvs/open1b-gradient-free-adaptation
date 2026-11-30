# Replaying the residual OPEN-1B study

This is a local research campaign, separate from the preceding looping study. Its contract permits 60 charged trials and six hours of local work. A paper draft, source analysis, or an exported adapter is not a publication or a guarantee of improved quality. Consult the completed decisions and numerical audits for measured claims; this guide contains no outcome claims.

## Two different activities

**Adapter replay** loads a frozen artifact and asks it a new question. It requires the original local checkpoint, pinned code and tokenizer assets, and a Mac environment in which MLX can access Metal.

**Experiment reproduction** repeats measurement and accounting. Use a fresh workspace or campaign output location, a new ledger, a new budget, and newly generated source/data/recipe freezes. The archived scripts contain campaign-specific paths. Copy and version the harness configuration before directing it to fresh output directories; do not silently alter archived source or its hashes.

The completed ledger, trial folders, raw predictions and freezes are evidence. Do not blindly rerun archived `confirm`, `intervention_runner`, `export_verify`, `row_runner`, or CPU-reference commands against their existing paths. Many outputs intentionally reject overwrite. A failed or partial attempt still consumes its reserved trial. A byte-for-byte replay of the frozen cases establishes repeatability; subsequent search needs fresh acceptance cases and cannot treat exposed final outcomes as sealed evidence.

## Required checkpoint and assets

The pinned source repository is [Gensyn/open-1b-sft at revision f478f330f171dc5fa30bb772e48c1b9e7507ddc2](https://huggingface.co/Gensyn/open-1b-sft/tree/f478f330f171dc5fa30bb772e48c1b9e7507ddc2).

The original master checkpoint is expected at:

```text
research/residual-open1b/upstream-source/model.safetensors
```

Its recorded byte count is **6,432,081,672**. The verified master SHA-256 is:

```text
a0fb727eda6b319f4cae8cfa6749d25764143e2a717cce74a4b3e7bd79fda5fa
```

Keep the adjacent pinned configuration, tokenizer JSON, tokenizer configuration, chat template, and reviewed source files. See [checkpoint-verification.json](upstream-source/checkpoint-verification.json), [hf-metadata.json](upstream-source/hf-metadata.json), and [final-freeze.json](final-freeze.json). Do not substitute the preceding campaign's converted model directory for this master checkpoint.

The master file is not bundled into each adapter. `artifact.load()` verifies the exported code, local base assets, and master hash by default. Hashing the master is a substantial initial disk read. Leaving the default `verify_master=True` preserves this integrity check. The loader derives project paths from the package location, so a relocated workspace needs the same relative asset layout and the exact recorded bytes.

The primary runtime uses the source-supported **BF16 master-weight forward** with `quantized_forward=False`. It preserves runtime embedding normalization, source RMSNorm rounding, interleaved RoPE and block-aligned attention masks. The source's default learned-scale W8A8/LSQ forward is a different arithmetic route. The independent MLX LSQ implementation failed its full-model numerical admission gate and must not be presented as validated upstream-default inference.

A separate root-owned CPU reference uses the reviewed original PyTorch source with `quantized_forward=True`; its selected-row readout is FP32 on CPU. Check its completion records before using it. Comparing that condition with BF16 candidates changes both backend and arithmetic, so it does not isolate the effect of a weight edit. None of these routes is bit-exact replay of the original training kernels.

## Expected exported adapters

The following directories are produced only if their reserved export/reload checks complete successfully. Inspect [artifact-verification.json](artifact-verification.json) and the corresponding `adapter.json` rather than inferring availability or correctness from this list.

| Directory under `adapters/` | Frozen object | Scope |
|---|---|---|
| `residual/` | L06 residual-window recipe | Reuses a shared block through explicit residual substeps; original matrices are unchanged. |
| `physical/` | L19 physical projection overlay and loop recipe | Scales actual attention/MLP output matrices. The saved overlay is already baked; the replay recipe repeats it without scaling twice. |
| `head/` | H02 numerical semantic sidecar | A separately fitted four-colour decision correction on native normalized features. It uses calibration labels and no gradient optimizer; it is not literal authorship of its matrix entries or an edit to the original vocabulary head. |
| `color_row_control/` | S01 colour-only output-row program | Replaces selected original BF16 vocabulary-head rows using four literal class coefficients and a calibration raw-mean direction. Its thousands of entries are mechanically derived, not independently authored. This is a descriptive control, not an additional formal capability claim. |

These are local replay adapters, **not standalone Hugging Face checkpoints**. They require this package, the master model, and the assets recorded by their manifests. They do not add a production KV-cache implementation.

The colour row program applies the same physical matrix to every input. It is not enabled only for colour questions. For a fixed hidden state, unedited raw logits stay unchanged; full-vocabulary probabilities and later generated context can change. The row program and the fitted sidecar are separate artifacts and must not be combined without a new registered experiment.

## Minimal four-colour decision example

Run from the project root with the recorded virtual environment, after exports and checks are complete. This example is an invented prompt; it has no hidden label field and is not a measurement performed by this guide.

```python
from residual_open1b.artifact import load

adapter = load("research/residual-open1b/adapters/head")
row = {
    "id": "local-demo",
    "task_kind": "memory",
    "prompt": (
        "Remember these assignments exactly. "
        "Ada's assigned colour is red. "
        "Ben's assigned colour is blue. "
        "Cora's assigned colour is green. "
        "Drew's assigned colour is yellow.\n"
        "According to the assignments, which colour belongs to Ada?"
    ),
    "options": ["red", "blue", "green", "yellow"],
}
result = adapter.predict(row)
if "error" in result:
    print(result["error"])
else:
    print(result["answer"])
    print(result["p"])  # Probabilities follow the supplied options order.
```

Use one of the other adapter directories in the same call to inspect that artifact. Load and evaluate adapters serially rather than keeping several copies of the model resident. `task_kind="memory"` selects the frozen colour readout; changing it changes the prompt/evaluation route. The semantic sidecar requires exactly these four colour options, in any order. Its `predict()` interface is not an unrestricted generation head.

The frozen scorer computes FP32 logits for stable answer aliases, aggregates each answer's alias mass, then normalizes over the candidate answers. On the Mac route the selected-row matmul uses MLX FP32. These are conditional answer probabilities, not a full-vocabulary calibration measure. The generation helper uses the vocabulary head and a different decision space; constrained prediction results do not establish generation quality.

Forward-capable adapters expose a bounded cache-free `generate()` helper. It recomputes the entire prefix for each new token, preserves the context cap, and is a prototype rather than an inference-throughput implementation. The four-colour sidecar deliberately rejects unrestricted generation. No generation-quality result follows from a smoke test.

## Recorded software environment

The table below was read from installed distribution metadata in `.venv` without importing MLX or running a model. It is an environment snapshot, not a complete hermetic dependency lock. Older root requirements files predate some source-reference additions.

| Component | Recorded version |
|---|---:|
| Python | 3.12.14 |
| macOS / machine | 26.7.3 / arm64 |
| mlx | 0.32.4 |
| mlx-lm | 0.32.2 |
| NumPy | 2.5.4 |
| SciPy | 1.18.1 |
| transformers | 5.23.0 |
| torch | 2.15.0 |
| tokenizers | 0.23.3 |
| safetensors | 0.8.0 |
| pyarrow | 26.0.1 |
| matplotlib | 3.11.2 |
| Jinja2 | 3.1.6 |
| datasets | 5.2.0 |

Use the project's `.venv/bin/python`, not an unrelated system interpreter. MLX must see a supported Metal device; headless or sandboxed execution may report `No Metal device available`. That is an execution-capability failure, not evidence about model quality. Model loads, physical overlays, retained originals and the FP32 master-to-BF16 loading process require substantial available memory. Do not infer capacity from checkpoint size alone.

## Reproducing the evidence safely

1. Preserve a copy of this campaign's contracts, source, manifests and archived raw data before preparing a new output location.
2. Declare the new time/trial budget and reserve setup and confirmation slots. Keep the old 60-slot ledger separate.
3. Pin and verify the original source/master/tokenizer assets. Repeat numerical source-BF16 and adapter identity/reset admission checks under the recreated environment. Retain the failed LSQ qualification unless a separately bounded diagnostic resolves it.
4. Recreate the frozen prompt/alias/healing readout. An evaluator change requires a new version and relevant baselines; it cannot retroactively improve archived scores.
5. For exact numerical replay, use the same frozen recipes and case IDs without selection changes. For new optimization, separate calibration, selection and fresh final evidence. Literal coefficient construction, supervised ridge fitting, and final evaluation have different label exposure and must stay distinguishable.
6. Execute GPU measurements serially. Reserve slots before jobs, keep failed attempts, and save predictions before loading labels for scoring. Cached feature transforms need their declared exact native reconstruction checks and an actual fresh edited-model/reload check before claiming a usable artifact.
7. Recompute paired uncertainty, noninferiority guards, retention and formal gates from the raw records. Keep descriptive diagnostic results separate from the campaign's three preregistered conjunction claims. The separately measured CPU default reference is descriptive, not a fourth weight-edit claim.
8. Export the chosen frozen artifacts into fresh directories and run the declared reload checks. Exact replay on one case per task does not establish exhaustive equivalence, useful new reasoning, or global interpretability.
9. Generate the paper and figures from completed evidence only. Keep it visibly a local research draft; source citations and local files do not authorize submission or publication.

Useful source entry points are [artifact.py](../../residual_open1b/artifact.py), [evaluate.py](../../residual_open1b/evaluate.py), [row_program.py](../../residual_open1b/row_program.py), [export_verify.py](../../residual_open1b/export_verify.py), and [intervention_runner.py](../../residual_open1b/intervention_runner.py). Their archived invocations are execution records, not a promise that calling them again will allocate a fresh campaign safely.
