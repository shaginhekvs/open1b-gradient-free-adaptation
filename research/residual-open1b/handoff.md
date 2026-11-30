# Completed OPEN-1B experiment

All 60 authorized trials are complete. Start: 2026-11-29T16:44:23.784172+00:00. Scientific completion and manuscript audit: 2026-11-29T19:34:18.279835+00:00 (2.83 hours), within the six-hour ceiling. Local Apple M1 Pro / 16 GiB; no paid compute provisioned. Model-token and monetary telemetry remain unknown. Earlier campaign ledgers are unchanged.

## Main outcome

The H02 four-color readout is the sole passing registered capability claim. Recall improved from 332/640 (51.875%) to 409/640 (63.90625%), a 12.03125-point gain; the predeclared 96.6667% paired component interval is [8.125,15.9375] points. It exceeded the fixed random 336/640 and shuffled-label 332/640 controls and preserved 256/256 correction answers. The 128 correction pairs had zero net losses; the one-sided upper pair-loss bound was 3.1481%, below 5%.

This is supervised numerical learning without gradients: 96 calibration labels fit 8192 floating-point entries by ridge solve. It is not literal GPT authorship of all entries or improved internal memory storage. The transformer body is unchanged. The primary public-benchmark incumbent remains the unchanged BF16 model; the secondary synthetic-readout incumbent is H02.

| Final condition | ARC /913 | Recall /640 | Updates /256 | Status |
|---|---:|---:|---:|---|
| Native BF16 |235|332|256|Baseline|
| Two-prompt ensemble |234|339|256|Control|
| Residual L06 |230|317|256|Primary conjunction failed|
| Physical L19 |212|315|256|Primary conjunction failed|
| H02 fitted head |—|409|256|Secondary conjunction passed|
| Literal color rows |235|366|256|Descriptive control only|
| Source LSQ body, CPU |224|298|239|Separate reference|

L06 and L19 repaired failures relative to matched naive loops (recall213 and225) but remained below the original332. Finite states, higher pass cosine and retained readout rank do not prove contraction or semantic memory improvement.

## Actual GPT-authored row edit

A worker configured as gpt-6.1-sol supplied eight literal coefficients; the color-only program uses four. A compiler combines those with an unlabeled native calibration mean to alter 4576 scalar entries across eight existing vocabulary-head rows. Actual BF16 row replacement was applied before inference; full-model final readouts were bit-identical to native, and the independent raw probability check agreed within 8.1e-7. This raised recall to 366/640 (+5.3125points; descriptive 95%paired interval[2.96875,7.65625]). It was frozen as a diagnostic control and cannot become a registered success after seeing results. Individual matrix entries were mechanically derived, not independently authored. The campaign as a whole uses labels for fitting, selection and evaluation.

## Behavior and preservation limits

H02 repairs 116 native recall errors but forgets 39 previously correct cases; row edits repair 52 and forget 18. Gains concentrate on red/yellow, with blue/green regressions reported. In the fixed 16-case recall intervention diagnostic, H02 correct switching improved 6→12, while nuisance invariance worsened 12→10. This is mixed behavioral selectivity, not broad robustness or whole-model interpretability. Counterfactual duplicate colors extend outside the original bijective generator.

## Deliverables and verification

- [Research draft](paper/index.html), [claim ledger](paper/claims.json), [figure](paper/final-accuracy.svg).
- [Final raw-derived results](final-results.json), [frozen protocol and hashes](final-freeze.json), [promotion decisions](promotion-decisions.json).
- [Reproduction and adapter usage](REPRODUCE.md). Four local adapters are in adapters/residual, adapters/physical, adapters/head and adapters/color_row_control. They require the pinned local source checkpoint and are not standalone Hugging Face checkpoints.
- All four adapters reproduced decision probabilities exactly after fresh source-model reloads on 11 pre/post case pairs. This is limited replay evidence, not exhaustive equivalence or generation-quality benchmarking.
- Independent raw, intervention, serialization and paper audits passed. These are separate CPU arithmetic/provenance paths, not independent full-model benchmark reruns.
- PNG figures passed visual inspection. Full HTML browser layout could not be inspected because the browser access host is unavailable; HTML structure, links, numbers and hashes passed checks.

The primary baseline is the source-supported BF16 branch, admitted on three numerical probes. The independent MLX LSQ implementation failed its numerical gate and was excluded. The CPU reference uses the original-source LSQ backbone under the shared F32 conditional-answer readout, not complete published generation. CPU/GPU timings are not comparable. ARC uses our answer-letter protocol, not a leaderboard reproduction; synthetic cases share names/templates and do not establish domain, entity or long-context transfer. Head and loop adapters were tested separately, not as an untested combination.

The ledger charges 10 initial setup/diagnostic trials, 34 development trials and 16 confirmation/admission/control/diagnostic/export/audit trials. No campaign model job remains running. Final artifact bookkeeping is independently checked after the metadata refresh; no further proposals or model calls are authorized in this completed budget.

Final metadata rebuild and independent paper recheck passed. All 110 frozen inputs still match, all60 ledger reservations/completions reconcile, and all trial evidence is present. Final report and artifact hashes are in final-verification.json.
