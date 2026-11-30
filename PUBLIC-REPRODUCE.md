# Public release verification and replay

## Evidence verification

Run `python3 tools/verify_release.py` from any supported Python 3 environment. No third-party libraries or checkpoint are required. The checker hashes scientific files copied into Git and recomputes final accuracy from the saved probability vectors, case IDs and evaluator labels. Historical statistical audits are included, but this publication check does not independently recalculate confidence intervals or repeat inference.

The activation archive is an optional download from the v1.0.0 release. Its digest is in `release-manifest.json`. After extracting it at the repository root, `python3 tools/verify_release.py --with-activations` verifies those files too. Extraction adds files; it does not require changing any frozen records.

## Model replay prerequisites

Replay requires Apple Silicon, working MLX/Metal access, the pinned original model, and substantial available RAM. The recorded machine had 16 GiB of unified memory. `requirements-replay.txt` records relevant installed package versions, not a hermetic cross-platform environment guarantee.

`python3 tools/download_checkpoint.py` downloads the original model to the relative location expected by the package. It verifies the recorded size and SHA-256 before accepting the download. It uses roughly 6.43 GB of disk and performs a full-file hash read. The checkpoint is not in Git or the evidence archive.

Read the archived [replay guide](research/residual-open1b/REPRODUCE.md) for the sidecar interface and arithmetic qualifications. Head, residual and colour row-program adapter files are included. The physical adapter's large weight overlay is intentionally absent. Its original recipe, source and recorded manifest remain available for reconstruction in a separate workspace; the release has not newly performed or verified that reconstruction.

The source-supported BF16 master forward is the primary baseline. The separate CPU default-LSQ reference has a different backend and selected-row readout. The independent MLX LSQ port failed numerical admission. Do not present it as validated default upstream inference.

## Preserve the completed campaign

The archived campaign ledger is exhausted at 60 trials. Many runner commands write into fixed campaign paths, reserve trial slots, or refuse overwrite. Do not execute them against this snapshot. Copy/version the harness into a fresh output location before another experiment. Use a new budget, ledger, freezes and fresh acceptance data for new search.

Original records contain absolute paths from the producer machine. The public accuracy checker translates the recorded prediction-directory prefix at read time. Other historical scripts may require deliberate adaptation. That work must be recorded as a new version; do not edit archived records and then claim their original hashes still apply.

Final cases and labels are public in this release. Replaying them checks repeatability, not fresh generalization. Their use for subsequent tuning invalidates their status as held-out evidence for that subsequent experiment.

## Paper

The preserved manuscript PDF was compiled and all nine pages visually checked before publication. Its offline HTML export is `research/residual-open1b/manuscript/index.html`; download it to read locally. HTML links and content were structurally checked; no live browser preview was completed. Build and evidence provenance are beside the manuscript. No new model measurements were run for this publication.
