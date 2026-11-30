# Draft and build readiness

Status: reader-facing research draft, not submitted. The earlier experiment report, claim statuses, raw results and all 110 frozen experimental inputs are preserved.

- [x] Argument-led paper with a worked example, defined mechanisms, equations, comparison controls, regressions and limitations.
- [x] All numerical and claim-scope checks passed independent manuscript review.
- [x] Three figures and five tables generated from completed report data, with source provenance.
- [x] Nine-page LaTeX/PDF compile, resolved bibliography/references, no overfull boxes, missing glyphs or undefined citations.
- [x] Every PDF page rendered and visually inspected.
- [x] Source-only clean offline rebuild: all nine page texts and rasters identical.
- [x] HTML generated from the canonical TeX; all links/anchors resolve, vector figures/math embedded, no external scripts.
- [ ] Full HTML browser layout preview: not completed; browser access host unavailable.
- [ ] Author/affiliation/contact declarations: intentionally unasserted, not copied from the Sirius reference.
- [ ] Venue-specific format, licensing and external submission: not requested or performed.

## Rebuild

Run from this directory with a Python environment containing NumPy/Matplotlib for assets, Markdown/Matplotlib for HTML, and PyMuPDF for checking. Use Tectonic0.17.0 or a compatible installed TeX toolchain. The first compiler invocation may fetch standard TeX resources; the recorded clean rebuild used only cached resources.

```sh
python generate_assets.py
tectonic --keep-logs --keep-intermediates main.tex
python export_manuscript.py
python check_manuscript.py
```

These are manuscript-only operations. They do not rerun or overwrite the completed 60-trial experiment. Original scientific evidence lives in the parent campaign; this folder is a new reader-facing version.
