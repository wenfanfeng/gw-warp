# Gravitational-wave tomography of the Galactic warp with double white dwarfs

This repository contains the analysis and plotting code for a forecast of the
Galactic warp and flare with resolved double white dwarfs observed by a future
LISA–TianQin–Taiji network. The December 2026 manuscript matches version
**0.31.1**. The mock catalogues, weighted posteriors, figure and table source
data, and manuscript figure PDFs accompany that release.

[Manuscript release v0.31.1](https://github.com/wenfanfeng/gw-warp/releases/tag/v0.31.1) · [Reproduction instructions](PUBLIC_RELEASE.md)

## Scientific scope

The controlled case checks recovery of a known warp and flare through an
Asimov catalogue and one realization of position errors. H0--H3 evidence
comparisons use the controlled catalogue. The native case compares the 10D
two-component and 8D single-component vertical profiles at a shared warp and
flare parameterization. The restricted 6D M3 fit checks sensitivity to
constant phase and a fixed flare shape.

The native fits use the same selected sources and target the pre-selection
population. Figure 3 compares their predictions with the empirical parent bins
at matched parent radii and azimuths. ED Figure 6 uses exact-coordinate joint
modes on the selected sources to isolate the comparison at fixed membership.
The common thickness $H_{68}$ encloses 68% of the vertical density about the
midplane. Near 12 kpc the native 10D, 8D and 6D amplitude half-widths are
11.2%, 25.0% and 62%, respectively.

The native P0 run guide describes Slurm submission, checkpoint recovery and
independent audits. The code retains the production selection and likelihood
interfaces and supports redraw from both the current and historical data
archives. [Native P0 run guide](NATIVE_P0_HUST.md)

The formal coordinate covariance is the measurement likelihood covariance
derived from `Gamma_data`. It contains no physical-prior curvature. Data and
the empirical selection pool use the same quality mask:

- fractional distance uncertainty below 0.3;
- no eigenvalue-clipped Fisher mode;
- a passed Fisher step-convergence diagnostic.

The shared latent radial domain is `0 <= R < 16 kpc`. Primary reconstruction
claims stop at `R < 14.9 kpc`; the outer interval is labelled as limited-support
model extrapolation. Here 14.9 kpc is a configured **reporting upper bound**,
not a radial lower limit, detector horizon or fitted change point. It aligns
with an existing recovery-bin edge and leaves the final 1.1-kpc interval
inside the latent domain outside the primary claims. See the radial-support
audit below before interpreting this as a local geometry limit.

## Repository map

```text
configs/publication_cluster.yaml    production parameters and catalogue sources
gw_warp_nnods/catalogue.py          catalogue loading and controlled embedding
gw_warp_nnods/snr.py                network SNR and cache contracts
gw_warp_nnods/fisher.py             measurement-likelihood Fisher covariance
gw_warp_nnods/selection*.py         selection pool, RQMC integration and gates
gw_warp_nnods/likelihood.py         coordinate-marginalized catalogue likelihood
gw_warp_nnods/nested.py             dynesty preparation, checkpointing and combine
gw_warp_nnods/asimov_closure.py     noiseless hierarchical closure products
gw_warp_nnods/noisy_m3_analysis.py  fixed noisy-M3 recovery products
gw_warp_nnods/native_*.py           native morphology and interpretation checks
gw_warp_nnods/paperfigs.py          final resolved-source figure assembly
gw_warp_nnods/publication_figures.py portable table-only manuscript figures
cluster/                            Slurm launchers and resumable stage jobs
```

## Installation

Python 3.11 or later is required. Install the Python dependencies and make the
official GWSpace package or site module available on the cluster.

```bash
python -m pip install -e .
```

The cluster environment can instead use:

```bash
python -m pip install -r requirements-cluster.txt
```

Raw segmented catalogue files are not redistributed. Set
`catalogue.input_directory` and output paths in
`configs/publication_cluster.yaml` for the local cluster.

## Production order

### 1. Noiseless Asimov closure

```bash
bash cluster/submit_asimov_closure.sh configs/publication_cluster.yaml
```

If a nested job reaches the wall-time limit, resume from its dynesty checkpoint:

```bash
bash cluster/resume_asimov_after_selection.sh configs/publication_cluster.yaml
```

Regenerate status tables and figures without rerunning inference:

```bash
bash cluster/submit_asimov_analysis_only.sh configs/publication_cluster.yaml
```

The formal gate requires all six injected parameters inside their directly
weighted central 95% credible intervals. Three sigma remains a severe-mismatch
diagnostic rather than the acceptance criterion.

### 2. Noisy controlled M3 and H0--H3 comparison

Run M3 first:

```bash
bash cluster/submit_publication_m3_first.sh configs/publication_cluster.yaml
```

Resume a wall-time-limited M3 run:

```bash
bash cluster/resume_publication_m3.sh configs/publication_cluster.yaml
```

After inspecting M3, submit H0--H2 and combine the four evidences:

```bash
bash cluster/submit_publication_remaining_models.sh \
  configs/publication_cluster.yaml 3
```

The evidence decision gate uses the full conservative 95% numerical allowance
and requires `abs(log Bayes factor) - Delta95 > 5`.

### 3. Native effective morphology

```bash
bash cluster/submit_native_recovery.sh \
  configs/publication_cluster.yaml lisa_f3_native
```

If support or validation must be resumed without rebuilding the expensive
selection shards, use the corresponding continuation:

```bash
bash cluster/resume_native_after_selection_overlap.sh \
  configs/publication_cluster.yaml lisa_f3_native

bash cluster/resume_native_after_selection_validate.sh \
  configs/publication_cluster.yaml lisa_f3_native
```

The formal native model has eight parameters:

```text
(z0, A0, Rw, beta, phi0, k_phi, h0, Rf)
```

Native supports two separate recovery runs: the existing **8D** model and an
optional **M3 (6D)** model with a fixed-phase warp and fixed polynomial flare
shape. M3 follows the native pilot, selection-shape validation, nested and
standalone result-presentation workflow; it is not just an overlay on the 8D
posterior. Its own `native_analysis/` contains parameter marginals, a parameter
table, warp/phase/flare curves, the four-panel effective morphology figure,
descriptive selection-imprint layers and a status file. It reuses the completed
native Fisher catalogue and frozen integration arrays, never reruns native8,
and performs **no native Bayes-factor comparison**. Model-dependent 8D flare
diagnostic modes are not imported into the 6D figures.
See [native M3 migration and submission](NATIVE_M3_MIGRATION.md) for the exact
workflow. Use v0.28.4 or later on both clusters for the historical v0.26.2
native selection dataset: the seven fingerprinted source files now exactly
match that production snapshot (`60e45b7d...`). A catalogue-cache helper added
to `snr.py` during public-release cleanup changed its byte fingerprint without
changing selection integration; the helper now lives in `snr_provenance.py`.
No manifest is edited and no fingerprint check is bypassed. Native cache verification must
match the non-parametric labels actually written by the native embedding,
not the configured controlled-injection labels. The correction changes no
saved numerical arrays or scientific gates. The migration guide contains the
download bundle, destination tree, checksum checks and site-neutral Slurm
commands, including the distinct compatibility rule for datasets actually
generated under public releases v0.27.0--v0.28.3. Do not use the full
`submit_native_recovery.sh` for this additional
M3 run. The dedicated launcher's historical `comparison` filename is retained
for command compatibility; its final job now generates standalone 6D results.

For a relocated bundle, generate `configs/native_m3_new_cluster.yaml` once as
described in the migration guide. Version 0.28.6 saves the Python executable
and optional partition/account/QOS/time settings in its top-level `slurm`
section. Subsequent submission requires only:

```bash
cd /path/to/hust-workspace/projects/gw_warp
bash cluster/submit_native_m3_comparison.sh \
  configs/native_m3_new_cluster.yaml
```

The dedicated M3 launcher supplies **no explicit memory option**, including
analysis, and does not require `GW_WARP_*` resource exports. It clears inherited
Slurm memory-request defaults; memory allocation follows site policy, not an
assumption that all node RAM is available. Set the new site's real high-memory
partition/account in the generated config when needed. Existing generated M3
configs without a `slurm` section remain valid with the active Python and site
defaults. Neither the immutable reuse bundle nor any scientific setting needs
changing for this submission update.

The native interpretation checks reuse completed products and do not rerun
Fisher, selection or nested sampling. They establish why the fitted vertical
scale is an effective population quantity. After those checks, regenerate only
the final native products:

```bash
bash cluster/submit_native_analysis_only.sh \
  configs/publication_cluster.yaml lisa_f3_native
```

### 4. Paper figures

```bash
bash cluster/submit_final_paper_figures.sh \
  configs/publication_cluster.yaml
```

The plot-only job assembles **three main figures**, **eight Extended Data
figures** and **four Supplementary figures**, with captions, representative
precision tables and a lightweight Source Data ZIP. Fig. 1 now has a dedicated
tracer/selection/coverage implementation; Fig. 2 shows noisy recovery and signed
residuals; Fig. 3 focuses on native warp amplitude and phase. Native vertical
interpretation and the H0--H3 comparison remain supporting material.

See [MANUSCRIPT_GUIDE.md](MANUSCRIPT_GUIDE.md) for the complete figure map,
conditional-precision definitions and recommended scientific wording. All
authored prose and labels use American **disk**. The figure stage reads only
completed scientific inputs and stops on missing/stale caches; it never starts
upstream repair or inference. Existing figure directories are archived after a
successful replacement build. The old-cluster job uses 4 CPUs, a two-hour limit
and no explicit memory option.

If a v9 Asimov receipt reports `3c91afa9...` while plotting expects
`35f30ac1...`, version 0.29.1 fixes the cause: the old config omitted
`max_support_logevidence_error` and `min_selection_reweighted_ess_fraction`,
whereas the new config explicitly writes their existing evaluator defaults,
`0.1` and `0.25`. These are equivalent settings, not changed numerical gates.
Both exact hash representations are recognized without editing the saved
receipt. Update the package and rerun the same figure-only command above; no
Asimov analysis, selection shards or nested rerun is needed for this specific
mismatch. Non-default values and genuine science-setting changes still
invalidate the receipt. Analysis-only refresh also checks the saved Asimov
configuration before writing any replacement products or status.

For the December 2026 manuscript, extract `gw_warp_public_v0.31.1.zip` and the
matched `gw_warp_source_data_v0.31.1.zip`. From the extracted code directory run

```bash
python -m gw_warp_nnods.publication_figures \
  --source-data /path/to/data_archive/SourceData \
  --output-dir /path/to/redrawn_figures
```

The command draws all 12 figures from numerical inputs. Its report lists the
source tables by figure and records missing items. The three exact inline
manuscript tables and related CSVs are in `Tables/`. The `Catalogues/`
directory contains parent and network-detected tables with flags for the final
quality selection. Use `gw_warp_release_v0.31.1.json` for matching archive
checksums. End-to-end inference additionally needs the upstream simulation,
production selection inputs, detector environment and computing resources.

### Display order and manuscript source packages

The current TeX contains three main figures, seven Extended Data figures and
two Supplementary figures. `gw_warp_nnods/publication_layout.py` records the
figure assets in TeX order. Validate or assemble a TeX source bundle with

```bash
python -m gw_warp_nnods.manuscript --source /path/to/current.tex
python -m gw_warp_nnods.manuscript --source /path/to/current.tex \
  --pdf /path/to/compiled.pdf --bundle /path/to/manuscript.zip
```

This keeps the existing TeX and collects the referenced figures. Include
bibliography, class or other required companion files with `--include`.
Older data archives retain their own display layouts.

### Controlled recovery residual panels

The Asimov and noisy-M3 warp/flare recovery PDFs, the controlled main recovery
figure and the supplementary recovery curves include a residual strip beneath
each radial profile:

\[
\Delta A(R)=A(R)-A_{\rm injected}(R),\qquad
\Delta h_z(R)=h_z(R)-h_{z,{\rm injected}}(R).
\]

Residuals are **signed physical differences in kpc**, not fractional errors or
sigma-normalized shifts. Blue bands retain the existing pointwise 68% and 95%
credible intervals; the red dashed line marks zero difference. The hatched
limited-support region is carried into the residual strips. All quantiles still
use every nested sample with its original normalized weight, without random
resampling. Subtracting the fixed injected curve does not change interval widths
or any scientific gate.

Residual tick numbers inherit the same font size as the parent profile,
including the manuscript plotting style. Version 0.29.2 also reduces the
profile-to-residual spacing; posterior curves and numerical results are unchanged.

Version 0.29.3 shares Main Figure 2 typography across newly generated paper
figures (10-point axis labels and tick numbers, plain bold panel letters
`a`, `b`, ... without parentheses, and matching posterior blues). Version
0.29.4 restores ED Figure 7's LISA/Network legend inside panel f. Panel e has
a compact upper-left legend ordered weak, quality, LISA, Network; the weak
and quality thresholds refer to sigma_D/D on its x axis. In Fig. 1, the selected map is
labelled with observed coordinates; `R` in the lower count/coverage panels
means simulated true Galactocentric radius, as defined in the caption. No
observed-radius selection cut is introduced. Regenerate the complete cluster
figure set with the existing `submit_final_paper_figures.sh` command. A partial
public Source Data snapshot without original weighted coordinates can only
copy its archived posterior PDFs; the build report lists these explicitly
under `archived_figures_without_style_regeneration` rather than claiming that
their typography was regenerated.

Version 0.29.5 makes the e legend explicit (`weak: >=1`, `quality: <0.3`,
LISA, Network), keeps axis labels at normal weight, and removes redundant
overall titles from ED Figures 1, 3 and 4. External legends in ED Figures 4
and 5 sit six points above the axes text instead of reserving a large blank
top strip. Standalone diagnostic plots can still show their titles.

### Radial support is not a hard detection horizon

Fig. 1c/d describes source counts and azimuthal coverage. Its broad count bins
are not a measurement of the precise 14.9-kpc boundary. The figure-only build
also exports `Tables/radial_support_diagnostics.csv` (and the matching Source
Data table), using the original recovery edges 7.4, 8.9, 10.4, 11.9, 13.4,
14.9 and 16 kpc, without adding a narrow artificial 14.9--15-kpc bin.
The table reports quality-selected counts, counts per kpc and the fraction of
12 equal true-azimuth sectors containing at least eight quality-selected
sources, for the controlled and, when cached, native catalogues. These are
sampling diagnostics, not radial-bin acceptance flags. The native counts are
12, 12, 12, 9, 6 and 5; coverage falls from 6/12 to 5/12 across 14.9 kpc,
consistent with the adopted half-coverage reporting choice. The formal fit
still uses 0 <= R < 16 kpc. Parametric posterior curves borrow information
across radius, so reporting within 14.9 kpc does not make each bin an
independent measurement.

Curve CSV files additionally contain `A_residual_*_kpc` and `h_residual_*_kpc`
for `q2p5`, `q16`, `median`, `q84`, and `q97p5`, plus
`A_abs_median_residual_kpc` and `h_abs_median_residual_kpc`. The latter are the
absolute differences of the posterior medians from injection, **not** estimator
expectation biases or posterior medians of absolute differences.

For a plot-only update, use an existing recovery CSV; no Fisher catalogue,
selection shards, nested sampling or gate regeneration is needed:

```bash
python -m gw_warp_nnods.plots \
  --recovery-table /path/to/noisy_M3_warp_flare_recovery.csv \
  --output /path/to/noisy_M3_warp_flare_recovery_with_residuals.pdf
```

The same command accepts `asimov_M3_warp_flare_recovery.csv`. Normal analysis-only
jobs also produce the new layout and record the recovery-plot version in their
status files. Plot-only redraws do not modify existing status files.

Native morphology figures intentionally do **not** acquire injection residuals:
there is no unique injected 8D truth. A supplementary difference from a
descriptive warp fit would compare different fit domains/estimands, and a flare
difference from the selection-corrected truth-coordinate conditional mode holds
six warp parameters fixed. Such differences must be labelled as reference
differences, not truth-recovery bias. Descriptive MAD thickness and the
likelihood's single-sech2 scale are different estimands and are not a closure
pair.

## Numerical configuration

| Component | Setting |
|---|---:|
| Coordinate integration | 1,024 nodes per event |
| Selection integration | 3,072 nodes per parent |
| Independent RQMC scrambles | 24 |
| Detector-response time grid | 4,096 samples |
| Nested sampling | `nlive=800`, `dlogz=0.2` |
| Selection shards | 64, at most 32 concurrent |

Selection validation reports node-halving, time-grid and RQMC uncertainty
separately. Cross-model evidence uses common-mode cancellation only where its
support contract is satisfied.

## Reproducibility products

Each expensive stage writes a machine-readable status file and a configuration
fingerprint. The current code archive includes code, configurations, tests and
minimal fixture data. Saved manuscript products are in the separate complete
data companion. Raw catalogue segments, multi-gigabyte selection shards,
dynesty checkpoints and cluster logs are excluded from this paired release.

## Historical computational cost

Measured execution times and cluster charges are documented in
[`COMPUTE_BUDGET.md`](COMPUTE_BUDGET.md). The two 10 October billing exports
merge to 214 unique jobs, including early Asimov upstream and selection costs.
Recorded calculations total CNY 7,494 and 2,009 node-hours, grouped in the
Asimov, noisy M3, H0--H3 supplementation and native order. H3/M3 is counted
once. Summed node-hours and elapsed parallel-stage spans remain separate.

| Recorded campaign | Summed node-hours | Charge (CNY) |
|---|---:|---:|
| Asimov closure, including upstream and selection | 729 | 2,531 |
| Noisy M3 | 180 | 804 |
| H0--H3 supplementation, reusing completed M3 | 294 | 1,316 |
| Native recovery and subsequent analysis | 806 | 2,842 |
| **Merged billing exports** | **2,009** | **7,494** |

The user-reported whole-project cost since early July is CNY 13,500. The
remaining CNY 6,006 is attributed to code testing and debugging outside the
exports. Its runtime was not supplied. Document and presentation values use
whole CNY and whole hours. Exact source precision remains in the accounting
data, so rounded components may differ from a rounded total.

These are **historical costs including repeated audits and diagnostic reruns**,
not the price of a minimum successful reproduction. In particular, the Asimov
selection array uses 574 summed node-hours over 26 elapsed hours; the native
array uses 585 summed node-hours over 31 elapsed hours. Increasing concurrency
shortens an array's elapsed span when resources permit, but does not by itself
reduce its summed execution or charge.

For cost-aware use of this package:

- To change plots or regenerate tables, use the analysis-only and paper-figure
  launchers above with the required saved products. They do not rerun Fisher,
  selection shards or nested inference.
- To continue a wall-time-limited nested run, retain its compatible checkpoint
  and use the relevant resume launcher. Do not restart the full upstream DAG.
- To add H0--H2 after noisy M3, reuse M3 and the validated controlled selection
  products through `submit_publication_remaining_models.sh`.
- Run native as its own inference case. Its selection pool, pilot and validation
  are separate costs, not free reuse of the controlled-case selection.

Reusing products always requires compatible configuration fingerprints and
passed scientific gates. The public ZIP alone contains no large checkpoints
or raw selection shards. Full recalculation requires a cluster, the catalogue
inputs and a new resource budget. The accounting does not include any new
foreground, coverage or robustness campaign.

The sanitized ledger and provenance are in `data/compute_*`. Regenerate the
machine-readable accounting without any inference dependencies or job
submission:

```bash
python tools/summarize_compute_budget.py
```

These are historical observations from this cluster, not portable performance
guarantees or a one-pass reproduction quote.

## Minimal source tree and public archive

Version 0.28.5 removes the retired detector-level foreground, repeated-coverage
calibration, exploratory systematics, robustness and input-structure fitting
modules, together with their obsolete launchers/tests. Eight unused
hierarchical/systematics plotting routines are also removed; retained plotting
code and every scientific setting are unchanged. Historical conclusions and
claim boundaries remain documented here and in `COMPUTE_BUDGET.md`.

Version 0.28.6 simplifies new-cluster native M3 submission: operational Slurm
settings are stored in the generated configuration, while explicit memory
requests are removed from every stage. The frozen science fingerprint,
integration data, inference settings and gate criteria are unchanged.

The active workflow remains Asimov closure, noisy M3, controlled H0--H3,
native8/native M3, selection audits, migration and final paper figures. The
native flare/tail/mixture/simulation-age context routines remain because the
the archived single-component manuscript figures require their products. Simulation
age is not a measured GW parameter. Production catalogue, SNR, Fisher,
selection and likelihood sources retain the `60e45b7d...` frozen fingerprint.

Generated results, PPTs, local development assets and historical release
archives are not deleted and are excluded from the public ZIP. Source cleanup
does not reduce the integration-array/parallel-worker memory requirement. See
the [migration resource guide](NATIVE_M3_MIGRATION.md#disk-space-and-running-memory)
for a read-only bundle-size report.

Build the curated release with:

```bash
bash tools/build_public_release.sh
```

The exact allow-list is [`PUBLIC_RELEASE_FILES.txt`](PUBLIC_RELEASE_FILES.txt).
All remaining regression tests are included. When updating an existing cluster
checkout, unpack into a clean code directory if you want the retired files
absent: overlaying a ZIP does not remove old files. Keep scientific output and
transfer-bundle directories intact and retain the intended configuration.

## Claim boundaries

Supported wording includes:

- measurement-likelihood Fisher forecast;
- selection-corrected hierarchical recovery;
- noiseless Asimov hierarchical closure test;
- controlled warp-plus-flare model comparison;
- native age-marginalized effective vertical structure.

The project does not establish calibrated frequentist coverage, estimator
expectation bias, a gravitational-wave stellar-age measurement, a physical
thin/thick-disk decomposition or detector-level foreground evidence.
