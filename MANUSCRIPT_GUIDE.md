# Warp-focused manuscript and figure map

## Current manuscript and v0.31.1 release

The manuscript has three main figures, seven Extended Data figures, two
Supplementary figures and three inline Supplementary tables. Main Fig. 1
opens with a warp and flare schematic in panel a, followed by the DWD maps
in panels b and c and the radial summaries in panels d and e. Main Fig. 3
shows 10D and 8D posteriors and residuals against pre-selection parent bins.
ED Fig. 6 compares the native posteriors with exact selected-coordinate modes.
ED Fig. 7 presents the Asimov and formal native 10D selection audits and the
controlled evidence allowances. Supplementary Fig. 1 shows the 10D, 8D and
6D amplitude precision. Supplementary Fig. 2 compares the cumulative height
profiles in the five primary parent bins.

The versioned data companion includes the weighted posterior samples for all
three native fits, four exact-coordinate reference fits, the 10D formal audit
and the plotted tables. `Catalogues/` includes the controlled and native mock
parent and network-detected tables. The archive manifest pins the current
manuscript and code hashes. [Release and redraw instructions](PUBLIC_RELEASE.md)

## Earlier drafting and workflow notes

The discussion below records the earlier single-component manuscript and its
historical figure numbering. Use the release instructions above for the
current manuscript.

## Scientific claim

Suggested title: **Gravitational-wave tomography of the Galactic compact-binary
warp**. The abstract and opening Results must state that this is a forecast
using simulated double white dwarf (DWD) populations and an assumed future
LISA--TianQin--Taiji network, rather than an observation of the real Galaxy.

Recommended central statement:

> Under the adopted population and detector assumptions, resolved double white
> dwarfs constrain radial warp morphology through selection-corrected,
> coordinate-marginalized inference. Their vertical-scale constraints describe
> a model-dependent effective population structure.

The FIRE+COSMIC native catalogue is one physically motivated simulated
population. Its preserved XYZ coordinates are simulation truth, not Milky Way
truth. The controlled branch tests recovery of a deliberately constructed
morphology. The native branch tests interpretation under a more complex
population; its descriptive projection is not a uniquely injected 8D truth.

## Earlier single-component abstract

Electromagnetic surveys reveal a warped and flared Galactic disk whose shape varies between stellar tracers. Double white dwarf binaries offer an extinction-independent gravitational-wave view of a different population. We forecast how a future LISA-TianQin-Taiji network could map the outer disk's bend, accounting for errors in binary positions and for which sources are detectable. Tests with a prescribed disk warp recover its input shape. At 12 kpc from the Galactic center, the bend's amplitude is constrained with statistical uncertainties of 4.4% in a controlled disk and about 25% in a more complex simulated binary population, within the adopted models. The bend's orientation and its change with radius are less well constrained. These results demonstrate the potential of gravitational waves to map the Galactic warp through a complementary stellar population.

## Article sequence

The current draft follows the common structure of the author-supplied examples
[Huang et al.](https://arxiv.org/html/2407.00319v1) and
[Dong et al.](https://arxiv.org/html/2502.01093v1): a single-paragraph Abstract,
then continuous main text **without displayed Introduction, Results or
Discussion headings**, followed by one Methods section with bold run-in topic
headings. The sequence below describes the narrative, not separate main-text
sections. Preserve short transitions between its stages.

After Methods, use Data availability, Code availability, Acknowledgements,
Author contributions, Competing interests, References, Extended Data, and
Supplementary Information. This back-matter order follows the first example;
the two reference manuscripts differ in their declaration order, so this is an
authoring choice rather than a claim of a universal journal requirement.
Supplementary Information has a contents line for Tables 1–2 and Figures 1–4.
The structure source comparison is recorded in the manuscript directory as
`STRUCTURE_REVISION_2026-10-24.md`.

1. Opening: begin with electromagnetic warp/flare observations (Cepheid geometry, precession studies and red-clump flaring/asymmetry), then motivate an extinction-independent DWD population tracer. Retain the slide-5 prior-work context (Korol 2019 disk/bulge, Wilhelm 2021 bar, Breivik 2020 unresolved foreground, Zhao 2026 position-error hierarchical inference). Pose the specific question of radial warp inference under coordinate uncertainty and selection. Explain controlled/native validation; keep the removed age-mixture refits in the internal archive. Do not claim first Galactic-structure inference or require DWDs to reproduce an electromagnetic tracer.
2. Spatial information and selection: introduce Fig. 1 and the
   simulation domain, the common data/selection quality mask and the supported
   radial interval. Retained counts or geometry coverage are not alpha(Theta).
3. Controlled reconstruction: Fig. 2 gives credible curves and signed
   residuals. State one noisy realization, not calibrated coverage. Mention
   Asimov in the text and place its complete diagnostics in Extended Data.
4. Native warp: Fig. 3 gives amplitude and phase constraints. Report
   credible widths at representative radii. A nonzero k_phi posterior median
   does not by itself establish a twist detection. Refer to Extended Data for
   effective vertical structure and its distinct descriptive reference.
5. Discussion: population-specific GW tomography; conditional precision versus
   accuracy; assumptions in the empirical parent distribution and Fisher
   likelihood; implications and limits of effective vertical structure.
6. Methods: catalogue provenance and cuts, likelihood and priors, matching data
   and selection masks, numerical integration, nested sampling, diagnostics,
   data/code availability. The compute budget is a reproducibility detail.

## Main and supporting display items

New figures share Main Figure 2 typography and unparenthesized bold panel
letters. Fig. 1a/b use Galactic-center polar count maps, with phi=0 at +X,
increasing counterclockwise, and the Sun at phi=180 degrees and R=8.178 kpc.
The 32 by 36 cells retain the original 0.5-kpc and 10-degree edges and shared
logarithmic count color scale. Counts per cell are not surface density because
cell area increases with R. The polar projection is a display change, not an
inference or coordinate-frame change. In Fig. 1, lower-panel `R` denotes simulated true Galactocentric
radius for diagnostic bins, while the selected map uses `R_obs`/`phi_obs`.
The distinction belongs in the caption and is not an observed-radius cut.
The Sun uses a yellow circle with a black outline. Radial tick labels have
white outlines. Figure 1a/b titles are one line with parenthesized coordinates;
the GC text is below/right of the origin. Titles, polar ticks, colorbar and
lower-panel axes use 12 pt. Figure 1c/d have 11-pt single-column inset legends
at lower left, and d places its 11-pt coverage/count description below its legend.
Main Figures 2/3 use a shared 10-pt single-column legend inside the left panel,
matching their axis labels. All manuscript legends have transparent backgrounds.
Headroom is calculated over the individual legend text/handle footprints;
the profile panels are modestly taller. No plotted values are rescaled. The legacy
supporting-figure recovery legend remains the default for other callers.
Table 1 uses normalsize to match manuscript body text, with wrapping columns.
ED Figure 1 uses compact upper-left legends in panels e/f, with e ordered
`weak: >=1`, `cut: <0.3`, LISA, Network and f retaining LISA/Network.
Panel e remains a distance-error CDF. Panel f adds hatched All cuts bars after
the three distance-only thresholds. The common denominator is 19,210 sources
detected by LISA before quality cuts: full selection retains 3,884 (20%)
with LISA and 12,213 (64%) with the network. The distance-only values remain
3,912 (20.4%) and 12,278 (63.9%). The complete requirements use each detector's
fdot/distance errors, clipped-mode counts and derivative-step convergence.
Use ED1f for the full-cut statement in the main text. The overall network
fraction 13,912/30,197=46.1% has a different denominator. Source counts do not
measure a morphology-posterior precision ratio. The public Source Data contains
all diagnostics, the exact bar-count table and cut configuration. Blue ratio
bands in a--d summarize central 68% scatter across sources, not morphology
posterior credible intervals.

ED Figures 2, 4 and 5 omit redundant overall titles; identify each figure in
its caption instead. The pair-specific headings in ED5 may remain. The shared
legends in ED5/6 sit six points above the axes text. Axis labels have normal
weight; only panel letters are bold.

### Methods wording for the radial reporting boundary

"The hierarchical analysis uses the simulated latent domain
0 <= R < 16 kpc. We adopt R < 14.9 kpc as the primary reporting interval,
aligned with a pre-defined radial-bin edge, and display the outer 1.1 kpc as
limited-support, model-dependent continuation. This is a reporting choice,
not an inferred detection horizon or a guarantee of local non-parametric
identifiability. Source counts and azimuthal coverage are reported separately;
the parametric posterior can borrow information across radius."

Use Fig. 1c/d together with `Tables/radial_support_diagnostics.csv`. The fine
outer-disk bins differ from Fig. 1's broader count bins. Divide each bin into
12 equal sectors in true azimuth; a sector contributes to coverage when it
contains at least eight quality-selected sources. Native supported-sector
counts are 12, 12, 12, 9, 6 and 5 for edges [7.4,8.9,10.4,11.9,13.4,14.9,16]
kpc. Thus the adopted 14.9-kpc reporting edge is consistent with the fine-bin
half-coverage diagnostic. Counts and fractions are descriptive: they do not
accept/reject radial bins or restrict the likelihood. Native phase also uses
its amplitude-support requirement.

Figure 1d displays a gray dashed 50% coverage reference. Its broad-bin points
and connecting lines are a visual guide; an interpolated crossing does not
estimate the radial reporting boundary. Keep the configured boundary at
14.9 kpc and the full latent fit domain at 0 <= R < 16 kpc.

Figure 1a/b uses a fine **display grid**: 32 radial bins of 0.5 kpc by
36 azimuth bins of 10 degrees. The heat maps share one logarithmic color
normalization and one colorbar to the right of b; a has no separate colorbar
or colorbar label. Keep the layout compact while separating the top-row phi labels: use 1-pt y-label padding in a/b and constrained-layout wspace=0.06.
Figure 1d recomputes coverage on a separate
**counting grid** of 12 azimuth sectors of 30 degrees, within the broader
true-radius intervals [0,4,6,8,10,12,15,16] kpc. Its denominator 12 refers to
these sectors, with at least eight quality-selected sources in a supported
sector; it is not a count of colored heat-map pixels. Panel b uses observed
coordinates, whereas d uses true coordinates. Keep both grid sizes visible
in the figure and explain the distinction in the caption. These panels use
the controlled tracer catalogue; the native count audit is reported separately.

### Symmetry assumptions and the Uppal template

The controlled/M3 cubic flare template uses the north-plus-south **Combined**
coefficients in Uppal et al. (2024), equation 13 and Table 3, with one fitted
normalization. It does not use their separate northern/southern fits. The
paper's vertical profile is exponential; the pipeline uses sech2, so importing
the radial template does not make the profile scale heights physically equal.
Native8 instead fits its own exponential radial scale law. Both likelihoods
are reflection-symmetric about the **local warped midplane**, with one scale
on either side, and use a single m=1 warp with equal opposite-lobe amplitudes
relative to z0 at each radius. Radial phase twist does not fit independent
northern/southern warp strengths. Original native coordinates are preserved;
unequal counts above/below the Galactic plane can arise from warp and selection.
Do not claim hemisphere-specific recovery or that symmetric controlled closure
calibrates omitted asymmetry. Such model uncertainty is outside the reported
statistical credible intervals.

| File | Content |
|---|---|
| Main/Figure1_DWD_warp_tracers.pdf | Galactic-center polar parent/selected count maps, radial counts and true-coordinate coverage. |
| Main/Figure2_noisy_M3_reconstruction.pdf | Recovery of a prescribed warp/flare with signed residuals. |
| Main/Figure3_native_warp.pdf | Warp amplitude and orientation in the original simulated population. |
| ExtendedData/ED_Figure1_source_quality_and_network.pdf | Paired Network/LISA distance and position information. |
| ExtendedData/ED_Figure2_Asimov_parameter_closure.pdf | Idealized-test parameter recovery. |
| ExtendedData/ED_Figure3_Asimov_recovery.pdf | Idealized-test curve recovery and signed residuals. |
| ExtendedData/ED_Figure4_noisy_M3_marginals.pdf | Parameter distributions for the noisy controlled test. |
| ExtendedData/ED_Figure5_noisy_M3_joint_posteriors.pdf | Correlations between controlled warp parameters. |
| ExtendedData/ED_Figure6_native_parameter_marginals.pdf | Parameters for the original simulated population. |
| ExtendedData/ED_Figure7_native_vertical_estimands.pdf | Descriptive and fitted disk thickness; matched conditional reference. |
| ExtendedData/ED_Figure8_selection_numerical_audits.pdf | Numerical integration and model-comparison audits. |
| Supplement/Supp_Figure1_H0_H3_model_comparison.pdf | Controlled H0--H3 model comparison with full numerical allowances. |
| Supplement/Supp_Figure2_conditional_warp_precision.pdf | Warp-amplitude precision versus radius; different populations/models. |
| Supplement/Supp_Figure3_vertical_tail_adequacy.pdf | Truth-coordinate vertical-tail adequacy; no formal alternative GW model fit. |
| Supplement/Supp_Figure4_simulation_age_context.pdf | Simulation-age and selection context; no GW age inference. |

This is an organization choice, not a requirement to fill all journal slots.
Extended Data items must be cited from the main text. The H0--H3 comparison can
remain Supplementary, as chosen for this manuscript.

## Precision, recovery difference and numerical error

Tables/conditional_precision_by_radius.csv contains
`halfwidth68 = (q84 - q16)/2`. The representative table uses the **nearest saved
grid node** at requested radii 10, 12 and 14 kpc and records the actual R. No
posterior samples or quantiles are reconstructed from a PDF. Relative widths
are omitted if q16 <= 0, the median is zero, or support is insufficient. Phase
is reported in radians rather than as a fractional error.

The representative results near 12 kpc are:

| Case | Warp A [kpc], median [q16,q84] | Relative half-width | h_z [kpc], median [q16,q84] |
|---|---|---:|---|
| Controlled noisy M3 | 0.751 [0.718,0.785] | 4.4% | 0.640 [0.635,0.645] |
| Native8 | 0.666 [0.498,0.833] | 25.1% | 3.949 [3.845,4.058] |

Controlled flare fixes the polynomial radial shape and fits its normalization;
the narrow height interval is not an independent measurement of the entire
flare shape. Native h_z is an effective exponential single-sech2 scale. The
fixed empirical p0(R,phi|f,Mc_GW) is not inferred jointly with morphology.
Population-model uncertainty, model inadequacy and all instrumental systematics
are not included in the plotted statistical credible bands. Do not add these
unmeasured contributions in quadrature or label the statistical width total
error. A narrow posterior can still have model-dependent interpretation.

An injected-curve residual measures recovery difference in that particular
mock. MAD thickness and the native likelihood scale have different estimands.
The conditional truth-coordinate effective mode holds six warp parameters
fixed; it is not an independent full-8D reference posterior. Lack of age
information limits component interpretation; it does not prove that a bulk
DWD flare can never be measured.

Node/time/RQMC audits constrain numerical integration. Cross-model decision
robustness is reported separately from absolute precision. Preserve the full
evidence budget and the statement that not all cross-model absolute-precision
gates passed. The completed native M3 (6D) result is now available as a separate
model-sensitivity check in `SourceData/native_M3/`. The original 15-figure set
continues to use the native8 inputs; no native6D--8D Bayes factor is authorized.

### Completed native M3 model-sensitivity check, 2026-11-04

The supplied 2026-10-30 HUST output has a scientifically valid formal nested
posterior, preserved native coordinates, selection correction and its own
selection posterior-shape gate. It reuses the frozen native8 numerical inputs
and fits the same 13,571 selected binaries over `0 <= R < 16 kpc`.

At the common saved grid point R = 11.986666666666668 kpc:

| Quantity | Native8 | Native M3 (6D) |
|---|---:|---:|
| A median [q16, q84], kpc | 0.666 [0.498, 0.833] | 0.621 [0.190, 0.961] |
| Relative amplitude half-width | 25.1% | 62.0% |
| Effective h_z median [q16, q84], kpc | 3.949 [3.845, 4.058] | 7.214 [7.155, 7.276] |

The relative half-width is `(q84 - q16) / (2 * median)`. M3 changes both the
radial phase law and the radial flare shape, so this check does not identify
which assumption causes the differences. The effective single-sech2 scales
are model conditional; a narrow interval under a fixed flare shape is not a
calibration of population-model accuracy. This check is not an alternative
vertical-profile inference or a native injected-truth closure test.

The existing controlled 4.4% and native8 25% values may be retained with their
model-conditional interpretation. Suggested addition after the native
amplitude result, for the author to insert into the current manuscript:

```latex
As a model-sensitivity check, fitting the same native catalogue with the
six-parameter M3 model, which assumes a radius-independent warp phase
and a fixed polynomial flare shape, yields
$A(R\simeq12\,\mathrm{kpc})=0.62^{+0.34}_{-0.43}\,\mathrm{kpc}$
(16th--84th percentile interval), with a relative half-width of about 62\%.
The compatible amplitude estimates, broader uncertainty and substantially
different effective vertical scales underscore that the quoted native
precision is conditional on the adopted morphology model.
```

The companion contains `native_effective_morphology_curves.csv` and the
unchanged original `native_recovery_status.json`, with a README and checksums.
This is a two-file subset of the completed M3 output, not a complete M3 raw
inference or posterior-redraw deposit. No native evidence ranking or twist
detection is inferred. No manuscript prose or scientific inference is
automatically changed by this source-data synchronization.

## Old-cluster analysis-only submission

After syncing the public source update to the old cluster:

```bash
cd /path/to/pku-workspace/gw_warp
bash cluster/submit_final_paper_figures.sh configs/publication_cluster.yaml
```

This 4-CPU, two-hour-limit job requests no explicit memory option. It reads
completed, validated scientific inputs. Missing caches or original curve tables
cause an actionable error; the paperfigs stage never repairs or rebuilds
scientific inputs. It writes Main/, ExtendedData/, Supplement/, Tables/,
SourceData/, captions, an input manifest with SHA256 checksums, and
`gw_warp_source_data.zip`. Existing paper_figures are moved to a timestamped
archive only after the new build succeeds.

The complete Source Data deposit retains morphology coordinates and log weights
from the original Asimov/noisy/native nested samples as compact compressed CSVs,
without posterior resampling. Marginals and joint posteriors can therefore be
redrawn from numerical data. The initial partial snapshot uses archived PDFs
where those original samples are not locally available and labels that
limitation in its manifest.

The original Asimov curve table and closure CSV must be taken from the cluster
analysis directory. If absent, run the existing Asimov **analysis-only** job on
completed nested samples. Never use the presentation's vector-PDF reconstruction
as paper Source Data.

## AI-use disclosure and author contributions

Methods ends with Use of AI-assisted tools, followed by Data availability. Disclose code generation/debugging/refactoring and manuscript drafting/editing, while stating the researcher's conception, design, direction, implementation review, validation and scientific judgement. Author contributions records the actual lead researcher roles separately. Fill [XX], actual tool/model identifiers and usage dates, institutional HPC details and co-author roles before submission; do not invent missing metadata. See `AI_DISCLOSURE_REVISION_2026-10-25.md` in the manuscript directory.

## October 2026 submission format

No line numbers. Explain the warp's bending height and orientation in the abstract/main text, keeping detailed inference terminology and equations in Methods. Keep 3 main + 8 Extended Data + 4 Supplementary figures and 2 Supplementary tables. Former Supplementary Figures 5-6, their auxiliary age-mixture refits and Tables 3-4 are removed from the submission; preserve them as internal archived results. The 5.6% effective-thickness sentence is removed. The retained warp-precision plot is Supplementary Figure 2 in v0.29.6. See `PHYSICAL_NARRATIVE_REVISION_2026-10-25.md`. These current instructions supersede the earlier narrative-priority notes.

## Display order and safe packaging, v0.29.6

`gw_warp_nnods/publication_layout.py` is the display-order registry. Main figures stay 1-3. ED 1 is measurement quality, ED 2-5 controlled recovery, ED 6-7 original-population parameters/thickness, and ED 8 numerical audits. Supplement 1 is model comparison, 2 warp precision, 3 tails and 4 age context. Tables retain the production settings in Methods and controlled parameter/evidence tables in Supplement. Main figure barriers keep a later results stage from passing an earlier figure.

Validate an edited manuscript before packaging:

```bash
python -m gw_warp_nnods.manuscript --source /path/to/current.tex
python -m gw_warp_nnods.manuscript --source /path/to/current.tex \
  --pdf /path/to/compiled.pdf --bundle /path/to/manuscript.zip
```

The package contains the referenced 15 figure assets and two table fragments. Add other derived-data or provenance paths explicitly with repeated `--include` options. The tool preserves the authored TeX, checks first-citation/display order and refuses retired/unreferenced figure or table includes. It never regenerates text or runs inference. The historical `refresh_draft_assets_2026-10-24.py` now delegates to this validator/packager. Complete and partial Source Data redraws share the registry; missing inputs remain explicit. Use a new redraw directory when changing figure numbering.

This is a display/release update. Detector response, catalogue selection, likelihoods, priors, numerical production settings, scientific cache contracts and recorded inference results are unchanged.

## Two-column draft and reproduction scope, v0.29.7

The current manuscript uses two columns for the main narrative, Methods and
References, with a spanning title/abstract and three spanning main figures.
Extended Data and Supplementary figures retain full-width pages. The short
production-settings table fits one column. Display numbering is unchanged.
The validator accepts both `figure` and `figure*`, with matching environment
ends, and applies the same asset/order checks to each.

Public v0.29.6 was tested with the complete `source_data/publication` from the
manuscript source bundle: all 15 figures rendered from numerical inputs, with
no missing figures or archived-PDF fallbacks. Historical public ZIPs through
v0.29.7 contained a partial snapshot: 11 outputs included 7 numerical redraws
and 4 archived PDF copies. That subset could not generate the missing four
displays. Release v0.30.6 used its separately packaged data companion.

All paper-table inputs exist: settings in `configs/publication_cluster.yaml`,
controlled parameter diagnostics in `noisy/noisy_M3_parameter_diagnostics.csv`
and controlled evidence in `evidence/H0_H3_model_comparison.csv`. The public
plotting command does not typeset the three paper tables. Their exact TeX is
in the manuscript source (settings inline; two Supplementary table fragments).
Re-running inference from raw catalogues also needs the separately obtained
catalogue files, detector dependency and an appropriate compute budget. A
successful 15-figure redraw is not a new test of the full expensive pipeline.
