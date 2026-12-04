# Code and data release v0.31.1

This release corresponds to the December 2026 manuscript on Galactic warp
tomography with double white dwarfs. It includes the completed native 10D
two-component inference and the single-component 8D and restricted 6D fits.
The release index records the manuscript SHA-256 and the matching archives.
This version updates Figure 1 with the warp and flare schematic and synchronizes
the labels in Figure 3, Extended Data Figure 7 and Supplementary Figure 1.
It reuses the validated catalogue, posterior and audit data from v0.31.0.

## Files

- `gw_warp_public_v0.31.1.zip` contains the analysis and plotting code,
  configurations, launchers, tests and reproducibility instructions.
- `gw_warp_source_data_v0.31.1.zip` contains the numerical inputs to all
  12 figures, the three printed Supplementary tables, the controlled and
  native mock catalogues, the weighted posteriors and the audit receipts.
- `gw_warp_figures_v0.31.1.zip` contains the exact 12 PDFs referenced by the
  reviewed TeX, with a manifest in manuscript order.
- `gw_warp_release_v0.31.1.json` and `SHA256SUMS_v0.31.1.txt` link the files
  by version and SHA-256. The release-validation JSON records the checks.

The results and completeness of earlier versions are recorded in their
respective archives.

## Reproduce the figures

Extract the code and data archives into separate directories. In the code
directory, install the project and run the saved-result plotting command.

```bash
python -m pip install -e .
python -m gw_warp_nnods.publication_figures \
  --source-data /path/to/data_archive/SourceData \
  --output-dir /path/to/redrawn_figures
```

The report should list 3 main, 7 Extended Data and 2 Supplementary figures,
with empty missing-input and archived-PDF lists. `figure_manifest.csv` links
each figure to its numerical inputs. Figure asset filenames follow the TeX.
The current Supplementary Fig. 1 and Fig. 2 assets have retained filenames
starting with `Supp_Figure2` and `Supp_Figure3`, respectively.

## Scientific data and provenance

The mock catalogues are derived from the version-1 `LISA_f3_fiducial.tar.gz`
population by Kremer, Breivik and Ye, distributed under CC BY 4.0.
[Upstream Zenodo dataset](https://doi.org/10.5281/zenodo.19615369)

`SourceData/` contains the original weighted posterior samples for the native
10D, 8D and 6D fits. It also contains the pointwise curves, common $H_{68}$
comparisons, pre-selection parent bins, matched-bin residuals, vertical CDFs,
tail checks and the numerical inputs for the controlled case. `Tables/`
contains the exact three inline LaTeX tables and the accompanying CSVs.

The 10D event-integral check compares 1,024 with 8,192 nodes per source at
64 formal-posterior support points. The maximum centred shifts in nats are
0.103 (event), 0.067 (selection nodes) and 0.225 (response time grid). The
largest RQMC 95% half-width is 0.098 nat. The data include the passing audit,
the selected-source exact-coordinate joint modes and full-parent projections.
The evidence comparison reported in the manuscript uses the controlled case.

`Catalogues/` provides the two mock populations in the latent domain
`0 <= R < 16 kpc`. Each has a parent table and a network-detected table. The
`quality_selected` field identifies the sources used by the inference. The
detected tables include true and noisy coordinates and the position-likelihood
covariance elements. See the included catalogue manifest and field guide.

The archives support independent redraw of the paper and reuse of the saved
catalogues and results. End-to-end regeneration also requires the upstream
population, detector environment, production selection inputs or their
regeneration, and the computing resources described in `README.md` and
`NATIVE_P0_HUST.md`.
