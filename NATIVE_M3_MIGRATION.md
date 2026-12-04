# Independent native M3 recovery and migration to another Slurm cluster

## Scientific scope and cost guard

The default native result remains the completed eight-parameter model
`native_twisted_warp_flare`. The optional native M3 recovery applies the
existing six-parameter `matched_static_warp_flare` model to **the same original
native catalogue**, with no new vertical injection and no additional `|Z|` cut:

```text
native8: z0, A0, Rw, beta, phi0, k_phi, h0, Rf
native M3: z0, ln_h_ref, A20, beta, Rw, phiw
```

Native M3 has a constant warp phase and the fixed Uppal-inspired polynomial
flare shape with a fitted normalization. It is not merely native8 with two
parameters removed. Compare the common functions `A(R)`, `phi_w(R)` and `h_z(R)`,
not `A0` against `A20`, or `h0` against `h_ref`. A better-looking curve alone
does not establish that either effective model describes the native tails.

The new workflow never reruns native8, Fisher, detector response or selection
shards. It reuses the **native8** proposal nodes, stored `logq_Z`, full/coarse
detection decisions, normalization counts and the original event coordinate
nodes/weights from the saved likelihood payload. A completed controlled injection
pool must not be substituted. Native M3 receives its own selection-aware pilot,
posterior support, selection audit, formal nested posterior and standalone
native analysis. Native8 authorization is not inherited. The two models each
have their own result directory; producing the 6D result does not rerun 8D.

Unchanged numerical settings:

| Quantity | Setting |
|---|---:|
| Event coordinate integration | 1,024 nodes |
| Frozen selection integration | 3,072 nodes per parent, 24 scrambles |
| Detector time grids in stored pool | 4,096 and 2,048 |
| Native M3 support pilot | `nlive=400`, `dlogz=0.5`, `maxbatch=0` |
| Formal native M3 | `nlive=800`, `dlogz=0.2`, existing dynamic stopping |
| Native posterior-shape node / time / RQMC gates | 0.2 / 0.25 / 0.23 |

The common-mode removal used by the existing native posterior-shape gate is
appropriate for parameter inference. Two individual shape-gate passes do not
validate a difference of absolute evidences. The new products therefore report
**no native M3-versus-8D Bayes factor**. That would need a separate joint
selection-evidence audit. No injected-native truth or closure pass is claimed.

## Completed output and Source Data synchronization, 2026-11-04

The downloaded `native_M3_H3_6D_HUST_program_outputs_only_20261030` output
records a scientifically valid formal six-parameter nested result and an
independent selection posterior-shape gate pass. It retains the original
native heights exactly and uses 13,571 selected sources. The existing
migration and resume instructions below remain the recipe for a new run;
the completed output does not require another inference run for this update.

The matched v0.29.10 data companion adds `SourceData/native_M3/`, containing
the original `native_effective_morphology_curves.csv` and
`native_recovery_status.json`, together with a README and SHA-256 checksums.
The working manuscript deposit has the same subset under
`output/manuscript/latex/source_data/publication/native_M3/`.

Near 12 kpc, native M3 gives A = 0.62 [0.19, 0.96] kpc (16th-84th
percentiles), with a relative half-width of about 62%, compared with about
25% for native8. The effective vertical scales also change substantially.
These results support a morphology-model sensitivity statement, not a native
Bayes-factor ranking, an injected-truth closure claim or a twist detection.
See `MANUSCRIPT_GUIDE.md` for the exact saved-grid comparison and proposed
two-sentence LaTeX addition. The original 15 manuscript-figure inputs and all
numerical production settings remain unchanged.

## Disk space and running memory

Disk/transfer size is not peak RAM. Existing native diagnostic reports give
77,222 input parents, **75,702** parents in the formal `0 <= R < 16 kpc` domain,
and **13,571** quality-selected events. At 3,072 nodes per parent this design
contains **232,556,544** selection nodes before analytic parent compaction.
These are the existing run's counts, not universal catalogue constants.

- One float64 vector over that full design occupies **1.73 GiB**.
- Five float64 plus two int64 selection vectors occupy **12.13 GiB** before
  active-parent compaction; analytically represented stable parents reduce the
  stored payload. This is not a bound on all dataset columns or peak RAM.
- Four float64 event coordinate/weight arrays at 1,024 nodes per event occupy
  about **0.41 GiB**; metadata and working arrays are additional.
- Parquet/NPZ compression changes disk size. The entire transfer also includes
  raw HDF segments, upstream catalogues, selection summaries/audits and tables.
  Their exact sizes cannot be inferred from the implementation hash.

After export, obtain exact inventoried logical file sizes and the payload's
uncompressed NPY-member sizes without loading its arrays:

```bash
python -m gw_warp_nnods.native_reuse footprint \
  --bundle /path/to/pku-workspace/native_reuse_bundle

du -sh /path/to/pku-workspace/native_reuse_bundle
```

The first command reports category totals and the largest payload members. It
reads file sizes and ZIP directory metadata only; it does not load Parquet
tables or numerical arrays. It grants no scientific authorization and does
not replace transfer checksums. NPY-member sizes include small headers and
are not a peak-RAM measurement. `du` instead reports filesystem allocation;
hardlinks, compression and receipt overhead can make these totals differ.
Before export, `native_reuse inventory` reports the required source-file bytes
without recomputing numerical stages, but performs the normal catalogue checks.

Export copies one file at a time and hashes in 8 MiB blocks; it does not load
the likelihood payload or concatenate selection parts. Its RAM is dominated by
the much smaller upstream catalogue checks, not the total bundle size. A copy
needs roughly one additional bundle's logical disk space on the source
filesystem; `--hardlink` avoids that duplicate only on the same filesystem.

Selection validation and nested sampling are much heavier. Validation holds
full/half/coarse views and 24 delete-one-scramble views. Nested `fork` workers
share read-only arrays but allocate sizeable active-node temporaries per
worker. Reducing native8 to M3 does **not** remove these nodes or imply a
proportional memory reduction. A historical 64-worker job reached about
**475 GiB MaxRSS**, but this was not a measured native M3 peak. A roughly
1-TB high-memory node is a conservative starting choice for 64 workers, not a
guarantee; confirm the new site's job memory limits and inspect its measured
MaxRSS. Code cleanup alone cannot make this a laptop-sized calculation.

## What to download from the old cluster

Use **v0.28.4 or later on both clusters** for the original production selection
dataset recorded as package v0.26.2. Version 0.28.2 incorrectly compared
the real native embedding's non-parametric labels with the configured Uppal
injection labels, which could reject an intact native cache before export or
during M3 preflight/final analysis. The corrected native-only checker follows
the labels actually written by `embed_catalogue`; it does not rewrite cached
Parquets, relax scientific gates, or change the frozen numerical implementation
or bundle format. Earlier test fixtures hand-stamped a generic fingerprint;
the migration tests now use the actual native embedding producer.

### Historical selection implementation fingerprint

The production native selection's `manifest.json` and `dataset_plan.json`
record the following implementation fingerprint:

```text
60e45b7d46111ca259ee4f1f9605c6994765a720ca95a11fe01e312b064624ad
```

This SHA256 covers the filename and complete source bytes of `selection.py`,
`selection_dataset.py`, `snr.py`, `fisher.py`, `quality.py`, `tdi_gwspace.py`
and `likelihood.py`, in that order. The v0.27 public-release cleanup relocated
`snr_input_fingerprint` from the optional foreground module into `snr.py`.
That input-cache helper is not used by selection integration, but adding it
changed the complete-source fingerprint to `56ac5e7f...`.

The pre-cleanup `snr.py` was recovered from the original task's source output.
Its SHA256 is
`0c331471a58c746b069a9051f2d81c206a501bdc6fd991c8041489803c0bb118`.
Combining that file with the other six current files exactly reproduces the
recorded production hash. Version 0.28.4 restores these historical bytes and
keeps the input-cache helper, unchanged, in `snr_provenance.py`. Tests pin both
source hashes and the helper's behavior. Detector response, Fisher, selection
nodes, numerical likelihoods and scientific gates are unchanged.

No allowlist, manifest-dependent hash, manifest rewrite or selection rebuild
is used. `package_version: 0.26.2` in old metadata remains correct provenance;
do not change it to the new package version. Before resubmitting export, check:

```bash
python -c 'from gw_warp_nnods.selection_dataset import _implementation_fingerprint; print(_implementation_fingerprint())'
```

It must print the full `60e45...` hash above. This confirms the source snapshot,
not the integrity of every data part; export/preflight still verify the data.
Datasets or transfer bundles actually generated under the distinct
v0.27.0--v0.28.3 `56ac5e7f...` snapshot still fail closed under this release.
Keep those with their matching archived release or audit an explicit migration
separately. Do not substitute either hash into saved metadata.

If a cache still fails, the error reports which cache failed and the expected
versus recorded provenance. Investigate the raw collection, original science
configuration and loader version; do not edit fingerprints or rebuild expensive
stages automatically. A failure in inventory occurs before creation/copying of
the export bundle.

Use the updated code on the old cluster with the environment that read the
completed native run. First list required files and their total byte size:

```bash
cd /path/to/pku-workspace/gw_warp
python -m gw_warp_nnods.native_reuse inventory \
  --config configs/publication_cluster.yaml
```

On the original `wm2` cluster, submit the export as a file-based Slurm job:

```bash
cd /path/to/pku-workspace/gw_warp
mkdir -p logs
sbatch cluster/slurm_native_reuse_export.sbatch \
  configs/publication_cluster.yaml \
  /path/to/pku-workspace/native_reuse_bundle
```

This old-cluster-only exporter uses one CPU and partition-default memory,
because the site's submission filter disables explicit memory requests. It
uses the existing `gwspace_new` Python, submits no numerical pipeline stages
and refuses an existing destination. Unlike the site-neutral M3 launchers,
its account, partition and project defaults intentionally describe the source
cluster. Pass `--hardlink` as a third script argument only when all source
files and the bundle are on the same filesystem and remain immutable.

Export a complete, checksum-verified bundle into a **new** directory:

```bash
python -m gw_warp_nnods.native_reuse export \
  --config configs/publication_cluster.yaml \
  --bundle /path/to/pku-workspace/native_reuse_bundle
```

The default copies the files and needs additional disk space equal to the
bundle size. To avoid duplicating large selection parts on the **same
filesystem**, use `--hardlink` on the export command instead. This shares file
contents with the original run: treat both copies as immutable. A cross-device
hardlink fails rather than silently copying. If export is interrupted, retain
the partial directory for inspection and choose a new destination for retry.

Download the **entire** `native_reuse_bundle` directory. Do not select only the
PDF/CSV analysis directory, only active selection rows, or one shard. Upload
the updated public code ZIP separately. No numerical job is submitted by
inventory, export, configure or check; checksumming large files still incurs
filesystem I/O.

Required bundle contents:

| Files | Why needed |
|---|---|
| Complete 60-segment `LISA_f3_fiducial` HDF collection | Content-based provenance of cached data, independent of the old absolute path |
| `intrinsic.parquet`, `embedded.parquet` | Exact native parent and preserved input geometry |
| `detected_with_errors.parquet` | Exact same observed centres, measurement-likelihood Fisher covariances and quality data |
| Entire finalized native selection `run=...` directory | All summary/audit Parquets, full/coarse decisions, proposal densities, counts, metadata and `_SUCCESS` |
| Native8 nested summary, samples, posterior table and run manifest | Read-only completion/provenance record; not overlaid in standalone M3 figures |
| Native8 `nested/likelihood_payload.npz` | Identical event nodes, empirical-prior weights and selection arrays, avoiding reconstruction under a different numerical environment |
| Native8 `selection_convergence.json` | Archived reference authorization, not a new M3 authorization |
| `source_config.yaml`, `transfer_manifest.json` | Frozen science settings, file checksums and source dependency versions |

The exporter checks the old catalogue/Fisher provenance, native8 completion and
the old native selection gate before making the bundle. It refuses incomplete
or scientifically incompatible source products. The complete HDF collection is
small compared with the merger archives; do not download `WDmergers_*`, FIRE
simulation snapshots, or COSMIC intermediate binary-evolution output.

Not required for this additional native M3 run:

- Asimov products, controlled H0--H3 results or their selection pool;
- old native8 `.save` checkpoints (the likelihood payload **is** required);
- old native support-pilot checkpoints, logs and historical interpretation tests;
- the old Conda environment directory or operating-system binaries.

## Destination folder structure

Use any writable project root on the new cluster. Preserve the bundle's
internal names, especially all `run=...` and `shard=...` names:

```text
work/
├── gw_warp/                         # unzip the updated public code here
│   ├── gw_warp_nnods/
│   ├── cluster/
│   ├── configs/
│   └── requirements-cluster.txt
├── native_reuse_bundle/             # download/upload this directory intact
│   ├── transfer_manifest.json
│   ├── source_config.yaml
│   ├── raw/LISA_f3_fiducial/         # all 60 original HDF segments
│   └── products/native8/
│       ├── intrinsic.parquet
│       ├── embedded.parquet
│       ├── detected_with_errors.parquet
│       ├── nested/                  # 8D tables + run manifest + likelihood_payload.npz
│       └── selection/
│           ├── selection_convergence.json
│           └── injection_pool/run=<fingerprint>/
│               ├── manifest.json
│               ├── _SUCCESS
│               ├── dataset_plan.json
│               └── shard=000/... through shard=063/...
└── gw_warp_outputs/native/lisa_f3_m3/ # created by configure, isolated from 8D
```

The finalized selection manifest already uses relative part paths. Old paths
inside its `root`, shard sidecars and historical manifests remain provenance;
the new reuse-only workflow does not call shard construction/finalization.
**Do not edit fingerprints or `_SUCCESS` to force acceptance.** The frozen
selection/Fisher/likelihood implementation files exactly match the original
production snapshot, so compatible native data retain their recorded fingerprint.
On a compute node, payload preparation checks the old payload's numerical hash
against its original run manifest and verifies the complete frozen science
contract. It reuses every numerical array unchanged and rebinds only the
configuration fingerprint that includes the relocated selection path. The new
run manifest records this narrow metadata change explicitly. This does not
copy the old selection-gate authorization to M3.

When direct transfer is allowed, resumable `rsync -a --partial` between hosts
avoids routing the large bundle through the laptop. Otherwise use the site's
file-transfer service to download/upload the directory. Verify checksums after
transfer; file existence alone is insufficient.

## Configure the new cluster

Activate or create a Linux Python environment, then install the code's Python
dependencies. Reuse-only inference does not call GWSpace detector response, so
rebuilding the old detector binaries is not required for this path. A future
upstream recomputation would require GWSpace and is deliberately blocked here.

```bash
cd /path/to/hust-workspace/projects/gw_warp
python -m pip install -r requirements-cluster.txt
python -m pip install -e . --no-deps

python -m gw_warp_nnods.native_reuse configure \
  --bundle /path/to/hust-workspace/projects/native_reuse_bundle \
  --output-config configs/native_m3_new_cluster.yaml \
  --output-dir /path/to/hust-workspace/projects/gw_warp_outputs/native/lisa_f3_m3 \
  --workers 64
```

`configure` hashes every transferred file, verifies the raw catalogue and
unchanged scientific contract, and creates links to the three original
Parquets. It writes a resolved M3 configuration with absolute **new-cluster**
paths. Neither the old account name nor the old partition/module names are
needed. Existing config/output paths are never overwritten. Run configure only
after the bundle reaches its final destination. If fewer than 64 cores are
available, choose the final worker count here before starting the sampler.

Version 0.28.6 also saves the active Python executable and site-neutral Slurm
settings in the new configuration. Before first submission, edit only this
generated `slurm` section if the new site's defaults are unsuitable:

```yaml
slurm:
  python: /absolute/path/to/your/environment/bin/python
  partition: null
  account: null
  qos: null
  time: '5-00:00:00'
  analysis_time: '02:00:00'
```

The `python` value is filled automatically with the interpreter used by
`configure`; retain that actual path rather than the illustrative path above.
Replace `partition`, `account` and `qos` with the new site's real names when
required. `null` omits that submission option and leaves the choice to the
site. No new-cluster partition name is assumed. The optional configure flags
`--partition`, `--account`, `--qos` and `--time-limit` can save those choices
directly instead of editing YAML. Slurm settings are operational metadata, not
part of the frozen scientific contract; do not change the bundle itself.

If `configs/native_m3_new_cluster.yaml` already exists from an earlier release,
do not rerun configure or recreate its output directory. The updated launcher
accepts it unchanged, using the active Python and site defaults when `slurm`
is absent. Alternatively add only the section above to that existing config.

The old native8 runtime versions are recorded in `transfer_manifest.json`.
Using `dynesty==3.0.0` matches the historical sampler shown in the job logs;
once the new 6D checkpoint exists, keep its Python/dependency environment and
sampler/worker settings stable when resuming. Do not restore an 8D checkpoint
into the 6D run.

Routine, non-mutating preflight:

```bash
python -m gw_warp_nnods.native_reuse check \
  --config configs/native_m3_new_cluster.yaml
```

Add `--full` to rehash every selection Parquet and the saved payload after a suspected transfer
or storage problem. Routine checks verify metadata/checksum markers and part
sizes without repeatedly streaming all large Parquets/NPZs. Payload preparation
additionally verifies the numerical arrays against the original payload hash.

## Submit only new M3 work

With the site choices saved once in the generated configuration, submission
requires no resource-variable exports:

```bash
cd /path/to/hust-workspace/projects/gw_warp
bash cluster/submit_native_m3_comparison.sh \
  configs/native_m3_new_cluster.yaml
```

The launcher never supplies `--mem`, `--mem-per-cpu` or `--mem-per-gpu`, including
the final analysis job. It removes inherited `SBATCH_MEM_PER_NODE`,
`SBATCH_MEM_PER_CPU` and `SBATCH_MEM_PER_GPU` submission defaults, and ignores
the retired `GW_WARP_MEM` and `GW_WARP_ANALYSIS_MEM` variables. Memory follows
the site's partition/account policy, as on the old cluster.

**Omitting a memory request does not allocate all node RAM or guarantee enough
memory.** Existing formal jobs used a 1-TB-class node; reducing dimension does
not proportionally reduce the large coordinate/selection arrays or worker
memory. Confirm the new site's partition memory policy before starting. A
per-CPU default is especially relevant because the final analysis job uses
one CPU, with `analysis_time: '02:00:00'`, and receives no special memory
allocation. Use an appropriate high-memory partition or ask the administrator
about its policy rather than assuming a whole-node allocation.

The requested sampling CPU count follows the generated configuration. Project
location and Python are resolved automatically. Optional non-memory
`GW_WARP_PYTHON`, `GW_WARP_PARTITION`, `GW_WARP_ACCOUNT`, `GW_WARP_QOS` and
`GW_WARP_TIME` overrides remain available, but are not required for routine
submission. No hard-coded old-cluster module load or Conda prefix appears in
these two new launchers. The historical `comparison` launcher/worker filenames
are retained for compatibility; they do not request a Bayes-factor calculation
or default to an 8D--6D overlay.

Dependency chain:

```text
new M3 selection-aware pilot
  -> new M3 selection_validate
  -> new M3 nested_prepare
  -> new M3 nested + combine
  -> standalone M3 native_analysis (parameters, curves, morphology, status)
```

The launcher records job IDs in the new output's `native_M3_jobs.tsv` and
refuses duplicate active submissions. If a gate fails, inspect its JSON before
proceeding. No threshold is automatically relaxed and no missing pool is
automatically rebuilt.

## Resume without repeating expensive stages

After correcting a validation issue, resume from the relevant **new M3** stage:

```bash
bash cluster/submit_native_m3_comparison.sh configs/native_m3_new_cluster.yaml validate
```

If formal M3 reaches the new site's time limit, keep its entire new output
directory, payload, manifest and `.save` checkpoint. Resume only nested and
analysis in the same Python/dependency environment and with unchanged worker
settings. The saved `slurm` section still applies, so no resource exports are
needed:

```bash
GW_WARP_CANCEL_STALE_DEPENDENCIES=1 \
bash cluster/submit_native_m3_comparison.sh \
  configs/native_m3_new_cluster.yaml nested
```

The opt-in flag cancels **only this M3 workflow's recorded pending jobs with
`DependencyNeverSatisfied`**, then resubmits the remaining chain. It never
cancels running jobs or unrelated/native8 jobs. A pending job with another
reason blocks submission rather than being silently duplicated.

For plotting-only regeneration after M3 completion:

```bash
bash cluster/submit_native_m3_comparison.sh configs/native_m3_new_cluster.yaml analysis
```

New default products are under `gw_warp_outputs/native/lisa_f3_m3/native_analysis/`,
matching the existing 8D native result-presentation layout:

- `native_effective_morphology_comparison.pdf`: M3's own four-panel native result,
  not a two-model overlay;
- `native_effective_parameter_marginals.pdf`: all six M3 parameters, weighted
  histograms, black posterior medians, three blue credible bands, no artificial
  native truth lines;
- `native_posterior_parameter_summary.csv`: six parameters and weighted quantiles;
- `native_effective_morphology_curves.csv`: weighted warp-amplitude, constant-phase
  and polynomial-flare posterior curves;
- `native_parent_descriptive_binned.csv`, `native_population_layers.csv`: the
  original-coordinate parent, SNR-detected and quality-selected descriptions;
- `native_input_integrity.json`, `native_recovery_status.json`, `CAPTION.txt`.

The four panels keep the previous native analysis logic: (a) warp amplitude,
(b) warp phase, (c) selection imprint on descriptive MAD thickness and (d)
the selection-conditioned effective single-sech2 flare. The descriptive red
lines connect original-coordinate bins, only between supported bin centres;
no 8D descriptive fit is imposed on M3. Panel (d) shows the formal M3 posterior
alone. The old 8D selection-corrected truth-coordinate h0/Rf mode is specific
to its exponential flare and must not be used as a reference for M3's fixed
polynomial flare. Obtaining that additional M3-specific likelihood reference
would require a separate diagnostic, not a copied 8D orange line. Historical
age/mixture/debugging diagnostics are not automatically repeated.

The same plotting-only entry point is available through the pipeline:

```bash
python -m gw_warp_nnods.main \
  --config configs/native_m3_new_cluster.yaml --stage native_analysis
```

Use the Slurm analysis submission above on the cluster; the direct Python
command is useful inside an existing compute allocation. The optional
`native_model_comparison` utility remains available for a later curve overlay,
but is not run by this workflow and does not produce native Bayes factors.

Both models use the same formal `0 <= R < 16 kpc` domain, while each figure
shows the common outer-disk interval `7.4 <= R < 16 kpc`. Phase appears only
where the relevant posterior-median amplitude exceeds the existing 0.15-kpc
display threshold. Bands use all weighted nested samples, not a random
resample. No age inference or historical diagnostic rerun is added.

The historical native selection shards cost about CNY 1,872, versus CNY 578
for formal native8 nested. Reusing the original immutable data targets that
large avoidable cost; it does not guarantee the new model's selection gates
will pass or establish the new site's price or runtime.
