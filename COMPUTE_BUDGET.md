# Measured compute budget

## Planned native P0 additions (2026-11-06; not incurred charges)

The v0.30.0 adapter adds joint native8 true-coordinate references, a 10D
two-profile GW posterior, independent selection/coordinate audits and a direct
formal-posterior postcheck. Frozen donor inputs are reused. For an initial
64-CPU high-memory allocation, reserve approximately 300–750 node-hours;
an optional full native8 true-coordinate posterior adds a planning allowance
of 100–250 node-hours. These are forecasts, not measured runs or a HUST tariff.
Use the new pilot's actual calls and allocation time to revise the estimate.
Details and resume commands: `NATIVE_P0_HUST.md`.

## Historical measured ledger

The public ledger merges two exports dated 10 October 2026:
`job_record-2026_10_10 15_40_21.xlsx` (140 jobs) and
`job_record-2026_10_10 16_07_01.csv` (74 supplementary early Asimov jobs).
There are **214 unique jobs**, with 190 positive execution times and no
overlapping job IDs. The supplementary export includes Asimov upstream,
selection preparation, 64 shards, finalize, two audits and nested preparation.

The [sanitized ledger](data/compute_job_ledger.csv),
[source provenance](data/compute_ledger_provenance.json), and
[recomputed summary](data/compute_budget_summary.json) retain exact source
values for reconciliation. This document and the presentation display money
as whole CNY and duration as whole hours, rounded after aggregation. Rounded
components can differ from a rounded total by one CNY or one hour.

## Whole-project allocation

The user reports **CNY 13,500** for the project from early July 2026 through
10 October 2026. Formal publication-parameter calculations began in late
August. Per the user's attribution rule, all spending outside the two merged
exports belongs to **code testing and debugging**.

| Category | Charge (CNY) | Runtime available? |
|---|---:|---|
| Recorded production-era calculations | 7,494 | 2,009 summed node-hours |
| Code testing and debugging outside the exports | 6,006 | Not recorded |
| **Whole project, user-reported** | **13,500** | Total runtime unavailable |

The testing/debugging amount is the residual of the user-reported total minus
the exact merged charges, calculated before rounding. It is an attribution,
not a reconstruction of unprovided job records. No testing runtime is inferred
from that spending. Production-era costs include repeated audits and historical
native interpretation diagnostics in the exports.

## Campaign totals in execution order

| Campaign | Jobs | Summed node-hours | Charge (CNY) |
|---|---:|---:|---:|
| Asimov, including upstream and selection | 85 | 729 | 2,531 |
| Noisy M3 | 10 | 180 | 804 |
| H0--H3 supplementation: adds H0, H1, H2 and reuses H3 | 13 | 294 | 1,316 |
| Native and subsequent analysis | 106 | 806 | 2,842 |
| **Merged exports** | **214** | **2,009** | **7,494** |

The records span 25 August to 9 October. The 5 September Asimov check remains
in Asimov. The two 18 September H0--H3 plot jobs remain in H0--H3 rather than
native. No job state is inferred because neither export provides that column.

Noisy M3 plus H0--H3 supplementation totals **CNY 2,120**. H3/M3 is charged
once and reused for the comparison. Upstream and numerical audits are
included in the campaign totals.

## Asimov upstream and selection, now included

| Major component | Executed jobs | Summed node-hours | Charge (CNY) |
|---|---:|---:|---:|
| Upstream | 1 | 10 | 43 |
| Selection shards | 64 | 574 | 1,837 |
| Selection validation, two attempts | 2 | 20 | 90 |
| M3 nested including continuation | 2 | 125 | 561 |

The Asimov shard stage spans **26 elapsed hours**, with an observed peak of
**32 concurrent nodes**. Individual shards run for approximately 6--17 h.
The **574 node-hours** sum all 64 allocations and are not the array's elapsed
time. Preparation, finalize, combine and check jobs total less than one hour
and are included in the campaign total. Earlier unlisted investigations are
covered only by the testing/debugging residual above.

## Nested inference including checkpoint continuations

| Model | Executed allocations | Summed runtime (h) | Charge (CNY) |
|---|---:|---:|---:|
| Noiseless Asimov M3 | 2 | 125 | 561 |
| Noisy H3/M3 | 2 | 125 | 562 |
| H0: flat + constant | 1 | 65 | 289 |
| H1: flat + flare | 1 | 83 | 371 |
| H2: warp + constant | 1 | 112 | 500 |
| Native 8D | 2 | 129 | 578 |

The initial Asimov, noisy M3 and native nested allocations each last about
120 h. Their continuations add approximately 5, 5 and 9 h respectively.
Only actual resumed execution is charged in the accounting, not another
nominal five-day allocation.

The generic nested job names do not contain model identities. H0/H1/H2
assignments use the previously reported 65/83/112-hour runs and job IDs
`14873249` / `14873549` / `14873212`. The provenance records this mapping.

The four controlled H0--H3 nested results total **384 node-hours** and
**CNY 1,722**, counting noisy M3 once. The added H0--H2 allocations overlap:
their observed first-start to last-end span is **112 h**, compared with
**259 h** of summed execution.

## Noisy and native upstream costs

| Component | Executed jobs | Summed node-hours | Charge (CNY) |
|---|---:|---:|---:|
| Noisy M3 upstream, bundled stages | 1 | 23 | 103 |
| Noisy M3 selection validation | 1 | 31 | 139 |
| H0--H3 cross-model selection validation | 1 | 35 | 155 |
| Native upstream | 1 | 6 | 26 |
| Native selection shards | 64 | 585 | 1,872 |
| Native selection validation, four attempts | 4 | 38 | 169 |
| Native support pilot | 1 | 42 | 190 |
| Native historical diagnostic jobs | 10 | 6 | 6 |

Native selection shards span **31 elapsed hours** with a peak of **32 nodes**,
compared with **585 summed node-hours**. Individual shards run for about
6--20 h. The four native validations each run for about 9--10 h.
Native upstream, preparation, finalize, combine and figures together cost
**CNY 27** outside the listed selection/audit/pilot/nested/diagnostic totals.

The native formal posterior completed on 29 September, followed by diagnostic
and figure reruns through 9 October. That calendar span includes idle gaps
and does not represent continuous inference. Historical age-provenance
diagnostics are billed research history, not a claim that GW measurements
identify stellar ages or an instruction to rerun those tests.

## Time and billing definitions

- Summed execution adds per-job seconds. Every executed record received one
  node, so summed job hours equal node-hours in this ledger.
- Elapsed span is last end minus first start. It includes staggered starts
  and can include idle gaps or resubmission delays.
- Source charges are summed exactly before display rounding.
- Zero-execution jobs stay in the ledger but do not extend execution spans.
- Waiting-time columns include dependency waiting and are not pure queue delay.

The accounting uses:

```text
node-hours = sum(execution_seconds * allocated_nodes) / 3600
CPU core-hours = sum(execution_seconds * allocated_cpus) / 3600
elapsed span = last executed-job end - first executed-job start
recorded charge = sum(source job charges), before display rounding
```

These quantities cannot be substituted for one another. The 2,009 node-hours
are not 2,009 calendar hours or CPU core-hours. Running 32 shards concurrently
can reduce the elapsed array duration but does not divide the charge by 32.
Queue/dependency waiting is not added to executed node-hours; the charge
reported here comes directly from the billing exports rather than a guessed
queue-time or CPU-time tariff.

## Resource assumptions and limits of the measurements

The current formal configuration uses 1,024 coordinate nodes per event,
3,072 selection nodes per parent, 24 RQMC scrambles, a 4,096-point detector
time grid and `nlive=800`, `dlogz=0.2`. Selection has 64 shards with a maximum
of 32 concurrent jobs. These settings describe the release, not proof that
every historical diagnostic used identical parameters.

Current selection-shard launchers allocate one 64-CPU node in `C064M0256G`.
Formal nested and selection-validation launchers allocate one 64-CPU node in
`C064M1024G`. Analysis-only jobs have their own smaller allocations. Partition
names and resource requests are site-specific defaults, not measured peak
memory or portable hardware requirements. Adapting them to another cluster
does not change the accounting source.

The historical 120-hour nested allocations required checkpoint continuations
for Asimov, noisy M3 and native. Their measured totals are 125, 125 and 129 h,
not two full five-day charges per model. Retain checkpoints, likelihood
payloads, configuration fingerprints and validated selection products before
releasing or relocating cluster storage.

The exports include two Asimov selection-validation attempts, four native
validation attempts and historical interpretation/figure reruns. Their costs
remain in the associated campaign. The CNY 6,006 testing/debugging residual
classifies only spending outside the exports; it does not remove diagnostic
jobs already present inside them. Without per-job success states or a fresh
run, these records do not establish a minimum successful reproduction cost.

## Cost-aware reproduction

| Intended work | Required existing products | Expensive stages started? |
|---|---|---|
| Regenerate Asimov plots/status | Completed Asimov Fisher, selection and nested products | No; use analysis-only |
| Regenerate native interpretation figures | Completed native posterior and required diagnostic products | No; use analysis-only |
| Assemble final paper figures | Accepted controlled and native analysis/status products | No; use paper-figure assembly |
| Resume interrupted nested inference | Compatible sampler checkpoint, prepared payload and validated selection | Only the remaining nested work |
| Add H0--H2 after noisy M3 | Accepted M3 and authorized controlled selection-evidence audit | H0--H2 nested work, preparation and combine |
| Reproduce from raw catalogues | External raw inputs and configured cluster environment | Full expensive pipeline |

The README gives the corresponding launchers. Analysis-only work can still
consume nonzero resources; this table distinguishes it from regenerating the
expensive forecast and posterior products and does not claim it is free.
The public ZIP excludes large checkpoints and shards, so reuse requires those
products from the completed run or a separate data deposit.

Do not reuse a controlled selection pool for the native population merely to
save money. Do not relax a scientific gate to fit an assumed cost. Resume
launchers and cached products require compatible configurations. New quality
cuts, detector settings or population/selection contracts may invalidate the
relevant cached stage and require renewed validation.

No prospective cost is assigned to omitted foreground inference, coverage
campaigns, systematics ensembles or unsubmitted robustness runs. Their removal
from the public workflow does not retroactively change the historical bill.

## 中文费用口径速查

项目自 2026 年七月初实施，八月底开始采用正式论文参数计算 Asimov 及后续
结果。项目总花费按用户提供的 **13,500 元**记录；两份账单内的计算合计
**7,494 元、2,009 节点小时**，账单外的 **6,006 元**统一归为代码测试调试。
调试耗时未提供，保留为未知，不能按费用反推。

正文说明中的金额和耗时均取整；底层账单保留原始精度。各阶段的整数相加
可能与汇总后取整相差 1 元或 1 小时。历史费用包含重复审计与诊断，不能
直接作为一次成功复现的报价；并行阶段应同时区分累计节点小时和实际经过时间。

## Reproduce the accounting

The public accounting tool uses only the Python standard library:

```bash
python tools/summarize_compute_budget.py
python -m pytest tests/test_compute_budget.py
```

Both source hashes and the user's whole-project total are recorded in the
provenance. Personal names, accounts and node-host details are omitted from the
public ledger. Original billing files are not redistributed. No inference
parameters or scientific acceptance gates changed.

These are historical costs for this cluster, not a one-pass reproduction quote.
Future charges depend on the applicable tariff, allocated node-hours and
repeated audits. Resume saved nested checkpoints and reuse validated selection
products. Generate figures from saved posterior products.

