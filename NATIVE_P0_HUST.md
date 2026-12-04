# Native P0 正式补算华科运行说明

## 已有 10D 先导的续算（2026-11-12）

本节适用于运行签名 `d92630b0…` 的华科任务。作业 267621 已完成 10D 先导。`tail_validate` 中，选择归一化的 `node`、`time`、`rqmc` 均通过，事件积分的两个 512 节点半块对照给出 `event = 0.30926`，超过 0.20。对原全部 64 个绑定点做完整 1024、2048 和两套 4096 节点积分，去除共同偏移后的最大差异为 0.12655。由此采用完整积分对照作为本次续算的事件审计，沿用 0.20 尺度和原 1024 节点采样似然。

上传新版原 P0 代码包 `gw_warp_native_p0_code_v0.30.6_20261112.zip` 到项目上级目录。激活 267621 使用的 Python 环境。下列路径按原说明填写，实际不同则替换。

```bash
cd /path/to/hust-workspace/projects
CFG="$PWD/gw_warp_native_p0_v0.30.0/configs/native_p0_hust.yaml"
unzip -n gw_warp_native_p0_code_v0.30.6_20261112.zip
cd gw_warp_native_p0_v0.30.6
export GW_WARP_PYTHON="$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["slurm"]["python"])' "$CFG")"
"$GW_WARP_PYTHON" -m gw_warp_nnods.native_p0 check --config "$CFG"
squeue -u "$USER"
```

`check` 应输出原运行签名 `d92630b0…` 和 `event_audit_method: full_event_resolution_v1`。若原链仍有挂起作业，按 `native_p0_jobs.tsv` 核对旧作业号，只清理等待旧失败依赖的作业。正常排队或运行的作业结束后再续算。

```bash
bash cluster/submit_native_p0.sh "$CFG" --from tail_validate
```

新版识别原 YAML 的兼容代码签名，直接读取该输出目录的 `prepared/` 和已完成的 `tail/pilot/`。`tail_validate` 从原先导样本重选支持点，并在计算节点重算选择和完整事件积分审计。首次运行把旧审计文件保存到 `tail/validation/previous_event_audit/`。新 `audit_status.json` 记录事件方法版本、各对照最大差异、原半块诊断和采样文件指纹。通过后，原 `afterok` 链依次执行 `tail_nested`、`tail_postcheck` 和配置启用的后续阶段。正式结果以 `tail/posterior/summary.json` 的 `scientific_valid: true` 为准。 [Slurm 依赖说明](https://slurm.schedmd.com/sbatch.html)

本次更新需上传代码 ZIP。该 ZIP 含重建加密节点的紧凑 Fisher 坐标提议和 Sobol 设计，直接配用原共享数据。发布校验记录见 `native_p0_upload_manifest_20261112.json` 与 `SHA256SUMS_20261112.txt`。

## 首次配置与通用流程

## 1. 上传哪些文件

| 文件 | 用途 |
|---|---|
| `gw_warp_native_p0_code_v0.30.6_20261112.zip` | P0 代码、Slurm 脚本、说明及完整事件积分审计的紧凑输入 |
| `native_p0_shared_full_20261106.zip` | 完整共享输入，约 6.49 GB；用于华科没有原 native8 复用包的情形 |
| `native_p0_shared_delta_20261106.zip` | 小补充包，约 5.02 MB；用于华科已有完整 `native_reuse_bundle/products/native8` 的情形 |
| `native_p0_upload_manifest_20261112.json`、`SHA256SUMS_20261112.txt` | 上传前后核对文件大小和 SHA-256 |

**完整共享包和小补充包二选一。** 两个数据包都解压为 `native_p0_shared/`。完整包已经包含补充包的所有文件。小补充包不是独立数据全集；必须绑定旧 native8 的 `nested/likelihood_payload.npz` 和完整 `selection/injection_pool/run=29fd44c963d4dcd2/`。如果已有的只是 M3 输出，不能使用小补充包。

数据包保留：13,571 个选中源和 75,702 个同域母体源的真坐标及源 ID、原 native8 加权后验和状态、1,024 个/源的 GW 坐标积分节点与原权重、完整 24×128 个/母体源的选择池、原 `logq_Z`、完整/粗时间网格的检测与质量决策。原始 LISA HDF、探测器计算及 Fisher 重算不是这次补算的依赖。共享输入逐文件校验；不会重写原完成标记或缓存指纹。

## 2. 华科首次配置

以下路径沿用之前 native M3 的 `/path/to/hust-workspace/projects` 布局。若实际路径不同，只需改变量。新代码解压到独立目录，避免覆盖正在运行 M3 的代码。

```bash
cd /path/to/hust-workspace/projects
unzip gw_warp_native_p0_code_v0.30.6_20261112.zip
# 按实际选择只解压其中一个数据包：
unzip native_p0_shared_delta_20261106.zip

P0_PROJECT=/path/to/hust-workspace/projects/gw_warp_native_p0_v0.30.6
P0_DATA=/path/to/hust-workspace/projects/native_p0_shared
P0_OUT=/path/to/hust-workspace/projects/native_p0_outputs_20261106
P0_NATIVE=/path/to/hust-workspace/projects/native_reuse_bundle/products/native8
cd "$P0_PROJECT"

# 先激活之前成功执行 M3 的环境，再取实际 Python 路径。
export GW_WARP_PYTHON="$(python -c 'import sys; print(sys.executable)')"
"$GW_WARP_PYTHON" -c 'import numpy,scipy,pandas,pyarrow,yaml,matplotlib,dynesty; print("dynesty",dynesty.__version__)'
# 如依赖缺失，使用环境允许的安装方式：
# "$GW_WARP_PYTHON" -m pip install -r requirements-native-p0.txt

"$GW_WARP_PYTHON" -m gw_warp_nnods.native_p0 configure \
  --data-dir "$P0_DATA" --native-base "$P0_NATIVE" \
  --output-root "$P0_OUT" --config configs/native_p0_hust.yaml \
  --workers 64 --python "$GW_WARP_PYTHON"

"$GW_WARP_PYTHON" -m gw_warp_nnods.native_p0 check \
  --config configs/native_p0_hust.yaml --deep
```

若解压的是**完整共享包**，上述 `configure` 命令删除 `--native-base "$P0_NATIVE"` 即可。`configure` 会检查全部输入校验值；输入文件缺失、大小或哈希不符就停止。配置文件必须是新路径，输出目录必须与输入目录分离。

分区、账户和 QoS 默认沿用站点默认值；需要指定时，在 `configure` 后追加 `--partition 分区名 --account 账户名 --qos QoS名`，只填写实际需要的选项。脚本不写入 `--mem`、`--mem-per-cpu` 或 `--mem-per-gpu`，并清除提交环境中的 `SBATCH_MEM*`，与之前 M3 的内存策略一致。

## 3. 提交、查询、续算

```bash
bash cluster/submit_native_p0.sh configs/native_p0_hust.yaml
squeue -u "$USER"
"$GW_WARP_PYTHON" -m gw_warp_nnods.native_p0 status --config configs/native_p0_hust.yaml
```

默认使用 `afterok` 依赖链：

```text
prepare → reference → reference_check
        → tail_pilot → tail_validate → tail_nested → tail_postcheck
        → tail_reference → tail_reference_check → analysis
```

`reference` 阶段还计算同域母体八参数投影。每个优化起点完成即保存，重提交会复用已完成的起点。采样每 600 秒保存检查点。正式 10D 采样的初始 `nlive=800,dlogz=0.2`；保留动态停止条件，不以调用次数或批次数截断正式结果。默认采样作业时限 120 小时，超时后从自己的检查点继续。

`tail_nested` 超时或中断时，先确认原任务已结束，再从该阶段续算。已经完成正式采样时，可从 `tail_postcheck` 开始重做后验审计。

```bash
# 仅当本次 DAG 留下了 DependencyNeverSatisfied 的待排队任务时使用：
export GW_WARP_CANCEL_STALE_DEPENDENCIES=1
bash cluster/submit_native_p0.sh configs/native_p0_hust.yaml --from tail_nested
```

程序仅允许取消本次输出目录记录的、状态为 `PENDING DependencyNeverSatisfied` 的任务。仍有运行或正常排队任务时会拒绝重复提交。不要更换 Python/dynesty/numpy/scipy 环境、工作进程数或模型配置后继续旧采样检查点。数值设置需要改变时使用新配置与新输出目录。

审计失败后，后续依赖不会运行。先阅读 `*/validation/audit_status.json` 或 `*/postcheck/audit_status.json`。这通常需要增加积分精度或评估提议分布支持，不能通过放松阈值、复制旧 native8/M3 的通过标记来解决。本包不会自动启动昂贵的选择池或探测器重算。

## 4. 两项计算的科学定义

**八参数联合真坐标参考。** 使用与 native8 GW 分析相同的源 ID、潜在 `0≤R<16 kpc` 域、模型和选择归一化，优化

\[
\ell_\mathrm{true}(\Theta)=\sum_i\log p_\Theta(Z_i^*\mid R_i^*,\phi_i^*)-N\log\alpha(\Theta)+C.
\]

八个参数全部自由，默认进行 12 起点的联合似然优化，不是固定六个 warp 参数后只拟合厚度，也不是最大后验拟合。至少两个收敛起点必须重复得到相近的最佳似然。随后对局部及多起点支持独立审计。其输出是联合似然模态，不附可信区间。母体联合投影不含选择项，并明确标为模型投影；native 星族没有唯一的人工注入真值，不能据此声称重复实现的无偏性或覆盖率。

需要完整八参数真坐标后验时，**首次配置**增加 `--with-truth-posterior`，会在尾部计算后增加 `truth_pilot → truth_validate → truth_nested → truth_postcheck` 四阶段。这是额外计算，不是默认 12 起点优化的置信区间替代品。

**双剖面尾部传播。** 原八参数 warp 和指数 flare 形式不变，垂直密度改为

\[
p(\Delta Z)=\frac{1-\epsilon}{2h_1}\,\mathrm{sech}^2(\Delta Z/h_1)
+\frac{\epsilon}{2\kappa h_1}\,\mathrm{sech}^2[\Delta Z/(\kappa h_1)].
\]

两个新增全局参数为均匀先验 `epsilon∈[0.001,0.95]` 和对数均匀先验 `kappa∈[1.01,20]`。原八参数先验与原 native8 一致。两个分量共用中面且强制尺度有序，不将其解释为物理薄盘和厚盘。`h0` 变为窄分量尺度，因此额外输出 MAD 和中心 68% 半宽作为共同厚度指标。

双剖面同时进入全部原始 GW 坐标积分和 `alpha(Theta)`，不是只对真坐标画图或更换拟合曲线。默认还计算全部十参数联合真坐标参考，形成单/双剖面 × GW/真坐标的对应检查。

## 5. 独立审计与结果解释

P0 模块位于 `gw_warp_nnods/native_p0/`。分组实现利用准备阶段验证过的完整 parent/scramble/node 排列，代数上复现原 leave-one-scramble-out 控制变量估计。准备阶段分别与冻结选择核和事件积分做数值回归。

每个新目标使用自己的选择感知 pilot，分别核对选择节点前后半、完整/粗时间网格、24 个删除单个 scramble 的 jackknife。10D 事件积分在默认 64 个加权支持点上比较完整 1024、2048、4096 及独立随机化的 4096 节点结果。六组两两差分分别扣除加权共同偏移，再取最大绝对值。事件阈值为 0.20，两个 512 节点半块差分另作诊断。选择节点、时间网格和 RQMC 阈值分别为 0.20、0.25 和 0.23，另记录边缘极端点上的选择指标。正式后验使用自己的支持点重复同一套审计。

正式采样完成仍为 `formal_pending_direct_postcheck`；只有正式后验自己的直接审计通过，才写入 `scientific_valid=true`。真坐标模态使用局部及多起点等权支持，明确不冒充后验支持。这些检查不验证跨模型绝对 evidence；程序不输出 native Bayes factor。

主要新增产物均在 `$P0_OUT`，论文旧图件不会被覆盖：

| 路径 | 内容 |
|---|---|
| `reference/mode.json`、`reference/validation/` | 八参数选中样本联合真坐标模态及审计 |
| `parent/mode.json` | 同域母体八参数联合模型投影 |
| `tail/posterior/`、`tail/postcheck/` | 十参数完整 GW 后验及直接审计 |
| `tail_reference/` | 十参数联合真坐标模态及审计 |
| `analysis/comparison_R10_R12_R14.csv` | 精确在 10、12、14 kpc 的振幅、相位、正余弦系数和共同厚度指标 |
| `analysis/model_shifts_and_reference_offsets.csv` | 双剖面中位数移动、区间宽度比、GW 与真坐标模态偏移 |
| `analysis/curves_pointwise.csv`、`native_p0_comparison.pdf/png` | 新比较曲线及图件 |
| `analysis/conditional_tail_diagnostics.csv` | 母体/选中样本的真坐标条件尾部期望和经验残差比例 |
| `analysis/analysis_status.json` | 总体有效性及解释边界 |
| `stage_status/`、`native_p0_jobs.tsv`、`logs/` | 阶段状态、任务 ID 和日志 |

相位按圆周处理；弯曲很弱时应比较正余弦系数，避免强行解释方向。尾部诊断是固定母体几何下的条件期望，不是生成完整含噪 GW 数据的后验预测检验；其带宽仅表示后验变化，不含计数波动或数值积分误差。模态参考行的区间留空。

## 6. 资源与耗费

完整包约 6.49 GB，解压加准备数组及采样结果建议预留至少 20 GB。本机完整准备得到 19 个数组，共约 1.58 GB；完整/粗时间网格合并后需数值积分的母体源为 20,527 个，原完整网格对应 20,198 个。准备数组采用只读内存映射，工作进程按 128 个活跃母体源分块计算；文件大小不等于峰值内存，首次作业仍建议使用之前成功运行 M3 的 64 CPU 高内存分区。

旧 M3 在华科的 pilot 为 32.76 小时、正式采样为 122.74 小时。此前对两项补算的保守规划为 **300–700 个 64 CPU 节点小时**；若增加完整八参数真坐标后验，额外规划 100–250 节点小时。新分组核消除了每次似然的全量排序，但尚无华科实测新流程吞吐量，不能预先承诺加速倍数。正式后验直接审计和模态审计亦占资源，建议首次按 300–750 节点小时预留，并用 pilot 的实际 `ncall` 和分配耗时修正。

历史 4.48 元/节点小时仅作旧账单换算，300–750 节点小时对应约 1,344–3,360 元，**不是华科报价**。审计不通过或需重建更宽尾部支持时，此预算不适用。本地测试不会替代华科资源和数值审计。

## 7. 原 v0.30.0 的本地验证记录

原包发布前，流程、native 形态及数值积分测试共 57 项测试和 4 项子测试通过。验证包含真实 dynesty 检查点恢复和小数据全流程。完整 native 输入执行两遍 320 个选择池分块扫描，源 ID、顺序及母体几何通过核对，抽样事件积分与分组选择归一化的数值回归差值均为零。上传包逐文件哈希及 ZIP 验证记录随 2026-11-06 清单提供。该批 Slurm 提交测试采用模拟调度器。华科运行及续算状态见本文开头。
