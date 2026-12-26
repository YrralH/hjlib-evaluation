# 设计 —— hjlib-evaluation

SMPL22 的 pelvis-centered T 与 proper-rigid RT 指标见
[local SMPL22 metrics](local_smpl22_metrics.md)。

[双臂人体重建 validation](body_reconstruction_validation.md)定义 SMPL22 T/PA 指标、
唯一 person-frame 支持、充分统计量与可复用结果契约。

GT-MOT sequence 的 additive partition 与 nullable reduction 见
[NAIVE track statistics](naive_track_statistics.md)。

LSV-HR 14-metric standard profile 的一次 shared index、TRACK/VISRUN/FRAME 三次
traversal 与 raw reduction contract 见
[standard evaluation](standard_evaluation.md)。

Per-frame unordered person OKS association 的稳定接口见
[usage](../usage/person_oks_association.md)；两个 profile 共用一个结果 contract，standard pair
按 GT row canonical 排序，Crowd4D-author pair 保留 release process order。Crowd3D 的跨仓
owner split 与完整形式化定义留在
[task design](../../../hjlib-experiments-results/docs/design/tasks/crowd3d_matching/README.md)。

修改本仓的唯一 onboarding 入口(family 规定:每仓仅一个 onboarding doc,无
`docs/CLAUDE.md`)。

## Scope

- **是什么**:动态场景评测协议的执行层 harness。给一个训好的
  `hjlib-network` estimator(`Seq_Estimator`,`L.LightningModule`)+ 一个 filter
  配置好的 `hjlib-dataset-assembly` Dataset(测试集),它:
  1. 枚举 test segment(哪个 dataset / scene / raw-seq / person / 帧区间);
  2. 逐 segment 跑网络推理(`Network_Driver`,载 ckpt + 适配 `dict_batch`);
  3. 从 per-dataset `GT_Provider` 取世界空间原始 GT(SMPL joints / params / 相机
     K,RT / 地面);
  4. 按 per-dataset `Eval_Meta` 把预测对齐 GT、归约出指标表(MPJPE / T-MPJPE / Jitter,
     2D OKS 占位)。
- **不做什么**:不持有任何**模型定义**(模型在 hjlib-network)或**数据集定义 / 取数
  逻辑**(在 hjlib-dataset-assembly);不自建训练;不做 filter 生产(复用 assembly
  已 washed 的 `Filter_Modifications_Store`,见下「与 assembly 的接线」)。
- **来源**:从 monolith `lib_dynamic_hvip/test/protocol_dynamic/`(pin
  `2bc42db4`)整体迁出。见 [migration.md](migration.md)。

## 依赖方向(铁律)

```
hjlib-experiments → { hjlib-evaluation, hjlib-network, vis 仓 }      # app/编排层
hjlib-evaluation  → { hjlib-dataset-assembly, hjlib-dataset-std,
                      hjlib-skeleton, hjlib-geometry, hjlib-detection,
                      hjlib-ground-solver, hjlib-filesystem-atomic } # 执行层(本仓);已 pin
                  ( + hjlib-network / hjlib-smpl )      # live driver 落地时再 pin
```

> dep 图增补(2026-06-24,用户确认):设计 SSOT 原列 `{assembly, network} (+smpl/geometry)`;
> Phase 3 GT provider 需 raw 数据集 GT(JTA 22-joint + WP joints/param),故加
> **hjlib-dataset-std**(raw GT 访问)+ **hjlib-skeleton**(JTA-22→SMPL-54 joint name map)。
> `[tool.hjlibm.deps]` pin assembly / dataset-std / skeleton / geometry。
> geometry supplies corrected crowd point-registration fits; network / smpl
> remain deferred to live network_driver. Dependency direction remains acyclic.

- 与 **hjlib-trainer 对称**:都是执行层(消费 network + assembly),`hjlib-experiments`
  在其上编排。trainer 是 model-/dataset-agnostic 的纯 leaf;evaluation 因为要做
  per-dataset GT 接线 + 指标,**允许**依赖 assembly + network(这是二者的设计差异,
  评测的 GT/指标天然 dataset-coupled)。
- **无环**:`hjlib-network` 是纯下游,不反向依赖 assembly / trainer / evaluation
  (建仓前由 validity_filtering_analysis.md §5 D5 核实)。

## 四层架构里的位置

| 层 | 仓 | 职责 |
|---|---|---|
| app / 编排 | `hjlib-experiments` | train/eval 入口 + adapter seam |
| 训练编排 | `hjlib-trainer` | model-/dataset-agnostic 训练 harness(纯 leaf) |
| **评测编排** | **`hjlib-evaluation`(本仓)** | 评测 harness + per-dataset GT/testset/指标接线 |
| 模型 | `hjlib-network` | 纯定义;对外契约仅 `dict_batch` |
| 数据 | `hjlib-dataset-assembly` | 产出 Dataset + 按参数选 split/filter;owns collate |

设计 SSOT:`hjlib-dataset-assembly/docs/design/validity_filtering_analysis.md`
(§5 四层架构 / §6 track 2 / §7.2 evaluation protocol filtering)。

## 与 hjlib-dataset-assembly 的接线(关键)

**复用 assembly 已 washed 的 filter,不港 415 行 filter 生产**:filter 数据已 washed 进
`Filter_Modifications_Store` v1(根 `<dataset>_filter_stats/seq_modifications_jsonbin`)。
本仓的 `TestSet_Builder` 读该 store,用 assembly 的 `partition_filtered_sub_seq` 在**一个
循环里**同时造 `Filtered_Sub_Seq_Divider` 与 scene-level `Test_Segment` 列表(保证 GT 查找
按 flat-index 对齐),构成 `TestSet`。

**测试集 Dataset 经 assembly 工厂的 `divider=` 注入构造**(`build_test_assembly` →
`get_dataset_seq_assembly(path_root, name_dataset, fps, divider=testset.divider, ...)`):

- assembly 的 `get_dataset_seq_assembly` 加了 additive 的 `divider: Optional[Seq_Divider]`
  注入参(本仓引入,见 migration.md DIV-6),工厂用注入的 divider、跳过 split/config 的
  divider 构造,但仍封装 label-manager / encoder / Dataset 接线。
- **为何注入 divider,而非 by-parameter `Assembly_Config_Filtered_Seq`**:eval 必须把 divider
  与 `Test_Segment` 在同一循环造(对齐)、且要支持 `TestSet.restrict_to_scenes` + curated 策略,
  这些 by-parameter config 路径表达不了(它从 `split` 重建 divider,无法收窄/对齐)。所以 eval
  **不走** `Assembly_Config_Filtered_Seq`(那是 assembly 给「按参数选 filter」调用方的另一条路)。
  详见 migration.md DIV-1。

## 与 hjlib-network 的接线(network_driver)

`hjlib-network` 的 `Seq_Estimator`(`L.LightningModule`)对外只吃 `dict_batch`
(见 network `batch_input/CONTRACT.md`)。assembly 的 `Single_Seq_Sample_Batch` →
`dict_batch` 的翻译当前由 experiments 的 adapter
(`hjlib-experiments/smpl_ief_global/real_dataset.py::adapt_batch_to_dict_batch`)做。
本仓的 `Network_Driver` 需要类似适配(参考它,**别重造**)。

## Repo layout(monolith protocol_dynamic → src/hjlib_evaluation)

见 [repo_layout_monolith_protocol_dynamic_src_hj.md](repo_layout_monolith_protocol_dynamic_src_hj.md)。

## Family conventions inherited

- pyright `strict`(`pyrightconfig.json`),见 family memory `pyright-strict-default`。
- 覆盖父类方法加 `@override`(stdlib typing),`reportImplicitOverride=error` 强制;见
  family memory `pyright-override`。
- 字符串 `'%s' % x` 单引号;注释英文标点;缩进 4 空格整数倍。
- 命名:类名实词大写+蛇形 / acronym 整段大写;禁 `utils_` 前缀。见
  family memory `naming-style`（canonical owner=`hjlib-agent`）。
- 测试两棵树 `test_smoke/`(无数据)vs `test/`(真实数据 FAIL-not-skip),见
  `hjlib_standard/test_layout.md` 与 [test.md](test.md)。

## Must-read(建议顺序)

1. 本文件「依赖方向铁律」+「与 assembly / network 的接线」—— 改本仓前必须守住的线。
2. [migration.md](migration.md) —— 从 monolith 迁出的 port 表 / divergence / 测试状态。
3. [jta_protocol_parity_and_standup.md](jta_protocol_parity_and_standup.md) —— campaign 02
   标准 eval standup / JTA parity 的实测驻地(读数和阶段计划)。
4. [testing_protocol_from_monolith.md](testing_protocol_from_monolith.md) —— monolith
   test filter 设计复盘 / 当前筛选逻辑 / 筛选比例驻地。
5. `hjlib-dataset-assembly/docs/design/validity_filtering_analysis.md` —— 本 initiative
   设计 SSOT(§5 四层架构 / §6 track 2)。
6. [test.md](test.md) —— 测试两棵树本仓如何实例化。
7. [fixed_window_testset.md](fixed_window_testset.md) —— `TestSet.make_fixed_window_testset(...)`
   的 fixed-window subset contract; cached-fusion eval consumes this API from experiments.
8. [trajectory_residual.md](trajectory_residual.md) —— generic scalar residual summary/reduction 的数学与 ownership 边界。
9. [VirtualCrowd corrected metric protocol](tasks/virtualcrowd-corrected-metric-protocol/README.md)
   —— Campaign 03 T3 的 reviewed population、completeness、metric 与
   reduction 数学，以及后续 Code Architecture residence。
10. [VirtualCrowd RCR ground evaluation](tasks/virtualcrowd-rcr-ground-evaluation/README.md)
    —— `Tracked_Scene` observation protocol、RCR baseline 与 same-ray ground-effect
    evaluation 的数学和代码边界。
11. [VirtualCrowd density-balanced RCR ground](tasks/virtualcrowd-density-balanced-rcr-ground/README.md)
    —— strict full-observation population、density intermediate、weighted RCR、
    normal/D decomposition 与四版本真实结果。
12. [VirtualCrowd corrected selected population](tasks/virtualcrowd-corrected-population-profile/README.md)
    —— 在不改变 legacy corrected schema/result 的前提下，定义
    `C4D_DYCROWD_COMMON_COCO17_VISIBLE_GE9` 的 mask、selected-view schema 与
    exact reduction boundary。
13. [Corrected-crowd world dynamics](tasks/corrected-crowd-world-dynamics/README.md)
    —— additive `ACC-JOINT` / `ACC-ROOT` / `JERK-JOINT` / `JERK-ROOT`
    GT-relative world-space temporal metrics、reference status 与 exact-window
    reduction boundary。
14. [VirtualCrowd evaluation profiles](tasks/virtualcrowd-evaluation-profiles/README.md)
    —— 区分 population / association / metric / complete evaluation profile，
    冻结 `VC_HJ_DEFAULT_V1` 与 `VC_CROWD4D_NATIVE_V1` 的名字、组成和比较边界。
15. [JTA person-detection evaluation](tasks/jta-person-detection-evaluation/README.md)
    —— unordered per-frame people 的 raw-JTA GT、OKS association、完整性与
    MPJPE/PA-MPJPE exact reduction contract。
16. [Joint-error leaves](joint_error.md) —— method-neutral Euclidean、per-occurrence
    PA 与 normalized-ground-height unreduced primitives；不拥有 population/profile/reduction。
17. [JTA fitted-SMPL six metrics](jta_sota_six_metrics.md) —— paired occurrence
    identity、12-endpoint/root/alignment math、additive reduction 与完整性边界。
18. [NAIVE track statistics](naive_track_statistics.md) —— GT identity track partition、
    frame-range support、additive merge 与 nullable finalization。
19. [VirtualCrowd provisional NAIVE comparison](virtualcrowd_naive_comparison.md)
    —— `MPJPE-WORLD` / `T-MPJPE` / `PA-MPJPE` / `OKS-VIS` / `ACC-ROOT-RATIO` 的
    exact-target completeness、support、additive reduction boundary，以及 LSV-HR
    exact population / official-entry matrix composition。
20. [LSV-HR NAIVE PA-MPJPE task](tasks/lsvhr-naive-pa-mpjpe/README.md)
    —— V2 数学定义、V1/V2 contract 和跨 evaluation/results 仓实现边界。
21. [LSV-HR method-camera 与 renderable-frame](lsvhr_frame_visualization.md)
    —— OKS/visualization 共用的 method camera、world mesh value 与 provider boundary。

## Dump prediction field contract

`eval_reducer.eval_dumps_against_gt` 和 `Tester.stage_eval` 默认读取
`pred['joints_54_world']`。这是本仓的标准 protocol 字段,也与 monolith 的
`protocol_dynamic` eval 等价:monolith 在 dump 侧先根据 detector/input KP 的
`invalid_frame_mask` 对 `transl_raw` 做线性插值/tame,再把同一个 translation delta
平移到 `joints_54_world`。reducer 本身不按 invalid mask 分支。

`pred_joints_key='joints_54_world_raw'` 是显式诊断通道,用于观察 no-invalid-tame
raw 输出。它不是新标准 protocol:无 KP / 无观测帧的 raw root translation 可能来自
0、fallback 或任意失败值,所以绝对 MPJPE 变差是预期信号;T-MPJPE 常常接近不变,因为
主要差异落在每帧平移上。

若未来要把 invalid 处理改成数据侧 validity(bbox/visibility/in-image/GT availability),
应作为 protocol redesign 单独落地,不得默默替换默认 `joints_54_world` 口径。

## State of the world

见 [state_of_the_world.md](state_of_the_world.md)。

## What's open

- **Phase 6 parity + behavior**:已在 `hjlib-migration-tests/evaluation/` 落地并跑绿(capstone
  end-to-end wp×2+jta×2 + enumeration/GT 含 jta_ext + behavior;monolith 侧经 `py312th280cu128`
  subprocess 跑活的——本仓 env 进不去 monolith 重栈 yacs)。**只差 SHA pin**:待 assembly + eval commit
  后钉 `(monolith 2bc42db4, new_lib_sha)` 进 migration-tests README + 本仓 migration.md Phase 2 + 台账。
- **live network_driver**(DIV-10 deferred):评新 ckpt 用(载 ckpt + dict_batch 适配,参考
  experiments `adapt_batch_to_dict_batch`);非迁移 parity 关键路径。
- **GT camera/ground/video**(DIV-8 deferred):2D OKS(stage_eval 未实现)+ vis,待取用时经
  dataset-std 接。
- **curated 策略(visualize_v2/v3/smoke)**:deferred(narrow scenes below split,工厂
  split 路径表达不了;vis-only,非指标 baseline)。见 EVAL Cross-lib TODO。
- **evaluation protocol filtering 重设计**(§7.2 D6,multi-path / optional 模型):在
  评测 baseline 之后,**不在本端口范围**。

## 本目录其余文档

- [testing_protocol_from_monolith_reproducible_criteria_list.md](testing_protocol_from_monolith_reproducible_criteria_list.md) — Reproducible Criteria List
- [vrv1_dumped_runs.md](vrv1_dumped_runs.md) — VRv1 whole-run 与 dump-backed GT
