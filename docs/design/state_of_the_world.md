# State of the world

- 2026-10-09 VRv1 local profile primitives: immutable SMPL22 T/rigid RT leaves
  select0..21 before checks/fit, retain wrists and leave legacy SMPL24 untouched.
  The current combined worktree passes181 portable tests and master smoke;
  strict pyright passes, covering81/88 Python files with seven existing campaign
  exclusions and no unregistered file. New local-metric files and additive
  exports/docs/test calls are this wave's scope; previously staged body-validation
  source belongs to another session and is not adopted by this task.

- **2026-10-05 VRv1 existing dumps**：full-only main/GoPro builder 与 generic
  dump-backed SMPL GT 已接线，WP wrapper 保留原行为。全量 data-free smoke 167 passed；
  strict pyright 0 errors，78 files analyzed。覆盖检查：77 Python files 进入 config，
  7 个 campaign scripts 已有显式 exclusion，无未登记文件。真实资产接纳与 cache ready
  verdict 留在 experiments receipt；此处未运行模型 benchmark。

- Data-free smoke: 155 passed on 2026-09-15. Repository strict pyright completed
  with 0 errors across 72 analyzed files. The standard evaluator's real VC
  scene2 final profile measured 0.0560 s scope indexing and 7.203 s metrics over
  38,652 selected occurrences: index share 0.772%, below the 1% gate.

- **2026-09-02 LSV-HR registered-entry composition**：新增 evaluation-owned
  `LSVHR_Evaluation_Profile.NAIVE`、exact split population projection、official
  entry binding 与 ordered matrix reduction。方法 artifact decoding 和 registry/report
  selection 留在上层 owner；本层不读 registry 或 method-native output。

- **2026-08-19 corrected world dynamics**：新增独立 schema-v1 dynamics
  summary/result，不改变原 15-metric corrected schema-v1。GroupRec 在同一
  159,405-occurrence population 上完成 8 scenes：156,263 acceleration triples、
  154,883 jerk quadruples；重新发布的 legacy result 与接受版本 SHA-256
  `f7c36b7...c2c36` byte-identical。

- **2026-08-19 GroupRec three-method corrected evaluation**：新增 additive
  selected-population contract；旧 167,243-key common manifest/result 未改写。
  `C4D_DYCROWD_COMMON_COCO17_VISIBLE_GE9` 精确包含 159,405 occurrences，三种
  method 均完成 8 scenes、159,405 matched occurrences 与 156,263 acceleration
  triples 的同口径 reduction。完整 provenance/result 见 Campaign 04。

- **2026-08-18 VirtualCrowd density-balanced RCR**：在严格 confidence>4、
  ankle/bbox ratio<0.20 的完整 17,992 observations 上完成 exact-LOO Gaussian
  KDE + Scott bandwidth single arm，并在同一 167,243 GT-ray support 评估。Global
  mean same-ray error 从 unweighted 18.8961 m 降到 KDE 16.4576 m（12.90%），但
  normal-oracle / distance-only 没有同步改善，记录为包含组合误差 cancellation。
  历史 k=16/32/64 结果保留为 fixed-scale 探索。后续 3 confidence × 2
  ankle-ratio × 2 density-mode matrix 已完成 12-arm 求解、plain result 写入和
  independent source reconstruction/readback。六组 KDE 均降低 combined mean；
  raw best 为 `confidence>5.0, ankle<0.20, KDE = 15.7277 m`，但该 arm 最小
  scene 仅 256 observations，且全部六组 normal-oracle/distance-only means 同时
  变差，故保留低 support 与 error-cancellation 限制。

- **2026-08-18 VirtualCrowd RCR baseline**：新增 generic ground-observation
  sampling / RCR solve / same-ray evaluation public API 与 dataset-specific script。
  Portable smoke 43 passed；本次新增 module/script/test targeted Pyright strict 0。
  真实 headline 使用 8×5,000 sampled observations，完整 167,243 support 的
  mean/median ground-effect error 为 14.0449/10.4662 m；first-frame diagnostic
  有 5/8 scene 因非 forward full-support intersection 被整体标 invalid。

- **2026-06-30 field-select eval**:`eval_dumps_against_gt(..., pred_joints_key=...)` 与
  `Tester.stage_eval(..., pred_joints_key=...)` 支持同一套 TestSet/GT 同时读
  monolith-equivalent `joints_54_world` 和 raw diagnostic `joints_54_world_raw`;
  默认值保持 `joints_54_world`。新增 smoke 覆盖字段选择;pyright strict 0。
- 2026-06-24 仓初建 + **端口 Phase 1-5 done**(脚手架 / testset 层 / GT 层 / network_driver ABC /
  tester + eval_reducer + dump_reader);**Phase 6 parity + behavior 已在 `hjlib-migration-tests/evaluation/`
  落地并跑绿**(2026-06-25,只差 SHA pin —— 见 What's open)。
- **FIX-1(2026-06-25,parity 时发现)**:`dump_reader` 把 legacy monolith dump 的 bare `name_dataset`
  (`worldpose` 等)硬映射到 canonical 变体(`worldpose_smpl` 等)。否则 reducer 的 `seg==seg_on_disk`
  全等会因 assembly 把 bare 名 deprecate 而炸(只 `name_dataset` 一字段不符)。见 migration.md §7 / DIV-9。
- `pip install -e .` PASS；本次 `src` + `test_smoke` targeted pyright **strict, 0 errors**
  （CLI 须带 `--pythonpath <hjlib_py312>/bin/python`）。`test/` 的两个真实数据模块
  在 import 时要求 gitignored `local_setting_test`，因此未配置机器上不构成 data-free
  full-repo Pyright 0；这是既有 repo-level open item。
- **Phase 2(testset)**:`test_segment` / `testset`(+ Filter_Stats)/ `testset_builder`(单一泛型,
  合并 wp/jta/jta_ext)/ `testset_builder_base` / `get_by_dataset` / `assembly_factory`
  (`build_test_assembly` 经工厂 `divider=` 注入)。
- **Phase 3(GT,scoped 指标 baseline)**:`eval_meta` + per-dataset metas + `gt_provider_base`
  (ABC;joints/param/eval_meta abstract,camera/ground/video deferred→raise)+ `WP_GT_Provider`
  (从 assembly dump full label)+ `JTA/JTA_Ext_GT_Provider`(从 dataset-std raw 22-joint,22→54
  limb remap)+ `get_gt_provider`。**新增 deps = hjlib-dataset-std + hjlib-skeleton**(用户确认)。
  - **real-data 验证绿**:worldpose/test build=195 seg、jta_ext/test=122 seg(divider↔segment
    对齐 + scene offset + assembly len);WP GT joints (L,54,3) SMPL_24 非 NaN + param;jta_ext GT
    joints (L,54,3) 12 limb slot 非 NaN + param raise。smoke(无数据)`test_testset` + `test_gt` 全绿。
- **Phase 4(network_driver)**:`Network_Driver_Base` ABC 迁;**live driver deferred**(DIV-10)
  —— 迁移 + parity 走 monolith 真 inference dump,不需 live 网络。
- **Phase 5(tester + eval)**:`eval_meta`(已在 Phase 3)+ `eval_reducer`(`eval_dumps_against_gt`,
  MPJPE/T-MPJPE/Jitter,verbatim 数学,`compute_jitter` inline)+ `dump_reader`(qualname-routing,
  读 monolith 真 dump 零 monolith import,DIV-9)+ `tester`(stage_eval / stage_list_segments /
  stage_inference;stage_vis 不迁)。
  - **real-data 验证绿(eval-on-real-dumps)**:`test/test_eval_on_dumps_with_data.py` 在 **195
    个 monolith 真 worldpose 预测 dump**(`ablation_a00...ep0004`)上跑 `stage_eval` →
    SMPL_24_full ALL **MPJPE=655.97 / T-MPJPE=57.56 mm**(145754 frames / 11 scenes;split=test
    与 dump 段完全对齐)。data-dependent suite 全绿;smoke + pyright strict 0。
- **跨仓改动(随 assembly 同批落)**:assembly `get_dataset_seq_assembly` 加 `divider=` 注入参 +
  `py.typed`(migration.md DIV-6),且把 bare 数据集名 deprecate 为 canonical 后缀名(`get_dataset_facts`
  对 bare 名 raise)—— FIX-1 即应对此。`[tool.hjlibm.deps]` 钉 assembly / dataset-std / skeleton
  (assembly SHA 待 commit 后 `hjlibm update` bump)。
- GitHub remote：`YrralH/hjlib-evaluation` 已建立；`main` 由 family gitsync
  workflow 维护与 `origin/main` 的同步。
