# Repo layout(monolith protocol_dynamic → src/hjlib_evaluation)

file-mapping port（monolith `test/protocol_dynamic/` → 本仓;逐文件对应见
[migration.md](migration.md) §4）。

```
src/hjlib_evaluation/
    __init__.py            顶层 re-export(全部公开件)
    py.typed               PEP 561 标记
    test_segment.py        Test_Segment(per-item 元数据;scene-level 帧坐标)
    testset.py             TestSet + Filter_Stats(只读容器,持 divider + scene-level segments + build recipe)
    testset_builder_base.py  TestSet_Builder_Base(ABC)
    testset_builder.py     TestSet_Builder(单一泛型,合并 monolith wp/jta/jta_ext;读 washed filter store)
    eval_meta.py           Eval_Meta / Metric_Spec_3D / Metric_Spec_2D_OKS(评测契约)
    eval_reducer.py        eval_dumps_against_gt(预测 vs GT → MPJPE/T-MPJPE/Jitter;pred_joints_key 字段选择)+ compute_jitter
    output_publication.py  推理/CLI 共用的 failure-clean staged directory wrapper；原子 no-replace commit 复用 hjlib-filesystem-atomic
    joint_error.py         method-neutral unreduced per-joint Euclidean and normalized-ground-height errors
    joint_acceleration.py  method-neutral acceleration magnitudes and GT-relative residuals
    joint_jerk.py          method-neutral GT-relative joint jerk residuals
    keypoint_oks.py        method-neutral pairwise OKS leaves + canonical COCO17 sigma policy
    person_oks_association.py named COCO17 association dispatcher + cardinality-first and Crowd4D-author greedy implementations
    corrected_crowd_data.py immutable corrected-crowd input/result records and validation
    corrected_crowd_protocol.py corrected-crowd evaluation and exact reduction
    crowd_layout.py        unordered-pair crowd-layout metric leaves
    jta_sota_metric_reducer.py paired fitted-SMPL six-metric sufficient statistics
    jta_person_detection_data.py immutable unordered-JTA GT/prediction/result contracts + canonical result codec
    jta_person_detection_protocol.py cardinality/quality + explicit row-lex OKS association + 3D metric reducer
    trajectory_residual.py generic scalar trajectory residual summary + macro/micro reduction
    virtualcrowd_naive_comparison.py versioned five-metric NAIVE summary/reducer; historical V1 read support
    naive_track_statistics.py GT identity track partition + additive NAIVE sufficient statistics
    smpl_joint_occurrence_reducer.py sparse paired SMPL occurrence MPJPE/T-MPJPE reduction
    lsvhr_evaluation.py    registered-entry identity、exact split projection 与 ordered matrix composition
    lsvhr_frame_visualization.py method-owned camera、world mesh/frame 与 provider contract
    standard_evaluation_scope.py lightweight direct join + TRACK/VISRUN/FRAME partitions
    standard_evaluation_metrics.py scope-blind pure metric leaves
    standard_evaluation.py three-loop orchestration + raw scene/global reduction
    corrected_crowd_population.py named additive selected-population mask
    corrected_crowd_world_dynamics.py additive exact-window world dynamics summary/result
    ground_estimation_protocol.py generic Tracked_Scene observation selection/sampling + RCR solve + plane/same-ray diagnostics
    dump_reader.py         load_inference_dump(qualname-routing unpickler,读 monolith 真 dump 零 monolith import;legacy bare name→canonical 归一,FIX-1)
    gt_provider_base.py    GT_Provider_Base(ABC;joints/param/eval_meta 抽象,camera/ground/video deferred→raise)
    dumped_smpl_gt_provider.py generic full-dump fitted-SMPL GT reader, shared by WP and VRv1
    network_driver_base.py Network_Driver_Base(ABC,infer(dict_item)->dict;live driver deferred)
    assembly_factory.py    build_test_assembly(经 assembly 工厂 divider= 注入建测试集 Dataset)
    get_by_dataset.py      name_dataset → TestSet_Builder / GT_Provider 工厂(注入数据根)
    tester.py              Tester(stage_eval / list_segments / inference)+ build_segment_tag + path_pkl_for_segment
    per_dataset/
        wp_eval_meta.py        WP_EVAL_META(全 SMPL-24)
        jta_eval_meta.py       JTA_EVAL_META / JTA_EXT_EVAL_META(12·10 limb endpoints)
        gt_provider_wp.py      WP_GT_Provider(从 assembly dump full label)
        testset_builder_vrv1.py VRv1 full-run builder; disjoint camera families, no filter store
        vrv1_eval_meta.py       preserved SMPL_24 metric identities for VR main and GoPro
        gt_provider_jta.py     JTA_GT_Provider / JTA_Ext_GT_Provider(从 dataset-std raw 22-joint)
docs/{usage,design}/       用法 / 设计两棵树(design/README 本文件 = 唯一 onboarding 入口)
script/evaluate_virtualcrowd_rcr_ground.py  VirtualCrowd dataset-specific RCR experiment entry
script/evaluate_virtualcrowd_density_balanced_rcr_ground.py strict single-arm unweighted/KDE operation
script/evaluate_virtualcrowd_density_balanced_rcr_cartesian.py prepared 3x2x2 matrix; default prepare-only, explicit future execution
test_smoke/                合成数据 smoke(test_testset + test_gt + master runner)
test/                      真实数据 FAIL-not-skip(testset / GT / eval-on-dumps + local_setting_test)
```

VRv1 canonical fitted-SMPL dumps 使用 full-only whole-run builder，main/GoPro 分别为
30/50 FPS。稳定边界见 [VRv1 dump-backed evaluation](vrv1_dumped_runs.md)。
**curated 策略**(visualize_v2/v3/
smoke)deferred(narrow scenes below split,vis-only)。
