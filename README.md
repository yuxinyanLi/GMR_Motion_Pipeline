# GMR_Motion_Pipeline

**2026-12-21 用户视频复核后的选择：** K1 85_14 完整 v11（`run_20261221_k1_85_foot_anchor_v11`，1237 帧 / 50 FPS）已登记为用户视觉认可的受控试训候选，后续版本不自动替换。10–18 秒支撑滑动/离地残差保留，尚未全面通过数值与动力学验收；原诊断准入标记不改写。见[候选选择索引](data/indexes/retargeting/run_20261221_k1_85_user_selected_v11/manifest.json)、[人工复核与已知局限](docs/质量排查/run_20261221_k1_85_pose_review_v1/85_14_v11_人工视频复核.md)。90_19 仍冻结于 v16；未启动训练。下方为各阶段历史记录。

**2026-12-21 人工复审更新：** 用户确认 85_14 的 MP4 与独立控制仿真在 20 秒附近均不理想。K1 85_14 v4 暂不视为已验收结果；保留历史文件，当前重新诊断姿态还原和接触衔接。90_19 冻结不动。见[本轮复审记录](docs/质量排查/run_20261221_k1_85_pose_review_v1/85_14_20秒姿态失真复审.md)。

**2026-12-18 K1 最新状态：** 90_19 冻结于 `run_20261218_k1_preserve_merge_v16`；85_14 完整修正为 `run_20261218_k1_85_balanced_final_v4`（1237 帧 / 50 FPS，未裁剪）。21 秒附近全身与根旋转急变已专项降低，接触合理性仍有已知局限，不声称动力学完全合格。见[跳变修正记录](docs/质量排查/run_20261218_k1_force_review_v1/85_14_21秒跳变修正_20261218.md)、[最终版本统计与哈希](evaluation/reports/k1_final_delivery_20261218_v4.json)、[本次 GitHub 同步范围](docs/GitHub同步范围_20261218.md)。当前只处理动作数据，不涉及训练；下方 G1 更新保留为历史记录。

GitHub同步范围：代码、配置与共同诊断摘要纳入版本管理；完整动作、模型权重、视频和逐帧派生数据按已有许可隔离规则保留本地，见[本次同步范围](docs/GitHub同步范围_20261214.md)。

两套当前完整动作的统一结论见[90_19 与 85_14 共同诊断日志](docs/质量排查/run_20261212_projects_v1/90_19与85_14_共同诊断日志_20261214.md)：24 项检查中9项已核验、7项仍需处理/验证、8项未验证。两条都仍有必要腰力矩超限及接触/受力风险；条件受限的试训候选不等于正式训练质量或动力学通过。

**2026-12-14 G1 历史记录：完整 85_14 的适中候选已另存，1237 帧 / 50 Hz，未裁剪。** [完整训练文件](projects/06_multiple_backflips/outputs/unitree_g1/cmu_85_14/run_20261214_full_balanced_trial_v1/supermimic_reference/cmu85_14_G1_50fps.npz) · [完整 MP4](visualization/videos/CMU85_14_GMR_FULL_BALANCED_20261214_v1.mp4) · [修改与风险记录](docs/质量排查/run_20261212_projects_v1/85_14_完整动作折中与用户澄清_20261214.md)。仅作为有已知动力学风险的小规模仿真试训参考，仍有腰部超限，尚未训练。下方五段裁剪方案及视频仅为历史对照。90_19 保持不动。

85_14 的五个正式试训片段已按实际训练文件逐帧导出：[打开五段播放页面](visualization/demos/cmu85-14-trial-segments-20261214-v1/index.html) · [导出与核验记录](docs/质量排查/run_20261212_projects_v1/85_14_试训片段可视化_20261214.md)。共 421 帧、50 FPS、8.42 秒；第四段末帧保留受力复查提示。

2026-12-14 85_14 最新折中：已整理 **5 个独立试训片段（421 帧 / 50 Hz，总样本时长 8.42 s）**，腰部抖动指标较对应原段降低约 21%–25%。完整 85_14 仍未通过；片段获有条件的受控试训数据准入，尚未启动训练。见[修改与准入记录](docs/质量排查/run_20261212_projects_v1/85_14_腰部负荷与抖动折中_20261214.md)、[正式训练清单](projects/06_multiple_backflips/outputs/unitree_g1/cmu_85_14/run_20261214_waist_trial_segments_v1/training_manifest.json)。90_19 保持不变。

2026-12-14：90_19 与 85_14 的最终训练适配版本已导出完整 50 FPS 人体/G1 对照视频。[打开播放页面](visualization/demos/final-training-adapt-20261214-v1/index.html) · [导出记录](docs/质量排查/run_20261212_projects_v1/最终完整可视化_20261214.md)。本次可视化不改变各自的数据准入状态。

2026-12-13 最新：**90_19 的完整 433 帧 / 50 Hz 训练适配版本已获有条件的受控试训数据准入；85_14 的完整 1237 帧版本仍因腰部负荷超限暂不准入。** 这只评价参考数据，策略跟踪、训练效果和实机尚未验证；本阶段未启动训练。见[整段验收与修改日志](docs/质量排查/run_20261212_projects_v1/整段训练适配与验收_20261213.md)和[最终数据索引](data/indexes/retargeting/run_20261213_training_adapt_trial_v1/manifest.json)。

保留 GMR 论文基线，并依用户明确授权，在实际 G1 训练模型上单独开展连续性、接触、避碰及受力目标的训练适配扩展。扩展与论文方法分别记录。[首轮试训参考清单](data/indexes/retargeting/run_20261213_training_adapt_trial_v1/training_manifest.json)仅包含 90_19；完整 NPZ 在各自 `projects` 的版本输出目录内。

论文实现及完整对照保留在[论文流程主线](docs/质量排查/run_20261212_projects_v1/论文流程主线_20261213.md)、[论文内调参](docs/质量排查/run_20261212_projects_v1/论文内调参与训练验收_20261213.md)和[90_19 人体输入修正](docs/质量排查/run_20261212_projects_v1/输入修正与首阶段验证_20261213.md)。两条原论文基线均未通过训练验收。

**通过工程实践系统掌握 General Motion Retargeting**

## 1. Project Overview

### Project Mission

本项目旨在通过多来源、多类型、多难度的人体动作数据，系统研究 General Motion Retargeting 技术，掌握从原始人体动作数据解析、人体运动学建模、机器人运动学适配，到动作重定向、结果评估和问题诊断的完整技术链条。

以 Unitree G1 为第一阶段主要研究平台，以高难度全身运动为主要研究对象，逐步建立一套模块化、自动化、可复现、可扩展的 GMR 动作数据处理与重定向工程。

项目的最终目标不是单纯生成机器人动作，而是培养独立分析、实现、调试和迁移 GMR 技术的能力，并为未来扩展到不同机器人平台奠定基础。

**核心理念：以工程实践掌握算法，以多样化动作检验技术，以跨机器人迁移验证能力。**

完整能力验收、边界与阶段路线见 [项目宗旨与研究路线](docs/项目宗旨与研究路线.md)。后续工程与实验遵循本宗旨。

学习从 [第 1 课：动作数据怎样让人体走起来](docs/学习01_动作参数与人体FK.md) 开始：先看简单行走与单帧关节位置，理解 FK，再逐步解释已有 GMR 实验。工程结果作为教材，学习按用户掌握的节奏推进。

随后阅读 [第 2 课：可视化流程与训练参考动作判断](docs/学习02_可视化原理与训练参考动作判断.md)，区分逐帧指定姿态、数值/几何筛查和受控动力学跟踪各自能支持的结论。

当前重点学习质量验收与问题诊断，持续记录在[本批动作排查记录](docs/质量排查/run_20261212_projects_v1/排查记录.md)。每次围绕一个现象补充证据、原因假设、验证过程与结论。

当前同步研究 90_19 与 85_14，保留论文两阶段逐帧 IK 对照；此前[跨帧修正记录](docs/质量排查/run_20261212_projects_v1/90_19与85_14_同步修正_20261213.md)保留作历史对照。当前数据准入状态以上方最终索引为准。

当前按[逐组排查进度](docs/质量排查/run_20261212_projects_v1/逐组排查进度.md)先分析和处理十类数据问题，暂不新增可视化；第一组未解决前不推进第二组。

十类结果的[整体筛查与完整可视化](docs/质量排查/run_20261212_projects_v1/整体筛查与完整可视化.md)提供历史动作的逐帧网格播放入口与复查位置。这些旧版本未因新版本的准入而自动合格。

90_19 的[早期修改日志](docs/质量排查/run_20261212_projects_v1/90_19_最终修改日志_20261213.md)和两条的[早期同步排查](docs/质量排查/run_20261212_projects_v1/90_19与85_14_同步修正_20261213.md)保留原始阶段结论；最终扩展版本、残余风险和文件哈希见[整段验收](docs/质量排查/run_20261212_projects_v1/整段训练适配与验收_20261213.md)。

## 2. Main Objectives

- Acquire and inspect human motion datasets.
- Process BVH and other motion capture formats.
- Retarget human motion to Unitree G1.
- Export and inspect robot motion data.
- Evaluate motion quality and continuity.
- Visualize retargeted motions.
- Diagnose failures with controlled, reproducible experiments and explain the underlying kinematics.
- Build independent robot adapters for future cross-robot transfer.

## 3. Project Workflow

1. Motion Data Acquisition
2. Raw Motion Inspection
3. Motion Preprocessing
4. GMR Retargeting
5. Robot Motion Data Export
6. Motion Quality Evaluation
7. Visualization and Validation
8. Failure Diagnosis, Controlled Comparisons and Reusable Methods

当前不开展强化学习、BeyondMimic 或 SuperMimic。训练是未来独立的结果验证手段，不是本阶段主线。

## 4. Project Structure

```text
GMR_Motion_Pipeline/
├── configs/
│   ├── robots/
│   └── retargeting/
├── scripts/
├── data/
│   ├── raw/
│   ├── retargeted/
│   └── processed/
├── evaluation/
│   ├── metrics/
│   └── reports/
├── visualization/
├── projects/
└── docs/
```

## 5. Initial Experimental Scope

- Current Research Robot: Unitree G1 (29 DoF)
- Deferred Extension: Booster K1 (22 DoF); retain independent configuration, no K1 experiments yet
- Current Dataset: AMASS CMU (1,983 motion sequences)
- Current Input Format: SMPL-X Stage II NPZ
- Retargeting Direction: Human Skeleton → Unitree G1

### Target Motion Categories

01. Run-up Backflip
02. Standing Backflip
03. 360° Flip
04. 180° Flip
05. Side Flip
06. Multiple Backflips
07. Side Roll
08. Standing Long Jump
09. Running Jump
10. Fall and Get Up

See [CMU target coverage](docs/CMU_十类目标动作候选分析.md) for candidate availability and limitations. All candidates require motion preview before labeling.

Category folders and candidate lists are indexed in [projects/README.md](projects/README.md).

## 6. Motion Quality Evaluation

- Data integrity
- Joint position limits
- Joint velocity
- Joint acceleration
- Motion continuity
- Root position and orientation
- Foot sliding
- Ground penetration
- Self-collision
- Dynamic simulation performance

## 7. Data Management

The project maintains three separate data stages:

- Raw Motion: Original motion capture data.
- Retargeted Motion: GMR-generated robot motion.
- Processed Motion: Validated and processed motion data.

Original motion data must never be overwritten.

Large datasets and generated binary files are stored separately from the Git source repository.

Dataset redistribution must comply with the original dataset licenses.

The public Git repository contains source code, configurations, indexes, documentation and experiment summaries. Complete AMASS motion files in `projects/*/motions/`, full experiment trajectories/previews, SMPL-X weights and local environments remain on the local machine. The AMASS package includes a `No Distribution` license; the public repository is not a dataset mirror. After obtaining the licensed data, use the included preparation and experiment scripts to recreate local files.

## 8. Development Environment

- Local Development: Windows + Visual Studio Code
- Version Control: Git + GitHub
- Experiment Execution: Ubuntu Server
- Current Robot: Unitree G1; K1 adaptation is deferred
- Retargeting Framework: General Motion Retargeting (GMR)

## 9. Relationship with Other Projects

This repository is independent of the existing GMR source project and the SuperMimic training project.

GMR_Motion_Pipeline focuses on motion data preparation and evaluation.

SuperMimic is a downstream motion learning and control project.

## 10. Project Status

Current Stage: G1 Kinematics, Baseline Diagnosis and Classified Candidate Retargeting.

Data preparation is complete; see [the data guide](docs/CMU_数据准备使用说明.md). The complete CMU library is on D:, with full candidate copies in `projects/<category>/motions/`. Formal research starts with a simple G1 walking control baseline; the ten difficult motion categories remain the research targets. Each experiment records data/model/configuration hashes, time sampling, FK/IK diagnostics, outputs and limitations in `experiments/`.

The first baseline is complete: [Experiment 0001 — G1 walking and wrist diagnosis](experiments/0001_g1_walk_baseline/README.md). It has finite outputs and passes sampled joint limits, but a wrist velocity peak also appears alongside substantial source-human wrist rotation. It is a diagnostic baseline, not an accepted robot motion or dynamics result.

[Experiment 0002 — right-wrist orientation cost control](experiments/0002_right_wrist_weight/README.md) reproduced that baseline exactly. Scaling only the right-wrist orientation costs by 0.1 reduced its yaw velocity peak by 62.39%, while increasing mean orientation error from 1.24° to 8.17°. This records a tracking/smoothness tradeoff on one clip, not a general parameter recommendation.

G1, K1 and all three SMPL-X body models have passed loading checks; see [model setup](docs/模型配置说明.md). This does not establish motion quality or physical feasibility. K1 remains deferred. Locally installed SMPL-X weights came from the user's download and are excluded from Git.

[Experiment 0003](experiments/0003_projects_g1/README.md) applies the original G1 mapping to the complete candidates in the ten `projects/` categories. Classified robot exports live in `projects/<category>/outputs/unitree_g1/<motion>/<batch>/`, with a central run index, source/version hashes and separate label, timing and quality status. See [output formats and workflow](docs/动作重定向输出与索引.md). Full robot motion exports remain local, subject to source-data licensing.

Current quality-review decisions are recorded in [the review tracker](docs/质量排查/run_20261212_projects_v1/逐组排查进度.md). The 88_05 input has a verified 60 FPS clock, but its local refit was rejected for promotion after comparison with original fit predictions; the suspect observation interval remains unresolved. Revised 88_05/90_19 robot candidates pass sampled foot nonpenetration only, with other checks pending. The separately requested 85_14 assessment rejects its current full G1 export as a training reference because of large joint steps and ground penetration. None of these results is approved for training or real-robot execution.

GitHub synchronization includes code, templates, configurations, indexes, aggregate reports and review documents. Full NPZ/PKL motions, model weights, per-frame diagnostics and rendered videos remain local under the exclusions above; links to those local artifacts require the licensed local workspace.

The current active motion is **90_19**: diagnose its shoulder IK behavior, validate the complete reference motion, then plan training validation after admission requirements are met. The 88_05 input-anomaly case and 85_14 correction work are paused. See [the staged research plan](docs/质量排查/run_20261212_projects_v1/90_19_主线与阶段验收.md).
