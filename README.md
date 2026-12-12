# GMR_Motion_Pipeline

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

当前按[逐组排查进度](docs/质量排查/run_20261212_projects_v1/逐组排查进度.md)先分析和处理十类数据问题，暂不新增可视化；第一组未解决前不推进第二组。

十类结果的[整体筛查与完整可视化](docs/质量排查/run_20261212_projects_v1/整体筛查与完整可视化.md)提供全部动作的逐帧网格播放入口与复查位置。数值触发条件用于排查，当前尚未批准动作质量或训练适用性。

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
