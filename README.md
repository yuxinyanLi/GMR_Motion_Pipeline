# GMR_Motion_Pipeline

**通过工程实践系统掌握 General Motion Retargeting**

## 1. Project Overview

### Project Mission

本项目旨在通过多来源、多类型、多难度的人体动作数据，系统研究 General Motion Retargeting 技术，掌握从原始人体动作数据解析、人体运动学建模、机器人运动学适配，到动作重定向、结果评估和问题诊断的完整技术链条。

以 Unitree G1 为第一阶段主要研究平台，以高难度全身运动为主要研究对象，逐步建立一套模块化、自动化、可复现、可扩展的 GMR 动作数据处理与重定向工程。

项目的最终目标不是单纯生成机器人动作，而是培养独立分析、实现、调试和迁移 GMR 技术的能力，并为未来扩展到不同机器人平台奠定基础。

**核心理念：以工程实践掌握算法，以多样化动作检验技术，以跨机器人迁移验证能力。**

完整能力验收、边界与阶段路线见 [项目宗旨与研究路线](docs/项目宗旨与研究路线.md)。后续工程与实验遵循本宗旨。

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

Current Stage: G1 Kinematics and Single-Motion Baseline Experiments.

Data preparation is complete; see [the data guide](docs/CMU_数据准备使用说明.md). The complete CMU library is on D:, with full candidate copies in `projects/<category>/motions/`. Formal research starts with a simple G1 walking control baseline; the ten difficult motion categories remain the research targets. Each experiment records data/model/configuration hashes, time sampling, FK/IK diagnostics, outputs and limitations in `experiments/`.

The first baseline is complete: [Experiment 0001 — G1 walking and wrist diagnosis](experiments/0001_g1_walk_baseline/README.md). It has finite outputs and passes sampled joint limits, but a wrist velocity peak also appears alongside substantial source-human wrist rotation. It is a diagnostic baseline, not an accepted robot motion or dynamics result.

G1, K1 and all three SMPL-X body models have passed loading checks; see [model setup](docs/模型配置说明.md). This does not establish motion quality or physical feasibility. K1 remains deferred. Locally installed SMPL-X weights came from the user's download and are excluded from Git.
