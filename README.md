# GMR_Motion_Pipeline

**Human Motion Retargeting and Dataset Processing Pipeline for Unitree G1**

## 1. Project Overview

GMR_Motion_Pipeline is an independent research project for human motion data processing, robot motion retargeting, motion quality evaluation, and dataset preparation.

The initial target is to retarget human motion data to the Unitree G1 humanoid robot using General Motion Retargeting (GMR).

## 2. Main Objectives

- Acquire and inspect human motion datasets.
- Process BVH and other motion capture formats.
- Retarget human motion to Unitree G1.
- Export and inspect robot motion data.
- Evaluate motion quality and continuity.
- Visualize retargeted motions.
- Prepare motion datasets for downstream reinforcement learning and motion tracking.

## 3. Project Workflow

1. Motion Data Acquisition
2. Raw Motion Inspection
3. Motion Preprocessing
4. GMR Retargeting
5. Robot Motion Data Export
6. Motion Quality Evaluation
7. Visualization and Validation
8. Dataset Preparation for Training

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

- Target Robot: Unitree G1
- Initial Dataset: LAFAN1
- Initial Input Format: BVH
- Retargeting Direction: Human Skeleton → Unitree G1

### Planned Motion Categories

- Walking
- Running
- Jumping
- Squatting
- Dancing
- Turning
- Falling and Getting Up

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

## 8. Development Environment

- Local Development: Windows + Visual Studio Code
- Version Control: Git + GitHub
- Experiment Execution: Ubuntu Server
- Robot Target: Unitree G1
- Retargeting Framework: General Motion Retargeting (GMR)

## 9. Relationship with Other Projects

This repository is independent of the existing GMR source project and the SuperMimic training project.

GMR_Motion_Pipeline focuses on motion data preparation and evaluation.

SuperMimic is a downstream motion learning and control project.

## 10. Project Status

Current Stage: Project Structure Initialization.

The retargeting scripts, configurations, evaluation tools, and experimental datasets will be added and validated incrementally.