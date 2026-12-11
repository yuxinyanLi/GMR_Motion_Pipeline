# 机器人模型配置

已配置两台标准机器人，统一路径见 [`models.example.json`](../models.example.json)，本机覆盖配置为 `configs/models.local.json`。

- Unitree G1：29 自由度，根 body `pelvis`，入口 `third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml`。
- Booster K1：22 自由度，根 body `Trunk`，入口 `third_party/GMR/assets/booster_k1/K1_serial.xml`。

完整模型和网格保存在官方 GMR 检出中，对应映射保存在 `configs/retargeting/`。下载不等于检查通过，实际加载结果见 `evaluation/reports/models_setup.json`。

使用步骤见 [模型配置说明](../../docs/模型配置说明.md)。当前没有运行 GMR。
