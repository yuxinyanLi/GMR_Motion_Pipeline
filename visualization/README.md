# 可视化与学习演示

十类项目动作的完整 60 FPS 人体网格/G1 网格对照见[整体筛查与完整可视化](../docs/质量排查/run_20261212_projects_v1/整体筛查与完整可视化.md)。本地页面为 `visualization/demos/full-review/index.html`，支持分类、慢放、逐帧、峰值定位和按列表连续播放；其状态仍为待质量审核。

第一项学习演示见 [动作参数与人体 FK](../docs/学习01_动作参数与人体FK.md)。

- 生成工具：`scripts/build_walk_lesson.py`。
- 交互演示模板：`visualization/templates/walk-lesson.html`。
- 本地生成内容：`visualization/demos/walk-lesson/`。
- 本轮使用人体真实网格和 G1 已有模型，G1 动画复用实验 0001，不做新 IK 求解。

本地演示含动作轨迹与模型可视化，已排除 Git 同步。生成报告保留在该目录的 `lesson-report.json`，学习说明列出观看顺序与限制。
