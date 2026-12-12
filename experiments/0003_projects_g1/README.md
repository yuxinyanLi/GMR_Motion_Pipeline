# 实验 0003：十类项目候选的 G1 初步重定向

后续学习与人工审核入口：[质量排查记录](../../docs/质量排查/run_20261212_projects_v1/排查记录.md)。该记录独立保留现象、假设和验证过程，不修改原始结果的审核状态。

研究问题：同一套未经逐片调参的 SMPL-X → G1 映射，能否处理项目已有的全部候选片段，并把结果、来源、类别证据与失败分别记录？

假设：统一条件可以建立后续故障诊断的基线。导出成功不表示语义、运动质量、真实时间基准或动力学已经合格。

配置：[0003_projects_g1.json](../../configs/experiments/0003_projects_g1.json)。执行入口：[retarget_projects_g1.py](../../scripts/retarget_projects_g1.py)。输出规范与完整操作说明见[动作重定向输出与索引](../../docs/动作重定向输出与索引.md)。

当前批次：`run_20261212_projects_v1`。总索引：[index.csv](../../data/indexes/retargeting/run_20261212_projects_v1/index.csv)，进度与结果：[summary.json](../../data/indexes/retargeting/run_20261212_projects_v1/summary.json)。完整机器人动作位于各类别的 `outputs/unitree_g1/<动作编号>/<批次>/` 中。

本批已完成：89 条不同源动作、97 份分类结果，0 条导出失败；完整机器人状态共 31,120 帧（按不同动作去重），采样 60 FPS。每份分类结果都含 NPZ、PKL、完整 trace、逐帧诊断、报告、人体骨架/G1 网格预览及峰值截图。

| 类别 | 完整结果数 |
| --- | ---: |
| 01 助跑后空翻候选 | 5 |
| 02 原地后空翻候选 | 5 |
| 03 360° 翻转候选 | 12 |
| 04 180° 翻转候选 | 10 |
| 05 侧空翻候选 | 1 |
| 06 连续空翻候选 | 2 |
| 07 侧滚翻候选 | 10 |
| 08 立定跳远候选 | 22 |
| 09 助跑跳跃候选 | 10 |
| 10 跌倒与自主起身候选 | 20 |

核验见 [audit.json](../../data/indexes/retargeting/run_20261212_projects_v1/audit.json)：全部源文件/代码/模型哈希及分类输出哈希一致，NPZ/PKL/trace 的时间和姿态一致，全部机器人 FK 复现差为 0。采样关节限位的最大越界为约 `2.84e-8 rad`，属于本次报告记录的数值残差，不能据此推导连续时间或动力学可行。动作数据及逐帧诊断共约 238 MiB，不含预览。

回归核验见 [regression_validation.json](../../data/indexes/retargeting/run_20261212_projects_v1/regression_validation.json)：原 walk 的所有轨迹数组逐项精确复现；侧空翻候选的人体 FK 在使用复用模型与重新加载模型时逐项一致；3 条短/中/长预览的帧数、30 FPS 与 640×480 分辨率通过实际解码抽检。97 份预览均通过文件哈希核验。

诊断入口：[90_08 侧空翻候选预览](../../projects/05_side_flip/outputs/unitree_g1/cmu_90_08/run_20261212_projects_v1/preview/human_g1.mp4)。右腕 yaw 在源帧 196 → 198 的离散速度约 87.40 rad/s；需要用源人体、IK 目标及机器人相邻帧进一步诊断，不能从视频“能播放”得出训练可用。其余诊断线索见 [review_queue.json](../../data/indexes/retargeting/run_20261212_projects_v1/review_queue.json)，该文件按峰值排序，不代表整体质量排名。

本轮保留整个候选片段，以声明的 120 FPS 整数抽样到 60 FPS。每个不同源动作重新初始化求解器；同一源文件的跨类别分配复用计算并保存完整副本。原始映射、原始人体数据和早期 walk 结果不被覆盖。没有继承实验 0002 的腕部调参。

11 条源动作存在 120/60 FPS 元数据冲突，输出保留明确标记。所有类别分配仍待人工确认，所有导出动作均为待审核候选。没有进行接触、自碰撞、动力学跟踪、训练或实机验证。

`run_validation_walk/` 仅用于验证批处理入口复用的核心没有改变原有 walk 数值结果，不属于十类候选计数。
