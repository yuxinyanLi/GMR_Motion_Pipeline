# CMU 十类候选数据目录

本阶段仅完成原始数据解压、完整性核验及按描述分配候选；尚未运行 GMR。

每个类别的 `motions/` 内存放完整 NPZ 文件副本，全部帧与数组保持原样；`candidates.csv` 是辅助索引。

| 编号 | 类别 | 候选数 | 优先数 |
| --- | --- | ---: | ---: |
| 01 | [助跑后空翻](01_run_up_backflip/README.md) | 5 | 3 |
| 02 | [原地后空翻](02_standing_backflip/README.md) | 5 | 2 |
| 03 | [360° 翻转](03_flip_360/README.md) | 12 | 4 |
| 04 | [180° 翻转](04_flip_180/README.md) | 10 | 3 |
| 05 | [侧空翻](05_side_flip/README.md) | 1 | 1 |
| 06 | [连续空翻](06_multiple_backflips/README.md) | 2 | 2 |
| 07 | [侧滚翻](07_side_roll/README.md) | 10 | 5 |
| 08 | [立定跳远](08_standing_long_jump/README.md) | 22 | 5 |
| 09 | [助跑跳跃](09_running_jump/README.md) | 10 | 7 |
| 10 | [跌倒与自主起身](10_fall_and_get_up/README.md) | 20 | 8 |

共 89 个独立动作进入至少一个候选类别，1894 条尚未分配。
已实际保存 97 份完整 NPZ，动作数据共 434,771,296 字节；多标签动作在不同类别各保存一份。
未分配动作仍完整保存在 D 盘；清单见 ../data/indexes/cmu/unassigned_motions.csv。

旧的 walking/running 等空目录属于初始通用实验占位，目前十类数据准备以本页为准。
检索命中不代表符合完整类别定义或适合 G1；各目录 README 记录了判定限制。
