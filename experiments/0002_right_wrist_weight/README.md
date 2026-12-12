# 实验 0002：右腕朝向权重的单因素对照

日期：2026-12-12。主线：G1；K1 和训练继续暂缓。

## 问题与假设

实验 0001 在行走动作中发现右腕 yaw 约 20.12 rad/s 的峰值，同时原始人体腕部朝向也快速变化。本实验检验：**如果减弱右腕朝向任务，在输入不变的情况下，机器人腕部速度与位姿误差会怎样变化？**

假设是降低跟踪强度可能减小速度峰值，但会损失朝向精度。本实验不是寻找“最佳参数”，也不把“速度较小”直接作为动作合格判据。

## 严格保持和唯一改变

两组都使用完整的 `CMU/08/08_01_stageii.npz`、相同人体模型、G1 模型、求解器、阻尼、状态初值、采样和代码。均为原始 120 fps 的帧 `0,4,...,276`，共 70 帧、30 fps，没有剪裁、平滑或速度限制。

| 条件 | 第一阶段右腕朝向 cost | 第二阶段右腕朝向 cost |
| --- | ---: | ---: |
| 原权重 | 10 | 5 |
| 低权重 | 1 | 0.5 |

只改变 `right_wrist_yaw_link` 对应 `right_wrist` 的朝向 cost。位置 cost、其他部位、所有偏置与比例保持不变。左腕没有改权重，但全身耦合求解仍可能让左腕结果变化。

为什么是 10%，没有直接设零：上游初始化仅为非零任务建立偏置，而后续变换会访问缩放表中的腕部偏置；第一阶段右腕原先只有朝向 cost，完全关掉它会导致该偏置缺失。本轮保持任务结构，先改变一个非零参数因子，避免把目标变换的接入问题混入对照。

Mink 中 cost 乘在残差上再平方。因此 cost 乘 0.1，对应平方残差项系数约为原来的 0.01；任务的误差相关 LM 阻尼也会随之变化。这不是给关节设置速度上限。

## 对照是否成立

比较工具逐项核对，结果均通过：

- 新的原权重运行与实验 0001 的 qpos 最大绝对差 **0.0**，精确复现。
- 两组源文件 SHA-256、模型/代码哈希、环境和上游 commit 一致。
- 人体位置、朝向、采样帧、时间戳及缩放/偏置后的目标逐元素一致。
- 映射差异恰好只有上述两个朝向 cost 字段。
- 两组输出均为 70×36、全有限、没有采样帧关节角越界。

原始基线和原始映射没有覆盖。两组使用当前同一版运行器，配置独立保存。

## 实测结果

| 指标 | 原权重 | 右腕朝向 cost ×0.1 |
| --- | ---: | ---: |
| 右腕 yaw 关节速度峰值 | 20.120 rad/s | 7.567 rad/s |
| 右腕 body 全局角速度峰值 | 19.272 rad/s | 7.443 rad/s |
| 右腕位置误差均值 | 7.837 cm | 7.607 cm |
| 右腕朝向误差均值 | 1.243° | 8.174° |
| 右腕朝向误差 P95 | 1.599° | 11.671° |
| 右腕朝向误差最大值 | 1.734° | 27.767° |
| 左腕 yaw 速度峰值 | 4.396 rad/s | 4.899 rad/s |
| 右踝 pitch 速度峰值 | 8.809 rad/s | 8.796 rad/s |
| 全身关节速度峰值 | 20.120 rad/s | 8.796 rad/s |

右腕 yaw 峰值降低约 **62.39%**。原来的峰值时刻仍是输出 49→50 帧、源帧 196→200，约 1.633→1.667 秒；同一时刻的速度由 −20.120 变成 −7.567 rad/s。

位置与朝向误差都对**相同的缩放/偏置目标**计算，报告物理距离与旋转测地角，而非用更低的优化权重人为压低评价指标。右腕 body 的真实全局角速度峰值也降低，说明变化不只发生在单个关节坐标的数值表达中；关节速度与 body 三维角速度仍是不同量。

低权重结果的全身最大值位于右踝，不能说“腕部问题转移到了脚踝”：原权重右踝本来就有约 8.809 rad/s 的峰值，调整后约 8.796 rad/s，几乎没变。

## 可以得出的结论

**在本条行走动作和当前求解设置下，减弱右腕朝向跟踪确实减小了右腕快速变化，同时明显牺牲朝向精度。** 速度下降不等于整体动作质量提高，27.77° 的最大朝向偏差也说明只看均值会遗漏重要误差。

本实验支持“右腕朝向任务对输出峰值有影响”，不证明原始输入一定是噪声，不证明 IK 没有其他问题，也不证明 0.1 是最佳权重。单条动作、单个权重水平不能直接推广到空翻或其他机器人。

## 本轮学到的算法关系

1. 朝向任务是软目标：降低权重，优化器允许更大的朝向误差，以换取其他目标和数值更新上的折中。
2. 权重不是速度限制：本轮未增加速度约束，速度下降是优化结果，不是一个硬保证。
3. 全身 IK 是耦合的：右腕权重变化，也可能让未修改的左腕结果略变。
4. “输入不变”要验证到实际人体和目标位姿，不能只核对两个文件名。
5. 跑通、限位通过、峰值降低、任务精度、动力学可行，是不同层次的证据。

## 查看与复现

- [四联对照图](run_001_comparison/comparison.png)：角度、速度、位置残差与朝向残差。
- [比较报告](run_001_comparison/comparison.json)、[指标表](run_001_comparison/metrics.csv)、[29 个关节的峰值表](run_001_comparison/joint_peak_summary.csv)。
- [低权重人体/G1 FK 骨架预览](run_001_low_weight/human_g1_fk.mp4)。
- 两组完整数据分别在 `run_001_baseline/` 与 `run_001_low_weight/`；包含 NPZ、PKL、逐帧诊断与代码/配置快照。

完整轨迹、PNG、视频只在本机保留，遵循已确定的公开仓库同步范围。此轮没有自动提交或推送。

```powershell
# 每次运行使用新目录名，避免覆盖已有结果
.\.venv-models\Scripts\python.exe scripts/run_g1_baseline.py --config configs/experiments/0002_baseline.json --output experiments/0002_right_wrist_weight/run_002_baseline
.\.venv-models\Scripts\python.exe scripts/run_g1_baseline.py --config configs/experiments/0002_right_wrist_rot_0p1.json --output experiments/0002_right_wrist_weight/run_002_low_weight
.\.venv-models\Scripts\python.exe scripts/analyze_g1_baseline.py experiments/0002_right_wrist_weight/run_002_baseline
.\.venv-models\Scripts\python.exe scripts/analyze_g1_baseline.py experiments/0002_right_wrist_weight/run_002_low_weight
.\.venv-models\Scripts\python.exe scripts/compare_g1_runs.py experiments/0002_right_wrist_weight/run_002_baseline experiments/0002_right_wrist_weight/run_002_low_weight --reference experiments/0001_g1_walk_baseline/run_001 --output experiments/0002_right_wrist_weight/run_002_comparison
```

下一步先核对人体腕部原始姿态与期望保留的动作语义，再决定是否引入时间平滑、选择中间权重或对高难动作采用不同任务策略。各项仍应单独对照，不把所有修正同时加入。接触、脚滑、自碰撞、动力学跟踪、K1 和训练均未在此轮验证。
