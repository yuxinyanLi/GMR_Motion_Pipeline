# CMU 数据包检查与项目接入

检查日期：2026-12-11。对象：项目的 `data/CMU.tar.bz2`。
已完整读取压缩包并生成索引，随后实际解压到 `D:\MotionDatasets\CMU_verified\CMU`，2,080 个文件均通过落盘 SHA-256 核验。原始压缩包未修改，没有提交或推送 Git，没有启动 GMR。

## 1. 完整性结论

**本地包通过全量读取与结构检查，但尚不能证明它覆盖官方某个版本的全部 CMU 数据。**

已通过：bzip2 全流解码与尾部读取、tar 成员读取、NPZ 内每个 ZIP 条目的 CRC 检查、非 object 数组解析与有限值检查、动作 `poses/trans` 帧数一致性及帧率合法性检查。未发现重复路径、不安全路径或链接类成员。校验错误为 0。

有 2,079 个 NPZ 包含 object 类型的辅助元数据。为避免执行 pickle，检查只验证这些条目的 ZIP CRC 和 NPY 头，没有反序列化其对象内容；动作数值数组已读取检查。此结论也不代表没有脚滑、穿地、姿态抖动或重定向问题。

尚缺：与下载时选定的 AMASS 发布版本相对应的官方文件清单或官方 SHA-256。因此不能把“压缩包可完整读取”表述为“包含原始 CMU 数据库的所有动作”。不同 AMASS 格式/版本不能仅凭压缩包名称或大小相互比较。

本地压缩包：

- 大小：11,572,134,418 字节，约 10.78 GiB。
- SHA-256：`8a276bd0ed23fa72202f80f1dcf8fd9a336eb053ad86233cd47a9a2f51210270`。
- 结果依据：[`audit.json`](../data/indexes/cmu/audit.json) 和 [`manifest.jsonl`](../data/indexes/cmu/manifest.jsonl)。本地哈希供后续复核，不是官方真实性证明。

## 2. 实际动作数量和格式

| 项目 | 实测数量 |
| --- | ---: |
| 动作序列 `*_stageii.npz` | **1,983** |
| Stage I 拟合辅助文件 `*_stagei.npz` | 96 |
| `LICENSE.txt` | 1 |
| 普通文件总数 | 2,080 |
| 目录数（含 CMU 根目录） | 97 |
| 主体编号目录数 | 96 |
| 帧数合计 | 3,451,735 |
| 文件内容合计 | 27,261,391,446 字节，约 **25.39 GiB** |

这里的 1,983 是序列文件数，不是语义动作种类数，也不是最终可用于机器人训练的片段数。一条序列可能包含多个动作，筛选、切分后数量会变化。96 个目录也不直接等同于 96 位独立参与者。

全部动作实测为 `surface_model_type=smplx`，`poses.shape=(T,165)`、`trans.shape=(T,3)`；并非 BVH、AMC 或 SMPL-H 格式。应接入 GMR 的 SMPL-X 流程，不能按 BVH 输入处理，也不能套用 SMPL-H 的 156 维切片。

全部 NPZ 声明 `mocap_frame_rate=120`，按声明值相加约 7.99 小时。**其中 300 条对应的 CMU 原始官方记录为 60 fps。** 原始采样率和拟合输出率可能不同，必须结合帧数、原始时长或播放结果判断是否重采样；当前没有自动修改帧率，7.99 小时也不作为核定的真实总时长。

## 3. 十类目标动作候选（已按用户清单更新）

原先按 README 通用类别的临时筛选已替换。当前以助跑后空翻、原地后空翻、360° 翻转、180° 翻转、侧空翻、连续空翻、侧滚翻、立定跳远、助跑跳跃、跌倒与自主起身为目标。

逐类证据、实际包内文件和缺失原始动作，见 [十类目标动作候选分析](CMU_十类目标动作候选分析.md)。当前只有侧空翻、助跑跳跃两类有明确描述候选，其余为相关候选或组成动作，均待预览确认。1,925 条序列可匹配非空描述，58 条尚无非空描述。

## 4. D 盘解压已完成

当前数据根目录：`D:\MotionDatasets\CMU_verified`。本次实际解压约用 227 秒，落盘内容约 25.39 GiB，2,080 个文件全部核验通过。完成标记为根目录的 `EXTRACTION_VERIFIED.json`，项目内回执为 [`extraction.json`](../data/indexes/cmu/extraction.json)。下述命令供重建时参考；现有目录无需重复解压，脚本会拒绝覆盖。

检查时 D 盘约有 287 GiB 可用，足够容纳本包。脚本按内容大小加 10% 余量（至少 2 GiB）检查空间，本包要求约 27.93 GiB，实际建议预留至少 35 GiB；若还要复制一份压缩包，另加约 10.78 GiB。不要先生成一份中间 `.tar`，以免多占约 25.4 GiB。

现有 `D:\MotionDatasets\AMASS_SMPLX_G\CMU` 在检查时为空。为使下一步可复核且避免与该目录混用，推荐新建的数据根目录为 `D:\MotionDatasets\CMU_verified`，最终动作路径为 `D:\MotionDatasets\CMU_verified\CMU\<主体>\<动作>_stageii.npz`。

在项目根目录先预检（**此命令已验证通过，不写入 D 盘**）：

```powershell
python scripts/extract_cmu.py data/CMU.tar.bz2 --destination D:\MotionDatasets\CMU_verified
```

重建到新的、不存在的目标目录时可执行（本次实际执行增加了 `--workers 8 --receipt data/indexes/cmu/extraction.json`）：

```powershell
python scripts/extract_cmu.py data/CMU.tar.bz2 --destination D:\MotionDatasets\CMU_verified --execute
```

脚本会先核对整包 SHA-256，再写入同级唯一暂存目录；拒绝已存在的目标目录、不安全路径及链接类成员，只接受 manifest 中的文件；逐个重新读取落盘文件核对大小和 SHA-256。全量通过后写入 `EXTRACTION_VERIFIED.json`，再将暂存目录改为正式目录。不会覆盖原包或现有目标目录。

失败或中断时保留暂存目录用于检查，不会标记成功，也不自动删除任何数据。该脚本目前不支持断点续解；重试前应检查失败原因和剩余空间，选择新的目标目录。

真实 25.39 GiB 数据已解压，并逐文件重新读取核对大小及 SHA-256。小样本验证还覆盖了默认预检、覆盖拒绝、整包哈希变化拒绝和不安全路径检查。并行解码器通过了截断与损坏压缩流的拒绝测试。

## 5. 索引接入本项目

项目已具备原始数据、索引、查询及十类候选目录。89 条独立动作进入至少一个候选类别，共 97 条分类记录，同时在各类 `motions/` 中保存了 97 份完整 NPZ 副本（434,771,296 字节），均核对了源文件 SHA-256；其余 1,894 条保留在原始库并列入未分配清单。入口见 [`projects/README.md`](../projects/README.md)，完整使用说明见 [数据准备使用说明](CMU_数据准备使用说明.md)。

| 文件 | 用途 |
| --- | --- |
| `data/indexes/cmu/manifest.jsonl` | 全部文件的相对路径、大小、SHA-256、数组形状与类型 |
| `data/indexes/cmu/motions.csv` | 1,983 条动作的基础信息 |
| `data/indexes/cmu/catalog.csv` | 动作 ID、描述、候选类别、审核状态、帧率对照及文件哈希 |
| `configs/datasets.example.json` | 外部数据根目录与项目内索引的映射示例 |
| `scripts/query_cmu.py` | 按类别查询并将相对路径解析到 D 盘，可校验文件哈希 |
| `scripts/audit_cmu.py` | 只读全包审计工具，依赖 NumPy |
| `scripts/extract_cmu.py` | 预检及受控解压工具，复用审计的路径检查 |
| `scripts/index_cmu_categories.py` | 描述与实际文件匹配，生成候选目录 |
| `scripts/prepare_cmu_projects.py` | 从已核验的数据根目录生成十类候选文件夹和未分配清单 |
| `data/indexes/cmu/preparation.json` | 数据准备状态、分类数量和原始文件来源 |

例如：

```powershell
# 当前候选已接通 D 盘，available 为 true
python scripts/query_cmu.py --category side_flip --limit 5

# 检查候选文件是否与索引哈希一致
python scripts/query_cmu.py --category side_flip --limit 5 --verify

# 换机器或改数据存储位置，只覆盖根目录
$env:CMU_DATA_ROOT = 'D:\MotionDatasets\CMU_verified'
```

也可复制 `configs/datasets.example.json` 为 `configs/datasets.local.json`，再用 `--config configs/datasets.local.json` 指定。根目录必须是包含 `CMU` 子目录的目录，因为索引的 `relative_path` 已包含 `CMU/`。

下一阶段按“候选 → 人体动作预览 → 核实帧率和切分区间 → GMR SMPL-X 到 G1 → 质量评估”推进。审核记录应另存为人工维护的选片清单，包含 `motion_id`、`source_sha256`、起止帧、核定 FPS、人工类别和状态；不要直接修改生成后会被覆盖的 CSV。重定向结果用 motion_id 关联源文件、片段、模型版本和配置。

GMR 官方仓库提供 [`smplx_to_robot.py`](https://github.com/YanjieZe/GMR) 对应流程。G1、K1 模型与映射，以及用户下载的三种 SMPL-X 人体模型均已接入并通过加载检查。准备阶段结束后已开展 [G1 首条运动学基线](../experiments/0001_g1_walk_baseline/README.md)，并记录源输入与输出的腕部变化诊断；K1 仍仅保留模型配置，暂缓实验。模型状态见 [模型配置说明](模型配置说明.md)。

`.gitignore` 只新增了本地 CMU 压缩包、可选解码器目录和本机配置的排除规则；原有 BVH/NPZ 等项目数据规则未扩大排除。索引、脚本、配置示例和报告可按项目流程审阅。原始数据及模型的使用和分发要求以各自许可证为准，本包包含 `CMU/LICENSE.txt`。

默认单进程审计可直接执行：

```powershell
python scripts/audit_cmu.py data/CMU.tar.bz2
```

本次为加速全量读取，使用了仅安装在 `data/indexes/cmu/tools/runtime` 的可选 `indexed_bzip2==2.0.1`，没有修改系统 Python 环境。移除该本地工具目录不影响默认单进程审计或数据索引。
