# CMU 数据准备使用说明

本项目用于练习 GMR，并为自己的 Unitree G1 模型准备更好的动作数据。当前阶段只完成数据解压、核验、索引和十类候选分配；动作预览、片段确认与 GMR 重定向属于后续阶段。

GitHub 同步范围：原包内 AMASS 许可证包含 `No Distribution` 条款，因此本机完整动作保留在 `projects/*/motions/` 与 D 盘，但不推送到公开仓库。GitHub 保存目录说明、候选 CSV、源文件哈希、准备工具和统计报告；本机数据没有删除。其他机器取得授权数据后可重新运行准备工具恢复完整目录。

## 数据放在哪里

- 原始压缩包：项目内 `data/CMU.tar.bz2`，保留不动。
- 解压数据根目录：`D:\MotionDatasets\CMU_verified`。
- 实际原始动作：`D:\MotionDatasets\CMU_verified\CMU\<主体编号>\<动作编号>_stageii.npz`。
- 解压核验标记：数据根目录的 `EXTRACTION_VERIFIED.json`，项目内副本为 `data/indexes/cmu/extraction.json`。
- 本机路径配置：`configs/datasets.local.json`，不提交 Git。
- 十类入口：[projects/README.md](../projects/README.md)。
- 各类别完整文件：`projects/<编号_类别>/motions/*.npz`，本机共 97 份、约 415 MiB，均已逐文件核对 SHA-256。

D 盘保留完整原始库，项目各类别的 `motions/` 中另存候选的完整 NPZ 副本，可直接打开使用。同一多标签动作在相关类别下各保存一份。`candidates.csv` 的 `local_path` 是相对类别目录的本地完整文件路径，`source_path` 保留 D 盘来源。没有命中十类检索规则的动作仍保留在原始目录，并列入 `data/indexes/cmu/unassigned_motions.csv`。

## 如何看分类结果

打开 `projects/README.md`，进入对应编号目录：

```text
projects/
  01_run_up_backflip/
  02_standing_backflip/
  03_flip_360/
  04_flip_180/
  05_side_flip/
  06_multiple_backflips/
  07_side_roll/
  08_standing_long_jump/
  09_running_jump/
  10_fall_and_get_up/
```

每个类别目录包含 `README.md`、`candidates.csv`、`LICENSE.txt` 和存放完整文件的 `motions/`。例如侧空翻文件为 `projects/05_side_flip/motions/90_08_stageii.npz`。`priority=True` 是优先检查文件，`evidence_status` 与 `caveat` 说明描述能支持什么、还有哪些条件未确认。`review_status=unreviewed` 表示尚未预览，也不表示已经适合 G1。

这是最初的候选分配，同一动作可被多个类别引用。例如 01 和 02 的后翻候选可能相同，需要后续确认起跳方式再区分。03、04 保留转体相关候选，尚未把转体跳认定为身体倒置的空翻；10 包含跌倒、起身的组成动作，尚未确认为完整连续恢复。

旧的 walking/running 等空目录是最初建立的通用实验占位，保留备用；当前十类准备结果以带编号的目录为准。

## 常用命令

在项目根目录执行，数据脚本使用 Python 3.12 和 NumPy。当前机器已有所需依赖，其他机器可参考 `requirements-data.txt`。

```powershell
# 查询侧空翻候选并核对源文件 SHA-256
python scripts/query_cmu.py --category side_flip --limit 5 --verify

# 查询助跑跳跃候选
python scripts/query_cmu.py --category running_jump --limit 5

# 查看最初的数据准备完成状态与各类数量
Get-Content data/indexes/cmu/preparation.json -Encoding utf8
```

重新生成分类（不会改变原始 NPZ）：

```powershell
python scripts/index_cmu_categories.py
python scripts/prepare_cmu_projects.py --root D:/MotionDatasets/CMU_verified
```

生成工具会保存完整 NPZ 副本并核对哈希，更新 `candidates.csv`、各目录 `README.md` 和准备状态文件。再次运行会保留已存在且哈希一致的完整文件；如本地文件内容不同，会拒绝覆盖。人工记录请另存为 `review.csv`；建议字段为 `motion_id,source_sha256,start_frame,end_frame,verified_fps,accepted,review_note`。

## 完成状态与范围

本机已完成：2,080 个文件落盘核验通过，其中 1,983 条为动作序列；十类目录共包含 89 个独立动作、97 条分类记录，另有 1,894 条未分配动作完整保留。优先预览清单包含 37 个独立文件。

`extraction.json` 中 `status=verified` 表示解压时逐一重新读取落盘文件，其大小与 SHA-256 均符合 manifest；`preparation.json` 中 `status=data_prepared_pending_preview` 表示分类目录和路径接入已完成。两份状态都存在且符合当前 manifest 时，才表示本阶段准备完成。

本阶段没有修改、重采样、切分任何动作，没有启动 GMR，也没有产生机器人动作结果。数据质量是否适合 G1 仍需后续评估。300 条原始帧率对照存在差异的记录已保留，不能在当前阶段盲目修正。

后续先预览并核定候选与帧率，再选少量动作练习 GMR。当前无需安装或启动 GMR 环境。
