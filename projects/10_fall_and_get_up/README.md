# 10 跌倒与自主起身 / Fall and Get Up

本目录保存完整人体候选数据；G1 初步重定向结果按 `outputs/unitree_g1/<动作编号>/<批次>/` 保存，均待质量审核。总索引与文件格式见[输出规范](../../docs/动作重定向输出与索引.md)。

- 描述检索候选：20 条；优先候选：8 条。
- 证据状态：`components_only`，全部 `review_status=unreviewed`。
- 判断限制：跌倒和地面起身分别有候选，尚未确认同序列连续跌倒后自主起身；主动躺下不等同跌倒。

`motions/` 存放本类别候选的完整原始 NPZ 副本，包含全部帧与数组，可直接打开使用。`candidates.csv` 中 `local_path` 指向本目录内完整文件，`source_path` 保留 D 盘来源。同一动作可属于多个候选类别。`priority=True` 表示优先预览，不表示已经合格。

本地副本已逐文件核对 SHA-256，与原始文件一致；类别与动作质量尚未人工确认。原始帧率对照不同的文件仍需核实；数据未重采样、未切分、未修改。

后续人工选片记录请另建 `review.csv`，建议字段为 motion_id、source_sha256、start_frame、end_frame、verified_fps、accepted、review_note。不要直接修改自动生成的 candidates.csv。
