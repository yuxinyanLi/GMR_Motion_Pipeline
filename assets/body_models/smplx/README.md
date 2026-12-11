# SMPL-X 人体模型存放目录

这里存放人体模型权重，不是 CMU 动作 NPZ。模型尚未下载时不得用空文件或动作文件代替。

本机已从用户提供的 `models_smplx_v1_1.zip` 原样导入以下三个 PKL，均通过落盘哈希核验与模型加载检查。安装记录为 `evaluation/reports/smplx_installation.json`，加载报告为 `evaluation/reports/models_setup.json`。以下获取步骤供其他机器参考。

请本人访问 https://smpl-x.is.tue.mpg.de/ ，注册/登录并同意模型许可，在 Download 页面获取包含 male、female、neutral 的 SMPL-X 模型包。按当前项目的 PKL 配置，将原始模型文件放在本目录：

```text
SMPLX_MALE.pkl
SMPLX_FEMALE.pkl
SMPLX_NEUTRAL.pkl
```

不要下载成 SMPL 或 SMPL-H。如下载的是 NPZ 格式人体模型，可将 `configs/models.local.json` 中 `smplx.extension` 改为 `npz`，并放入对应三个 `.npz` 文件；它们不是 `*_stageii.npz` 动作文件。

权重被 `.gitignore` 排除。下载后运行项目的 `scripts/check_models.py` 检查文件和人体模型能否加载。完整步骤见 [模型配置说明](../../../docs/模型配置说明.md)。
