# GMR_Motion_Pipeline：Git 与 GitHub 完整操作流程

> 本文记录本次从 Windows 本地创建 `GMR_Motion_Pipeline`，到初始化
> Git、关联 GitHub、处理双方已有提交历史、配置网络代理并成功 Push
> 的完整过程。
>
> **适用对象：** 初次使用 Git / GitHub 的开发者\
> **本地系统：** Windows + PowerShell + Visual Studio Code\
> **远程平台：** GitHub\
> **项目名称：** `GMR_Motion_Pipeline`\
> **文档性质：** 实际操作复盘 + 后续日常使用手册

------------------------------------------------------------------------

## 目录

1.  [本次项目的最终结构与目标](#1-本次项目的最终结构与目标)
2.  [先理解
    Git、GitHub、Remote、认证和代理](#2-先理解-gitgithubremote认证和代理)
3.  [本地环境与项目目录准备](#3-本地环境与项目目录准备)
4.  [创建项目目录结构](#4-创建项目目录结构)
5.  [创建 README.md](#5-创建-readmemd)
6.  [配置 .gitignore](#6-配置-gitignore)
7.  [使用 .gitkeep 保留空目录](#7-使用-gitkeep-保留空目录)
8.  [初始化 Git 并统一 main 分支](#8-初始化-git-并统一-main-分支)
9.  [配置本项目的 Git 提交身份](#9-配置本项目的-git-提交身份)
10. [第一次 Commit：保存本地初始版本](#10-第一次-commit保存本地初始版本)
11. [连接 GitHub 远程仓库](#11-连接-github-远程仓库)
12. [合并 GitHub 已有历史与本地历史](#12-合并-github-已有历史与本地历史)
13. [Push 失败的排查与代理配置](#13-push-失败的排查与代理配置)
14. [验证上传结果](#14-验证上传结果)
15. [以后每天如何使用 Git 管理项目](#15-以后每天如何使用-git-管理项目)
16. [Windows 与 Ubuntu
    服务器协作流程](#16-windows-与-ubuntu-服务器协作流程)
17. [常见问题与恢复方法](#17-常见问题与恢复方法)
18. [动作数据、Git LFS
    与公开仓库注意事项](#18-动作数据git-lfs-与公开仓库注意事项)
19. [本次操作的最终状态记录](#19-本次操作的最终状态记录)
20. [常用命令速查表](#20-常用命令速查表)

------------------------------------------------------------------------

# 1. 本次项目的最终结构与目标

## 1.1 项目定位

`GMR_Motion_Pipeline`
是一个独立的人体动作数据处理与机器人动作重定向工程。当前初始目标是围绕
Unitree G1，逐步完成：

-   人体动作数据的获取与检查；
-   BVH 等动作捕捉数据的预处理；
-   使用 General Motion Retargeting（GMR）将人体动作重定向到 Unitree
    G1；
-   保存和检查机器人动作结果；
-   评估动作质量与连续性；
-   可视化重定向结果；
-   为后续运动追踪、强化学习和 SuperMimic 等下游项目准备动作数据。

本项目采用独立目录，不直接覆盖之前已有的 GMR 工程，也不把 SuperMimic
训练代码混入本项目。

## 1.2 本地项目位置

本次 Windows 本地项目根目录：

``` text
C:\Users\tatak\Projects\GMR_Motion_Pipeline
```

GitHub 仓库：

``` text
https://github.com/yuxinyanLi/GMR_Motion_Pipeline
```

GitHub 仓库所有者：`yuxinyanLi`\
本地与远程统一使用的分支：`main`

## 1.3 项目目录结构

本次建立的目录如下：

``` text
GMR_Motion_Pipeline/
│
├── .gitignore
├── README.md
│
├── configs/
│   ├── robots/
│   │   └── .gitkeep
│   └── retargeting/
│       └── .gitkeep
│
├── scripts/
│   └── .gitkeep
│
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   ├── retargeted/
│   │   └── .gitkeep
│   └── processed/
│       └── .gitkeep
│
├── evaluation/
│   ├── metrics/
│   │   └── .gitkeep
│   └── reports/
│       └── .gitkeep
│
├── visualization/
│   └── .gitkeep
│
├── projects/
│   ├── walking/
│   │   └── .gitkeep
│   ├── running/
│   │   └── .gitkeep
│   ├── jumping/
│   │   └── .gitkeep
│   ├── squatting/
│   │   └── .gitkeep
│   ├── dancing/
│   │   └── .gitkeep
│   ├── turning/
│   │   └── .gitkeep
│   └── getting_up/
│       └── .gitkeep
│
└── docs/
    └── .gitkeep
```

各目录的职责：

  目录                     主要职责
  ------------------------ --------------------------------------------------
  `configs/robots/`        机器人模型相关配置，例如 G1 关节、骨架和模型参数
  `configs/retargeting/`   GMR 重定向参数、映射关系和实验配置
  `scripts/`               数据检查、预处理、重定向、导出等脚本
  `data/raw/`              原始人体动作数据
  `data/retargeted/`       GMR 生成的机器人动作数据
  `data/processed/`        验证、筛选和转换后的动作数据
  `evaluation/metrics/`    动作质量评估指标和计算结果
  `evaluation/reports/`    每组动作的评估报告
  `visualization/`         动作播放、轨迹和可视化工具
  `projects/`              按动作类别组织的独立实验
  `docs/`                  安装说明、工作流程、数据格式和实验记录

`projects/` 使用统一的小写英文目录名，后续新增动作类别时沿用这一规则。

------------------------------------------------------------------------

# 2. 先理解 Git、GitHub、Remote、认证和代理

这几个概念必须分清。它们解决的是不同问题。

## 2.1 Git 是什么

Git 是本地版本管理工具。

它可以：

-   记录文件每次重要修改；
-   保存不同时间点的项目版本；
-   查看两个版本之间的差异；
-   恢复到以前的版本；
-   创建分支，隔离不同实验；
-   记录每次提交的作者、时间和说明。

Git 不要求联网。即使电脑断网，也可以执行 `git status`、`git add` 和
`git commit`。

## 2.2 GitHub 是什么

GitHub 是远程代码托管与协作平台。

它可以：

-   保存远程 Git 仓库；
-   让不同电脑获取同一份项目历史；
-   进行代码审查和协作；
-   保存 Issue、Pull Request、Release 等项目资料。

Git 和 GitHub 不是同一个东西：

-   Git 负责版本管理；
-   GitHub 负责远程托管和协作。

## 2.3 Remote 是什么

本地 Git 仓库需要知道远程仓库在哪里。

本次配置：

``` powershell
git remote add origin https://github.com/yuxinyanLi/GMR_Motion_Pipeline.git
```

含义：

-   `remote`：管理远程仓库地址；
-   `add`：添加一个远程仓库；
-   `origin`：远程仓库的本地别名，通常使用这个名字；
-   后面的 URL：GitHub 仓库地址。

查看远程地址：

``` powershell
git remote -v
```

预期类似：

``` text
origin  https://github.com/yuxinyanLi/GMR_Motion_Pipeline.git (fetch)
origin  https://github.com/yuxinyanLi/GMR_Motion_Pipeline.git (push)
```

注意：**配置 Remote 不等于完成登录认证，也不等于已经上传。**

## 2.4 GitHub 认证是什么

认证用于证明当前操作者有权限访问或修改远程仓库。

本次 Push 时，Git 提示：

``` text
please complete authentication in your browser...
```

这是 GitHub 浏览器授权流程的提示。Remote
解决"上传到哪里"，认证解决"你有没有权限上传"。

不要把 GitHub 密码、Personal Access Token
或其他密钥写进仓库文件，也不要把密钥粘贴到公开聊天或公开日志中。

## 2.5 Git 代理是什么

代理解决的是网络连接路径问题。

本次电脑的 Windows 用户级代理为：

``` text
127.0.0.1:7897
```

其中：

-   `127.0.0.1` 是本机回环地址；
-   `7897` 是本机代理软件监听的端口。

本次排查发现：

-   常见代理环境变量没有设置；
-   Git 原先没有单独配置 HTTP 代理；
-   WinHTTP 显示直接访问，没有代理；
-   Windows 用户级 Internet Settings 中 `ProxyEnable = 1`；
-   `ProxyServer = 127.0.0.1:7897`；
-   GitHub 网页请求通过 `curl.exe` 得到 HTTP 200；
-   Git Push 连接失败；
-   为当前项目配置 Git 代理后，用户确认 Push 成功。

本项目使用的配置命令：

``` powershell
git config --local http.proxy http://127.0.0.1:7897
```

`--local` 表示只影响当前仓库，不修改电脑上其他 Git 项目。

查看配置：

``` powershell
git config --local --get http.proxy
```

删除该项目的代理配置：

``` powershell
git config --local --unset http.proxy
```

**注意：**
只有在本机代理软件正在运行、端口确实可用时，这个配置才有效。其他用户、其他电脑、实验室
Ubuntu 服务器不一定使用相同代理地址或端口。不能照搬
`127.0.0.1:7897`，应先检查各自环境。

------------------------------------------------------------------------

# 3. 本地环境与项目目录准备

本次检查的环境：

  项目                  实际结果
  --------------------- -----------------------------------------------
  Windows 用户目录      `C:\Users\tatak`
  PowerShell 当前用户   `李雨昕妍的lenov\tatak`
  Git                   `2.55.0.windows.3`
  VS Code               `1.149.1`
  本地项目根目录        `C:\Users\tatak\Projects\GMR_Motion_Pipeline`

## 3.1 打开 PowerShell 终端

在 VS Code 中：

1.  打开本地 VS Code；
2.  选择 `Terminal`；
3.  选择 `New Terminal`；
4.  确认终端是 PowerShell。

检查：

``` powershell
Get-Location
$HOME
git --version
code --version
```

## 3.2 创建项目根目录

本次先检查目标是否存在，再创建，避免覆盖已有项目。

``` powershell
Test-Path "$HOME\Projects"
Test-Path "$HOME\Projects\GMR_Motion_Pipeline"
```

确认项目目录不存在后：

``` powershell
New-Item -ItemType Directory -Path "$HOME\Projects" -Force
New-Item -ItemType Directory -Path "$HOME\Projects\GMR_Motion_Pipeline"
```

打开项目：

``` powershell
code "$HOME\Projects\GMR_Motion_Pipeline"
```

如果 `Projects`
已经存在，第一条创建命令可能提示目录已存在；这不代表项目创建失败。应以
`Test-Path` 的结果为准。

------------------------------------------------------------------------

# 4. 创建项目目录结构

本次建立了以下目录：

``` powershell
$root = "$HOME\Projects\GMR_Motion_Pipeline"

$folders = @(
    "configs\robots",
    "configs\retargeting",
    "scripts",
    "data\raw",
    "data\retargeted",
    "data\processed",
    "evaluation\metrics",
    "evaluation\reports",
    "visualization",
    "projects\walking",
    "projects\running",
    "projects\jumping",
    "projects\squatting",
    "projects\dancing",
    "projects\turning",
    "projects\getting_up",
    "docs"
)

$folders | ForEach-Object {
    New-Item -ItemType Directory -Path (Join-Path $root $_) -Force
}
```

检查：

``` powershell
tree "$HOME\Projects\GMR_Motion_Pipeline" /F
```

说明：

-   `New-Item -ItemType Directory` 创建目录；
-   `Join-Path` 拼接 Windows 路径；
-   `ForEach-Object` 逐个创建列表中的目录；
-   `-Force` 用于确保目录存在，不代表可以随意覆盖目录中的已有文件。

**PowerShell 操作习惯：**
一次粘贴一条完整命令或一个完整代码块。等待提示符重新出现 `PS ...>`
后，再执行下一条。若出现 `>>`，表示 PowerShell
仍在等待多行输入结束，不要继续把新命令粘在后面。

------------------------------------------------------------------------

# 5. 创建 README.md

`README.md` 是项目说明书，也是 GitHub 仓库首页通常展示的主要说明文件。

本次使用 VS Code Explorer 创建：

1.  在左侧 Explorer 选中 `GMR_Motion_Pipeline` 根目录；
2.  点击"新建文件"；
3.  输入 `README.md`；
4.  粘贴项目说明；
5.  按 `Ctrl + S` 保存。

README 主要说明：

-   项目目标和定位；
-   GMR 重定向工作流程；
-   Unitree G1 和 LAFAN1 等初始实验范围；
-   动作质量评估方向；
-   数据管理原则；
-   本地 Windows、GitHub、Ubuntu 服务器的分工；
-   与其他训练项目的边界。

检查：

``` powershell
Test-Path .\README.md
Get-Content .\README.md -TotalCount 25
```

本地 README 是本次项目的正式、详细版本。GitHub 初始仓库中曾有一份简短
README；后续合并时以本地详细版本为准。

------------------------------------------------------------------------

# 6. 配置 .gitignore

## 6.1 .gitignore 的作用

`.gitignore` 用来告诉 Git：哪些文件或目录默认不纳入版本管理。

本项目采用的原则是：

-   代码、配置、文档和实验记录纳入版本管理；
-   动作数据和重定向结果原则上允许纳入版本管理；
-   Python 虚拟环境、缓存、临时文件和秘密信息不上传；
-   大型数据是否上传，还要检查仓库容量、GitHub 限制和数据集授权。

本次最终采用的 `.gitignore` 规则如下：

``` gitignore
# Python cache
__pycache__/
*.py[cod]
*$py.class

# Python virtual environments
.venv/
venv/
env/
ENV/

# Secrets and local environment
.env
.env.*
!.env.example

# OS temporary files
.DS_Store
Thumbs.db
desktop.ini

# Temporary files
*.tmp
*.bak
*~

# Keep VS Code project settings trackable
# .vscode/ is intentionally NOT ignored

# Motion datasets and experimental outputs
# BVH, CSV, NPZ, PKL, JSON, logs and reports
# are intentionally NOT ignored.
```

## 6.2 为什么允许动作数据进入 Git 管理

项目需要追踪动作数据与代码、配置、评估报告之间的关系。因此，本次没有全局忽略：

-   `.bvh`
-   `.csv`
-   `.npz`
-   `.pkl`
-   `.json`
-   `.yaml`
-   实验报告和日志

这样 Git 才有机会追踪这些文件。

但是，"没有被 `.gitignore`
忽略"不等于"任何文件都可以无条件上传"。文件大小和数据许可仍然需要检查。

## 6.3 为什么忽略虚拟环境和密钥

虚拟环境包含大量与机器、操作系统和 Python
版本有关的文件，通常应在目标机器上重新创建。

`.env` 可能保存 API Key、Token、密码等敏感信息，不能上传。

可上传模板：

``` text
.env.example
```

不要把真实密钥复制进 `.env.example`。

检查忽略规则时，先确认已经初始化 Git；否则 `git check-ignore`
可能提示当前目录不是 Git 仓库。

------------------------------------------------------------------------

# 7. 使用 .gitkeep 保留空目录

Git 主要追踪文件，不直接追踪空目录。

例如，只有：

``` text
data/
└── raw/
```

但 `raw/` 里面没有任何文件时，GitHub 上不会单独显示这个空目录。

因此，本次为所有空的子目录创建 `.gitkeep`。

使用的 PowerShell 命令：

``` powershell
Get-ChildItem -LiteralPath "$HOME\Projects\GMR_Motion_Pipeline" -Directory -Recurse |
Where-Object {
    -not (Get-ChildItem -LiteralPath $_.FullName -Force)
} |
ForEach-Object {
    New-Item -ItemType File -Path (Join-Path $_.FullName ".gitkeep")
}
```

检查：

``` powershell
tree "$HOME\Projects\GMR_Motion_Pipeline" /F
```

`.gitkeep` 只是一个约定俗成的空占位文件名，不是 Git
的特殊命令或特殊文件类型。

当某个目录以后有了真正的代码、配置或数据文件，可以删除该目录中的
`.gitkeep`，也可以暂时保留。

------------------------------------------------------------------------

# 8. 初始化 Git 并统一 main 分支

## 8.1 初始化本地仓库

在项目根目录执行：

``` powershell
git init
```

这会在项目目录中创建隐藏的 `.git` 管理目录。

`.git` 保存：

-   提交历史；
-   分支信息；
-   暂存区信息；
-   Remote 配置；
-   仓库本地配置。

不要手动删除 `.git`，否则会丢失本地 Git 历史和配置。

## 8.2 检查状态

``` powershell
git status --short --branch
```

初始化后可能看到：

``` text
## No commits yet on master
?? .gitignore
?? README.md
?? configs/
?? data/
?? docs/
?? evaluation/
?? projects/
?? scripts/
?? visualization/
```

含义：

-   `No commits yet`：尚未创建提交；
-   `master`：当前分支名；
-   `??`：未跟踪文件或目录。

## 8.3 统一分支为 main

本次执行：

``` powershell
git branch -M main
```

检查：

``` powershell
git status --short --branch
```

预期：

``` text
## No commits yet on main
```

`main` 是本项目统一使用的主分支名称。

------------------------------------------------------------------------

# 9. 配置本项目的 Git 提交身份

Git Commit 会记录提交者姓名和邮箱。

本次只为当前项目设置身份，没有修改电脑上其他 Git 仓库的全局身份。

项目身份：

``` text
user.name  = yuxinyanLi
user.email = 317937601+yuxinyanLi@users.noreply.github.com
```

设置命令：

``` powershell
git config --local user.name "yuxinyanLi"
git config --local user.email "317937601+yuxinyanLi@users.noreply.github.com"
```

检查：

``` powershell
git config --local --list
git var GIT_AUTHOR_IDENT
git var GIT_COMMITTER_IDENT
```

注意：

-   `--local`：只写入当前仓库的 `.git/config`；
-   `--global`：写入当前 Windows 用户的全局 Git 配置，可能影响其他仓库；
-   Git 提交邮箱用于提交记录署名，不等于 GitHub 登录密码；
-   使用 GitHub noreply 邮箱有助于避免在提交记录中暴露个人邮箱。

------------------------------------------------------------------------

# 10. 第一次 Commit：保存本地初始版本

## 10.1 Add：加入暂存区

在项目根目录执行：

``` powershell
git add .
```

`git add .` 会将当前目录中未被忽略的新增、修改和删除内容加入暂存区。

## 10.2 检查暂存内容

``` powershell
git status --short
git diff --cached --stat
```

确认文件列表中没有：

-   API Key；
-   密码；
-   私人凭据；
-   不应公开的数据；
-   不必要的大型缓存或虚拟环境。

## 10.3 Commit：保存本地版本

本次执行：

``` powershell
git commit -m "Initial commit: establish GMR motion pipeline"
```

本地首次提交 ID：

``` text
a45cb46
```

检查：

``` powershell
git log -1 --oneline
```

预期看到类似：

``` text
a45cb46 Initial commit: establish GMR motion pipeline
```

**Commit 只保存本地版本，不会自动上传 GitHub。**

------------------------------------------------------------------------

# 11. 连接 GitHub 远程仓库

## 11.1 创建 GitHub 仓库

本次已在 GitHub 创建同名仓库：

``` text
yuxinyanLi/GMR_Motion_Pipeline
```

仓库地址：

``` text
https://github.com/yuxinyanLi/GMR_Motion_Pipeline.git
```

本次仓库创建时，GitHub 远程仓库已经存在一份简短
README，因此远程并非完全空仓库。

## 11.2 添加 Remote

在本地项目根目录执行：

``` powershell
git remote add origin https://github.com/yuxinyanLi/GMR_Motion_Pipeline.git
```

检查：

``` powershell
git remote -v
```

预期：

``` text
origin  https://github.com/yuxinyanLi/GMR_Motion_Pipeline.git (fetch)
origin  https://github.com/yuxinyanLi/GMR_Motion_Pipeline.git (push)
```

本次本地仓库与远程仓库的关联已经建立。

**重要纠正：** 后面 Push 失败时，并不是因为本地没有关联 GitHub。Remote
当时已经配置正确。失败发生在 Git 的网络连接阶段。

------------------------------------------------------------------------

# 12. 合并 GitHub 已有历史与本地历史

## 12.1 为什么需要合并

本地和远程仓库都各自有一个初始提交：

-   本地有完整的项目 README、目录和 `.gitkeep`；
-   GitHub 远程仓库有创建仓库时生成的简短 README。

两边的提交历史没有共同起点，因此不能简单把本地分支直接推到远程。

## 12.2 获取远程历史

``` powershell
git fetch origin
```

`fetch` 会获取远程分支和提交对象，但不会直接把远程文件合并到当前工作区。

检查历史：

``` powershell
git log --oneline --graph --decorate --all
```

## 12.3 合并不相关的历史

本次采用的合并命令：

``` powershell
git merge origin/main --allow-unrelated-histories -X ours
```

参数含义：

-   `git merge origin/main`：把远程跟踪分支 `origin/main`
    合并到当前分支；
-   `--allow-unrelated-histories`：允许合并两个没有共同祖先的历史；
-   `-X ours`：遇到合并冲突时，优先采用当前本地分支一侧的冲突内容。

**重要：** `-X ours`
是冲突解决策略，不是"无条件丢弃远程全部文件"。它只影响发生冲突的内容；没有冲突的远程提交仍然可以进入合并历史。

本项目希望保留本地完整 README，因此本地版本作为内容优先版本。

## 12.4 Vim 编辑器与合并提交信息

执行 Merge 时，Git 可能打开 Vim，让用户确认合并提交说明。

界面可能显示：

``` text
Merge remote-tracking branch 'origin/main'
# Please enter a commit message...
```

这是正常现象，不是程序卡死。

正常退出方法：

1.  按 `Esc`；
2.  输入 `:wq`；
3.  按 `Enter`。

其中：

-   `w`：保存；
-   `q`：退出。

不要误用 `:q!`，它会放弃当前编辑内容。

## 12.5 如果误关闭了 Vim 终端

本次实际遇到 Vim 不易退出的情况，于是终止了原终端，再打开新 PowerShell。

重新进入项目目录：

``` powershell
cd "$HOME\Projects\GMR_Motion_Pipeline"
```

检查：

``` powershell
git status
```

当输出为：

``` text
On branch main
All conflicts fixed but you are still merging.
  (use "git commit" to conclude merge)
```

说明合并内容已经解决，但合并提交尚未完成。

本次通过以下命令完成：

``` powershell
git commit -m "Merge remote-tracking branch 'origin/main'"
```

本次合并提交 ID：

``` text
60884fb
```

如果 `git status`
显示仍有未解决冲突，不要直接提交；应先检查冲突文件，解决后再 `git add`
对应文件并完成 Merge Commit。

## 12.6 为什么不使用 force push

本次没有使用：

``` powershell
git push --force
```

因为远程已经有提交历史。强制 Push 可能改写远程分支历史，覆盖其他提交。

更安全的原则是：

1.  Fetch 获取远程历史；
2.  Merge 或 Rebase 处理双方历史；
3.  检查结果；
4.  正常 Push。

------------------------------------------------------------------------

# 13. Push 失败的排查与代理配置

这是本次操作中最重要的一段故障排查记录。

## 13.1 第一次 Push 的现象

本地执行：

``` powershell
git push -u origin main
```

出现过：

``` text
please complete authentication in your browser...
Failed to connect to github.com port 443
```

再次尝试时出现：

``` text
Recv failure: Connection was reset
```

这说明 Push 没有完成。不能把浏览器认证提示误认为上传已经成功。

## 13.2 检查 TCP 443

执行：

``` powershell
Test-NetConnection github.com -Port 443
```

本次结果：

``` text
PingSucceeded    : True
TcpTestSucceeded : False
```

解释：

-   Ping 成功只说明 ICMP 探测有响应；
-   TCP 443 失败说明该测试路径无法建立到目标地址的 HTTPS TCP 连接；
-   Ping 成功不代表 HTTPS 一定可用。

## 13.3 检查 HTTPS 网页访问

执行：

``` powershell
curl.exe -I --connect-timeout 10 https://github.com
```

本次收到：

``` text
HTTP/1.1 200 OK
```

说明 `curl.exe` 的这次 HTTPS 请求成功到达 GitHub 并收到 HTTP 响应。

注意：`Test-NetConnection` 和 `curl.exe`
是不同的测试方式，可能使用不同的连接路径。不能只凭这两个结果就断定它们一定走了相同代理或相同出口。

## 13.4 检查代理环境变量

检查：

``` powershell
$names = @(
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy"
)

foreach ($name in $names) {
    $value = [Environment]::GetEnvironmentVariable($name)
    if ($value) {
        Write-Host "$name : 已设置"
    } else {
        Write-Host "$name : 未设置"
    }
}
```

本次六个常见代理环境变量均未设置。

## 13.5 检查 Git 自身代理

执行：

``` powershell
git config --show-origin --name-only --get-regexp "http\..*proxy"
```

本次没有匹配输出，说明 Git 当时没有相应的 HTTP 代理配置。

## 13.6 检查 WinHTTP 代理

执行：

``` powershell
netsh winhttp show proxy
```

本次显示：

``` text
直接访问(没有代理服务器)。
```

这只说明 WinHTTP 的代理配置，不代表 Windows 用户级 Internet
代理也没有配置。

## 13.7 检查 Windows 用户级代理

执行：

``` powershell
Get-ItemProperty "HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings" |
Select-Object ProxyEnable,ProxyServer,AutoConfigURL
```

本次结果：

``` text
ProxyEnable : 1
ProxyServer : 127.0.0.1:7897
```

这说明 Windows 用户级代理已经启用，代理地址为本机 `127.0.0.1` 的 `7897`
端口。

## 13.8 给当前 Git 仓库配置代理

确认本机代理软件正在运行、对应端口可用后，在项目根目录执行：

``` powershell
git config --local http.proxy http://127.0.0.1:7897
```

检查：

``` powershell
git config --local --get http.proxy
```

预期：

``` text
http://127.0.0.1:7897
```

本次配置是仓库级配置，只对 `GMR_Motion_Pipeline` 生效。

## 13.9 重新测试远程连接并 Push

确保终端位于项目根目录：

``` powershell
cd "$HOME\Projects\GMR_Motion_Pipeline"
```

可以先执行只读测试：

``` powershell
git ls-remote origin
```

如果成功，会显示远程分支及其 Commit 哈希。

然后上传：

``` powershell
git push -u origin main
```

本次用户确认：**配置后已经成功上传。**

## 13.10 为什么其他人不一定需要配置代理

不是每个人都需要单独给 Git 配代理。

-   如果 Git 能直接访问 GitHub，不需要；
-   如果 Git 能正确使用系统代理，也不一定需要单独配置；
-   如果当前网络要求通过本机代理，而 Git 没有自动使用它，就需要配置；
-   不同电脑的代理软件、端口和网络环境可能不同。

不要把本机 `127.0.0.1:7897` 当成所有机器的通用配置。

------------------------------------------------------------------------

# 14. 验证上传结果

Push 成功后，建议执行：

``` powershell
git status
```

理想状态：

``` text
On branch main
Your branch is up to date with 'origin/main'.

nothing to commit, working tree clean
```

再检查：

``` powershell
git log --oneline --graph --decorate -5
```

查看远程地址：

``` powershell
git remote -v
```

在浏览器打开：

``` text
https://github.com/yuxinyanLi/GMR_Motion_Pipeline
```

检查：

-   README 是否显示本地完整版本；
-   `.gitignore` 是否存在；
-   `configs/`、`data/`、`evaluation/`、`projects/` 等目录是否出现；
-   `.gitkeep` 是否保留空目录；
-   Commit 历史是否包含本地首次提交与合并提交。

本次用户已经确认 Push 成功。后续如需严格核验某个文件或远程提交，可以使用
GitHub 页面或 `git ls-remote`、`git log` 等命令检查。

------------------------------------------------------------------------

# 15. 以后每天如何使用 Git 管理项目

这是最重要的日常工作流程。

## 15.1 打开项目

在 VS Code 中打开：

``` text
C:\Users\tatak\Projects\GMR_Motion_Pipeline
```

VS Code 会识别项目根目录中的 `.git`，加载本地分支和提交历史。

Git 跟随项目目录中的 `.git` 工作，不是跟随某个 VS Code 窗口。

因此：

-   关闭 VS Code 不会删除 Git 历史；
-   重新打开项目会再次识别仓库；
-   在另一台电脑 Clone 后，会建立另一份本地 Git 仓库；
-   每份本地仓库都有自己的工作区、暂存区和本地提交历史。

## 15.2 修改代码或配置

例如新增：

``` text
scripts/retarget_motion.py
```

或者修改：

``` text
configs/retargeting/g1.yaml
```

Git 会检测到已跟踪文件的修改，也会在状态中显示新文件。

检查：

``` powershell
git status --short --branch
```

常见状态：

  标记   含义
  ------ --------------------
  `??`   未跟踪的新文件
  `M`    已跟踪文件被修改
  `D`    文件被删除
  `A`    新文件已加入暂存区
  `R`    文件重命名

VS Code Source Control 面板也会显示这些变化。

## 15.3 检查具体修改

查看尚未暂存的文本差异：

``` powershell
git diff
```

查看已经暂存的差异：

``` powershell
git diff --cached
```

查看暂存文件统计：

``` powershell
git diff --cached --stat
```

## 15.4 Add：选择要提交的内容

添加全部未忽略变化：

``` powershell
git add .
```

或者只添加指定文件：

``` powershell
git add scripts/retarget_motion.py
```

科研项目更推荐在提交前检查文件清单，避免不小心把大型无关文件、密钥或临时输出加入提交。

## 15.5 Commit：保存本地版本

``` powershell
git commit -m "Add GMR retargeting script"
```

提交说明建议简洁明确，例如：

``` text
Initial commit: establish GMR motion pipeline
Add BVH data inspection
Add G1 retargeting configuration
Add walking motion evaluation
Fix foot sliding evaluation
Document motion dataset format
```

Commit 只保存本地版本，不会自动上传。

## 15.6 Push：上传 GitHub

``` powershell
git push
```

首次设置上游分支时使用：

``` powershell
git push -u origin main
```

`-u` 会建立当前本地分支与远程分支的跟踪关系。之后通常可以直接使用
`git push`。

## 15.7 Pull：获取远程更新

``` powershell
git pull
```

`git pull` 通常先 Fetch，再把远程更新整合到当前分支。

在多人、多设备协作时，开始修改前建议先：

``` powershell
git pull
```

如果本地和远程都修改了同一文件，可能出现冲突，需要人工判断和解决。

## 15.8 推荐的日常循环

``` powershell
# 1. 进入项目
cd "$HOME\Projects\GMR_Motion_Pipeline"

# 2. 获取远程更新
git pull

# 3. 查看当前状态
git status

# 4. 修改代码、配置、文档或实验记录
# 在 VS Code 中完成

# 5. 查看修改
git diff

# 6. 加入暂存区
git add .

# 7. 检查即将提交的内容
git status
git diff --cached --stat

# 8. 保存本地版本
git commit -m "Describe the change"

# 9. 上传远程仓库
git push
```

如果当前没有远程更新，`git pull` 会提示已经是最新状态。

------------------------------------------------------------------------

# 16. Windows 与 Ubuntu 服务器协作流程

本项目最初规划的工作分工是：

-   Windows 本地 VS Code：开发、修改脚本、管理文档；
-   GitHub：保存远程版本；
-   Ubuntu 实验室服务器：运行 GMR 实验和处理数据。

## 16.1 服务器第一次获取项目

在服务器上先检查：

-   当前用户和权限；
-   目标目录是否存在；
-   是否会与其他项目冲突；
-   是否符合实验室共享服务器的目录规范；
-   是否已有可复用的 GMR 环境。

确认独立路径并获得相应许可后，再 Clone：

``` bash
git clone https://github.com/yuxinyanLi/GMR_Motion_Pipeline.git
```

如果希望指定目录名：

``` bash
git clone https://github.com/yuxinyanLi/GMR_Motion_Pipeline.git GMR_Motion_Pipeline
```

**共享服务器注意事项：**
不要随意创建公共目录、修改其他用户文件或升级公共环境。先只读检查，再在获准的独立路径操作。本次文档只记录计划，不代表已经在
Ubuntu 上完成 Clone。

## 16.2 Windows 修改代码后同步服务器

Windows：

``` powershell
git add .
git commit -m "Add motion preprocessing"
git push
```

Ubuntu 项目目录：

``` bash
git pull
```

服务器就能获取 Windows 已上传的提交。

## 16.3 服务器上也修改了代码怎么办

如果服务器也产生了需要保留的代码修改：

1.  先检查服务器 Git 状态；
2.  确认修改属于当前项目；
3.  Commit；
4.  Push；
5.  Windows 再 Pull。

不要让 Windows 和服务器长期各自修改同一文件却不交换更新。

## 16.4 动作实验数据如何同步

Git 可以追踪适合放入仓库的动作文件，但并不是所有训练产物都适合普通 Git。

建议根据数据类型和大小选择：

-   小型配置、评估报告、元数据：普通 Git；
-   适中大小且许可允许的动作文件：可考虑普通 Git；
-   大型二进制动作数据：考虑 Git LFS；
-   很大的数据集、训练检查点和可再生成产物：考虑独立数据存储或数据集仓库。

不要把服务器上的虚拟环境、缓存、临时文件或无关实验输出整体推到 GitHub。

------------------------------------------------------------------------

# 17. 常见问题与恢复方法

## 17.1 `fatal: not a git repository`

常见原因：当前终端不在项目根目录或其子目录中。

检查：

``` powershell
Get-Location
```

进入项目：

``` powershell
cd "$HOME\Projects\GMR_Motion_Pipeline"
```

再执行 Git 命令。

本次曾在 `C:\Users\tatak` 下执行
`git ls-remote origin`，由于不在项目目录中，Git 找不到该仓库的 `origin`
配置。

## 17.2 `git check-ignore` 提示不是 Git 仓库

如果尚未执行 `git init`，Git 还不能把当前目录当作仓库进行正常检查。

先初始化 Git，再执行：

``` powershell
git check-ignore -v .env
```

## 17.3 PowerShell 出现 `>>`

表示 PowerShell 正在等待多行命令或字符串结束。

常见原因：

-   粘贴了未闭合的括号；
-   多行字符串的结束标记没有输入；
-   将多条命令意外粘贴到同一行。

处理：

1.  如果输入不完整，按 `Ctrl + C` 取消；
2.  确认恢复到 `PS ...>`；
3.  一次执行一条完整命令；
4.  等提示符回来后再执行下一条。

## 17.4 Vim 不知道如何退出

在 Vim 中：

``` text
Esc
:wq
Enter
```

如果已经终止终端，不要立刻重新执行 Merge。先打开新终端并检查：

``` powershell
git status
```

若显示：

``` text
All conflicts fixed but you are still merging.
```

说明等待完成合并提交：

``` powershell
git commit -m "Merge remote-tracking branch 'origin/main'"
```

如果存在未解决冲突，应先处理冲突，不要强行提交。

## 17.5 Push 提示 443 连接失败

排查顺序：

``` powershell
Test-NetConnection github.com -Port 443
curl.exe -I --connect-timeout 10 https://github.com
git config --show-origin --name-only --get-regexp "http\..*proxy"
netsh winhttp show proxy
```

再检查 Windows 用户级代理：

``` powershell
Get-ItemProperty "HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings" |
Select-Object ProxyEnable,ProxyServer,AutoConfigURL
```

如果确认本机代理可用，而 Git 未使用它，再配置仓库级代理：

``` powershell
git config --local http.proxy http://127.0.0.1:7897
```

不要在未检查实际代理端口前照抄该地址。

## 17.6 `git remote add origin` 提示 origin 已存在

说明已经配置过远程仓库。

查看：

``` powershell
git remote -v
```

如果地址错误，先检查确认，再修改：

``` powershell
git remote set-url origin https://github.com/yuxinyanLi/GMR_Motion_Pipeline.git
```

不要重复添加同名 Remote。

## 17.7 Push 提示 non-fast-forward

说明远程分支比本地多出提交，不能直接快进更新。

先：

``` powershell
git fetch origin
git log --oneline --graph --decorate --all
```

再判断是否需要 Merge 或 Rebase。不要为了绕过提示直接使用 `--force`。

## 17.8 GitHub 已经有文件，本地也有同名文件

先 Fetch，查看双方历史，再决定合并策略。

本次使用：

``` powershell
git fetch origin
git merge origin/main --allow-unrelated-histories -X ours
```

这适用于本地和远程各自初始化、没有共同历史的特定情况，不是每个仓库都需要执行。

------------------------------------------------------------------------

# 18. 动作数据、Git LFS 与公开仓库注意事项

## 18.1 本项目希望尽可能保留动作数据

用户明确希望项目不只是代码空壳，还要尽可能保存：

-   原始动作数据；
-   GMR 重定向结果；
-   处理后的数据；
-   评估指标；
-   实验报告。

因此，本次 `.gitignore` 没有全局排除 BVH、CSV、NPZ、PKL 等文件。

## 18.2 公开仓库与数据授权

本次 GitHub 仓库是 Public（公开）。

公开仓库意味着其他人可以查看仓库中的公开文件。上传第三方数据集前，必须检查原始数据集许可协议，确认是否允许公开再分发。

尤其需要注意：

-   不要把不允许再分发的原始数据直接公开；
-   不要上传个人隐私或敏感信息；
-   不要上传 API Key、Token、密码；
-   如果需要保存受限制的数据，应考虑私有存储或仅提交获取说明、下载脚本和校验信息。

## 18.3 大文件与 Git LFS

普通 Git 不适合无限制地存储大型二进制文件。

GitHub 对普通 Git 仓库单文件有大小限制；超过普通 Git
文件限制时，需要考虑 Git LFS 或其他数据存储方案。GitHub 的具体限制、LFS
配额和计费规则可能调整，上传前应查看 GitHub 当前官方文档。

先扫描文件大小：

``` powershell
Get-ChildItem -File -Recurse |
Sort-Object Length -Descending |
Select-Object -First 20 FullName,
    @{Name="SizeMiB";Expression={[math]::Round($_.Length / 1MB, 2)}}
```

不要在未检查大小前就把整个动作数据集一次性 `git add .`。

## 18.4 Git LFS 的基本使用方式

如果确认某类大文件需要 Git LFS，先安装并初始化 Git
LFS，然后按实际数据类型跟踪，例如：

``` powershell
git lfs install
git lfs track "*.npz"
git lfs track "*.pkl"
```

检查 `.gitattributes`：

``` powershell
Get-Content .gitattributes
```

再添加并提交：

``` powershell
git add .gitattributes
git add path/to/large_motion_file.npz
git commit -m "Track large motion data with Git LFS"
git push
```

注意：

-   Git LFS 仍然受存储和带宽配额限制；
-   对已经提交进普通 Git 历史的大文件，后来增加 LFS
    规则不会自动把旧历史中的文件转换成 LFS；
-   历史迁移需要额外操作，可能改写提交历史，应先备份并确认，不要随意执行。

------------------------------------------------------------------------

# 19. 本次操作的最终状态记录

以下是本次实际操作过程中确认过的信息：

  项目               记录
  ------------------ -------------------------------------------------
  本地项目目录       `C:\Users\tatak\Projects\GMR_Motion_Pipeline`
  GitHub 仓库        `yuxinyanLi/GMR_Motion_Pipeline`
  Remote 名称        `origin`
  本地分支           `main`
  Git 版本           `2.55.0.windows.3`
  VS Code 版本       `1.149.1`
  Git 用户名         `yuxinyanLi`
  Git 提交邮箱       `317937601+yuxinyanLi@users.noreply.github.com`
  本地首次提交       `a45cb46`
  合并提交           `60884fb`
  本机代理地址       `127.0.0.1:7897`
  Git 代理配置范围   当前仓库 `--local`
  Push 结果          用户确认已成功上传

本次已完成：

-   Windows 本地项目创建；
-   项目目录结构建立；
-   README 编写；
-   `.gitignore` 配置；
-   空目录 `.gitkeep` 创建；
-   Git 初始化；
-   分支统一为 `main`；
-   当前仓库 Git 身份配置；
-   本地首次 Commit；
-   GitHub Remote 配置；
-   获取远程已有历史；
-   合并本地与远程历史；
-   完成 Merge Commit；
-   排查 Windows、Git 和代理配置；
-   为当前仓库配置 Git 代理；
-   成功 Push 到 GitHub。

本次尚未在本文所记录的操作中完成：

-   Ubuntu 服务器 Clone；
-   Ubuntu 服务器环境检查和依赖安装；
-   实际 GMR 动作重定向脚本；
-   多组动作的正式重定向实验；
-   Git LFS 的实际启用与大文件迁移。

这些属于下一阶段工作，不应误认为已经完成。

------------------------------------------------------------------------

# 20. 常用命令速查表

## 20.1 项目位置与状态

``` powershell
cd "$HOME\Projects\GMR_Motion_Pipeline"
Get-Location
git status
```

## 20.2 查看分支和提交历史

``` powershell
git branch
git log --oneline --graph --decorate -10
```

## 20.3 查看远程仓库

``` powershell
git remote -v
```

## 20.4 查看本地 Git 身份

``` powershell
git config --local user.name
git config --local user.email
```

## 20.5 查看当前项目代理

``` powershell
git config --local --get http.proxy
```

## 20.6 日常提交和上传

``` powershell
git status
git add .
git diff --cached --stat
git commit -m "Describe the change"
git push
```

## 20.7 获取远程更新

``` powershell
git pull
```

## 20.8 查看文件修改

``` powershell
git diff
git diff --cached
```

## 20.9 查看某次提交

``` powershell
git show --stat HEAD
```

## 20.10 检查远程分支

``` powershell
git ls-remote origin
```

------------------------------------------------------------------------

# 最后：本项目的 Git 管理原则

1.  **先检查，再修改。** 每次操作前先确认当前目录、分支和工作区状态。
2.  **一个 Commit 表达一组清晰的变化。**
    不要把大量无关修改混在一个提交中。
3.  **提交前检查暂存区。** 不要盲目提交密钥、缓存和无关大文件。
4.  **Push 前先处理远程更新。** 多设备协作时，避免覆盖远程新提交。
5.  **不随意使用 `git push --force`。** 特别是共享仓库和主分支。
6.  **保护稳定版本。** 重要实验可以通过分支和 Tag 管理。
7.  **代码、配置、数据、评估结果相互关联。** 让每组 GMR
    动作都能追溯生成它的脚本、参数和评估报告。
8.  **GitHub 不是唯一备份。**
    重要原始数据、模型和实验结果还应有独立备份。
9.  **尊重数据集授权。** 仓库公开前确认第三方动作数据允许再分发。
10. **服务器项目保持独立。** 在共享 Ubuntu
    服务器上先只读检查，确认路径和权限后再操作，不覆盖已有 GMR
    或其他人的项目。

本项目的目标不仅是把代码上传到
GitHub，而是逐步建立一套可追溯、可复现、可扩展的 GMR 动作数据处理工程。
