# Windows ↔ Ubuntu 双系统无缝交接与开发指南

由于本机 Windows 环境目前未安装 `cmake` / C++ 编译器，而双系统的 **原生 Ubuntu** 具备极佳的 C++17（GCC/Clang + ASan/UBSan）、`pybind11`、Docker 以及 **RTX 4090D (24GB) CUDA** 生态，推荐采用 **“Git 同步（最推荐）”** 或 **“NTFS 挂载拷贝”** 在双系统间无缝切换开发。

---

## 1. 双系统代码同步方式（强烈推荐 Git）

> ⚠️ **注意**：不建议直接在 Ubuntu 里对着 Windows 的 NTFS 分区原地 `cmake` 编译（NTFS 权限位与符号链接差异可能导致 CMake/Python venv 报错）。推荐用 **GitHub 私有/公开仓库** 同步，或者在 Ubuntu 挂载 Windows 盘后同步到 Linux 原生目录（如 `~/projects/LolaServe`）。

### 方式 A：通过 GitHub 仓库同步（推荐，顺便直接跑 GitHub Actions CI/CD）
在 Windows PowerShell 中首次初始化并推送：
```powershell
git init
git add .
git commit -m "feat: initialize LolaServe Step 1 architecture and scaffold"
# 关联你的 GitHub 仓库后推送
git remote add origin https://github.com/lolamash/LolaServe.git
git branch -M main
git push -u origin main
```
切到 Ubuntu 后直接克隆到 Linux 本地磁盘：
```bash
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/lolamash/LolaServe.git
cd LolaServe
```

### 方式 B：离线通过 NTFS 挂载直接同步（无需联网）
在 Ubuntu 下找到 Windows `D:` 盘挂载路径（通常在 `/mnt/...` 或 `/media/$USER/...`），使用 `rsync` 同步到 Linux 原生文件系统：
```bash
mkdir -p ~/projects/LolaServe
rsync -av --exclude 'build' --exclude '.venv' --exclude '__pycache__' \
  "/media/$USER/<你的D盘卷标>/研一上课设/软件设计/" ~/projects/LolaServe/
cd ~/projects/LolaServe
```

---

## 2. Ubuntu 首次环境初始化（一键脚本）

在 Ubuntu 终端进入项目根目录后，运行初始化脚本：
```bash
chmod +x scripts/setup_ubuntu.sh scripts/build_and_test.sh
./scripts/setup_ubuntu.sh
```

脚本会自动完成以下配置：
1. 安装 C++ 工具链：`build-essential`、`cmake`、`ninja-build`、`git`、`pkg-config`、`python3-dev`、`python3-venv`；
2. 创建项目独立 Python 虚拟环境 `.venv` 并安装 `pyproject.toml` 中的开发与服务依赖（含 `pybind11`、`fastapi`、`pytest`）；
3. 检查 `nvidia-smi` 是否正常识别 **RTX 4090D (24GB)**。

### 安装 GPU 版 PyTorch（仅 4090D 真模型推理需要，Step 3 使用）
```bash
source .venv/bin/activate
# 按本机 CUDA 版本安装 PyTorch（4090D 通常对应 CUDA 12.1 / 12.4）
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers accelerate
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. 编译 C++17 核心引擎与运行测试（Step 2 起使用）

```bash
# 默认 Release/RelWithDebInfo 编译 + 运行全部 C++ GoogleTest 单测
./scripts/build_and_test.sh

# 开启 AddressSanitizer + UndefinedBehaviorSanitizer 检测内存泄漏与越界（论文测试章节加分项！）
ENABLE_ASAN=ON ./scripts/build_and_test.sh
```

---

## 4. 双系统切换开发规范（防坑 Checklist）

1. **行尾符统一用 LF**：仓库内 `.sh`、`CMakeLists.txt`、C++/Python 代码均保持 LF 换行；如在 Windows 编辑脚本，建议执行 `git config core.autocrlf input`。
2. **绝不提交构建产物与大模型权重**：`.gitignore` 已屏蔽 `build/`、`.venv/`、`*.so`、`*.db`、`models/`。
3. **每次切换系统前**：执行 `git status` 并 `git commit && git push`，确保两边代码与进度完全一致。
