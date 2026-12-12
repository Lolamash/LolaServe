# LolaServe — Ubuntu 实测与截图交接清单

> 切到原生 **Ubuntu** 后，按本清单从第 1 步执行到第 5 步即可完成全部编译验证、4090D 实测与论文所需截图，最后 `git push` 回仓库，切回 Windows 后 `git pull` 即可直接排版生成 Word (`.docx`) / `.pdf` 课程论文。

---

## 第 1 步：拉取仓库并初始化环境

打开 Ubuntu 终端执行：

```bash
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/Lolamash/LolaServe.git
cd LolaServe

chmod +x scripts/setup_ubuntu.sh scripts/build_and_test.sh
./scripts/setup_ubuntu.sh
```

> 如果 Ubuntu 上克隆 GitHub 较慢，先给 Git 配一下你的本地代理端口（如 `git config --global http.proxy http://127.0.0.1:7890`）。

---

## 第 2 步：编译 C++17 核心 + ASan 内存泄漏检测（📸 截第 1 张图）

运行带 **AddressSanitizer + UndefinedBehaviorSanitizer** 的编译与 14 项 GoogleTest 单元测试：

```bash
ENABLE_ASAN=ON ./scripts/build_and_test.sh
```

- **📸 截图 1（保存为 `docs/screenshots/fig1_asan_tests.png`）**：
  截取终端显示 **`100% tests passed, 0 tests failed out of 14`** 以及 `pytest` 全部 `PASSED` 的画面。

---

## 第 3 步：编译 Release 版 C++ 扩展并启动 Web 透视台（📸 截第 2~4 张图）

```bash
# 编译供 Python 调用的原生 C++17 pybind11 扩展 (_lolaserve_core.so)
BUILD_DIR=build-release BUILD_TYPE=Release ENABLE_ASAN=OFF ./scripts/build_and_test.sh

# 激活虚拟环境并启动服务
source .venv/bin/activate
python -m lolaserve.cli --port 8000
```

服务启动后，在 Ubuntu 浏览器打开 **`http://localhost:8000`**，确认右上角显示绿色标签 **`Core: C++17 (pybind11)`**，然后依次截取下面 3 张图（建议浏览器全屏或窗口宽度 1440px 左右，清晰度最佳）：

- **📸 截图 2（保存为 `docs/screenshots/fig2_kv_heatmap.png`）**：
  在 **Tab 1「引擎实时透视大盘」**，点击绿色按钮 **「⚡ 发起 8 路共享前缀并发脉冲」**；等待 1~2 秒画面出现**灰/蓝/绿/橙 4 色物理块**且右侧曲线动起来时，立刻截一张全屏图。
- **📸 截图 3（保存为 `docs/screenshots/fig3_prefix_chat.png`）**：
  切换到 **Tab 2「流式对话 & 前缀缓存实测」**，点击 **「⚡ 连续发两问（对比冷启动 vs 缓存命中 TTFT）」**，等两轮都输出完毕且下方 SQLite 请求明细表刷新出来后截图。
- **📸 截图 4（保存为 `docs/screenshots/fig4_benchmark_lab.png`）**：
  切换到 **Tab 3「一键对照压测实验室」**，点击 **「🚀 运行三组对照实验（自动入库）」**，等顶部加速比卡片、三组柱状图与底部汇总表全部渲染完成后截图。

*(别忘了在浏览器里顺便把 GitHub 仓库 **Actions** 页面两关全绿的流程图也截一张，保存为 `docs/screenshots/fig5_github_ci.png`！)*

---

## 第 4 步（可选加分项）：在 RTX 4090D (24GB) 上真机跑开源模型

如果想在论文里顺便放一张 **RTX 4090D 真实驱动 `Qwen2.5-0.5B-Instruct`** 的截图（非常加分，耗时约 3 分钟）：

```bash
source .venv/bin/activate
# 如已安装 GPU 版 PyTorch 可跳过下面这行
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers accelerate

# 如果国内下载 HuggingFace 慢，先设置镜像：
export HF_ENDPOINT=https://hf-mirror.com

# 挂载真实模型启动 LolaServe（由我们写的 C++17 BlockManager 真实管理 4090D GPU KV-Cache 池！）
python -m lolaserve.cli --runner pytorch_paged --model Qwen/Qwen2.5-0.5B-Instruct --port 8000
```

打开 `http://localhost:8000`，右上角会显示 **`Runner: NVIDIA GeForce RTX 4090 D`**，在 Tab 2 发一次提问并截图保存为 `docs/screenshots/fig6_4090d_real_llm.png`（可选）。

---

## 第 5 步：把截图推送回仓库，无缝交接回 Windows

```bash
mkdir -p docs/screenshots
# 确认你的截图已经放进 docs/screenshots/ 目录
ls -lh docs/screenshots/

git add docs/screenshots/
git commit -m "docs: add Ubuntu test and Web console screenshots for course paper"
git push
```

切回 Windows 后，在工作目录执行一次 `git pull`，截图就会自动全部同步过来；然后我们直接把图文整合生成排版精美的 **Word (`.docx`) 与 `.pdf` 课程论文成品**！
