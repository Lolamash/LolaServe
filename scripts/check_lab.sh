#!/usr/bin/env bash
# LolaServe-Edu 本地分关评测脚本 (CMU 15-445 GradeScope 风格)
# 用法: ./scripts/check_lab.sh [0|1|2|3|4|5|all]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

LAB="${1:-}"
if [[ -z "$LAB" ]]; then
  echo "用法: ./scripts/check_lab.sh [0|1|2|3|4|5|all]"
  echo "  0   - 环境与骨架零警告编译检查 (Lab 0)"
  echo "  1   - 评测 Lab 1: 状态机 & BlockManager (GoogleTest #1-#7 + ASan)"
  echo "  2   - 评测 Lab 2: RadixPrefixCache (GoogleTest #8-#10 + ASan)"
  echo "  3   - 评测 Lab 3: Scheduler 全套 C++ 内核 (GoogleTest #1-#14 + ASan)"
  echo "  4   - 评测 Lab 4: pybind11 Release 扩展 + AsyncLLMEngine (Pytest)"
  echo "  5   - 评测 Lab 5: PyTorchPagedRunner 张量 Gather/Scatter/CoW/Swap"
  echo "  all - 依次评测 Lab 1 到 Lab 5 全部关卡"
  exit 1
fi

build_asan() {
  echo ">>> [Build] C++17 Debug + ASan/UBSan (-Wall -Wextra -Wpedantic)..."
  cmake -S . -B build-asan -G Ninja \
    -DCMAKE_BUILD_TYPE=Debug \
    -DLOLASERVE_ENABLE_ASAN=ON \
    -DLOLASERVE_BUILD_PYTHON=OFF
  cmake --build build-asan -j "$(nproc)"
}

build_pybind_release() {
  echo ">>> [Build] C++17 Release pybind11 extension (_lolaserve_core)..."
  cmake -S . -B build-release -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DLOLASERVE_ENABLE_ASAN=OFF \
    -DLOLASERVE_BUILD_TESTS=OFF \
    -DLOLASERVE_BUILD_PYTHON=ON \
    -DPython_EXECUTABLE="$(which python)"
  cmake --build build-release -j "$(nproc)"
}

run_lab0() {
  build_asan
  echo ""
  echo "============================================================"
  echo "✅ [Lab 0 PASS] C++17 作业骨架在 ASan/UBSan 下零警告编译通过！"
  echo "下一步：阅读 labs/lab1_paged_kv_block_manager.md 开始手写 Lab 1。"
  echo "============================================================"
}

run_lab1() {
  build_asan
  echo ">>> [Lab 1] Running State Machine & BlockManager tests (#1-#7)..."
  ctest --test-dir build-asan -R "^(SequenceRequestStateTest|BlockManagerTest)\." --output-on-failure
  echo ""
  echo "🎉 [Lab 1 PASS] 全部 7 项状态机与 Paged KV-Cache 内存池测试通过（ASan 零泄漏）！"
}

run_lab2() {
  build_asan
  echo ">>> [Lab 2] Running RadixPrefixCache tests (#8-#10)..."
  ctest --test-dir build-asan -R "^RadixPrefixCacheTest\." --output-on-failure
  echo ""
  echo "🎉 [Lab 2 PASS] 全部 3 项 RadixPrefixCache 前缀匹配与级联 LRU 淘汰测试通过！"
}

run_lab3() {
  build_asan
  echo ">>> [Lab 3] Running ALL 14 C++17 Core tests (#1-#14)..."
  ctest --test-dir build-asan --output-on-failure
  echo ""
  echo "🎉 [Lab 3 PASS] 全部 14/14 C++17 调度引擎核心测试通过（ASan 零泄漏）！"
}

run_lab4() {
  build_pybind_release
  echo ">>> [Lab 4] Verifying native C++17 pybind11 extension..."
  python -c "from lolaserve.core_bridge import USING_CPP_CORE; assert USING_CPP_CORE, 'Expected native C++17 _lolaserve_core!'"
  echo ">>> [Lab 4] Running FastAPI + AsyncLLMEngine + Benchmark Pytest suite..."
  pytest -v python/tests/test_api_and_engine.py
  echo ""
  echo "🎉 [Lab 4 PASS] pybind11 原生扩展与异步流式引擎集成测试全绿！"
}

run_lab5() {
  echo ">>> [Lab 5] Running PyTorchPagedRunner tensor Gather/Scatter/CoW/Swap tests..."
  pytest -v python/tests/test_lab5_paged_runner.py
  echo ""
  echo "🎉 [Lab 5 PASS] GPU 分页 KV 张量池 Gather/Scatter/CoW/Swap 数值完全正确！"
  echo "下一步：在 RTX 4090D 上真机运行 Qwen3-1.7B 验收实测："
  echo "  python -m lolaserve.cli --runner pytorch_paged --model Qwen/Qwen3-1.7B --gpu-blocks 128 --port 8000"
}

case "$LAB" in
  0)   run_lab0 ;;
  1)   run_lab1 ;;
  2)   run_lab2 ;;
  3)   run_lab3 ;;
  4)   run_lab4 ;;
  5)   run_lab5 ;;
  all)
    run_lab1
    run_lab2
    run_lab3
    run_lab4
    run_lab5
    echo ""
    echo "🏆 恭喜！你已从零亲手写完并通关 LolaServe 全部 5 关核心实验！"
    ;;
  *)
    echo "未知参数: $LAB（支持 0 | 1 | 2 | 3 | 4 | 5 | all）"
    exit 1
    ;;
esac
