# Lab 5：RTX 4090D 真机 GPU 分页 KV-Cache 执行器（PyTorchPagedRunner）

> **核心对标**：将 C++ 控制面块表与真实 GPU 显存张量池打通（Adapter Pattern）  
> **要手写的文件**：`python/lolaserve/runners/pytorch_paged_runner.py`（4 个核心方法）  
> **前置要求**：已通关 Lab 1–4，且本机处于 Ubuntu + NVIDIA RTX 4090D（PyTorch CUDA 环境）  
> **验收命令**：`./scripts/check_lab.sh 5`（单元形状自检）+ 本机 RTX 4090D 挂载 `Qwen3-1.7B` 实机流式对话验证！

---

## 一、核心原理：从逻辑块表到 6 维 GPU 显存张量池

到目前为止，你在 Lab 1–3 写的 `BlockManager`、`RadixPrefixCache` 和 `Scheduler` 管理的都是**整数块号（`BlockId`）**。这一关，我们要让这些整数真正控制 RTX 4090D 上真金白银的 BF16 显存！

### 1.1 物理块显存池的 6 维张量布局
在 `PyTorchPagedRunner.__init__` 中，启动时一次性预分配两块物理张量池：
```python
# GPU 物理块池（显存）：
gpu_kv_cache.shape == [num_gpu_blocks, num_layers, 2, num_kv_heads, block_size, head_dim]
#                      dim 0: 物理块号 BlockId (直接对应 C++ BlockManager 的块号!)
#                      dim 1: Transformer 层号 (0 .. num_layers - 1)
#                      dim 2: 0 表示 Key, 1 表示 Value
#                      dim 3: GQA KV 注意力头数
#                      dim 4: 块内槽位 slot (0 .. block_size - 1)
#                      dim 5: 单头特征维度 head_dim

# CPU 锁页内存交换池（Pinned Memory，支持 GPU<->CPU 高速 DMA 传输）：
cpu_kv_cache.shape == [num_cpu_blocks, num_layers, 2, num_kv_heads, block_size, head_dim]
```

### 1.2 单步执行流水线（4 步完成一次真实分页推理）
对于每个调度步 `schedule_output`，按下面 4 步执行：

1. **执行控制面下发的物理块搬运指令**：
   - `cow_ops`：`gpu_kv_cache[dst].copy_(gpu_kv_cache[src])`
   - `blocks_to_swap_out`：`cpu_kv_cache[dst].copy_(gpu_kv_cache[src], non_blocking=True)`
   - `blocks_to_swap_in`：`gpu_kv_cache[dst].copy_(cpu_kv_cache[src], non_blocking=True)`
2. **Gather（从离散物理块聚拢历史前缀 KV → `DynamicCache`）**：
   - 假如某请求已经计算过 `num_computed = 112` 个 Token（全命中 RadixCache！），`block_size = 16`，则用到 `used_blocks = block_table[:7]`；
   - 通过高级索引 `gathered = self.gpu_kv_cache[used_blocks]` 拿到形状 `[7, num_layers, 2, num_kv_heads, 16, head_dim]`；
   - 对每一层 `layer_idx`，取出 Key `gathered[:, layer_idx, 0]`（形状 `[7, num_kv_heads, 16, head_dim]`），经过 `.permute(1, 0, 2, 3)` 变成 `[num_kv_heads, 7, 16, head_dim]`，再 `.reshape(1, num_kv_heads, -1, head_dim)` 拼成连续序列 `[1, num_kv_heads, 112, head_dim]`，截断到 `[:, :, :num_computed, :]` 塞进 `DynamicCache`！
3. **只算未命中部分的前向计算（Prefill 提速的核心！）**：
   - `input_ids = torch.tensor([seq.input_tokens], dtype=torch.long, device=self.device)`
   - `outputs = self.model(input_ids=input_ids, past_key_values=past_kv, use_cache=True)`
   - 因为 `past_kv` 里已经装好了前 112 个前缀 Token 的真实 KV，模型这次只需计算剩下 5 个新 Token！
4. **Scatter（把新算出的 KV 写回离散物理块槽位）+ 采样**：
   - 从 `outputs.past_key_values` 中取出第 `layer_idx` 层的完整 K/V，切片出新计算区间 `[start_pos : start_pos + num_new_tokens]`；
   - 对每个位置 `pos = start_pos + offset`，算出目标物理块与块内槽位：
     ```python
     blk_id = block_table[pos // self.block_size]
     slot   = pos % self.block_size
     ```
     用 `.copy_()` 写入 `gpu_kv_cache[blk_id, layer_idx, 0/1, :, slot, :]`！
   - 取最后位置 logits 做贪心采样：`next_token = int(torch.argmax(outputs.logits[0, -1, :]).item())`。

### 1.3 版本兼容小贴士：`transformers 4.x` vs `5.x`
不同版本的 HuggingFace `transformers` 里 `DynamicCache` 内部属性名发生了重构：
- **transformers 5.x**：`past_key_values.layers[layer_idx].keys` / `.values`
- **transformers 4.x**：`past_key_values.key_cache[layer_idx]` / `.value_cache[layer_idx]`
- **早期元组格式**：`past_key_values[layer_idx]` 返回 `(k, v)`

所以我们在 `_extract_layer_kv` 里做了三分支兼容——这也是实际做 AI Infra 适配上游框架迭代时的真实工程经验。

---

## 二、分步实现任务清单（`python/lolaserve/runners/pytorch_paged_runner.py`）

1. **Task 5.1**：实现 `_extract_layer_kv(past_key_values, layer_idx)`，兼容 `transformers 5.x / 4.x / tuple`。
2. **Task 5.2**：实现 `_gather_past_kv(self, block_table, num_computed)`，把离散物理块聚拢成 HuggingFace `DynamicCache`（注意 `num_computed <= 0` 直接返回空 `DynamicCache()`，且 `permute` 后记得 `.contiguous()`）。
3. **Task 5.3**：实现 `_scatter_new_kv(self, past_key_values, block_table, start_pos, num_new_tokens)`，按 `pos // block_size` 和 `pos % block_size` 将新 KV 写回 `self.gpu_kv_cache`。
4. **Task 5.4**：实现 `execute_step(self, schedule_output)`：
   - 包裹在 `with torch.inference_mode():` 中（比 `torch.no_grad()` 更彻底，减少 PyTorch 视图跟踪开销）；
   - 先执行 `cow_ops`、`blocks_to_swap_out`、`blocks_to_swap_in`；
   - 遍历 `prefill_seqs + decode_seqs` 完成 Gather → Forward → Scatter → Argmax 采样；
   - 若在 CUDA 设备上，计时前调用 `torch.cuda.synchronize()`（**重要！CUDA kernel 是异步发射的，不同步测出来的耗时是假的！**）。

---

## 三、运行本关评测 & RTX 4090D 真机点亮！

### 第 1 步：无模型张量形状单元测试（不需要加载权重，秒级验证）
```bash
./scripts/check_lab.sh 5
```
脚本会自动构造一块微缩版模拟 `PyTorchPagedRunner`（不下载大模型权重），专门测试你的 `_gather_past_kv`、`_scatter_new_kv`、`_extract_layer_kv`、CoW 拷贝和 Swap 拷贝的数值完全一致！

### 第 2 步：在你的 RTX 4090D 上真机运行 `Qwen3-1.7B`！
```bash
python -m lolaserve.cli \
  --runner pytorch_paged \
  --model Qwen/Qwen3-1.7B \
  --gpu-blocks 128 \
  --cpu-blocks 64 \
  --block-size 16 \
  --port 8000
```
打开 `http://localhost:8000` 切换到「流式对话与前缀验证」：
- 连续发送两轮带相同 System Prompt 的提问；
- 亲眼看到你亲手写的 C++ 内核 + GPU 分页池跑出 **95%+ 前缀命中、~11 ms TTFT、流畅无乱码中文输出**——那一刻，你就真正从头到尾打通了一套大模型推理引擎！

---

## 四、AI Infra 面试真题复盘
1. **Q：为什么 CUDA 测延迟时必须在 `time.perf_counter()` 之前加 `torch.cuda.synchronize()`？**
   - *要点*：CPU 调 PyTorch CUDA 算子只是把 kernel 入队到 CUDA Stream 就立刻返回了（异步执行）；不加 `synchronize()` 测到的只是 CPU 发射耗时（几十微秒），而不是 GPU 实际算完的真实耗时。
2. **Q：`cpu_kv_cache` 为什么设置 `pin_memory=True`？**
   - *要点*：操作系统普通内存（Pageable Memory）可能被换页，GPU DMA 引擎不能直接读取，CUDA 必须先在主机内存里多拷贝一次到临时锁页区再走 PCIe；`pin_memory=True` 锁定物理页帧，让 GPU DMA 零中转直接异步（`non_blocking=True`）传输，带宽几乎翻倍。
3. **Q：你现在的 `PyTorchPagedRunner` 用 Gather/Scatter 实现了真实分页 KV-Cache，它在高并发长文本下有什么瓶颈？生产级 vLLM 怎么解决的？**
   - *要点*：每步都要把离散块聚拢成连续 `DynamicCache`（额外的 HBM 读写拷贝，且无法真正把不同长度序列打包成单次 Batch Attention）。生产级方案是手写 **CUDA / Triton PagedAttention 融合算子**——在算 Attention 时直接传入 `block_tables` 指针，在 GPU SRAM 里一边按块号读离散 KV 一边做 Online Softmax 归约，彻底消灭 Gather 拷贝！（详见 **[Lab 6 进阶扩展路线](lab6_extension_roadmap.md)**！）
