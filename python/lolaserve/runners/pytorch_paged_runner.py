"""Real PyTorch GPU Paged KV-Cache Runner for RTX 4090D (24GB) (Adapter Pattern).

Pre-allocates physical GPU & CPU KV-Cache block tensor pools whose indices are directly
controlled by LolaServe's C++17 BlockManager and RadixPrefixCache:
    gpu_kv_cache: [num_gpu_blocks, num_layers, 2, num_kv_heads, block_size, head_dim]
    cpu_kv_cache: [num_cpu_blocks, num_layers, 2, num_kv_heads, block_size, head_dim]

On every scheduled step:
  1. Executes C++-emitted CopyOnWriteOp & SwapMapping tensor copies.
  2. Gathers cached prefix KV blocks for each sequence via its logical->physical block_table.
  3. Runs real HuggingFace CausalLM forward pass on ONLY uncached input_tokens.
  4. Scatters newly produced KV slots back into gpu_kv_cache blocks.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

from lolaserve.runners.base import IModelRunner, ModelProfileConfig, StepExecutionResult


class PyTorchPagedRunner(IModelRunner):
    """Real GPU paged KV-Cache runner targeting NVIDIA RTX 4090D."""

    def __init__(self, profile: ModelProfileConfig) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.profile = profile
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(profile.model_path, trust_remote_code=True)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                profile.model_path,
                dtype=self.dtype,
                trust_remote_code=True,
            ).to(self.device)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                profile.model_path,
                torch_dtype=self.dtype,
                trust_remote_code=True,
            ).to(self.device)
        self.model.eval()

        cfg = self.model.config
        self.num_layers = int(getattr(cfg, "num_hidden_layers", profile.num_layers))
        self.num_kv_heads = int(
            getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", profile.num_kv_heads))
        )
        num_attn_heads = int(getattr(cfg, "num_attention_heads", self.num_kv_heads))
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // num_attn_heads))
        self.block_size = profile.block_size

        # Pre-allocate real Paged KV-Cache physical pools!
        self.gpu_kv_cache = torch.zeros(
            (profile.num_gpu_blocks, self.num_layers, 2, self.num_kv_heads, self.block_size, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.cpu_kv_cache = torch.zeros(
            (max(1, profile.num_cpu_blocks), self.num_layers, 2, self.num_kv_heads, self.block_size, self.head_dim),
            dtype=self.dtype,
            device="cpu",
            pin_memory=(self.device.type == "cuda"),
        )

    @property
    def runner_type(self) -> str:
        return "pytorch_paged"

    @property
    def eos_token_id(self) -> int:
        eos = self.tokenizer.eos_token_id
        return int(eos) if eos is not None else 2

    def format_chat_prompt(self, messages: List[Dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            except TypeError:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        return super().format_chat_prompt(messages)

    def encode(self, text: str) -> List[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return [int(x) for x in ids] if ids else [self.eos_token_id]

    def decode_token(self, token_id: int) -> str:
        return str(self.tokenizer.decode([token_id], skip_special_tokens=True))

    def decode(self, token_ids: List[int]) -> str:
        return str(self.tokenizer.decode(token_ids, skip_special_tokens=True))

    def _gather_past_kv(self, block_table: List[int], num_computed: int) -> Any:
        """TODO(Lab 5.2): 从 6 维物理块池 gpu_kv_cache 中按块表聚拢历史 KV 构造 DynamicCache。

        提示（详见 labs/lab5_gpu_paged_runner.md §1.2 & Task 5.2）：
          1. 创建 cache = DynamicCache()；若 num_computed <= 0 直接返回空 cache。
          2. 计算需读取的块数 num_blocks = ceil(num_computed / self.block_size)，
             切片 used_blocks = block_table[:num_blocks]。
          3. gathered = self.gpu_kv_cache[used_blocks]
             形状: [num_blocks, num_layers, 2, num_kv_heads, block_size, head_dim]
          4. 遍历每一层 layer_idx：
             - k = gathered[:, layer_idx, 0].permute(1, 0, 2, 3).reshape(1, self.num_kv_heads, -1, self.head_dim)
             - v 同理（dim2 索引为 1）
             - 截断有效长度 [:, :, :num_computed, :].contiguous() 后调 cache.update(k, v, layer_idx)
          5. 返回 cache。
        """
        raise NotImplementedError("TODO(Lab 5.2): implement PyTorchPagedRunner._gather_past_kv")

    @staticmethod
    def _extract_layer_kv(past_key_values: Any, layer_idx: int) -> tuple[Any, Any]:
        """TODO(Lab 5.1): 兼容提取 HuggingFace DynamicCache 指定层的 (key, value) 张量。

        兼容三种格式：
          - transformers 5.x: past_key_values.layers[layer_idx].keys / .values
          - transformers 4.x: past_key_values.key_cache[layer_idx] / .value_cache[layer_idx]
          - 早期元组格式:     past_key_values[layer_idx]
        """
        raise NotImplementedError("TODO(Lab 5.1): implement PyTorchPagedRunner._extract_layer_kv")

    def _scatter_new_kv(
        self,
        past_key_values: Any,
        block_table: List[int],
        start_pos: int,
        num_new_tokens: int,
    ) -> None:
        """TODO(Lab 5.3): 将模型新算出的 KV 切片写回离散物理块池 gpu_kv_cache。

        提示：
          遍历每层 layer_idx：
            1. layer_k, layer_v = self._extract_layer_kv(past_key_values, layer_idx)
            2. 切片出新区间 [0, :, start_pos : start_pos + num_new_tokens, :]
            3. 遍历 offset in range(num_new_tokens)：
               pos = start_pos + offset
               blk_id = block_table[pos // self.block_size]
               slot   = pos % self.block_size
               用 .copy_() 写入 self.gpu_kv_cache[blk_id, layer_idx, 0/1, :, slot, :]
        """
        raise NotImplementedError("TODO(Lab 5.3): implement PyTorchPagedRunner._scatter_new_kv")

    def execute_step(self, schedule_output: Any) -> StepExecutionResult:
        """TODO(Lab 5.4): 按 C++ 调度指令执行单步真实 GPU 分页推理。

        步骤（详见 labs/lab5_gpu_paged_runner.md §1.2 & Task 5.4）：
          1. 记录起始时间 t0 = time.perf_counter()，进入 with self.torch.inference_mode():
          2. 按顺序执行控制面下发的物理块拷贝指令：
             - cow_ops: gpu[dst].copy_(gpu[src])
             - blocks_to_swap_out: cpu[dst].copy_(gpu[src], non_blocking=True)
             - blocks_to_swap_in:  gpu[dst].copy_(cpu[src], non_blocking=True)
          3. 遍历 all_seqs = list(prefill_seqs) + list(decode_seqs)：
             - Gather: past_kv = self._gather_past_kv(seq.block_table, seq.num_computed_tokens)
             - Forward: outputs = self.model(input_ids=..., past_key_values=past_kv, use_cache=True)
             - Scatter: self._scatter_new_kv(outputs.past_key_values, seq.block_table, ...)
             - 贪心采样: next_token = int(torch.argmax(outputs.logits[0, -1, :]).item())
          4. 若 self.device.type == "cuda"，调用 self.torch.cuda.synchronize() 后再计算 latency_ms！
          5. 返回 StepExecutionResult。
        """
        raise NotImplementedError("TODO(Lab 5.4): implement PyTorchPagedRunner.execute_step")

    def get_hardware_info(self) -> Dict[str, Any]:
        from pathlib import Path

        torch = self.torch
        dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        kv_bytes = self.gpu_kv_cache.nelement() * self.gpu_kv_cache.element_size()
        model_display = self.profile.model_path
        p = Path(model_display)
        if p.exists():
            # If pointing at a 40-char git/HF snapshot hash dir, display parent model folder name
            model_display = p.parent.name if len(p.name) == 40 and p.parent.name else p.name
        return {
            "runner_type": self.runner_type,
            "device": dev_name,
            "model_name": model_display,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "total_kv_pool_mb": round(kv_bytes / (1024.0 * 1024.0), 2),
        }
