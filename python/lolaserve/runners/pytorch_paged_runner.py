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
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache()
        if num_computed <= 0:
            return cache

        torch = self.torch
        num_blocks = (num_computed + self.block_size - 1) // self.block_size
        used_blocks = block_table[:num_blocks]
        # Gather: [num_blocks, num_layers, 2, num_kv_heads, block_size, head_dim]
        gathered = self.gpu_kv_cache[used_blocks]
        for layer_idx in range(self.num_layers):
            # -> [1, num_kv_heads, num_blocks * block_size, head_dim]
            k = gathered[:, layer_idx, 0].permute(1, 0, 2, 3).reshape(1, self.num_kv_heads, -1, self.head_dim)
            v = gathered[:, layer_idx, 1].permute(1, 0, 2, 3).reshape(1, self.num_kv_heads, -1, self.head_dim)
            cache.update(k[:, :, :num_computed, :].contiguous(), v[:, :, :num_computed, :].contiguous(), layer_idx)
        return cache

    @staticmethod
    def _extract_layer_kv(past_key_values: Any, layer_idx: int) -> tuple[Any, Any]:
        """Support transformers 5.x (layers[i].keys/values), 4.x (key_cache/value_cache), and legacy tuples."""
        if hasattr(past_key_values, "layers"):
            layer = past_key_values.layers[layer_idx]
            return layer.keys, layer.values
        if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
            return past_key_values.key_cache[layer_idx], past_key_values.value_cache[layer_idx]
        return past_key_values[layer_idx]

    def _scatter_new_kv(
        self,
        past_key_values: Any,
        block_table: List[int],
        start_pos: int,
        num_new_tokens: int,
    ) -> None:
        for layer_idx in range(self.num_layers):
            layer_k, layer_v = self._extract_layer_kv(past_key_values, layer_idx)
            new_k = layer_k[0, :, start_pos : start_pos + num_new_tokens, :]
            new_v = layer_v[0, :, start_pos : start_pos + num_new_tokens, :]
            for offset in range(num_new_tokens):
                pos = start_pos + offset
                blk_id = block_table[pos // self.block_size]
                slot = pos % self.block_size
                self.gpu_kv_cache[blk_id, layer_idx, 0, :, slot, :].copy_(new_k[:, offset, :])
                self.gpu_kv_cache[blk_id, layer_idx, 1, :, slot, :].copy_(new_v[:, offset, :])

    def execute_step(self, schedule_output: Any) -> StepExecutionResult:
        torch = self.torch
        t0 = time.perf_counter()

        with torch.inference_mode():
            # 1. Execute Copy-on-Write & Swap instructions emitted by C++ BlockManager
            for op in schedule_output.cow_ops:
                self.gpu_kv_cache[op.dst_block_id].copy_(self.gpu_kv_cache[op.src_block_id])
            for m in schedule_output.blocks_to_swap_out:
                self.cpu_kv_cache[m.dst_block_id].copy_(self.gpu_kv_cache[m.src_block_id], non_blocking=True)
            for m in schedule_output.blocks_to_swap_in:
                self.gpu_kv_cache[m.dst_block_id].copy_(self.cpu_kv_cache[m.src_block_id], non_blocking=True)

            generated: Dict[int, int] = {}
            all_seqs = list(schedule_output.prefill_seqs) + list(schedule_output.decode_seqs)

            for seq in all_seqs:
                past_kv = self._gather_past_kv(seq.block_table, seq.num_computed_tokens)
                input_ids = torch.tensor([seq.input_tokens], dtype=torch.long, device=self.device)
                outputs = self.model(input_ids=input_ids, past_key_values=past_kv, use_cache=True)
                self._scatter_new_kv(
                    outputs.past_key_values,
                    seq.block_table,
                    start_pos=seq.num_computed_tokens,
                    num_new_tokens=len(seq.input_tokens),
                )
                next_token = int(torch.argmax(outputs.logits[0, -1, :]).item())
                generated[seq.request_id] = next_token

            if self.device.type == "cuda":
                torch.cuda.synchronize()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return StepExecutionResult(
            generated_tokens=generated,
            step_latency_ms=latency_ms,
            prefill_tokens_executed=sum(s.num_tokens_to_compute for s in schedule_output.prefill_seqs),
            decode_tokens_executed=len(schedule_output.decode_seqs),
        )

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
