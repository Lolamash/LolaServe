"""Roofline hardware performance simulator runner (Adapter Pattern).

Models realistic RTX 4090D Prefill (compute-bound) and Decode (memory-bandwidth-bound)
latencies, CoW copies, and PCIe Swap transfers without requiring a live GPU. Ideal for
unit tests, GitHub Actions CI, and deterministic large-scale concurrency benchmarks.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List

from lolaserve.runners.base import IModelRunner, ModelProfileConfig, StepExecutionResult

_DEMO_VOCAB_WORDS = [
    "LolaServe", "采用", "分页", "KV-Cache", "物理块", "内存池", "消除", "显存碎片，",
    "结合", "RadixTree", "前缀缓存", "实现", "公共", "Prompt", "零拷贝", "复用，",
    "并通过", "Continuous", "Batching", "逐", "Token", "迭代", "调度", "显著",
    "提升", "大语言模型", "在线", "推理", "吞吐量", "并降低", "首字延迟", "(TTFT)。",
    "在高并发", "请求", "到达时，", "当物理块", "紧张，", "引擎", "优先", "按LRU",
    "淘汰", "未引用", "前缀", "叶子节点，", "必要时", "触发", "抢占", "换出机制。",
]


class SimulatedRooflineRunner(IModelRunner):
    """Deterministic, physics-informed Roofline LLM runner."""

    def __init__(self, profile: ModelProfileConfig | None = None) -> None:
        self.profile = profile or ModelProfileConfig()
        self._eos_id = 2
        self._word_to_id: Dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
        self._id_to_word: Dict[int, str] = {0: "", 1: "", 2: ""}
        for idx, word in enumerate(_DEMO_VOCAB_WORDS, start=100):
            self._word_to_id[word] = idx
            self._id_to_word[idx] = word
        self._req_cursors: Dict[int, int] = {}

    @property
    def runner_type(self) -> str:
        return "simulated_roofline"

    @property
    def eos_token_id(self) -> int:
        return self._eos_id

    def encode(self, text: str) -> List[int]:
        if not text.strip():
            return [100]
        # Split on whitespace or CJK characters for deterministic, stable prefix token IDs
        pieces = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]|[^\s]", text)
        ids: List[int] = []
        for p in pieces:
            if p in self._word_to_id:
                ids.append(self._word_to_id[p])
            else:
                # Stable deterministic hash in [1000, 30000] so identical prefixes always match!
                h = int(hashlib.blake2b(p.encode("utf-8"), digest_size=4).hexdigest(), 16)
                tid = 1000 + (h % 29000)
                self._id_to_word.setdefault(tid, p)
                ids.append(tid)
        return ids or [100]

    def decode_token(self, token_id: int) -> str:
        if token_id == self._eos_id:
            return ""
        tok = self._id_to_word.get(token_id, f"tok_{token_id}")
        # Add trailing space for ASCII tokens
        if tok and tok[0].isascii() and tok[-1].isascii():
            return tok + " "
        return tok

    def decode(self, token_ids: List[int]) -> str:
        return "".join(self.decode_token(t) for t in token_ids).strip()

    def _estimate_step_latency_ms(self, schedule_output: Any) -> float:
        p = self.profile
        prefill_tokens = sum(s.num_tokens_to_compute for s in schedule_output.prefill_seqs)
        decode_seqs = len(schedule_output.decode_seqs)

        # Bytes per single KV-Cache block (2 for K & V, 2 bytes for FP16/BF16)
        kv_bytes_per_block = p.num_layers * 2 * p.num_kv_heads * p.block_size * p.head_dim * 2
        total_kv_blocks_read = sum(len(s.block_table) for s in schedule_output.decode_seqs)
        kv_read_gb = (total_kv_blocks_read * kv_bytes_per_block) / 1e9

        # Kernel launch & scheduler base overhead
        base_ms = 0.85

        # Prefill is compute-bound (scales roughly with uncached prefill tokens)
        prefill_ms = 0.0
        if prefill_tokens > 0:
            # ~14 GFLOPs per token for a ~7B-class Transformer (or scaled by weights)
            gflops_per_tok = max(1.5, p.model_weights_gb * 2.0)
            prefill_ms = (prefill_tokens * gflops_per_tok) / (p.peak_tflops * 1e3) * 1000.0
            # Add realistic attention overhead
            prefill_ms += 0.06 * prefill_tokens

        # Decode is memory-bandwidth-bound (reads model weights once per batch + active KV blocks)
        decode_ms = 0.0
        if decode_seqs > 0:
            total_bytes_gb = p.model_weights_gb + kv_read_gb
            decode_ms = (total_bytes_gb / p.mem_bandwidth_gbps) * 1000.0
            # Slight batching synchronization cost
            decode_ms += 0.08 * decode_seqs

        # CoW & PCIe swap transfer costs
        cow_ms = len(schedule_output.cow_ops) * (kv_bytes_per_block / 1e9 / p.mem_bandwidth_gbps) * 1000.0
        swap_blocks = len(schedule_output.blocks_to_swap_out) + len(schedule_output.blocks_to_swap_in)
        swap_ms = swap_blocks * (kv_bytes_per_block / 1e9 / p.pcie_bandwidth_gbps) * 1000.0

        return round(base_ms + prefill_ms + decode_ms + cow_ms + swap_ms, 3)

    def execute_step(self, schedule_output: Any) -> StepExecutionResult:
        generated: Dict[int, int] = {}
        vocab_len = len(_DEMO_VOCAB_WORDS)

        for seq in list(schedule_output.prefill_seqs) + list(schedule_output.decode_seqs):
            cursor = self._req_cursors.get(seq.request_id, int(seq.request_id % vocab_len))
            tok_id = 100 + (cursor % vocab_len)
            self._req_cursors[seq.request_id] = cursor + 1
            generated[seq.request_id] = tok_id

        latency_ms = self._estimate_step_latency_ms(schedule_output)
        return StepExecutionResult(
            generated_tokens=generated,
            step_latency_ms=latency_ms,
            prefill_tokens_executed=sum(s.num_tokens_to_compute for s in schedule_output.prefill_seqs),
            decode_tokens_executed=len(schedule_output.decode_seqs),
        )

    def get_hardware_info(self) -> Dict[str, Any]:
        p = self.profile
        kv_bytes_per_block = p.num_layers * 2 * p.num_kv_heads * p.block_size * p.head_dim * 2
        return {
            "runner_type": self.runner_type,
            "device": "Simulated RTX 4090D Roofline Model (CPU)",
            "model_name": p.name,
            "kv_block_kb": round(kv_bytes_per_block / 1024.0, 2),
            "total_kv_pool_mb": round((kv_bytes_per_block * p.num_gpu_blocks) / (1024.0 * 1024.0), 2),
        }
