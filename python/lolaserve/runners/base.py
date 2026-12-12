"""ModelRunner adapter interfaces and shared data structures (Adapter Pattern)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ModelProfileConfig:
    name: str = "Sim-Qwen2.5-7B-4090D"
    runner_type: str = "simulated_roofline"  # "simulated_roofline" | "pytorch_paged"
    model_path: str = "Qwen/Qwen2.5-0.5B-Instruct"
    num_layers: int = 28
    num_kv_heads: int = 4
    head_dim: int = 128
    block_size: int = 16
    num_gpu_blocks: int = 128
    num_cpu_blocks: int = 64
    # Hardware Roofline constants (RTX 4090D defaults)
    peak_tflops: float = 165.0
    mem_bandwidth_gbps: float = 1008.0
    pcie_bandwidth_gbps: float = 32.0
    model_weights_gb: float = 3.0


@dataclass
class StepExecutionResult:
    generated_tokens: Dict[int, int] = field(default_factory=dict)
    step_latency_ms: float = 0.0
    prefill_tokens_executed: int = 0
    decode_tokens_executed: int = 0


class IModelRunner(ABC):
    """Adapter interface decoupling Scheduler/Engine from concrete execution backends."""

    @property
    @abstractmethod
    def runner_type(self) -> str:
        """Identifier of this runner implementation."""

    @property
    @abstractmethod
    def eos_token_id(self) -> int:
        """End-of-sequence token ID."""

    @abstractmethod
    def encode(self, text: str) -> List[int]:
        """Tokenizes text into integer token IDs."""

    def format_chat_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Formats OpenAI-style chat messages into a prompt string."""
        return "\n".join(f"[{m['role']}]: {m['content']}" for m in messages) + "\n[assistant]: "

    @abstractmethod
    def decode_token(self, token_id: int) -> str:
        """Decodes a single generated token ID into display text."""

    @abstractmethod
    def decode(self, token_ids: List[int]) -> str:
        """Decodes a full token ID list into text."""

    @abstractmethod
    def execute_step(self, schedule_output: Any) -> StepExecutionResult:
        """Executes one scheduled Prefill/Decode iteration and returns sampled tokens."""

    @abstractmethod
    def get_hardware_info(self) -> Dict[str, Any]:
        """Returns runtime hardware & KV-Cache pool telemetry."""
