"""Unit tests for Lab 5: PyTorchPagedRunner Gather/Scatter, DynamicCache extraction & CoW/Swap.

Runs fast on CPU or CUDA without downloading any HuggingFace model weights.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List

import pytest

torch = pytest.importorskip("torch")
from transformers.cache_utils import DynamicCache  # noqa: E402

from lolaserve.runners.pytorch_paged_runner import PyTorchPagedRunner  # noqa: E402


class _TinyDummyModel:
    """Deterministic stub CausalLM that appends new KV slices and outputs predictable logits."""

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, vocab_size: int = 32) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.vocab_size = vocab_size
        self.seen_past_lens: List[int] = []

    def __call__(self, input_ids: Any, past_key_values: Any = None, use_cache: bool = True) -> Any:
        seq_len = input_ids.shape[1]
        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        self.seen_past_lens.append(past_len)

        cache = past_key_values if past_key_values is not None else DynamicCache()
        for layer_idx in range(self.num_layers):
            # Deterministic K/V filled with token IDs so we can verify exact block/slot placement
            vals = input_ids[0].to(torch.float32).view(1, 1, seq_len, 1).expand(
                1, self.num_kv_heads, seq_len, self.head_dim
            )
            k_new = vals + float(layer_idx * 100)
            v_new = vals + float(layer_idx * 100 + 50)
            cache.update(k_new.contiguous(), v_new.contiguous(), layer_idx)

        logits = torch.zeros((1, seq_len, self.vocab_size), dtype=torch.float32)
        next_tok = int((input_ids[0, -1].item() + 1) % self.vocab_size)
        logits[0, -1, next_tok] = 10.0
        return SimpleNamespace(logits=logits, past_key_values=cache)


def _make_stub_runner(num_gpu_blocks: int = 8, num_cpu_blocks: int = 4, block_size: int = 4) -> PyTorchPagedRunner:
    runner = object.__new__(PyTorchPagedRunner)
    runner.torch = torch
    runner.device = torch.device("cpu")
    runner.dtype = torch.float32
    runner.num_layers = 2
    runner.num_kv_heads = 2
    runner.head_dim = 4
    runner.block_size = block_size
    runner.model = _TinyDummyModel(runner.num_layers, runner.num_kv_heads, runner.head_dim)
    runner.gpu_kv_cache = torch.zeros(
        (num_gpu_blocks, runner.num_layers, 2, runner.num_kv_heads, block_size, runner.head_dim),
        dtype=torch.float32,
    )
    runner.cpu_kv_cache = torch.zeros(
        (num_cpu_blocks, runner.num_layers, 2, runner.num_kv_heads, block_size, runner.head_dim),
        dtype=torch.float32,
    )
    return runner


def test_lab5_extract_layer_kv_handles_all_formats() -> None:
    k = torch.ones(1, 2, 3, 4)
    v = torch.full((1, 2, 3, 4), 2.0)

    # transformers 5.x style
    c5 = SimpleNamespace(layers=[SimpleNamespace(keys=k, values=v)])
    ek, ev = PyTorchPagedRunner._extract_layer_kv(c5, 0)
    assert torch.equal(ek, k) and torch.equal(ev, v)

    # transformers 4.x style
    c4 = SimpleNamespace(key_cache=[k], value_cache=[v])
    ek, ev = PyTorchPagedRunner._extract_layer_kv(c4, 0)
    assert torch.equal(ek, k) and torch.equal(ev, v)

    # legacy tuple style
    ek, ev = PyTorchPagedRunner._extract_layer_kv([(k, v)], 0)
    assert torch.equal(ek, k) and torch.equal(ev, v)


def test_lab5_gather_scatter_and_cow_swap_execute_step() -> None:
    runner = _make_stub_runner(num_gpu_blocks=8, num_cpu_blocks=4, block_size=4)

    # Step 1: Prefill 6 tokens across physical blocks [5, 2] (non-contiguous!)
    prefill_seq = SimpleNamespace(
        request_id=1,
        is_prefill=True,
        num_computed_tokens=0,
        num_tokens_to_compute=6,
        cached_prefix_tokens=0,
        input_tokens=[1, 2, 3, 4, 5, 6],
        block_table=[5, 2],
    )
    out1 = SimpleNamespace(
        cow_ops=[],
        blocks_to_swap_out=[],
        blocks_to_swap_in=[],
        prefill_seqs=[prefill_seq],
        decode_seqs=[],
    )
    res1 = runner.execute_step(out1)
    assert res1.generated_tokens == {1: 7}
    assert res1.prefill_tokens_executed == 6
    # Verify token 1 landed in block 5 slot 0, token 6 landed in block 2 slot 1
    assert torch.allclose(runner.gpu_kv_cache[5, 0, 0, :, 0, :], torch.full((2, 4), 1.0))
    assert torch.allclose(runner.gpu_kv_cache[2, 1, 1, :, 1, :], torch.full((2, 4), 156.0))

    # Step 2: CoW block 2 -> block 7, Swap-Out block 5 -> cpu 1, then Swap-In cpu 1 -> gpu 3,
    # and run Decode token 7 with num_computed_tokens=6 on block_table=[3, 7]
    decode_seq = SimpleNamespace(
        request_id=1,
        is_prefill=False,
        num_computed_tokens=6,
        num_tokens_to_compute=1,
        cached_prefix_tokens=0,
        input_tokens=[7],
        block_table=[3, 7],
    )
    out2 = SimpleNamespace(
        cow_ops=[SimpleNamespace(src_block_id=2, dst_block_id=7)],
        blocks_to_swap_out=[SimpleNamespace(src_block_id=5, dst_block_id=1)],
        blocks_to_swap_in=[SimpleNamespace(src_block_id=1, dst_block_id=3)],
        prefill_seqs=[],
        decode_seqs=[decode_seq],
    )
    res2 = runner.execute_step(out2)
    assert res2.generated_tokens == {1: 8}
    assert runner.model.seen_past_lens == [0, 6]
    # Verify CoW preserved old token 6 in block 7 slot 1 AND wrote new token 7 in block 7 slot 2
    assert torch.allclose(runner.gpu_kv_cache[7, 1, 1, :, 1, :], torch.full((2, 4), 156.0))
    assert torch.allclose(runner.gpu_kv_cache[7, 0, 0, :, 2, :], torch.full((2, 4), 7.0))
    # Verify Swap preserved block 5's token 1 into gpu block 3 slot 0
    assert torch.allclose(runner.gpu_kv_cache[3, 0, 0, :, 0, :], torch.full((2, 4), 1.0))
