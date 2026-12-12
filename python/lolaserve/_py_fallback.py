"""Pure-Python reference mirror of _lolaserve_core.

Used ONLY as a preview fallback when the native C++17 pybind11 extension has not been
compiled yet (e.g., on Windows before switching to Ubuntu). On Ubuntu and in CI,
LolaServe automatically loads the compiled C++17 `_lolaserve_core` module.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Tuple


class RequestState(IntEnum):
    WAITING = 0
    RUNNING_PREFILL = 1
    RUNNING_DECODE = 2
    SWAPPED = 3
    FINISHED = 4
    ABORTED = 5


class BlockVisualState(IntEnum):
    FREE = 0
    ALLOCATED_EXCLUSIVE = 1
    ALLOCATED_SHARED = 2
    CACHED_EVICTABLE = 3


class SchedulingPolicyType(IntEnum):
    STATIC = 0
    CONTINUOUS_FCFS = 1
    CONTINUOUS_SJF = 2


class PreemptionPolicyType(IntEnum):
    RECOMPUTE = 0
    SWAP = 1


@dataclass
class BlockSnapshot:
    block_id: int
    visual_state: BlockVisualState
    ref_count: int
    num_tokens: int


@dataclass
class BlockMemoryStats:
    num_gpu_blocks: int
    num_cpu_blocks: int
    block_size: int
    free_gpu_blocks: int
    active_gpu_blocks: int
    shared_gpu_blocks: int
    cached_evictable_blocks: int
    free_cpu_blocks: int
    gpu_utilization: float


@dataclass
class CopyOnWriteOp:
    src_block_id: int
    dst_block_id: int


@dataclass
class SwapMapping:
    src_block_id: int
    dst_block_id: int


@dataclass
class SequenceRequest:
    request_id: int = 0
    prompt_tokens: List[int] = field(default_factory=list)
    output_tokens: List[int] = field(default_factory=list)
    max_new_tokens: int = 64
    eos_token_id: int = -1
    computed_tokens: int = 0
    cached_prefix_tokens: int = 0
    preemption_count: int = 0
    state: RequestState = RequestState.WAITING
    gpu_block_table: List[int] = field(default_factory=list)
    cpu_block_table: List[int] = field(default_factory=list)

    def total_tokens(self) -> int:
        return len(self.prompt_tokens) + len(self.output_tokens)


@dataclass
class SchedulerConfig:
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 2048
    enable_prefix_cache: bool = True
    scheduling_policy: SchedulingPolicyType = SchedulingPolicyType.CONTINUOUS_FCFS
    preemption_policy: PreemptionPolicyType = PreemptionPolicyType.RECOMPUTE


@dataclass
class ScheduledSeqInfo:
    request_id: int
    is_prefill: bool
    num_computed_tokens: int
    num_tokens_to_compute: int
    cached_prefix_tokens: int
    input_tokens: List[int]
    block_table: List[int]


@dataclass
class ScheduleOutput:
    step_id: int = 0
    prefill_seqs: List[ScheduledSeqInfo] = field(default_factory=list)
    decode_seqs: List[ScheduledSeqInfo] = field(default_factory=list)
    cow_ops: List[CopyOnWriteOp] = field(default_factory=list)
    blocks_to_swap_out: List[SwapMapping] = field(default_factory=list)
    blocks_to_swap_in: List[SwapMapping] = field(default_factory=list)
    num_preempted: int = 0
    total_batched_tokens: int = 0

    def is_empty(self) -> bool:
        return not self.prefill_seqs and not self.decode_seqs


@dataclass
class StepCommitResult:
    finished_request_ids: List[int] = field(default_factory=list)


@dataclass
class SchedulerMetrics:
    step_id: int
    running_reqs: int
    waiting_reqs: int
    swapped_reqs: int
    finished_reqs: int
    total_preemptions: int
    memory_stats: BlockMemoryStats
    prefix_cache_hit_rate: float
    cached_prefix_blocks: int


@dataclass
class _PhysicalBlock:
    block_id: int
    is_gpu: bool = True
    ref_count: int = 0
    is_cached: bool = False
    last_access_step: int = 0
    token_ids: List[int] = field(default_factory=list)


class _RadixNode:
    def __init__(
        self,
        key: Tuple[int, ...] = (),
        block_id: int = -1,
        parent: Optional[_RadixNode] = None,
        step: int = 0,
    ) -> None:
        self.key = key
        self.block_id = block_id
        self.parent = parent
        self.last_access_step = step
        self.children: Dict[Tuple[int, ...], _RadixNode] = {}


class Scheduler:
    """Reference Python mirror matching the C++17 Scheduler API 1-to-1."""

    def __init__(
        self,
        num_gpu_blocks: int,
        num_cpu_blocks: int,
        block_size: int,
        config: Optional[SchedulerConfig] = None,
    ) -> None:
        self.num_gpu_blocks = num_gpu_blocks
        self.num_cpu_blocks = num_cpu_blocks
        self.block_size = block_size
        self.config = config or SchedulerConfig()

        self._gpu_blocks = [_PhysicalBlock(i, True) for i in range(num_gpu_blocks)]
        self._free_gpu = deque(range(num_gpu_blocks))
        self._cpu_blocks = [_PhysicalBlock(i, False) for i in range(num_cpu_blocks)]
        self._free_cpu = deque(range(num_cpu_blocks))

        self._radix_root = _RadixNode()
        self._num_cached_blocks = 0
        self._total_queried_tokens = 0
        self._total_hit_tokens = 0

        self._waiting: deque[SequenceRequest] = deque()
        self._running: deque[SequenceRequest] = deque()
        self._swapped: deque[SequenceRequest] = deque()
        self._active: Dict[int, SequenceRequest] = {}

        self._step_id = 0
        self._finished_count = 0
        self._total_preemptions = 0

    def _alloc_gpu(self) -> int:
        if not self._free_gpu:
            return -1
        bid = self._free_gpu.popleft()
        blk = self._gpu_blocks[bid]
        blk.ref_count = 1
        blk.is_cached = False
        blk.last_access_step = self._step_id
        blk.token_ids = []
        return bid

    def _free_gpu_block(self, bid: int) -> None:
        blk = self._gpu_blocks[bid]
        blk.ref_count -= 1
        if blk.ref_count == 0 and not blk.is_cached:
            blk.token_ids = []
            self._free_gpu.append(bid)

    def _alloc_cpu(self) -> int:
        if not self._free_cpu:
            return -1
        bid = self._free_cpu.popleft()
        blk = self._cpu_blocks[bid]
        blk.ref_count = 1
        blk.last_access_step = self._step_id
        blk.token_ids = []
        return bid

    def _free_cpu_block(self, bid: int) -> None:
        blk = self._cpu_blocks[bid]
        blk.ref_count -= 1
        if blk.ref_count == 0:
            blk.token_ids = []
            self._free_cpu.append(bid)

    def _free_seq(self, req: SequenceRequest) -> None:
        for bid in req.gpu_block_table:
            self._free_gpu_block(bid)
        req.gpu_block_table = []
        for bid in req.cpu_block_table:
            self._free_cpu_block(bid)
        req.cpu_block_table = []

    def _evict_radix(self, needed: int) -> int:
        evicted = 0
        while evicted < needed:
            leaves: List[_RadixNode] = []

            def dfs(node: _RadixNode) -> None:
                if node is not self._radix_root and not node.children:
                    if self._gpu_blocks[node.block_id].ref_count == 0:
                        leaves.append(node)
                    return
                for ch in node.children.values():
                    dfs(ch)

            dfs(self._radix_root)
            if not leaves:
                break
            victim = min(leaves, key=lambda n: n.last_access_step)
            blk = self._gpu_blocks[victim.block_id]
            blk.is_cached = False
            blk.token_ids = []
            self._free_gpu.append(victim.block_id)
            assert victim.parent is not None
            del victim.parent.children[victim.key]
            self._num_cached_blocks -= 1
            evicted += 1
        return evicted

    def _ensure_gpu(self, needed: int) -> bool:
        if len(self._free_gpu) >= needed:
            return True
        self._evict_radix(needed - len(self._free_gpu))
        return len(self._free_gpu) >= needed

    def _match_prefix(self, tokens: List[int]) -> Tuple[List[int], int]:
        self._total_queried_tokens += len(tokens)
        if len(tokens) < self.block_size:
            return [], 0
        max_blocks = (len(tokens) - 1) // self.block_size
        curr = self._radix_root
        matched_ids: List[int] = []
        for i in range(max_blocks):
            key = tuple(tokens[i * self.block_size : (i + 1) * self.block_size])
            nxt = curr.children.get(key)
            if nxt is None:
                break
            nxt.last_access_step = self._step_id
            blk = self._gpu_blocks[nxt.block_id]
            blk.ref_count += 1
            blk.last_access_step = self._step_id
            matched_ids.append(nxt.block_id)
            curr = nxt
        matched_tokens = len(matched_ids) * self.block_size
        self._total_hit_tokens += matched_tokens
        return matched_ids, matched_tokens

    def _insert_radix(self, req: SequenceRequest) -> None:
        curr = self._radix_root
        for bid in req.gpu_block_table:
            blk = self._gpu_blocks[bid]
            if len(blk.token_ids) != self.block_size:
                break
            key = tuple(blk.token_ids)
            existing = curr.children.get(key)
            if existing is not None:
                existing.last_access_step = self._step_id
                curr = existing
            else:
                blk.is_cached = True
                blk.last_access_step = self._step_id
                node = _RadixNode(key=key, block_id=bid, parent=curr, step=self._step_id)
                curr.children[key] = node
                curr = node
                self._num_cached_blocks += 1

    def _alloc_decode_slot(
        self, req: SequenceRequest, tok: int, cow_ops: List[CopyOnWriteOp]
    ) -> bool:
        if not req.gpu_block_table or len(self._gpu_blocks[req.gpu_block_table[-1]].token_ids) >= self.block_size:
            bid = self._alloc_gpu()
            if bid < 0:
                return False
            self._gpu_blocks[bid].token_ids.append(tok)
            req.gpu_block_table.append(bid)
            return True

        tail_id = req.gpu_block_table[-1]
        tail = self._gpu_blocks[tail_id]
        if tail.ref_count > 1 or tail.is_cached:
            dst = self._alloc_gpu()
            if dst < 0:
                return False
            self._gpu_blocks[dst].token_ids = list(tail.token_ids) + [tok]
            cow_ops.append(CopyOnWriteOp(tail_id, dst))
            req.gpu_block_table[-1] = dst
            self._free_gpu_block(tail_id)
            return True

        tail.token_ids.append(tok)
        tail.last_access_step = self._step_id
        return True

    def _preempt(
        self,
        victim: SequenceRequest,
        swap_outs: List[SwapMapping],
        force_recompute: bool = False,
    ) -> None:
        if (
            not force_recompute
            and self.config.preemption_policy == PreemptionPolicyType.SWAP
            and len(self._free_cpu) >= len(victim.gpu_block_table)
        ):
            for gid in victim.gpu_block_table:
                cid = self._alloc_cpu()
                self._cpu_blocks[cid].token_ids = list(self._gpu_blocks[gid].token_ids)
                victim.cpu_block_table.append(cid)
                swap_outs.append(SwapMapping(gid, cid))
            for gid in victim.gpu_block_table:
                self._free_gpu_block(gid)
            victim.gpu_block_table = []
            victim.preemption_count += 1
            victim.state = RequestState.SWAPPED
            self._swapped.append(victim)
            return

        self._free_seq(victim)
        victim.computed_tokens = 0
        victim.cached_prefix_tokens = 0
        victim.preemption_count += 1
        victim.state = RequestState.WAITING
        self._waiting.appendleft(victim)

    def add_request(self, request: SequenceRequest) -> None:
        request.state = RequestState.WAITING
        self._active[request.request_id] = request
        self._waiting.append(request)

    def abort_request(self, request_id: int) -> bool:
        req = self._active.pop(request_id, None)
        if req is None:
            return False
        for q in (self._waiting, self._running, self._swapped):
            try:
                q.remove(req)
            except ValueError:
                pass
        self._free_seq(req)
        req.state = RequestState.ABORTED
        self._finished_count += 1
        return True

    def has_unfinished_requests(self) -> bool:
        return bool(self._waiting or self._running or self._swapped)

    def current_step(self) -> int:
        return self._step_id

    def step(self) -> ScheduleOutput:
        self._step_id += 1
        out = ScheduleOutput(step_id=self._step_id)
        budget = self.config.max_num_batched_tokens

        # Phase 1: Decode running
        next_running: deque[SequenceRequest] = deque()
        while self._running:
            req = self._running.popleft()
            tok = req.output_tokens[-1]
            ok = self._alloc_decode_slot(req, tok, out.cow_ops)
            while not ok:
                if self._evict_radix(1) > 0:
                    ok = self._alloc_decode_slot(req, tok, out.cow_ops)
                    continue
                if self._running:
                    victim = self._running.pop()
                    self._preempt(victim, out.blocks_to_swap_out, force_recompute=False)
                elif next_running:
                    victim = next_running.pop()
                    if out.decode_seqs and out.decode_seqs[-1].request_id == victim.request_id:
                        popped = out.decode_seqs.pop()
                        out.total_batched_tokens -= popped.num_tokens_to_compute
                        budget += popped.num_tokens_to_compute
                    self._preempt(victim, out.blocks_to_swap_out, force_recompute=True)
                else:
                    self._free_seq(req)
                    req.state = RequestState.ABORTED
                    self._active.pop(req.request_id, None)
                    self._finished_count += 1
                    break
                out.num_preempted += 1
                self._total_preemptions += 1
                ok = self._alloc_decode_slot(req, tok, out.cow_ops)

            if not ok:
                continue

            out.decode_seqs.append(
                ScheduledSeqInfo(
                    request_id=req.request_id,
                    is_prefill=False,
                    num_computed_tokens=req.computed_tokens,
                    num_tokens_to_compute=1,
                    cached_prefix_tokens=req.cached_prefix_tokens,
                    input_tokens=[tok],
                    block_table=list(req.gpu_block_table),
                )
            )
            out.total_batched_tokens += 1
            budget -= 1
            next_running.append(req)
        self._running = next_running

        # Phase 2: Swap-In
        while (
            out.num_preempted == 0
            and self._swapped
            and len(self._running) < self.config.max_num_seqs
            and budget > 0
        ):
            req = self._swapped[0]
            need = len(req.cpu_block_table)
            if not self._ensure_gpu(need + 1):
                break
            self._swapped.popleft()
            for cid in req.cpu_block_table:
                gid = self._alloc_gpu()
                self._gpu_blocks[gid].token_ids = list(self._cpu_blocks[cid].token_ids)
                req.gpu_block_table.append(gid)
                out.blocks_to_swap_in.append(SwapMapping(cid, gid))
            for cid in req.cpu_block_table:
                self._free_cpu_block(cid)
            req.cpu_block_table = []
            req.state = RequestState.RUNNING_DECODE
            tok = req.output_tokens[-1]
            self._alloc_decode_slot(req, tok, out.cow_ops)
            out.decode_seqs.append(
                ScheduledSeqInfo(
                    request_id=req.request_id,
                    is_prefill=False,
                    num_computed_tokens=req.computed_tokens,
                    num_tokens_to_compute=1,
                    cached_prefix_tokens=req.cached_prefix_tokens,
                    input_tokens=[tok],
                    block_table=list(req.gpu_block_table),
                )
            )
            out.total_batched_tokens += 1
            budget -= 1
            self._running.append(req)

        # Phase 3: Admit waiting
        can_admit = (
            (len(self._running) == 0 and len(self._swapped) == 0)
            if self.config.scheduling_policy == SchedulingPolicyType.STATIC
            else (len(self._swapped) == 0)
        )
        if out.num_preempted == 0 and can_admit:
            while self._waiting and len(self._running) < self.config.max_num_seqs and budget > 0:
                if self.config.scheduling_policy == SchedulingPolicyType.CONTINUOUS_SJF:
                    idx = min(
                        range(len(self._waiting)),
                        key=lambda i: self._waiting[i].total_tokens() + self._waiting[i].max_new_tokens,
                    )
                else:
                    idx = 0
                req = self._waiting[idx]
                all_tokens = req.prompt_tokens + req.output_tokens
                matched_ids: List[int] = []
                matched_toks = 0
                if self.config.enable_prefix_cache:
                    matched_ids, matched_toks = self._match_prefix(all_tokens)

                uncached = len(all_tokens) - matched_toks
                if uncached > budget and out.total_batched_tokens > 0:
                    for bid in matched_ids:
                        self._free_gpu_block(bid)
                    break

                total_blocks = (len(all_tokens) + self.block_size - 1) // self.block_size
                extra = max(0, total_blocks - len(matched_ids))
                if not self._ensure_gpu(extra):
                    for bid in matched_ids:
                        self._free_gpu_block(bid)
                    break

                req.gpu_block_table = list(matched_ids)
                for b_idx in range(len(matched_ids), total_blocks):
                    bid = self._alloc_gpu()
                    start = b_idx * self.block_size
                    end = min(start + self.block_size, len(all_tokens))
                    self._gpu_blocks[bid].token_ids = list(all_tokens[start:end])
                    req.gpu_block_table.append(bid)

                del self._waiting[idx]
                req.cached_prefix_tokens = matched_toks
                req.computed_tokens = matched_toks
                req.state = RequestState.RUNNING_PREFILL

                out.prefill_seqs.append(
                    ScheduledSeqInfo(
                        request_id=req.request_id,
                        is_prefill=True,
                        num_computed_tokens=matched_toks,
                        num_tokens_to_compute=uncached,
                        cached_prefix_tokens=matched_toks,
                        input_tokens=list(all_tokens[matched_toks:]),
                        block_table=list(req.gpu_block_table),
                    )
                )
                out.total_batched_tokens += uncached
                budget -= uncached
                self._running.append(req)

        return out

    def commit_step_outputs(self, generated_tokens: Dict[int, int]) -> StepCommitResult:
        res = StepCommitResult()
        still_running: deque[SequenceRequest] = deque()
        while self._running:
            req = self._running.popleft()
            if req.request_id not in generated_tokens:
                still_running.append(req)
                continue
            nxt = generated_tokens[req.request_id]
            if req.state == RequestState.RUNNING_PREFILL:
                req.computed_tokens = req.total_tokens()
                req.output_tokens.append(nxt)
            else:
                req.computed_tokens += 1
                req.output_tokens.append(nxt)

            if self.config.enable_prefix_cache:
                self._insert_radix(req)

            hit_eos = req.eos_token_id >= 0 and nxt == req.eos_token_id
            hit_max = len(req.output_tokens) >= req.max_new_tokens
            if hit_eos or hit_max:
                res.finished_request_ids.append(req.request_id)
                self._free_seq(req)
                req.state = RequestState.FINISHED
                self._active.pop(req.request_id, None)
                self._finished_count += 1
            else:
                if req.state == RequestState.RUNNING_PREFILL:
                    req.state = RequestState.RUNNING_DECODE
                still_running.append(req)
        self._running = still_running
        return res

    def get_metrics(self) -> SchedulerMetrics:
        active = sum(1 for b in self._gpu_blocks if b.ref_count > 0)
        shared = sum(1 for b in self._gpu_blocks if b.ref_count > 1)
        cached_evict = sum(1 for b in self._gpu_blocks if b.ref_count == 0 and b.is_cached)
        mem = BlockMemoryStats(
            num_gpu_blocks=self.num_gpu_blocks,
            num_cpu_blocks=self.num_cpu_blocks,
            block_size=self.block_size,
            free_gpu_blocks=len(self._free_gpu),
            active_gpu_blocks=active,
            shared_gpu_blocks=shared,
            cached_evictable_blocks=cached_evict,
            free_cpu_blocks=len(self._free_cpu),
            gpu_utilization=active / float(self.num_gpu_blocks),
        )
        hit_rate = (
            self._total_hit_tokens / float(self._total_queried_tokens)
            if self._total_queried_tokens > 0
            else 0.0
        )
        return SchedulerMetrics(
            step_id=self._step_id,
            running_reqs=len(self._running),
            waiting_reqs=len(self._waiting),
            swapped_reqs=len(self._swapped),
            finished_reqs=self._finished_count,
            total_preemptions=self._total_preemptions,
            memory_stats=mem,
            prefix_cache_hit_rate=hit_rate,
            cached_prefix_blocks=self._num_cached_blocks,
        )

    def get_block_states_snapshot(self) -> List[BlockSnapshot]:
        snaps: List[BlockSnapshot] = []
        for b in self._gpu_blocks:
            if b.ref_count > 1:
                vs = BlockVisualState.ALLOCATED_SHARED
            elif b.ref_count == 1:
                vs = BlockVisualState.ALLOCATED_EXCLUSIVE
            elif b.is_cached:
                vs = BlockVisualState.CACHED_EVICTABLE
            else:
                vs = BlockVisualState.FREE
            snaps.append(
                BlockSnapshot(
                    block_id=b.block_id,
                    visual_state=vs,
                    ref_count=b.ref_count,
                    num_tokens=len(b.token_ids),
                )
            )
        return snaps
