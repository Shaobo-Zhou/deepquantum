"""Schedule compiled gates and expose canonical shards for the distributed GPU executor."""

from __future__ import annotations

from bisect import bisect_right
from typing import TYPE_CHECKING, Any

from .compiler import OP_PAULI_ROTATION, OP_PERMUTATION, OP_PHASE

if TYPE_CHECKING:
    import torch

    from .compiler import CompiledCircuitPlan

Swap = tuple[int, int]
Step = tuple[list[int], list[int], list[Swap], list[Swap]]


def distributed_schedule(
    plan: CompiledCircuitPlan, nlocal: int, *, reference: bool = False
) -> tuple[list[Step], list[Swap]]:
    """Localize mixing targets and keep the layout until its next required change."""
    positions = list(range(plan.nqubit))
    logical_at = positions.copy()

    def swap(a: int, b: int) -> Swap:
        logical_at[a], logical_at[b] = logical_at[b], logical_at[a]
        positions[logical_at[a]], positions[logical_at[b]] = a, b
        return a, b

    diagonal = [
        code == OP_PHASE
        or (code == OP_PAULI_ROTATION and all(p == 3 for p in plan.paulis[i]))
        or (code == OP_PERMUTATION and all(row == col for row, col in enumerate(plan.permutations[i])))
        for i, code in enumerate(plan.opcodes)
    ]
    uses: list[list[int]] = [[] for _ in positions]
    for i, targets in enumerate(plan.targets):
        if not diagonal[i]:
            for wire in targets:
                uses[wire].append(i)

    def next_use(physical: int, gate: int) -> int:
        indices = uses[logical_at[physical]]
        next_index = bisect_right(indices, gate)
        return indices[next_index] if next_index < len(indices) else len(plan.targets)

    steps = []
    for i, (targets, controls) in enumerate(zip(plan.targets, plan.controls, strict=True)):
        before: list[Swap] = []
        if not diagonal[i]:
            local_targets = {positions[wire] for wire in targets}
            remote = [bit for bit in map(positions.__getitem__, targets) if bit >= nlocal]
            free = sorted(set(range(nlocal)) - local_targets, key=lambda bit: (-next_use(bit, i), bit))
            if len(remote) > len(free):
                raise ValueError(
                    f'distributed gate {i} needs {len(targets)} local target bits, only {nlocal} available'
                )
            before = [
                swap(global_bit, local_bit) for global_bit, local_bit in zip(remote, free[: len(remote)], strict=True)
            ]
        mapped = [positions[wire] for wire in targets], [positions[wire] for wire in controls]
        after = [swap(*pair) for pair in reversed(before)] if reference else []
        steps.append((*mapped, before, after))

    restore = [swap(bit, positions[bit]) for bit in range(plan.nqubit) if positions[bit] != bit]
    return steps, restore


class DistributedGPUState:
    """Borrowed read-only statevector shards in canonical amplitude order.

    Shard ordinal represents the high index bits, with qubit 0 as the MSB.
    Accessing a borrowed state's shards after its executor is invalidated raises
    an error. Call ``clone()`` to keep an independent snapshot on the same GPUs.
    """

    def __init__(
        self,
        executor: Any,
        devices: tuple[int, ...],
        nqubit: int,
        *,
        snapshot: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        self._executor = executor
        self._generation = executor.generation() if executor is not None else None
        self._snapshot = snapshot
        self.devices = devices
        self.nqubit = nqubit
        self.nglobal = len(devices).bit_length() - 1
        self.nlocal = nqubit - self.nglobal

    @property
    def shards(self) -> tuple[torch.Tensor, ...]:
        """Return the read-only shard tensors in the configured device order."""
        if self._snapshot is not None:
            return self._snapshot
        if self._executor.generation() != self._generation:
            raise RuntimeError('distributed state is stale; clone it before another execution')
        return tuple(self._executor.shards())

    def clone(self) -> DistributedGPUState:
        """Keep a snapshot independent of subsequent circuit execution."""
        return DistributedGPUState(
            None, self.devices, self.nqubit, snapshot=tuple(shard.clone() for shard in self.shards)
        )
