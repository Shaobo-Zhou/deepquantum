"""Canonical layout, sampling and adjoint tests for multi-GPU QubitCircuitGPU."""

import os
from types import SimpleNamespace

import pytest
import torch

import deepquantum as dq
from deepquantum.custatevec.compiler import OP_MATRIX, OP_PAULI_ROTATION, OP_PERMUTATION, OP_PHASE
from deepquantum.custatevec.distributed import distributed_schedule
from deepquantum.custatevec.loader import resolve_sdk


def test_schedule_keeps_mixing_targets_local():
    plan = SimpleNamespace(
        nqubit=5,
        opcodes=[OP_MATRIX, OP_MATRIX, OP_PAULI_ROTATION, OP_PHASE, OP_PERMUTATION, OP_MATRIX],
        targets=[(4,), (4,), (3, 4), (3,), (3, 4), (3, 2)],
        controls=[(3,), (), (0,), (4,), (), (1,)],
        paulis=[(), (), (3, 3), (), (), ()],
        permutations=[(), (), (), (), (0, 1, 2, 3), ()],
    )
    for reference in (False, True):
        steps, restore = distributed_schedule(plan, 3, reference=reference)
        current = list(range(5))
        exchanges = 0
        for i, (targets, controls, before, after) in enumerate(steps):
            for a, b in before:
                current[a], current[b] = current[b], current[a]
            assert tuple(current[t] for t in targets) == plan.targets[i]
            assert tuple(current[c] for c in controls) == plan.controls[i]
            if i in (0, 1, 5):
                assert all(t < 3 for t in targets)
            else:
                assert before == after == []
            for a, b in after:
                current[a], current[b] = current[b], current[a]
            exchanges += len(before) + len(after)
        for a, b in restore:
            current[a], current[b] = current[b], current[a]
        assert current == list(range(5))
        if reference:
            assert steps[1][2]
        else:
            assert not steps[1][2]
            assert exchanges + len(restore) < 8


@pytest.fixture(params=[2, 4])
def gpu_devices(request):
    if not getattr(torch, 'corex', False) or torch.cuda.device_count() < request.param:
        pytest.skip('requires multiple Iluvatar GPUs')
    try:
        resolve_sdk('ixquantum')
    except RuntimeError as exc:
        if os.environ.get('DQ_GPU_BACKEND') == 'ixquantum':
            pytest.fail(str(exc))
        pytest.skip(str(exc))
    devices = tuple(reversed(range(request.param)))
    if not all(torch.cuda.can_device_access_peer(a, b) for a in devices for b in devices if a != b):
        pytest.skip('requires bidirectional P2P access')
    return devices


def add_gates(circuit):
    circuit.h(0)
    circuit.h(1)
    circuit.ry(0)
    circuit.ry(0, controls=1)
    circuit.cnot(0, 4)
    circuit.rzz([0, 1])
    circuit.cp(4, 0)
    circuit.cp(0, 3)
    circuit.ry(1, controls=4)
    circuit.add(circuit.operators[-1].inverse())
    circuit.iswap([0, 4])
    circuit.cz(1, 0)
    circuit.observable([0, 1], 'xy')
    circuit.observable([0, 4], 'yz')
    circuit.observable(3, 'x')
    circuit.observable(1, 'z')


@pytest.mark.parametrize('reference_schedule', [False, True])
def test_distributed_forward_and_adjoint(gpu_devices, reference_schedule):
    actual = dq.QubitCircuitGPU(5, devices=gpu_devices)
    expected = dq.QubitCircuit(5)
    try:
        actual._distributed_reference = reference_schedule
        add_gates(actual)
        add_gates(expected)
        expected.double()
        torch.manual_seed(43)
        with torch.no_grad():
            for param, reference_param in zip(actual.parameters(), expected.parameters(), strict=True):
                param.uniform_(-0.8, 0.8)
                reference_param.copy_(param)
        with torch.no_grad():
            state = actual()
            assert isinstance(state, dq.DistributedGPUState)
            assert state.devices == gpu_devices
            assert tuple(shard.get_device() for shard in state.shards) == gpu_devices
            gathered = torch.cat([shard.cpu() for shard in state.shards]).reshape(-1, 1)
            torch.testing.assert_close(gathered.to(torch.complex128), expected(), atol=2e-5, rtol=2e-4)
            torch.testing.assert_close(
                actual.expectation().cpu().double(), expected.expectation(), atol=2e-5, rtol=2e-4
            )
        weights = torch.tensor([0.3, -0.7, 0.1, 0.4], device=actual.gpu_device)
        old_count = actual.execution_trace()['forward_calls']
        value = actual.expectation().dot(weights)
        value.backward()
        assert actual.execution_trace()['forward_calls'] == old_count + 1
        with pytest.raises(RuntimeError, match='stale'):
            _ = state.shards
        expected()
        ref_value = expected.expectation().dot(weights.cpu().double())
        ref_value.backward()
        torch.testing.assert_close(value.cpu().double(), ref_value, atol=2e-5, rtol=2e-4)
        for lhs, rhs in zip(actual.parameters(), expected.parameters(), strict=True):
            torch.testing.assert_close(lhs.grad.double(), rhs.grad, atol=1e-4, rtol=5e-4)
        fused_value, fused_grad = actual.value_and_grad(None, weights)
        direct_grad = actual.adjoint_vjp(None, weights)
        torch.testing.assert_close(fused_value, value, atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(fused_grad, direct_grad, atol=1e-4, rtol=5e-4)
    finally:
        actual.close()


def test_distributed_sampling_and_state_lifetime(gpu_devices):
    circuit = dq.QubitCircuitGPU(5, devices=gpu_devices)
    try:
        circuit.h(0)
        circuit.cnot(0, 4)
        stream = torch.cuda.Stream(device=circuit.gpu_device)
        with torch.cuda.stream(stream):
            state = circuit()
            snapshot = state.clone()
        stream.synchronize()
        assert set(circuit.measure(shots=128, wires=[4, 0])) == {'00', '11'}
        circuit.x(4)
        with pytest.raises(RuntimeError, match='stale'):
            _ = state.shards
        circuit()
        assert set(circuit.measure(shots=128, wires=[4, 0])) == {'01', '10'}
        assert abs(sum(s.abs().square().sum().item() for s in snapshot.shards) - 1) < 1e-5
    finally:
        circuit.close()


def test_local_gates_have_zero_exchanges(gpu_devices):
    circuit = dq.QubitCircuitGPU(5, devices=gpu_devices)
    try:
        circuit.ry(3)
        circuit.cnot(3, 4)
        circuit.observable(4)
        first = circuit.expectation()
        second = circuit.expectation()
        with pytest.raises(RuntimeError, match='stale'):
            first.sum().backward()
        second.sum().backward()
        assert circuit.execution_trace()['swap_calls'] == 0
    finally:
        circuit.close()
