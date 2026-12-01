"""Time identical forward and VQE cases in separate builds of DeepQuantum."""

import argparse
import hashlib
import importlib
import json
import math
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

FIXTURE = 'distributed-ry-cnot-pauli-v1'
LEGACY_COMMIT = '74fb8a5f381b6e9617632a178c164bdef7bad981'
UPSTREAM_COMMIT = 'e8934eea3d752b895cd5638a230c7cb28bb27fc9'
SDK_SHA256 = '190ee12ae688cd4b33e3f8ebb48c63569b9f60cae58192dd14bf80ab8845394f'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def source_id(paths, base):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(base).as_posix().encode())
        digest.update(b'\0')
        digest.update(sha256(path).encode())
    return digest.hexdigest()


def fixture(dq, torch, n, devices, network, variant, profile, mode):
    local_only = profile == 'local'
    nglobal = len(devices).bit_length() - 1
    start = nglobal if local_only else 0
    circuit = dq.QubitCircuitGPU(n, devices=devices, network_type=network, diff_method=mode, backend='ixquantum')
    if variant == 'reference':
        circuit._distributed_reference = True
    for _ in range(8):
        for wire in range(start, n):
            circuit.ry(wire)
        for wire in range(start, n - 1):
            circuit.cnot(wire, wire + 1)
        circuit.cnot(n - 1, start)
        if not local_only:
            for wire in range(nglobal):
                circuit.ry(wire)
                circuit.cnot(n - 2, wire)
    if mode == 'adjoint':
        for j in range(8):
            local = nglobal + j
            next_local = nglobal + (j + 1) % 8
            global_wire = local if local_only else j % nglobal
            circuit.observable([local, next_local], 'xz')
            circuit.observable(global_wire, 'z')
            circuit.observable(global_wire, 'x')
            circuit.observable([global_wire, next_local], 'yz')
    generator = torch.Generator().manual_seed(617)
    with torch.no_grad():
        for value in circuit.parameters():
            value.copy_(torch.rand(value.shape, generator=generator).mul_(1.4).sub_(0.7))
    return circuit


def check_state(torch, state):
    checks = []
    for shard in state.shards:
        indices = torch.linspace(0, shard.numel() - 1, 128, dtype=torch.float64).long().to(shard.device)
        amplitudes = torch.view_as_real(shard[indices]).cpu().tolist()
        checks.extend([shard.norm().item(), *[x for amplitude in amplitudes for x in amplitude]])
    return checks


def timed(torch, devices, call, circuit, warmup, repeats):
    def sync():
        for device in devices:
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        call()
    sync()
    before = circuit.execution_trace()
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(repeats):
        sync()
        start = perf_counter()
        call()
        sync()
        samples.append(1000 * (perf_counter() - start))
    after = circuit.execution_trace()
    return {
        'samples_ms': samples,
        'p50_ms': statistics.median(samples),
        'p90_ms': sorted(samples)[math.ceil(0.9 * len(samples)) - 1],
        'peak_allocated_bytes': {str(i): torch.cuda.max_memory_allocated(i) for i in devices},
        'peak_reserved_bytes': {str(i): torch.cuda.max_memory_reserved(i) for i in devices},
        'trace': {
            key: value - before[key]
            for key, value in after.items()
            if isinstance(value, (int, float)) and isinstance(before.get(key), (int, float))
        },
    }


def run_case(dq, torch, args, n, devices, profile, metric):
    mode = 'none' if metric == 'forward' else 'adjoint'
    circuit = fixture(dq, torch, n, devices, args.network, args.variant, profile, mode)
    try:
        start = perf_counter()
        circuit.compile()
        for device in devices:
            torch.cuda.synchronize(device)
        compile_ms = 1000 * (perf_counter() - start)
        if metric == 'forward':
            def call():
                with torch.no_grad():
                    return circuit()

            checks = check_state(torch, call())
        else:
            weights = torch.linspace(-0.9, 1.1, 32, device=f'cuda:{devices[0]}')
            parameters = tuple(circuit.parameters())

            def call():
                for parameter in parameters:
                    parameter.grad = None
                energy = circuit.expectation().dot(weights)
                energy.backward()
                return energy

            energy = call().item()
            gradient = torch.cat([p.grad.reshape(-1).cpu() for p in parameters])
            checks = [energy, *gradient.tolist()]

        result = timed(torch, devices, call, circuit, args.warmup, args.repeats)
        result.update(compile_ms=compile_ms, checks=checks)
        return result
    finally:
        circuit.close()
        for device in devices:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()


def measure(args):
    import torch

    source = args.source.resolve()
    source = source / 'src' if (source / 'src' / 'deepquantum').is_dir() else source
    if not (source / 'deepquantum' / '__init__.py').is_file():
        raise ValueError(f'no DeepQuantum source package under {source}')
    sys.path.insert(0, str(source))
    dq = importlib.import_module('deepquantum')
    if Path(dq.__file__).resolve().parent != source / 'deepquantum':
        raise RuntimeError(f'import came from {dq.__file__}, expected {source}')
    devices = tuple(int(raw) for raw in args.devices.split(','))
    if len(devices) not in (2, 4) or len(set(devices)) != len(devices):
        raise ValueError('expected 2 or 4 distinct device IDs')
    if not getattr(torch, 'corex', False) or torch.__version__.split('+')[0] != '2.7.1':
        raise RuntimeError('requires locked CoreX PyTorch 2.7.1')
    sdk_hash = sha256(args.sdk_library.resolve())
    if sdk_hash != SDK_SHA256:
        raise RuntimeError(f'expected the pinned CoreX library hash, found {sdk_hash}')
    if args.variant != 'legacy':
        loader = importlib.import_module('deepquantum.custatevec.loader')
        _, resolved = loader.resolve_sdk('ixquantum')
        if resolved != args.sdk_library.resolve():
            raise RuntimeError(f'set IXQUANTUM_ROOT so the fork resolves {args.sdk_library.resolve()}')
    if not all(0 <= device < torch.cuda.device_count() for device in devices):
        raise ValueError(f'not all requested devices are visible: {devices}')
    git = subprocess.run(['git', '-C', str(source), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False)
    result = {
        'fixture': FIXTURE,
        'variant': args.variant,
        'source': str(source),
        'source_git_head': git.stdout.strip() or None,
        'source_tree_sha256': source_id(
            sorted(p for p in (source / 'deepquantum').rglob('*') if p.suffix in {'.py', '.cpp', '.cu'}), source
        ),
        'upstream_pin': UPSTREAM_COMMIT,
        'legacy_pin': LEGACY_COMMIT,
        'runtime': {
            'sdk_library': str(args.sdk_library.resolve()),
            'sdk_sha256': sdk_hash,
            'torch': torch.__version__,
            'python': platform.python_version(),
            'host': platform.node(),
            'devices': devices,
            'gpu_names': [torch.cuda.get_device_name(i) for i in devices],
            'network': args.network,
        },
        'config': {'warmup': args.warmup, 'repeats': args.repeats},
        'cases': {},
    }
    for n in args.qubits:
        for profile in ('mixed', 'local'):
            for metric in ('forward', 'vqe'):
                key = f'{n}/{profile}/{metric}'
                result['cases'][key] = run_case(dq, torch, args, n, devices, profile, metric)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


def collect(paths, variant):
    runs = {}
    for path in paths:
        run = json.loads(path.read_text())
        if run['fixture'] != FIXTURE or run['variant'] != variant or not run['cases']:
            raise ValueError(f'{path} is not a matching {variant} result')
        devices = tuple(run['runtime']['devices'])
        if devices in runs:
            raise ValueError(f'duplicate {variant} result for {devices}')
        runs[devices] = run
    return runs


def compare(args):
    legacy = collect(args.legacy, 'legacy')
    candidate = collect(args.candidate, 'candidate')
    if legacy.keys() != candidate.keys() or not any(len(devices) == 2 for devices in legacy):
        raise ValueError('provide matched legacy and candidate device sets including a two-GPU run')
    ratios = {'forward': [], 'vqe': []}
    failures = []
    for devices, old in legacy.items():
        new = candidate[devices]
        if (
            old['runtime'] != new['runtime']
            or old['config'] != new['config']
            or old['cases'].keys() != new['cases'].keys()
        ):
            raise ValueError(f'mismatched runtime or benchmark cases for {devices}')
        required = {f'{n}/{profile}/{metric}' for n in (22, 26) for profile in ('mixed', 'local') for metric in ratios}
        if not required.issubset(old['cases']):
            raise ValueError(f'missing required cases for {devices}: {sorted(required - old["cases"].keys())}')
        for key in sorted(required):
            base, current = old['cases'][key], new['cases'][key]
            _, profile, metric = key.split('/')
            atol, rtol = (2e-5, 2e-4) if metric == 'forward' else (1e-4, 5e-4)
            if any(
                not math.isfinite(a) or not math.isfinite(b) or abs(a - b) > atol + rtol * abs(a)
                for a, b in zip(base['checks'], current['checks'], strict=True)
            ):
                failures.append(f'{devices} {key} numerical parity')
            ratio = current['p50_ms'] / base['p50_ms']
            print(f'{devices} {key}: {base["p50_ms"]:.3f} -> {current["p50_ms"]:.3f} ms ({ratio:.3f}x time)')
            if not math.isfinite(ratio) or ratio <= 0 or ratio > 1.05:
                failures.append(f'{devices} {key} regression')
            elif profile == 'mixed':
                ratios[metric].append(ratio)
            delta = current['trace']
            if metric == 'vqe' and delta.get('forward_calls') != len(current['samples_ms']):
                failures.append(f'{devices} {key} repeated forward')
            if profile == 'local' and delta.get('swap_calls') != 0:
                failures.append(f'{devices} {key} local swaps')
    for metric, timings in ratios.items():
        if not timings:
            failures.append(f'{metric} missing valid timings')
            continue
        geomean = statistics.geometric_mean(timings)
        print(f'{metric} geometric mean time ratio: {geomean:.3f}')
        if geomean > 0.80:
            failures.append(f'{metric} improved by less than 20%')
    if failures:
        raise SystemExit('\n'.join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    run = subcommands.add_parser('run')
    run.add_argument('--variant', choices=['legacy', 'reference', 'candidate'], required=True)
    run.add_argument('--source', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--sdk-library', type=Path, default=Path('/usr/local/corex-4.4.0/lib64/libcustatevec.so.1.8.0'))
    run.add_argument('--devices', default='0,1')
    run.add_argument('--network', choices=['switch', 'fullmesh'], default='switch')
    run.add_argument('--qubits', type=int, nargs='+', default=[22, 26])
    run.add_argument('--warmup', type=int, default=5)
    run.add_argument('--repeats', type=int, default=30)
    check = subcommands.add_parser('compare')
    check.add_argument('--legacy', type=Path, nargs='+', required=True)
    check.add_argument('--candidate', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    if args.command == 'compare':
        compare(args)
    else:
        if args.warmup < 1 or args.repeats < 1 or min(args.qubits) < 10:
            parser.error('provide positive warmup and repeat counts and at least 10 qubits')
        measure(args)


if __name__ == '__main__':
    main()
