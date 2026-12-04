# Single-GPU simulation

Build a `QubitCircuit`, then call `dq.compile_gpu()` to create a runner for one NVIDIA GPU with cuQuantum or one Iluvatar GPU with ixquantum.
The runner supports statevector simulation, measurement sampling, and adjoint gradients for Pauli expectation values.

## Installation

Run the commands from a DeepQuantum source checkout. Choose the section for your GPU, then run the GHZ example below in that Conda environment.
Both examples use Python 3.10. For CoreX, match the Python version to the PyTorch wheel from Iluvatar (`cp310` for Python 3.10 or `cp311` for Python 3.11).

### NVIDIA cuQuantum

This example requires a compatible NVIDIA driver, the [CUDA 12.6 Toolkit](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-installation-guide-linux/index.html) with `nvcc`, and a C++17 compiler.

```bash
conda create -n dq-cuquantum python=3.10 pip -y
conda activate dq-cuquantum
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[cuquantum]' 'custatevec-cu12==1.14.0'
export CUDA_HOME=/usr/local/cuda-12.6  # Adjust to your CUDA Toolkit path.
```

### Iluvatar ixquantum

Install the GPU driver and CoreX toolkit from Iluvatar (天数智芯). Obtain the CoreX PyTorch wheel and the ixquantum SDK files from Iluvatar as well.

- `custatevec.h` is the C API header used to compile the DeepQuantum GPU extension.
- `libcustatevec.so.1.8.0` is the ixquantum shared library that DeepQuantum links to and calls at runtime.

Please contact Iluvatar for the ixquantum SDK files using the contact details at the bottom of its [developer downloads page](https://developer.iluvatar.com/downloads).
This backend has been tested on Linux x86_64 with a BI-V150 GPU, CoreX 5.0.0, CoreX PyTorch 2.10.0, and ixquantum 1.8.0.
A C++17 compiler and Python development headers are also required.

Set `IXQUANTUM_ROOT` to the directory containing the ixquantum SDK files.
Replace `/path/to/corex-torch.whl` with the path to the CoreX PyTorch wheel.
The commands assume CoreX is installed at `/usr/local/corex`.

```bash
conda create -n dq-ixquantum python=3.10 pip -y
conda activate dq-ixquantum
export PATH="/usr/local/corex/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:/usr/local/corex/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export IXQUANTUM_ROOT=/path/to/ixquantum
python -m pip install /path/to/corex-torch.whl
python -m pip install -e '.[ixquantum]'
python -c "import torch; assert getattr(torch, 'corex', False) and torch.cuda.is_available()"
```

The extension compiles on first use and is cached for subsequent runs.

## Build and run a circuit

Choose the backend and device when compiling the circuit. The examples use `backend='cuquantum'` for NVIDIA. Set `backend='ixquantum'` for Iluvatar.
This example checks that the three-qubit GHZ state has amplitude $1/\sqrt{2}$ on each of `000` and `111` and zero on every other bit string.

```python
import deepquantum as dq
import torch

circuit = dq.QubitCircuit(3)
circuit.h(0)
circuit.cnot(0, 1)
circuit.cnot(1, 2)

runner = dq.compile_gpu(circuit, backend='cuquantum', device='cuda:0')
state = runner()
expected = torch.zeros((8, 1), device=state.device, dtype=torch.complex64)
expected[[0, 7], 0] = 2**(-0.5)
torch.testing.assert_close(state, expected)
runner.close()
```

The state is a `complex64` tensor, with qubit 0 as the most significant bit, matching `QubitCircuit`.
Treat the returned state as read-only. The runner reuses its storage, so use `state.clone()` to keep or modify a copy.
`runner.close()` releases the runner's GPU resources. Call `dq.compile_gpu(circuit, ...)` to create another runner when needed.

## Train a circuit

Use `encode=True` for angles supplied by the input data. A rotation added without an angle or `encode=True` has a trainable parameter owned by the circuit.

```python
import torch
import deepquantum as dq

circuit = dq.QubitCircuit(1)
circuit.ry(0, encode=True)
circuit.ry(0)
circuit.observable(0, 'z')

runner = dq.compile_gpu(circuit, backend='cuquantum', device='cuda:0')
optimizer = torch.optim.Adam(circuit.parameters(), lr=0.05)
samples = torch.tensor([[0.2], [0.7], [-0.3]])
for x in samples:
    optimizer.zero_grad()
    runner(data=x)
    loss = runner.expectation().sum()
    loss.backward()
    optimizer.step()

runner.close()
```

Each forward reads the current input and circuit weights. `runner.expectation()` reads the resulting state. Its backward pass computes first-order gradients for the trainable weights and for input data with `requires_grad=True`. Combine the Pauli components into one loss and finish its backward pass before the next forward.

Pass a vector for a single sample or a matrix of shape `(batch, features)` for a batch. A batch returns states of shape `(batch, 2**nqubit, 1)` and expectations of shape `(batch, number_of_observables)`. The runner evolves each sample in turn. Omitting `data` reuses the last sample, or the encoder values captured at compilation on the first call. Set `reupload=True` on the source circuit to reuse features when it has more encoder angles than input features.

## Supported operations

The runner supports pure-state unitary circuits with a fixed initial state, including controlled gates, encoded rotations and layers, and exact Pauli expectations. After a forward, `runner.measure(shots=100)` samples bit strings from the final state. Pass `with_prob=True` to include their probabilities.

Use the original circuit for construction, composition, `inverse()`, `get_unitary()`, `pattern()`, and checkpoints. Compile again after editing the gates, initial state or observables, replacing a parameter, or changing which parameters are trainable. Updating bound weights or supplying new input data reuses the compiled runner.

Density matrices, MPS, noise, mid-circuit measurement, conditional operations, and gradients through the returned statevector are outside the runner's scope.
