// Pointwise gate actions and Pauli reductions on physical shard indices.
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <stdint.h>

using Complex = cuFloatComplex;

namespace {
constexpr int threads = 256;

int blocks(uint64_t n) {
  const uint64_t needed = (n + threads - 1) / threads;
  return needed > 256 ? 256 : static_cast<int>(needed);
}

__device__ Complex pauli_value(const Complex* source, uint64_t output, uint64_t x, uint64_t z, int phase) {
  const uint64_t input = output ^ x;
  const Complex value = source[input];
  const float sign = (__popcll(input & z) & 1) ? -1.f : 1.f;
  switch (phase & 3) {
    case 1: return make_cuFloatComplex(-sign * value.y, sign * value.x);
    case 2: return make_cuFloatComplex(-sign * value.x, -sign * value.y);
    case 3: return make_cuFloatComplex(sign * value.y, -sign * value.x);
    default: return make_cuFloatComplex(sign * value.x, sign * value.y);
  }
}

__device__ void add_block(float contribution, float* output) {
  __shared__ float partial[threads];
  partial[threadIdx.x] = contribution;
  __syncthreads();
  for (int stride = threads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(output, partial[0]);
}

__global__ void factor_kernel(Complex* state, uint64_t n, uint64_t controls, uint64_t parity,
                              float real, float imag) {
  for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
    if ((i & controls) != controls) continue;
    const float signed_imag = (__popcll(i & parity) & 1) ? -imag : imag;
    const Complex value = state[i];
    state[i] = make_cuFloatComplex(real * value.x - signed_imag * value.y,
                                  real * value.y + signed_imag * value.x);
  }
}

__global__ void permutation_kernel(Complex* state, uint64_t n, uint64_t controls, uint64_t targets,
                                   const int64_t* offsets, const int64_t* columns, const int64_t* starts,
                                   uint64_t cycles, const Complex* diagonal) {
  for (uint64_t base = blockIdx.x * blockDim.x + threadIdx.x; base < n; base += uint64_t(gridDim.x) * blockDim.x) {
    if ((base & (targets | controls)) != controls) continue;
    // A thread owns all amplitudes for this assignment of non-target bits.
    for (uint64_t cycle = 0; cycle < cycles; ++cycle) {
      const auto start = starts[cycle];
      const auto saved = state[base | offsets[start]];
      auto row = start;
      do {
        const auto col = columns[row];
        const auto input = col == start ? saved : state[base | offsets[col]];
        const auto factor = diagonal[row];
        state[base | offsets[row]] = make_cuFloatComplex(factor.x * input.x - factor.y * input.y,
                                                        factor.x * input.y + factor.y * input.x);
        row = col;
      } while (row != start);
    }
  }
}

__global__ void local_swap_kernel(Complex* state, uint64_t n, uint64_t first, uint64_t second) {
  for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
    if ((i & (first | second)) != first) continue;
    const uint64_t partner = i ^ first ^ second;
    const Complex value = state[i];
    state[i] = state[partner];
    state[partner] = value;
  }
}

__global__ void word_kernel(const Complex* state, const Complex* source, Complex* adjoint, uint64_t n,
                            uint64_t x, uint64_t z, int phase, const float* weight, float* expectation) {
  float contribution = 0.f;
  const float coefficient = weight ? *weight : 0.f;
  for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
    const auto transformed = pauli_value(source, i, x, z, phase);
    if (adjoint) {
      adjoint[i].x += coefficient * transformed.x;
      adjoint[i].y += coefficient * transformed.y;
    }
    if (expectation) {
      const auto value = state[i];
      contribution += value.x * transformed.x + value.y * transformed.y;
    }
  }
  if (expectation) add_block(contribution, expectation);
}

__global__ void gradient_kernel(const Complex* state, const Complex* adjoint, uint64_t n, uint64_t x,
                                uint64_t z, int phase, uint64_t controls, float scale, float* gradient) {
  float contribution = 0.f;
  for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
    if ((i & controls) != controls) continue;
    const auto transformed = pauli_value(state, i, x, z, phase);
    const auto value = adjoint[i];
    contribution += value.x * transformed.y - value.y * transformed.x;
  }
  add_block(scale * contribution, gradient);
}
}  // namespace

extern "C" void dq_dist_factor(void* state, uint64_t n, uint64_t controls, uint64_t parity,
                               float real, float imag, cudaStream_t stream) {
  factor_kernel<<<blocks(n), threads, 0, stream>>>(
      static_cast<Complex*>(state), n, controls, parity, real, imag);
}

extern "C" void dq_dist_permutation(void* state, uint64_t n, uint64_t controls, uint64_t targets,
                                    const int64_t* offsets, const int64_t* columns, const int64_t* starts,
                                    uint64_t cycles, const void* diagonal, cudaStream_t stream) {
  permutation_kernel<<<blocks(n), threads, 0, stream>>>(static_cast<Complex*>(state), n, controls, targets,
      offsets, columns, starts, cycles, static_cast<const Complex*>(diagonal));
}

extern "C" void dq_dist_local_swap(void* state, uint64_t n, int a, int b, cudaStream_t stream) {
  local_swap_kernel<<<blocks(n), threads, 0, stream>>>(
      static_cast<Complex*>(state), n, uint64_t{1} << a, uint64_t{1} << b);
}

extern "C" void dq_dist_word(const void* state, const void* source, void* adjoint, uint64_t n, uint64_t x,
                             uint64_t z, int phase, const float* weight, float* expectation, cudaStream_t stream) {
  word_kernel<<<blocks(n), threads, 0, stream>>>(static_cast<const Complex*>(state),
      static_cast<const Complex*>(source), static_cast<Complex*>(adjoint), n, x, z, phase, weight, expectation);
}

extern "C" void dq_dist_gradient(const void* state, const void* adjoint, uint64_t n, uint64_t x, uint64_t z,
                                 int phase, uint64_t controls, float scale, float* gradient, cudaStream_t stream) {
  gradient_kernel<<<blocks(n), threads, 0, stream>>>(static_cast<const Complex*>(state),
      static_cast<const Complex*>(adjoint), n, x, z, phase, controls, scale, gradient);
}
