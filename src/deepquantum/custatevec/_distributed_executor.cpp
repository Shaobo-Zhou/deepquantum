// Single-process ixquantum execution of canonical statevector shards.
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuComplex.h>
#include <cuda_runtime_api.h>
#include <custatevec.h>
#include <pybind11/complex.h>
#include <torch/extension.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

extern "C" void dq_dist_factor(void*, uint64_t, uint64_t, uint64_t, float, float, cudaStream_t);
extern "C" void dq_dist_permutation(void*, uint64_t, uint64_t, uint64_t, const int64_t*, const int64_t*,
                                    const int64_t*, uint64_t, const void*, cudaStream_t);
extern "C" void dq_dist_local_swap(void*, uint64_t, int, int, cudaStream_t);
extern "C" void dq_dist_word(const void*, const void*, void*, uint64_t, uint64_t, uint64_t, int,
                             const float*, float*, cudaStream_t);
extern "C" void dq_dist_gradient(const void*, const void*, uint64_t, uint64_t, uint64_t, int,
                                 uint64_t, float, float*, cudaStream_t);

namespace py = pybind11;
namespace {
using Clock = std::chrono::steady_clock;
using Tensor = torch::Tensor;
using State = std::vector<Tensor>;
using Swap = std::pair<int, int>;
using Step = std::tuple<std::vector<int32_t>, std::vector<int32_t>, std::vector<Swap>, std::vector<Swap>>;

enum class OpCode { Matrix = 0, PauliRotation = 1, Phase = 2, Permutation = 3 };
enum class Derivative { None = 0, Pauli = 1, Phase = 2 };

void check_cuda(cudaError_t status, const char* call) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
}

void check_custatevec(custatevecStatus_t status, const char* call) {
  if (status != CUSTATEVEC_STATUS_SUCCESS)
    throw std::runtime_error(std::string(call) + ": ixquantum status " + std::to_string(status));
}

double milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

uint64_t bit(int index) { return uint64_t{1} << index; }

uint64_t mask(const std::vector<int32_t>& indices) {
  uint64_t result = 0;
  for (const int index : indices) result |= bit(index);
  return result;
}

struct Pauli {
  uint64_t x = 0, z = 0;
  int phase = 0;
};

Pauli pauli_masks(const std::vector<int32_t>& indices, const std::vector<int>& paulis) {
  if (indices.size() != paulis.size()) throw std::invalid_argument("invalid Pauli word");
  Pauli result;
  for (size_t j = 0; j < indices.size(); ++j) {
    const auto p = paulis[j];
    if (p < 1 || p > 3) throw std::invalid_argument("invalid Pauli label");
    if (p == 1 || p == 2) result.x |= bit(indices[j]);
    if (p == 2 || p == 3) result.z |= bit(indices[j]);
    if (p == 2) ++result.phase;
  }
  return result;
}

struct Matrix {
  Tensor forward, inverse;
};

struct StructuredMatrix {
  Tensor offsets, permutations[2], cycle_starts[2], diagonals[2];
  c10::complex<float> scalar[2];
};

struct Gate {
  OpCode code;
  Derivative derivative;
  int parameter;
  double angle, scale, generator;
  uint64_t controls, target_mask;
  std::vector<int32_t> targets, local_controls, control_values;
  std::vector<Swap> before, after;
  std::vector<Matrix> matrices;
  std::vector<StructuredMatrix> structured;
  std::vector<custatevecPauli_t> paulis;
  Pauli pauli;
  bool diagonal = false;
};

struct Resource {
  int device = -1;
  custatevecHandle_t handle = nullptr;
  cudaEvent_t ingress = nullptr, egress = nullptr, compute_ready = nullptr;
  custatevecSamplerDescriptor_t sampler = nullptr;
  Tensor workspace, receive, sampler_workspace;
  size_t work_bytes = 0, sample_bytes = 0;
  uint32_t shots = 0;

  c10::cuda::CUDAStream stream() const { return c10::cuda::getDefaultCUDAStream(device); }
};

class DistributedExecutor {
 public:
  DistributedExecutor(int nqubit, std::vector<int> devices, const std::string& network, bool reference)
      : nqubit_(nqubit), devices_(std::move(devices)), reference_(reference) {
    const auto count = devices_.size();
    if (count < 2 || count > 32 || (count & (count - 1)))
      throw std::invalid_argument("expected 2..32 GPUs in a power-of-two count");
    while (bit(nglobal_) < count) ++nglobal_;
    nlocal_ = nqubit_ - nglobal_;
    if (nlocal_ < 1 || nlocal_ > 30) throw std::invalid_argument("expected 1..30 local qubits");
    if (network != "switch" && network != "fullmesh") throw std::invalid_argument("invalid device topology");
    network_ = network == "switch" ? CUSTATEVEC_DEVICE_NETWORK_TYPE_SWITCH : CUSTATEVEC_DEVICE_NETWORK_TYPE_FULLMESH;
    int visible = 0;
    check_cuda(cudaGetDeviceCount(&visible), "get device count");
    auto sorted = devices_;
    std::sort(sorted.begin(), sorted.end());
    if (sorted.front() < 0 || sorted.back() >= visible ||
        std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
      throw std::invalid_argument("devices must be unique visible CUDA IDs");
    // Validate the complete topology before creating P2P-dependent resources.
    for (const int from : devices_) {
      for (const int to : devices_) {
        if (from == to) continue;
        int supported = 0;
        check_cuda(cudaDeviceCanAccessPeer(&supported, from, to), "query peer access");
        if (!supported)
          throw std::runtime_error("Iluvatar peer access unavailable from "
                                   + std::to_string(from) + " to " + std::to_string(to));
      }
    }
    const c10::cuda::CUDAGuard device_guard(devices_.front());
    handles_.resize(count);
    pointers_.resize(count);
    resources_.resize(count);
    try {
      for (size_t i = 0; i < count; ++i) {
        auto& r = resources_[i];
        r.device = devices_[i];
        check_cuda(cudaSetDevice(r.device), "select device");
        for (const int to : devices_) {
          if (to == r.device) continue;
          const auto status = cudaDeviceEnablePeerAccess(to, 0);
          if (status == cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
          } else {
            check_cuda(status, "enable peer access");
          }
        }
        check_custatevec(custatevecCreate(&r.handle), "create handle");
        handles_[i] = r.handle;
        check_cuda(cudaEventCreateWithFlags(&r.ingress, cudaEventDisableTiming), "create ingress event");
        check_cuda(cudaEventCreateWithFlags(&r.egress, cudaEventDisableTiming), "create egress event");
        check_cuda(cudaEventCreateWithFlags(&r.compute_ready, cudaEventDisableTiming), "create peer event");
      }
    } catch (...) {
      close_noexcept();
      throw;
    }
  }

  ~DistributedExecutor() { close_noexcept(); }

  void compile(const std::vector<int>& codes, const std::vector<Step>& steps, const std::vector<Swap>& restore,
               const py::list& matrices, const std::vector<std::vector<int64_t>>& permutations,
               const std::vector<std::vector<std::complex<float>>>& diagonals, const std::vector<double>& angles,
               const std::vector<std::vector<int>>& paulis, const std::vector<int>& parameters,
               const std::vector<double>& scales, const std::vector<int>& derivatives,
               const std::vector<double>& generators, const std::vector<std::vector<int>>& obs_paulis,
               const std::vector<std::vector<int32_t>>& obs_bits) {
    if (closed_) throw std::runtime_error("distributed executor is closed");
    const c10::cuda::CUDAGuard device_guard(devices_.front());
    synchronize_devices();
    invalidate();
    ++plan_version_;
    compiled_ = false;
    const auto count = codes.size();
    if (steps.size() != count || matrices.size() != count || permutations.size() != count ||
        diagonals.size() != count || angles.size() != count || paulis.size() != count || parameters.size() != count ||
        scales.size() != count || derivatives.size() != count || generators.size() != count ||
        obs_paulis.size() != obs_bits.size())
      throw std::invalid_argument("inconsistent distributed plan");
    gates_.clear();
    observable_groups_.clear();
    adjoint_.clear();
    for (auto& r : resources_) { r.work_bytes = 0; r.workspace = Tensor(); r.receive = Tensor(); }
    parameter_count_ = 0;
    restore_ = restore;
    observable_count_ = obs_paulis.size();
    for (size_t i = 0; i < observable_count_; ++i) {
      const auto word = pauli_masks(obs_bits[i], obs_paulis[i]);
      observable_groups_[word.x >> nlocal_].emplace_back(i, word);
    }
    for (size_t i = 0; i < count; ++i) {
      const auto& [targets, controls, before, after] = steps[i];
      Gate gate{};
      gate.code = static_cast<OpCode>(codes[i]);
      gate.derivative = static_cast<Derivative>(derivatives[i]);
      gate.angle = angles[i];
      gate.scale = scales[i];
      gate.generator = generators[i];
      gate.parameter = parameters[i];
      gate.controls = mask(controls);
      gate.target_mask = mask(targets);
      gate.targets = targets;
      gate.before = before;
      gate.after = after;
      for (const auto control : controls) if (control < nlocal_) gate.local_controls.push_back(control);
      gate.control_values.assign(gate.local_controls.size(), 1);
      parameter_count_ = std::max(parameter_count_, gate.parameter + 1);
      if (gate.code == OpCode::PauliRotation) {
        gate.pauli = pauli_masks(targets, paulis[i]);
        for (const auto p : paulis[i]) gate.paulis.push_back(static_cast<custatevecPauli_t>(p));
      } else if (gate.code == OpCode::Matrix) {
        prepare_matrix(gate, py::cast<Tensor>(matrices[i]));
      } else if (gate.code == OpCode::Permutation) {
        prepare_structured(gate, permutations[i], diagonals[i]);
      } else if (gate.code != OpCode::Phase) {
        throw std::invalid_argument("unsupported distributed opcode");
      }
      gates_.push_back(std::move(gate));
    }
    for (auto& r : resources_) {
      const c10::cuda::CUDAStreamGuard guard(r.stream());
      if (r.work_bytes) r.workspace = torch::empty({int64_t(r.work_bytes)}, options(r, torch::kUInt8));
    }
    forward_calls_ = reverse_calls_ = swaps_ = swap_pairs_ = estimated_bytes_ = peer_bytes_ = 0;
    swap_ms_ = dispatch_ms_ = 0;
    compiled_ = true;
  }

  void execute(const Tensor& parameters) {
    const auto values = host_parameters(parameters);
    run([&] { forward(values); });
  }

  Tensor forward_expectation(const Tensor& parameters) {
    const auto values = host_parameters(parameters);
    auto result = output(observable_count_);
    run([&] {
      forward(values);
      reduce(observe(Tensor()), result);
    });
    return result;
  }

  Tensor expectation() {
    require_state();
    auto result = output(observable_count_);
    run([&] { reduce(observe(Tensor()), result); });
    return result;
  }

  Tensor adjoint_vjp(const Tensor& parameters, const Tensor& weights) {
    const auto values = host_parameters(parameters);
    const auto resolved = resolve_weights(weights);
    auto result = output(parameter_count_);
    run([&] {
      forward(values);
      backward(resolved, result, generation_);
    });
    return result;
  }

  Tensor adjoint_vjp_prepared(const Tensor& parameters, const Tensor& weights, int64_t generation) {
    validate(parameters, parameter_count_, "parameters");
    require_prepared(generation);
    const auto resolved = resolve_weights(weights);
    auto result = output(parameter_count_);
    run([&] { backward(resolved, result, generation); });
    return result;
  }

  py::tuple value_and_grad(const Tensor& parameters, const Tensor& weights, double constant) {
    const auto resolved = resolve_weights(weights);
    auto values = forward_expectation(parameters);
    const auto generation = generation_;
    auto energy = torch::dot(values, resolved) + constant;
    return py::make_tuple(energy, adjoint_vjp_prepared(parameters, resolved, generation));
  }

  void invalidate() {
    ++generation_;
    state_ready_ = false;
  }

  int64_t generation() const { return generation_; }
  int64_t plan_version() const { return plan_version_; }

  State shards() const {
    require_state();
    for (size_t i = 0; i < state_.size(); ++i) {
      c10::cuda::CUDACachingAllocator::recordStream(
          state_[i].storage().data_ptr(), c10::cuda::getCurrentCUDAStream(devices_[i]));
    }
    return state_;
  }

  py::dict stats() const {
    py::dict result;
    result["forward_calls"] = forward_calls_;
    result["reverse_calls"] = reverse_calls_;
    result["swap_calls"] = swaps_;
    result["swap_pairs"] = swap_pairs_;
    result["estimated_swap_bytes"] = estimated_bytes_;
    result["pauli_peer_bytes"] = peer_bytes_;
    result["swap_ms"] = swap_ms_;
    result["host_gate_dispatch_ms"] = dispatch_ms_;
    return result;
  }

  py::dict memory_report() const {
    py::list per_device;
    for (size_t i = 0; i < resources_.size(); ++i) {
      const auto& r = resources_[i];
      py::dict row;
      row["device"] = r.device;
      row["state_bytes"] = i < state_.size() ? state_[i].nbytes() : 0;
      row["adjoint_bytes"] = i < adjoint_.size() ? adjoint_[i].nbytes() : 0;
      row["peer_buffer_bytes"] = r.receive.defined() ? r.receive.nbytes() : 0;
      row["workspace_bytes"] = r.work_bytes;
      row["sampler_workspace_bytes"] = r.sample_bytes;
      per_device.append(row);
    }
    py::dict result;
    result["per_device"] = per_device;
    return result;
  }

  void close() {
    if (closed_) return;
    const c10::cuda::CUDAGuard guard(devices_.front());
    invalidate();
    closed_ = true;
    std::string error;
    for (auto& r : resources_) {
      if (r.device < 0) continue;
      if (cudaSetDevice(r.device) != cudaSuccess) {
        error = "could not select shard device during close";
        continue;
      }
      if (cudaDeviceSynchronize() != cudaSuccess) error = "device synchronization failed during close";
      if (r.sampler && custatevecSamplerDestroy(std::exchange(r.sampler, nullptr)) != CUSTATEVEC_STATUS_SUCCESS)
        error = "sampler destruction failed";
      if (r.handle && custatevecDestroy(std::exchange(r.handle, nullptr)) != CUSTATEVEC_STATUS_SUCCESS)
        error = "handle destruction failed";
      for (auto event : {r.ingress, r.egress, r.compute_ready})
        if (event && cudaEventDestroy(event) != cudaSuccess) error = "event destruction failed";
    }
    gates_.clear();
    state_.clear();
    adjoint_.clear();
    resources_.clear();
    if (!error.empty()) throw std::runtime_error(error);
  }

  Tensor sample(int shots, const std::vector<int32_t>& bits, const Tensor& randoms) {
    require_state();
    if (shots <= 0 || bits.empty() || bits.size() > size_t(nqubit_) ||
        std::any_of(bits.begin(), bits.end(), [&](int b) { return b < 0 || b >= nqubit_; }))
      throw std::invalid_argument("invalid sampling arguments");
    if (!randoms.device().is_cpu() || randoms.scalar_type() != torch::kFloat64 ||
        !randoms.is_contiguous() || randoms.numel() != shots)
      throw std::invalid_argument("randoms must be contiguous CPU float64[shots]");
    const auto* numbers = randoms.data_ptr<double>();
    for (int i = 0; i < shots; ++i)
      if (!(numbers[i] >= 0 && numbers[i] < 1)) throw std::invalid_argument("randoms must be in [0,1)");
    auto result = torch::empty({shots}, torch::TensorOptions().dtype(torch::kInt64));
    run([&] { sample_shards(shots, bits, numbers, result.data_ptr<int64_t>()); });
    return result;
  }

 private:
  torch::TensorOptions options(const Resource& r, torch::ScalarType dtype = torch::kComplexFloat) const {
    return torch::TensorOptions().device(torch::kCUDA, r.device).dtype(dtype);
  }

  uint64_t local_mask() const { return bit(nlocal_) - 1; }
  uint64_t base_index(size_t shard) const { return uint64_t(shard) << nlocal_; }

  void close_noexcept() {
    try { close(); } catch (...) {}
  }

  void ready() const {
    if (!compiled_ || closed_) throw std::runtime_error("distributed executor is not compiled or has closed");
  }

  void require_state() const {
    ready();
    if (!state_ready_) throw std::runtime_error("distributed readout requires a completed forward pass");
  }

  void require_prepared(int64_t generation) const {
    if (!state_ready_ || generation != generation_)
      throw std::runtime_error("prepared adjoint state is stale; execute forward again");
    for (size_t i = 0; i < state_.size(); ++i)
      if (state_[i]._version() != state_versions_[i])
        throw std::runtime_error("prepared adjoint state was modified in place; execute forward again");
  }

  void synchronize_devices() {
    for (const auto& r : resources_) {
      check_cuda(cudaSetDevice(r.device), "select device for synchronization");
      check_cuda(cudaDeviceSynchronize(), "synchronize shard device");
    }
  }

  template <typename Function>
  void run(Function fn) {
    ready();
    const c10::cuda::CUDAGuard device_guard(devices_.front());
    auto handoff = [&](bool entering) {
      for (const auto& r : resources_) {
        const auto caller = c10::cuda::getCurrentCUDAStream(r.device).stream();
        const auto worker = r.stream().stream();
        if (caller == worker) continue;
        check_cuda(cudaSetDevice(r.device), "select device for stream handoff");
        const auto event = entering ? r.ingress : r.egress;
        check_cuda(cudaEventRecord(event, entering ? caller : worker), "record stream handoff");
        check_cuda(cudaStreamWaitEvent(entering ? worker : caller, event, 0), "wait for stream handoff");
      }
    };
    handoff(true);
    try {
      fn();
      handoff(false);
    } catch (...) {
      invalidate();
      try { handoff(false); } catch (...) {}
      throw;
    }
  }

  void mark_compute_ready() {
    for (const auto& r : resources_) {
      check_cuda(cudaSetDevice(r.device), "select device for peer event");
      check_cuda(cudaEventRecord(r.compute_ready, r.stream().stream()), "record peer-ready event");
    }
  }

  void wait_for_peer_reads() {
    mark_compute_ready();
    for (const auto& dest : resources_) {
      check_cuda(cudaSetDevice(dest.device), "select device for peer barrier");
      for (const auto& source : resources_) {
        if (dest.device != source.device)
          check_cuda(cudaStreamWaitEvent(dest.stream().stream(), source.compute_ready, 0), "join peer readers");
      }
    }
  }

  void validate(const Tensor& values, size_t count, const char* name) const {
    ready();
    if (!values.is_cuda() || values.get_device() != devices_.front() || values.scalar_type() != torch::kFloat32 ||
        values.dim() != 1 || !values.is_contiguous() || size_t(values.numel()) != count)
      throw std::invalid_argument(std::string(name) + " must be a contiguous float32 vector on the primary GPU");
  }

  std::vector<float> host_parameters(const Tensor& parameters) const {
    validate(parameters, parameter_count_, "parameters");
    if (!parameter_count_) return {};
    const auto host = parameters.resolve_neg().cpu();
    const auto* data = host.data_ptr<float>();
    return {data, data + parameter_count_};
  }

  Tensor resolve_weights(const Tensor& weights) const {
    validate(weights, observable_count_, "weights");
    if (!observable_count_) throw std::runtime_error("adjoint requires Pauli observables");
    return weights.resolve_neg();
  }

  Tensor output(size_t count) const {
    return torch::empty({int64_t(count)}, options(resources_.front(), torch::kFloat32));
  }

  void prepare_matrix(Gate& gate, const Tensor& host) {
    for (auto& r : resources_) {
      const c10::cuda::CUDAStreamGuard guard(r.stream());
      auto matrix = host.to(torch::Device(torch::kCUDA, r.device));
      // Explicit U^dagger preserves ixquantum's row-major matrix behavior.
      auto inverse = matrix.conj().transpose(0, 1).contiguous();
      size_t bytes = 0;
      check_custatevec(custatevecApplyMatrixGetWorkspaceSize(
          r.handle, CUDA_C_32F, nlocal_, matrix.data_ptr(), CUDA_C_32F, CUSTATEVEC_MATRIX_LAYOUT_ROW,
          0, gate.targets.size(), gate.local_controls.size(), CUSTATEVEC_COMPUTE_32F, &bytes), "matrix workspace");
      r.work_bytes = std::max(r.work_bytes, bytes);
      gate.matrices.push_back({std::move(matrix), std::move(inverse)});
    }
  }

  template <typename Value>
  Tensor upload(std::vector<Value>& values, const Resource& r, torch::ScalarType dtype) {
    auto host = torch::from_blob(values.data(), {int64_t(values.size())}, torch::TensorOptions().dtype(dtype));
    return host.to(options(r, dtype));
  }

  void prepare_structured(Gate& gate, const std::vector<int64_t>& permutation,
                          const std::vector<std::complex<float>>& diagonal) {
    gate.diagonal = true;
    for (size_t row = 0; row < permutation.size(); ++row) gate.diagonal &= permutation[row] == int64_t(row);
    const auto physical_targets = gate.targets;
    if (gate.diagonal)
      gate.targets.erase(std::remove_if(gate.targets.begin(), gate.targets.end(),
                                       [&](int target) { return target >= nlocal_; }), gate.targets.end());
    gate.structured.resize(resources_.size());
    const size_t size = bit(gate.targets.size());
    std::vector<int64_t> offsets(size);
    for (size_t row = 0; row < size; ++row) {
      for (size_t j = 0; j < gate.targets.size(); ++j)
        if (row & bit(j)) offsets[row] |= bit(gate.targets[j]);
    }
    for (size_t shard = 0; shard < resources_.size(); ++shard) {
      const auto& r = resources_[shard];
      const c10::cuda::CUDAStreamGuard guard(r.stream());
      auto& entry = gate.structured[shard];
      std::vector<c10::complex<float>> coefficients[2];
      std::vector<int64_t> columns[2];
      for (int direction = 0; direction < 2; ++direction) {
        coefficients[direction].resize(size);
        columns[direction].resize(size);
      }
      for (size_t row = 0; row < size; ++row) {
        size_t original = row;
        if (gate.diagonal) {
          original = 0;
          int local = 0;
          for (size_t i = 0; i < physical_targets.size(); ++i) {
            const int target = physical_targets[i];
            const uint64_t value = target < nlocal_ ? (row >> local++) : (base_index(shard) >> target);
            original |= (value & 1) << i;
          }
        }
        const auto value = diagonal.at(original);
        const size_t col = gate.diagonal ? row : size_t(permutation.at(row));
        coefficients[0][row] = {value.real(), value.imag()};
        coefficients[1][col] = {value.real(), -value.imag()};
        columns[0][row] = col;
        columns[1][col] = row;
      }
      if (gate.targets.empty()) {
        entry.scalar[0] = coefficients[0].front();
        entry.scalar[1] = coefficients[1].front();
        continue;
      }
      entry.offsets = upload(offsets, r, torch::kInt64);
      for (int direction = 0; direction < 2; ++direction) {
        std::vector<int64_t> starts;
        std::vector<bool> visited(size, false);
        for (size_t start = 0; start < size; ++start) {
          if (visited[start]) continue;
          starts.push_back(start);
          for (size_t row = start; !visited[row]; row = columns[direction][row]) visited[row] = true;
        }
        entry.cycle_starts[direction] = upload(starts, r, torch::kInt64);
        entry.permutations[direction] = upload(columns[direction], r, torch::kInt64);
        entry.diagonals[direction] = upload(coefficients[direction], r, torch::kComplexFloat);
      }
    }
  }

  void forward(const std::vector<float>& values) {
    invalidate();
    last_values_ = values;
    if (state_.empty()) {
      const c10::InferenceMode inference_mode(false);
      State allocated;
      allocated.reserve(resources_.size());
      for (const auto& r : resources_) {
        const c10::cuda::CUDAStreamGuard guard(r.stream());
        allocated.push_back(torch::empty({int64_t(bit(nlocal_))}, options(r)));
      }
      state_ = std::move(allocated);
    }
    for (size_t i = 0; i < state_.size(); ++i) {
      const c10::cuda::CUDAStreamGuard guard(resources_[i].stream());
      state_[i].zero_();
      if (i == 0) state_[i].index({0}).fill_(c10::complex<float>(1, 0));
    }
    for (const auto& gate : gates_) {
      swaps(state_, gate.before, false, true);
      apply_gate(state_, gate, false);
      swaps(state_, gate.after, false, true);
    }
    swaps(state_, restore_, false, false);
    state_versions_.clear();
    for (const auto& shard : state_) state_versions_.push_back(shard._version());
    state_ready_ = true;
    ++forward_calls_;
  }

  void vendor_swap(State& state, const std::vector<int2>& pairs) {
    const auto start = Clock::now();
    // The pinned ixquantum swap may use internal streams. Retain the ordering
    // boundary here while keeping local gates on per-device streams.
    synchronize_devices();
    check_cuda(cudaSetDevice(devices_.front()), "select swap device");
    for (size_t i = 0; i < state.size(); ++i) pointers_[i] = state[i].data_ptr();
    check_custatevec(custatevecMultiDeviceSwapIndexBits(
        handles_.data(), handles_.size(), pointers_.data(), CUDA_C_32F, nglobal_, nlocal_, pairs.data(), pairs.size(),
        nullptr, nullptr, 0, network_), "swap distributed index bits");
    synchronize_devices();
    swap_ms_ += milliseconds(start);
    ++swaps_;
    swap_pairs_ += pairs.size();
    estimated_bytes_ += uint64_t(state.front().nbytes()) * state.size() * pairs.size() / 2;
  }

  void swaps(State& state, const std::vector<Swap>& pairs, bool reverse, bool disjoint) {
    if (pairs.empty()) return;
    if (disjoint) {
      // A localization step contains disjoint global/local pairs.
      std::vector<int2> batch;
      for (const auto& [a, b] : pairs) batch.push_back(int2{a, b});
      vendor_swap(state, batch);
      return;
    }
    for (size_t i = 0; i < pairs.size(); ++i) {
      const auto [a, b] = pairs[reverse ? pairs.size() - i - 1 : i];
      if (a < nlocal_ && b < nlocal_) {
        for (size_t shard = 0; shard < state.size(); ++shard) {
          const auto& r = resources_[shard];
          check_cuda(cudaSetDevice(r.device), "select local transpose device");
          dq_dist_local_swap(state[shard].data_ptr(), bit(nlocal_), a, b, r.stream().stream());
          check_cuda(cudaGetLastError(), "local index transpose");
        }
      } else if (a >= nlocal_ && b >= nlocal_) {
        // Route a global/global transposition through a local bit and restore it.
        vendor_swap(state, {int2{a, 0}});
        vendor_swap(state, {int2{b, 0}});
        vendor_swap(state, {int2{a, 0}});
      } else {
        vendor_swap(state, {int2{std::max(a, b), std::min(a, b)}});
      }
    }
  }

  bool active(const Gate& gate, size_t shard) const {
    const auto required = gate.controls & ~local_mask();
    return (base_index(shard) & required) == required;
  }

  bool active_phase(const Gate& gate, size_t shard) const {
    return (gate.target_mask & (base_index(shard) | local_mask())) == gate.target_mask;
  }

  double angle(const Gate& gate) const {
    if (gate.parameter < 0) return gate.angle;
    const double value = gate.scale * last_values_[gate.parameter];
    return gate.code == OpCode::PauliRotation ? -0.5 * value : value;
  }

  void apply_gate(State& state, const Gate& gate, bool inverse) {
    const auto start = Clock::now();
    const double theta = inverse ? -angle(gate) : angle(gate);
    for (size_t i = 0; i < state.size(); ++i) {
      if (!active(gate, i)) continue;
      auto& r = resources_[i];
      check_cuda(cudaSetDevice(r.device), "select gate device");
      const auto n = bit(nlocal_);
      const auto stream = r.stream().stream();
      const auto local_controls = gate.controls & local_mask();
      auto* const data = state[i].data_ptr();
      auto* const workspace = r.work_bytes ? r.workspace.data_ptr() : nullptr;
      const auto* controls = gate.local_controls.empty() ? nullptr : gate.local_controls.data();
      const auto* values = gate.control_values.empty() ? nullptr : gate.control_values.data();
      if (gate.code == OpCode::Matrix) {
        const auto& matrix = gate.matrices[i];
        check_custatevec(custatevecApplyMatrix(
            r.handle, data, CUDA_C_32F, nlocal_, (inverse ? matrix.inverse : matrix.forward).data_ptr(),
            CUDA_C_32F, CUSTATEVEC_MATRIX_LAYOUT_ROW, 0, gate.targets.data(), gate.targets.size(), controls, values,
            gate.local_controls.size(), CUSTATEVEC_COMPUTE_32F, workspace, r.work_bytes), "apply local matrix");
      } else if (gate.code == OpCode::Permutation) {
        const auto& entry = gate.structured[i];
        if (gate.targets.empty()) {
          const auto scalar = entry.scalar[inverse];
          if (scalar != c10::complex<float>(1, 0))
            dq_dist_factor(data, n, local_controls, 0, scalar.real(), scalar.imag(), stream);
        } else {
          const auto& starts = entry.cycle_starts[inverse];
          dq_dist_permutation(data, n, local_controls, gate.target_mask & local_mask(),
                              entry.offsets.data_ptr<int64_t>(), entry.permutations[inverse].data_ptr<int64_t>(),
                              starts.data_ptr<int64_t>(), starts.numel(), entry.diagonals[inverse].data_ptr(), stream);
        }
      } else if (gate.code == OpCode::Phase) {
        if (active_phase(gate, i))
          dq_dist_factor(data, n, (gate.controls | gate.target_mask) & local_mask(), 0,
                         std::cos(theta), std::sin(theta), stream);
      } else if (gate.pauli.x == 0) {
        const double sign = __builtin_parityll(gate.pauli.z & base_index(i)) ? -1.0 : 1.0;
        dq_dist_factor(data, n, local_controls, gate.pauli.z & local_mask(),
                       std::cos(theta), sign * std::sin(theta), stream);
      } else {
        check_custatevec(custatevecApplyPauliRotation(
            r.handle, data, CUDA_C_32F, nlocal_, theta, gate.paulis.data(), gate.targets.data(), gate.targets.size(),
            controls, values, gate.local_controls.size()), "apply local Pauli rotation");
      }
      check_cuda(cudaGetLastError(), "dispatch local gate");
    }
    if (reference_) synchronize_devices();
    dispatch_ms_ += milliseconds(start);
  }

  void copy_peer(const Resource& destination, void* dst, const Resource& source, const void* src, size_t bytes) {
    const auto stream = destination.stream().stream();
    check_cuda(cudaSetDevice(destination.device), "select receiving device");
    if (source.device == destination.device) {
      check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), "copy local reduction");
      return;
    }
    check_cuda(cudaStreamWaitEvent(stream, source.compute_ready, 0), "wait for peer producer");
    check_cuda(cudaMemcpyPeerAsync(dst, destination.device, src, source.device, bytes, stream), "copy peer data");
  }

  State observe(const Tensor& weights) {
    const bool weighted = weights.defined();
    if (!observable_count_) throw std::runtime_error("distributed readout requires Pauli observables");
    const bool has_remote = observable_groups_.rbegin()->first != 0;
    State contributions, local_weights;
    for (size_t i = 0; i < resources_.size(); ++i) {
      auto& r = resources_[i];
      const c10::cuda::CUDAStreamGuard guard(r.stream());
      if (weighted) {
        if (adjoint_.size() <= i) adjoint_.push_back(torch::empty_like(state_[i]));
        adjoint_[i].zero_();
        local_weights.push_back(i == 0 ? weights : torch::empty_like(weights, options(r, torch::kFloat32)));
      } else {
        contributions.push_back(torch::zeros({int64_t(observable_count_)}, options(r, torch::kFloat32)));
      }
      if (has_remote && !reference_ && !r.receive.defined()) r.receive = torch::empty_like(state_[i]);
    }

    if (has_remote || weighted) mark_compute_ready();
    if (weighted) {
      for (size_t i = 1; i < resources_.size(); ++i)
        copy_peer(resources_[i], local_weights[i].data_ptr(), resources_.front(), weights.data_ptr(), weights.nbytes());
    }
    for (const auto& [flip, terms] : observable_groups_) {
      for (size_t i = 0; i < resources_.size(); ++i) {
        const auto& r = resources_[i];
        const auto partner = i ^ flip;
        const auto stream = r.stream().stream();
        check_cuda(cudaSetDevice(r.device), "select Pauli contraction device");
        const void* source = state_[partner].data_ptr();
        if (flip && reference_) {
          check_cuda(cudaStreamWaitEvent(stream, resources_[partner].compute_ready, 0), "wait for peer state");
        } else if (flip) {
          copy_peer(r, r.receive.data_ptr(), resources_[partner], source, state_[partner].nbytes());
          peer_bytes_ += state_[partner].nbytes();
          source = r.receive.data_ptr();
        }
        for (const auto& [term, word] : terms) {
          const int sign_phase = __builtin_parityll(base_index(partner) & word.z) ? 2 : 0;
          dq_dist_word(state_[i].data_ptr(), source, weighted ? adjoint_[i].data_ptr() : nullptr, bit(nlocal_),
                       word.x & local_mask(), word.z & local_mask(), word.phase + sign_phase,
                       weighted ? local_weights[i].data_ptr<float>() + term : nullptr,
                       weighted ? nullptr : contributions[i].data_ptr<float>() + term, stream);
          check_cuda(cudaGetLastError(), "contract distributed Pauli term");
        }
      }
    }
    // The next gate may overwrite a shard or the primary weights while another
    // device still reads it. Establish those dependencies before returning.
    if (has_remote || weighted) wait_for_peer_reads();
    return contributions;
  }

  void reduce(const State& contributions, Tensor& result) {
    if (!result.numel()) return;
    mark_compute_ready();
    const auto& primary = resources_.front();
    const c10::cuda::CUDAStreamGuard guard(primary.stream());
    auto gathered = torch::empty({int64_t(contributions.size()), result.numel()}, result.options());
    for (size_t i = 0; i < contributions.size(); ++i) {
      copy_peer(primary, gathered.data_ptr<float>() + i * result.numel(), resources_[i],
                contributions[i].data_ptr(), result.nbytes());
      c10::cuda::CUDACachingAllocator::recordStream(contributions[i].storage().data_ptr(), primary.stream());
    }
    result.copy_(gathered.sum(0));
  }

  void gradient(const Gate& gate, State& gradients) {
    if (gate.parameter < 0) return;
    const bool phase_gate = gate.derivative == Derivative::Phase;
    const auto controls = gate.controls | (phase_gate ? gate.target_mask : 0);
    const double coefficient = -2.0 * (phase_gate ? gate.scale : gate.generator);
    for (size_t i = 0; i < state_.size(); ++i) {
      if (!active(gate, i) || (phase_gate && !active_phase(gate, i))) continue;
      const auto& r = resources_[i];
      const int sign_phase = __builtin_parityll(base_index(i) & gate.pauli.z) ? 2 : 0;
      check_cuda(cudaSetDevice(r.device), "select gradient device");
      dq_dist_gradient(state_[i].data_ptr(), adjoint_[i].data_ptr(), bit(nlocal_), gate.pauli.x,
                       gate.pauli.z & local_mask(), gate.pauli.phase + sign_phase, controls & local_mask(),
                       coefficient, gradients[i].data_ptr<float>() + gate.parameter, r.stream().stream());
      check_cuda(cudaGetLastError(), "contract distributed gradient");
    }
  }

  void backward(const Tensor& weights, Tensor& result, int64_t generation) {
    require_prepared(generation);
    invalidate();
    ++reverse_calls_;
    if (!parameter_count_) return;
    observe(weights);
    State gradients;
    for (const auto& r : resources_) {
      const c10::cuda::CUDAStreamGuard guard(r.stream());
      gradients.push_back(torch::zeros({parameter_count_}, options(r, torch::kFloat32)));
    }
    swaps(state_, restore_, true, false);
    swaps(adjoint_, restore_, true, false);
    for (auto it = gates_.rbegin(); it != gates_.rend(); ++it) {
      const auto& gate = *it;
      swaps(state_, gate.after, true, true);
      swaps(adjoint_, gate.after, true, true);
      gradient(gate, gradients);
      apply_gate(state_, gate, true);
      apply_gate(adjoint_, gate, true);
      swaps(state_, gate.before, true, true);
      swaps(adjoint_, gate.before, true, true);
    }
    reduce(gradients, result);
  }

  void ensure_sampler(size_t i, uint32_t shots) {
    auto& r = resources_[i];
    if (r.sampler && r.shots >= shots) return;
    if (r.sampler)
      check_custatevec(custatevecSamplerDestroy(std::exchange(r.sampler, nullptr)), "resize sampler");
    r.shots = 0;
    r.sampler_workspace = Tensor();
    check_custatevec(custatevecSamplerCreate(r.handle, state_[i].data_ptr(), CUDA_C_32F, nlocal_,
                                             &r.sampler, shots, &r.sample_bytes), "create shard sampler");
    try {
      if (r.sample_bytes)
        r.sampler_workspace = torch::empty({int64_t(r.sample_bytes)}, options(r, torch::kUInt8));
    } catch (...) {
      custatevecSamplerDestroy(std::exchange(r.sampler, nullptr));
      throw;
    }
    r.shots = shots;
  }

  void sample_shards(int shots, const std::vector<int32_t>& bits, const double* numbers, int64_t* result) {
    std::vector<double> edges(resources_.size() + 1);
    for (size_t i = 0; i < resources_.size(); ++i) {
      auto& r = resources_[i];
      const c10::cuda::CUDAStreamGuard guard(r.stream());
      ensure_sampler(i, shots);
      check_custatevec(custatevecSamplerPreprocess(
          r.handle, r.sampler, r.sample_bytes ? r.sampler_workspace.data_ptr() : nullptr, r.sample_bytes),
          "preprocess shard sampler");
    }
    for (size_t i = 0; i < resources_.size(); ++i) {
      auto& r = resources_[i];
      const c10::cuda::CUDAStreamGuard guard(r.stream());
      check_cuda(cudaDeviceSynchronize(), "wait for sampler preprocess");
      double norm = 0;
      check_custatevec(custatevecSamplerGetSquaredNorm(r.handle, r.sampler, &norm), "read shard norm");
      if (!std::isfinite(norm) || norm < 0) throw std::runtime_error("invalid shard norm");
      edges[i + 1] = edges[i] + norm;
    }
    if (!(edges.back() > 0)) throw std::runtime_error("cannot sample a zero-norm state");
    std::vector<int> order(shots);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return numbers[a] < numbers[b]; });
    std::vector<double> sorted(shots);
    for (int i = 0; i < shots; ++i) sorted[i] = numbers[order[i]];
    std::vector<custatevecIndex_t> samples(shots);
    std::vector<int32_t> full_bits(nqubit_);
    std::iota(full_bits.begin(), full_bits.end(), 0);
    for (size_t i = 0; i < resources_.size(); ++i) {
      const auto lo = std::lower_bound(sorted.begin(), sorted.end(), edges[i] / edges.back()) - sorted.begin();
      const auto hi = std::lower_bound(sorted.begin(), sorted.end(), edges[i + 1] / edges.back()) - sorted.begin();
      if (lo == hi) continue;
      auto& r = resources_[i];
      const c10::cuda::CUDAStreamGuard guard(r.stream());
      check_custatevec(custatevecSamplerApplySubSVOffset(
          r.handle, r.sampler, i, resources_.size(), edges[i], edges.back()), "set shard sampler offset");
      check_custatevec(custatevecSamplerSample(
          r.handle, r.sampler, samples.data() + lo, full_bits.data(), full_bits.size(), sorted.data() + lo,
          hi - lo, CUSTATEVEC_SAMPLER_OUTPUT_RANDNUM_ORDER), "sample shard");
      check_cuda(cudaDeviceSynchronize(), "wait for shard sampling");
    }
    for (int i = 0; i < shots; ++i) {
      int64_t packed = 0;
      for (size_t j = 0; j < bits.size(); ++j) packed |= ((samples[i] >> bits[j]) & 1) << j;
      result[order[i]] = packed;
    }
  }

  int nqubit_, nglobal_ = 0, nlocal_ = 0, parameter_count_ = 0;
  std::vector<int> devices_;
  bool reference_, closed_ = false, compiled_ = false, state_ready_ = false;
  custatevecDeviceNetworkType_t network_;
  std::vector<Resource> resources_;
  std::vector<custatevecHandle_t> handles_;
  std::vector<void*> pointers_;
  std::vector<Gate> gates_;
  std::vector<Swap> restore_;
  std::map<uint64_t, std::vector<std::pair<size_t, Pauli>>> observable_groups_;
  size_t observable_count_ = 0;
  State state_, adjoint_;
  std::vector<uint32_t> state_versions_;
  std::vector<float> last_values_;
  int64_t generation_ = 0, plan_version_ = 0;
  uint64_t forward_calls_ = 0, reverse_calls_ = 0, swaps_ = 0, swap_pairs_ = 0, estimated_bytes_ = 0, peer_bytes_ = 0;
  double swap_ms_ = 0, dispatch_ms_ = 0;
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  py::class_<DistributedExecutor>(module, "DistributedGPUCircuitExecutor")
      .def(py::init<int, std::vector<int>, const std::string&, bool>())
      .def("compile", &DistributedExecutor::compile)
      .def("execute", &DistributedExecutor::execute)
      .def("forward_expectation", &DistributedExecutor::forward_expectation)
      .def("expectation", &DistributedExecutor::expectation)
      .def("adjoint_vjp", &DistributedExecutor::adjoint_vjp)
      .def("adjoint_vjp_prepared", &DistributedExecutor::adjoint_vjp_prepared)
      .def("value_and_grad", &DistributedExecutor::value_and_grad)
      .def("sample", &DistributedExecutor::sample)
      .def("shards", &DistributedExecutor::shards)
      .def("generation", &DistributedExecutor::generation)
      .def("plan_version", &DistributedExecutor::plan_version)
      .def("invalidate", &DistributedExecutor::invalidate)
      .def("stats", &DistributedExecutor::stats)
      .def("memory_report", &DistributedExecutor::memory_report)
      .def("close", &DistributedExecutor::close);
}
