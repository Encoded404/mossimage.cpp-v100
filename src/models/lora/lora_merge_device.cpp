#include "models/lora/lora_merge_device.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "core/cuda_check.h"
#include "kernels/lora/lora_merge.h"
#include "kernels/lora/lora_merge_int8.h"

namespace mi::lora {

namespace {

[[noreturn]] void fail(const std::string& msg) { throw LoraError("mi::lora: " + msg); }

constexpr std::size_t kAlign = 256;
constexpr std::int64_t kRowTile = 32;  // rows of the kernel's CTA tile: chunks are multiples of it

std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

// The adapters merge_bf16 adds to `module` (merge_bf16's prepare(): merged ones with a nonzero coefficient), with
// their rank offsets; ok false when one is not low rank or carries a bias delta. A DoRA adapter is one whose magnitude
// scales its rows: its rows need the whole width at once, so the merge runs one row per CTA and its columns per thread
// are bounded (kDoraNormThreads * 64).
struct Plan {
  std::vector<const Adapter*> adapters;
  std::vector<int> bounds{0};
  std::vector<float> coef;      // additive: strength * alpha / rank; DoRA: alpha / rank
  std::vector<float> coef_old;  // the coefficients the current rows were merged with (the delta re-merge)
  std::vector<int> dora;        // 1 for a DoRA adapter
  std::vector<float> strength; // DoRA: the linear move's strength
  std::vector<int> mag_offset;  // DoRA: its magnitude's first element in the scratch's magnitude slab
  std::int64_t rank = 0, k = 0;
  std::int64_t mag_floats = 0;  // rows of every DoRA adapter's magnitude
  bool any_dora = false;
  bool ok = true;
};

Plan plan_of(const LoraStack& stack, std::string_view module, std::span<const float> old_strengths = {}) {
  Plan p;
  for (const Adapter* a : stack.adapters_of(module)) {
    if (a->side_branch) continue;
    const bool dora = a->dora.has_value();
    const float c = dora ? static_cast<float>(a->alpha_scale) : stack.coef(*a);
    if (!std::isfinite(c)) fail("coefficient strength * alpha / rank of '" + a->source + "' is not finite");
    const float c_old = old_strengths.empty()
                            ? c
                            : old_strengths[static_cast<std::size_t>(a->lora)] * static_cast<float>(a->alpha_scale);
    if (dora ? stack.strength(a->lora) == 0.0f : (c == 0.0f && c_old == 0.0f)) continue;  // nothing to add or remove
    if (a->kind != AdapterKind::kLowRank || a->bias_diff) p.ok = false;
    if (dora && !old_strengths.empty()) p.ok = false;  // the integer re-merge does not take DoRA
    p.adapters.push_back(a);
    p.coef.push_back(c);
    p.coef_old.push_back(c_old);
    p.dora.push_back(dora ? 1 : 0);
    p.strength.push_back(dora ? stack.strength(a->lora) : 1.0f);
    p.mag_offset.push_back(static_cast<int>(p.mag_floats));
    if (dora) {
      p.mag_floats += a->n;
      p.any_dora = true;
    }
    p.rank += a->rank;
    p.bounds.push_back(static_cast<int>(p.rank));
    p.k = a->k;
  }
  // One row per CTA, at most 64 of its columns per thread: a wider row is merged on the host instead.
  if (p.any_dora && p.k > static_cast<std::int64_t>(kDoraNormThreads) * 64) p.ok = false;
  return p;
}

// Scratch layout: [bad flag | bounds, coef, dora, strength, mag_offset | magnitude rows | down [R, k] | up [chunk, R] |
// (host weight) w [chunk, k]].
std::size_t fixed_bytes(const Plan& p) {
  const std::size_t head = p.bounds.size() * sizeof(int) + (p.coef.size() + p.coef_old.size()) * sizeof(float) +
                           p.dora.size() * sizeof(int) +
                           p.strength.size() * sizeof(float) + p.mag_offset.size() * sizeof(int);
  return align_up(sizeof(int)) + align_up(head) + align_up(static_cast<std::size_t>(p.mag_floats) * sizeof(float)) +
         align_up(static_cast<std::size_t>(p.rank * p.k) * sizeof(float));
}
std::size_t chunk_bytes(const Plan& p, std::int64_t rows, bool host_weight) {
  return align_up(static_cast<std::size_t>(rows * p.rank) * sizeof(float)) +
         (host_weight ? align_up(static_cast<std::size_t>(rows * p.k) * sizeof(std::uint16_t)) : 0);
}

// Rows per chunk for `scratch_bytes` of scratch: the most that fit (whole row tiles, or all n rows), counting the
// chunk regions' real alignment padding; 0 when not even one row tile (or all n rows below one tile) fits.
std::int64_t chunk_rows(const Plan& p, std::int64_t n, bool host_weight, std::size_t scratch_bytes) {
  const std::size_t fixed = fixed_bytes(p);
  if (scratch_bytes < fixed) return 0;
  const std::size_t per_row = static_cast<std::size_t>(p.rank) * sizeof(float) + (host_weight ? static_cast<std::size_t>(p.k) * 2 : 0);
  if (per_row == 0) return n;  // nothing to merge
  std::int64_t chunk = std::min(n, static_cast<std::int64_t>((scratch_bytes - fixed) / per_row));
  if (chunk < n) chunk = chunk / kRowTile * kRowTile;
  while (chunk > 0 && fixed + chunk_bytes(p, chunk, host_weight) > scratch_bytes) {
    chunk = chunk % kRowTile == 0 ? chunk - kRowTile : chunk / kRowTile * kRowTile;
  }
  return chunk;
}

// The INT8 scratch's chunk regions: [up [rows, R] | (host weight) q [rows, k] int8 | scale [rows] float]. `fixed_bytes`
// (the bad flag, bounds/coef and down [R, k]) is the same.
std::size_t chunk_bytes_int8(const Plan& p, std::int64_t rows, bool host_weight) {
  return align_up(static_cast<std::size_t>(rows * p.rank) * sizeof(float)) +
         (host_weight ? align_up(static_cast<std::size_t>(rows * p.k)) +
                            align_up(static_cast<std::size_t>(rows) * sizeof(float))
                      : 0);
}

std::int64_t chunk_rows_int8(const Plan& p, std::int64_t n, bool host_weight, std::size_t scratch_bytes) {
  const std::size_t fixed = fixed_bytes(p);
  if (scratch_bytes < fixed) return 0;
  const std::size_t per_row = static_cast<std::size_t>(p.rank) * sizeof(float) +
                              (host_weight ? static_cast<std::size_t>(p.k) + sizeof(float) : 0);
  if (per_row == 0) return n;
  std::int64_t chunk = std::min(n, static_cast<std::int64_t>((scratch_bytes - fixed) / per_row));
  if (chunk < n) chunk = chunk / kRowTile * kRowTile;
  while (chunk > 0 && fixed + chunk_bytes_int8(p, chunk, host_weight) > scratch_bytes) {
    chunk = chunk % kRowTile == 0 ? chunk - kRowTile : chunk / kRowTile * kRowTile;
  }
  return chunk;
}

std::int64_t rows_of(const LoraStack& stack, std::string_view module) {
  const TargetModule* t = stack.model().find(module);
  if (t == nullptr) fail("no module '" + std::string(module) + "' in the model");
  return t->n;
}

// The parameter region of a scratch buffer (its first fixed_bytes(p) bytes), shared by the bf16 and the INT8 merge:
// [bad | bounds [adapters + 1] | coef | dora | strength | mag_offset | magnitude rows | down [R, k]].
struct Params {
  int* bounds = nullptr;
  float* coef = nullptr;
  float* coef_old = nullptr;
  int* dora = nullptr;
  float* strength = nullptr;
  int* mag_offset = nullptr;
  float* mag = nullptr;
  float* down = nullptr;
};

Params params_at(std::byte* base, const Plan& p) {
  const std::size_t bounds_bytes = p.bounds.size() * sizeof(int);
  const std::size_t coef_bytes = p.coef.size() * sizeof(float);
  const std::size_t coef_old_bytes = p.coef_old.size() * sizeof(float);
  const std::size_t dora_bytes = p.dora.size() * sizeof(int);
  const std::size_t strength_bytes = p.strength.size() * sizeof(float);
  const std::size_t mag_offset_bytes = p.mag_offset.size() * sizeof(int);
  Params pr;
  auto* const params = base + align_up(sizeof(int));
  pr.bounds = reinterpret_cast<int*>(params);
  pr.coef = reinterpret_cast<float*>(params + bounds_bytes);
  pr.coef_old = reinterpret_cast<float*>(params + bounds_bytes + coef_bytes);
  pr.dora = reinterpret_cast<int*>(params + bounds_bytes + coef_bytes + coef_old_bytes);
  pr.strength = reinterpret_cast<float*>(params + bounds_bytes + coef_bytes + coef_old_bytes + dora_bytes);
  pr.mag_offset =
      reinterpret_cast<int*>(params + bounds_bytes + coef_bytes + coef_old_bytes + dora_bytes + strength_bytes);
  std::byte* const tail =
      base + align_up(sizeof(int)) + align_up(bounds_bytes + coef_bytes + coef_old_bytes + dora_bytes + strength_bytes +
                                               mag_offset_bytes);
  pr.mag = reinterpret_cast<float*>(tail);
  pr.down = reinterpret_cast<float*>(tail + align_up(static_cast<std::size_t>(p.mag_floats) * sizeof(float)));
  return pr;
}

// Uploads the plan's arrays (bounds, coef, dora, strength, mag_offset) and the DoRA adapters' magnitude rows (as the
// target's rows: a fused-qkv adapter's slice is its own). The factors follow (upload_down).
void upload_params(const LoraStack& stack, const Plan& p, const Params& pr, cudaStream_t stream) {
  std::vector<std::byte> head(p.bounds.size() * sizeof(int) + (p.coef.size() + p.coef_old.size()) * sizeof(float) +
                              p.dora.size() * sizeof(int) + p.strength.size() * sizeof(float) +
                              p.mag_offset.size() * sizeof(int));
  std::byte* at = head.data();
  const auto put = [&at](const auto& v) {
    std::memcpy(at, v.data(), v.size() * sizeof(v[0]));
    at += v.size() * sizeof(v[0]);
  };
  put(p.bounds);
  put(p.coef);
  put(p.coef_old);
  put(p.dora);
  put(p.strength);
  put(p.mag_offset);
  MI_CUDA_CHECK(cudaMemcpyAsync(pr.bounds, head.data(), head.size(), cudaMemcpyHostToDevice, stream));
  if (p.any_dora) {
    std::vector<float> m(static_cast<std::size_t>(p.mag_floats));
    for (std::size_t i = 0; i < p.adapters.size(); ++i) {
      if (p.dora[i] == 0) continue;
      const Adapter& a = *p.adapters[i];
      const std::vector<float> f = stack.read(*a.dora, a.row0, a.n);  // [n]
      std::copy(f.begin(), f.end(), m.begin() + p.mag_offset[i]);
    }
    MI_CUDA_CHECK(cudaMemcpyAsync(pr.mag, m.data(), m.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
}

// The adapters' down factors, stacked by their rank offsets.
void upload_down(const LoraStack& stack, const Plan& p, const Params& pr, cudaStream_t stream) {
  std::vector<float> d(static_cast<std::size_t>(p.rank * p.k));
  for (std::size_t i = 0; i < p.adapters.size(); ++i) {
    const std::vector<float> f = stack.read(p.adapters[i]->parts[0]);  // down [rank, k]
    std::copy(f.begin(), f.end(), d.begin() + static_cast<std::ptrdiff_t>(p.bounds[i]) * p.k);
  }
  MI_CUDA_CHECK(cudaMemcpyAsync(pr.down, d.data(), d.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
}

}  // namespace

bool device_mergeable(const LoraStack& stack, std::string_view module) { return plan_of(stack, module).ok; }

std::size_t device_merge_min_scratch(const LoraStack& stack, std::string_view module, bool host_weight) {
  const Plan p = plan_of(stack, module);
  return fixed_bytes(p) + chunk_bytes(p, std::min(kRowTile, rows_of(stack, module)), host_weight);
}

std::int64_t device_merge_chunk_rows(const LoraStack& stack, std::string_view module, bool host_weight,
                                     std::size_t scratch_bytes) {
  return chunk_rows(plan_of(stack, module), rows_of(stack, module), host_weight, scratch_bytes);
}

std::size_t device_merge_full_scratch(const LoraStack& stack, std::string_view module, bool host_weight) {
  const Plan p = plan_of(stack, module);
  return fixed_bytes(p) + chunk_bytes(p, rows_of(stack, module), host_weight);
}

int merge_bf16_device(const LoraStack& stack, std::string_view module, std::uint16_t* w, std::int64_t n, std::int64_t k,
                      bool host_weight, void* scratch, std::size_t scratch_bytes, cudaStream_t stream) {
  const TargetModule* t = stack.model().find(module);
  if (t == nullptr) fail("no module '" + std::string(module) + "' in the model");
  if (t->n != n || t->k != k) {
    fail("module '" + std::string(module) + "' is [" + std::to_string(t->n) + ", " + std::to_string(t->k) + "], got [" +
         std::to_string(n) + ", " + std::to_string(k) + "]");
  }
  const Plan p = plan_of(stack, module);
  if (!p.ok) fail("'" + std::string(module) + "' has adapters the device merge does not take (not low rank, a bias delta, or a DoRA row wider than " + std::to_string(kDoraNormThreads * 64) + " columns)");
  if (p.adapters.empty()) return 0;
  if (w == nullptr || scratch == nullptr || reinterpret_cast<std::uintptr_t>(scratch) % kAlign != 0) {
    fail("merge_bf16_device: null weight or unaligned scratch for '" + std::string(module) + "'");
  }
  const std::size_t fixed = fixed_bytes(p);
  const std::int64_t chunk = chunk_rows(p, n, host_weight, scratch_bytes);
  if (chunk <= 0) {
    fail("merge_bf16_device: " + std::to_string(scratch_bytes) + " bytes of scratch are too few for '" +
         std::string(module) + "' (" + std::to_string(device_merge_min_scratch(stack, module, host_weight)) + " needed)");
  }
  auto* const base = static_cast<std::byte*>(scratch);
  int* const bad = reinterpret_cast<int*>(base);
  const Params pr = params_at(base, p);
  float* const up = reinterpret_cast<float*>(base + fixed);
  auto* const wchunk = reinterpret_cast<std::uint16_t*>(base + fixed + align_up(static_cast<std::size_t>(chunk * p.rank) * sizeof(float)));

  // On an exception once work is queued (a CUDA error, a bad factor read between chunks), wait for that work before
  // the caller frees or reuses the scratch and the weight.
  struct SyncOnThrow {
    cudaStream_t stream;
    int pending = std::uncaught_exceptions();
    ~SyncOnThrow() {
      if (std::uncaught_exceptions() > pending) static_cast<void>(cudaStreamSynchronize(stream));
    }
  } sync_on_throw{stream};
  MI_CUDA_CHECK(cudaMemsetAsync(bad, 0, sizeof(int), stream));
  // Pageable host-to-device copies return once the host buffer has been staged, so the host vectors may be reused.
  upload_params(stack, p, pr, stream);
  upload_down(stack, p, pr, stream);
  std::vector<float> u(static_cast<std::size_t>(chunk * p.rank));
  for (std::int64_t r0 = 0; r0 < n; r0 += chunk) {
    const std::int64_t rows = std::min(chunk, n - r0);
    for (std::size_t i = 0; i < p.adapters.size(); ++i) {
      const Adapter& a = *p.adapters[i];
      const std::vector<float> f = stack.read(a.parts[1], a.row0 + r0, rows);  // up rows [rows, rank]
      for (std::int64_t r = 0; r < rows; ++r) {
        std::copy_n(f.begin() + r * a.rank, a.rank, u.begin() + r * p.rank + p.bounds[i]);
      }
    }
    MI_CUDA_CHECK(cudaMemcpyAsync(up, u.data(), static_cast<std::size_t>(rows * p.rank) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
    std::uint16_t* const target = host_weight ? wchunk : w + r0 * k;
    const std::size_t wbytes = static_cast<std::size_t>(rows * k) * sizeof(std::uint16_t);
    if (host_weight) MI_CUDA_CHECK(cudaMemcpyAsync(wchunk, w + r0 * k, wbytes, cudaMemcpyHostToDevice, stream));
    if (p.any_dora) {
      // One CTA per row, the row's whole width in the CTA: a DoRA adapter's magnitude scales its row, so the plain
      // per-tile kernel cannot apply it. kDoraNormThreads is the host merge's tiling of the row norm.
      kernels::lora::merge_dora_bf16(reinterpret_cast<__nv_bfloat16*>(target), k, static_cast<int>(r0), rows, k, up,
                                     p.rank, pr.down, k, pr.bounds, pr.coef, pr.dora, pr.strength, pr.mag,
                                     pr.mag_offset, static_cast<int>(p.adapters.size()), kDoraNormThreads, bad, stream);
    } else {
      kernels::lora::merge_low_rank_bf16(reinterpret_cast<__nv_bfloat16*>(target), k, rows, k, up, p.rank, pr.down, k,
                                         pr.bounds, pr.coef, static_cast<int>(p.adapters.size()), bad, stream);
    }
    if (host_weight) MI_CUDA_CHECK(cudaMemcpyAsync(w + r0 * k, wchunk, wbytes, cudaMemcpyDeviceToHost, stream));
  }
  int flag = 0;
  MI_CUDA_CHECK(cudaMemcpyAsync(&flag, bad, sizeof(int), cudaMemcpyDeviceToHost, stream));
  MI_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (flag != 0) fail("merged weight of '" + std::string(module) + "' is not finite");
  return static_cast<int>(p.adapters.size());
}

bool device_mergeable_int8(const LoraStack& stack, std::string_view module, int group) {
  if (group != kernels::lora::kMergeConvRotGroup) return false;
  const Plan p = plan_of(stack, module);
  return p.ok && p.k > 0 && p.k <= kernels::lora::kMergeConvRotMaxK;
}

std::size_t device_merge_int8_min_scratch(const LoraStack& stack, std::string_view module, bool host_weight) {
  const Plan p = plan_of(stack, module);
  return fixed_bytes(p) + chunk_bytes_int8(p, std::min(kRowTile, rows_of(stack, module)), host_weight);
}

std::size_t device_merge_int8_full_scratch(const LoraStack& stack, std::string_view module, bool host_weight) {
  const Plan p = plan_of(stack, module);
  return fixed_bytes(p) + chunk_bytes_int8(p, rows_of(stack, module), host_weight);
}

std::size_t device_merge_int8_delta_min_scratch(const LoraStack& stack, std::string_view module, bool host_weight,
                                                std::span<const float> old_strengths) {
  const Plan p = plan_of(stack, module, old_strengths);
  return fixed_bytes(p) + chunk_bytes_int8(p, std::min(kRowTile, rows_of(stack, module)), host_weight);
}

std::size_t device_merge_int8_delta_full_scratch(const LoraStack& stack, std::string_view module, bool host_weight,
                                                 std::span<const float> old_strengths) {
  const Plan p = plan_of(stack, module, old_strengths);
  return fixed_bytes(p) + chunk_bytes_int8(p, rows_of(stack, module), host_weight);
}

std::int64_t device_merge_int8_chunk_rows(const LoraStack& stack, std::string_view module, bool host_weight,
                                          std::size_t scratch_bytes) {
  return chunk_rows_int8(plan_of(stack, module), rows_of(stack, module), host_weight, scratch_bytes);
}

int merge_requantize_int8_device(const LoraStack& stack, std::string_view module, std::int8_t* q, float* scale,
                                 std::int64_t n, std::int64_t k, int group, bool host_weight, void* scratch,
                                 std::size_t scratch_bytes, cudaStream_t stream) {
  const TargetModule* t = stack.model().find(module);
  if (t == nullptr) fail("no module '" + std::string(module) + "' in the model");
  if (t->n != n || t->k != k) {
    fail("module '" + std::string(module) + "' is [" + std::to_string(t->n) + ", " + std::to_string(t->k) + "], got [" +
         std::to_string(n) + ", " + std::to_string(k) + "]");
  }
  if (group != kernels::lora::kMergeConvRotGroup) {
    fail("module '" + std::string(module) + "' has ConvRot group " + std::to_string(group) +
         "; the device merge takes " + std::to_string(kernels::lora::kMergeConvRotGroup));
  }
  const Plan p = plan_of(stack, module);
  if (!p.ok) {
    fail("'" + std::string(module) + "' has adapters the device merge does not take (not low rank, a bias delta, or a DoRA row wider than " + std::to_string(kDoraNormThreads * 64) + " columns)");
  }
  if (p.adapters.empty()) return 0;
  if (p.k > kernels::lora::kMergeConvRotMaxK) {
    fail("module '" + std::string(module) + "' has k=" + std::to_string(p.k) + ", above the device merge's " +
         std::to_string(kernels::lora::kMergeConvRotMaxK));
  }
  if (q == nullptr || scale == nullptr || scratch == nullptr || reinterpret_cast<std::uintptr_t>(scratch) % kAlign != 0) {
    fail("merge_requantize_int8_device: null weight or unaligned scratch for '" + std::string(module) + "'");
  }
  const std::size_t fixed = fixed_bytes(p);
  const std::int64_t chunk = chunk_rows_int8(p, n, host_weight, scratch_bytes);
  if (chunk <= 0) {
    fail("merge_requantize_int8_device: " + std::to_string(scratch_bytes) + " bytes of scratch are too few for '" +
         std::string(module) + "' (" + std::to_string(device_merge_int8_min_scratch(stack, module, host_weight)) +
         " needed)");
  }
  auto* const base = static_cast<std::byte*>(scratch);
  int* const bad = reinterpret_cast<int*>(base);
  const Params pr = params_at(base, p);
  float* const up = reinterpret_cast<float*>(base + fixed);
  const std::size_t up_bytes = align_up(static_cast<std::size_t>(chunk * p.rank) * sizeof(float));
  auto* const dq = host_weight ? reinterpret_cast<std::int8_t*>(base + fixed + up_bytes) : nullptr;
  float* const ds = host_weight
                        ? reinterpret_cast<float*>(base + fixed + up_bytes + align_up(static_cast<std::size_t>(chunk * p.k)))
                        : nullptr;

  // On an exception once work is queued, wait for that work before the caller frees or reuses the scratch and weight.
  struct SyncOnThrow {
    cudaStream_t stream;
    int pending = std::uncaught_exceptions();
    ~SyncOnThrow() {
      if (std::uncaught_exceptions() > pending) static_cast<void>(cudaStreamSynchronize(stream));
    }
  } sync_on_throw{stream};
  MI_CUDA_CHECK(cudaMemsetAsync(bad, 0, sizeof(int), stream));
  // Pageable host-to-device copies return once the host buffer has been staged, so the host vectors may be reused.
  upload_params(stack, p, pr, stream);
  upload_down(stack, p, pr, stream);
  std::vector<float> u(static_cast<std::size_t>(chunk * p.rank));
  const int adapters = static_cast<int>(p.adapters.size());
  for (std::int64_t r0 = 0; r0 < n; r0 += chunk) {
    const std::int64_t rows = std::min(chunk, n - r0);
    for (std::size_t i = 0; i < p.adapters.size(); ++i) {
      const Adapter& a = *p.adapters[i];
      const std::vector<float> f = stack.read(a.parts[1], a.row0 + r0, rows);  // up rows [rows, rank]
      for (std::int64_t r = 0; r < rows; ++r) {
        std::copy_n(f.begin() + r * a.rank, a.rank, u.begin() + r * p.rank + p.bounds[i]);
      }
    }
    MI_CUDA_CHECK(cudaMemcpyAsync(up, u.data(), static_cast<std::size_t>(rows * p.rank) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
    std::int8_t* target_q = q + r0 * k;
    float* target_scale = scale + r0;
    const std::size_t qbytes = static_cast<std::size_t>(rows) * k;
    const std::size_t sbytes = static_cast<std::size_t>(rows) * sizeof(float);
    if (host_weight) {
      MI_CUDA_CHECK(cudaMemcpyAsync(dq, target_q, qbytes, cudaMemcpyHostToDevice, stream));
      MI_CUDA_CHECK(cudaMemcpyAsync(ds, target_scale, sbytes, cudaMemcpyHostToDevice, stream));
      target_q = dq;
      target_scale = ds;
    }
    if (p.any_dora) {
      // The ConvRot kernel holds a row in shared memory in the original basis, so a DoRA adapter's magnitude scales it
      // there (its CTA is kThreads threads, the host merge's kDoraNormThreads).
      kernels::lora::merge_requantize_int8_dora_convrot256(target_q, target_scale, static_cast<int>(r0), rows, k, up,
                                                           p.rank, pr.down, p.k, pr.bounds, pr.coef, pr.dora,
                                                           pr.strength, pr.mag, pr.mag_offset, adapters, bad, stream,
                                                           1.0f / merge_quant_range());
    } else {
      kernels::lora::merge_requantize_int8_convrot256(target_q, target_scale, rows, k, up, p.rank, pr.down, p.k,
                                                      pr.bounds, pr.coef, adapters, bad, stream,
                                                      1.0f / merge_quant_range());
    }
    if (host_weight) {
      MI_CUDA_CHECK(cudaStreamSynchronize(stream));
      MI_CUDA_CHECK(cudaMemcpyAsync(q + r0 * k, dq, qbytes, cudaMemcpyDeviceToHost, stream));
      MI_CUDA_CHECK(cudaMemcpyAsync(scale + r0, ds, sbytes, cudaMemcpyDeviceToHost, stream));
      MI_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
  }
  int flag = 0;
  MI_CUDA_CHECK(cudaMemcpyAsync(&flag, bad, sizeof(int), cudaMemcpyDeviceToHost, stream));
  MI_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (flag != 0) fail("merged weight of '" + std::string(module) + "' is not finite");
  return adapters;
}


// Shared body of the two integer-step device re-merges: same scratch layout and chunking as the requantizing one, but
// the kernel only adds integer steps on the existing scale (no dequantize/quantize rotation, no scale write).
namespace {

int merge_int8_steps_device(const LoraStack& stack, std::string_view module, std::int8_t* q, const float* scale,
                            std::int64_t n, std::int64_t k, int group, bool delta, std::span<const float> old_strengths,
                            bool dither, bool host_weight, void* scratch, std::size_t scratch_bytes,
                            cudaStream_t stream) {
  const TargetModule* t = stack.model().find(module);
  if (t == nullptr) fail("no module '" + std::string(module) + "' in the model");
  if (t->n != n || t->k != k) {
    fail("module '" + std::string(module) + "' is [" + std::to_string(t->n) + ", " + std::to_string(t->k) + "], got [" +
         std::to_string(n) + ", " + std::to_string(k) + "]");
  }
  if (group != kernels::lora::kMergeConvRotGroup) {
    fail("module '" + std::string(module) + "' has ConvRot group " + std::to_string(group) +
         "; the integer device re-merge takes " + std::to_string(kernels::lora::kMergeConvRotGroup));
  }
  const Plan p = plan_of(stack, module, delta ? old_strengths : std::span<const float>{});
  if (!p.ok) fail("'" + std::string(module) + "' has adapters the integer re-merge does not take (DoRA, not low rank, or a bias delta)");
  if (p.adapters.empty()) return 0;
  if (q == nullptr || scale == nullptr || scratch == nullptr || reinterpret_cast<std::uintptr_t>(scratch) % kAlign != 0) {
    fail("integer device re-merge: null weight or unaligned scratch for '" + std::string(module) + "'");
  }
  const std::size_t fixed = fixed_bytes(p);
  const std::int64_t chunk = chunk_rows_int8(p, n, host_weight, scratch_bytes);
  if (chunk <= 0) {
    fail("integer device re-merge: " + std::to_string(scratch_bytes) + " bytes of scratch are too few for '" +
         std::string(module) + "' (" +
         std::to_string(delta ? device_merge_int8_delta_min_scratch(stack, module, host_weight, old_strengths)
                              : device_merge_int8_min_scratch(stack, module, host_weight)) +
         " needed)");
  }
  auto* const base = static_cast<std::byte*>(scratch);
  int* const bad = reinterpret_cast<int*>(base);
  const Params pr = params_at(base, p);
  float* const up = reinterpret_cast<float*>(base + fixed);
  const std::size_t up_bytes = align_up(static_cast<std::size_t>(chunk * p.rank) * sizeof(float));
  auto* const dq = host_weight ? reinterpret_cast<std::int8_t*>(base + fixed + up_bytes) : nullptr;
  float* const ds = host_weight
                        ? reinterpret_cast<float*>(base + fixed + up_bytes + align_up(static_cast<std::size_t>(chunk * k)))
                        : nullptr;
  struct SyncOnThrow {
    cudaStream_t stream;
    int pending = std::uncaught_exceptions();
    ~SyncOnThrow() {
      if (std::uncaught_exceptions() > pending) static_cast<void>(cudaStreamSynchronize(stream));
    }
  } sync_on_throw{stream};
  MI_CUDA_CHECK(cudaMemsetAsync(bad, 0, sizeof(int), stream));
  upload_params(stack, p, pr, stream);
  upload_down(stack, p, pr, stream);
  std::vector<float> u(static_cast<std::size_t>(chunk * p.rank));
  const int adapters = static_cast<int>(p.adapters.size());
  for (std::int64_t r0 = 0; r0 < n; r0 += chunk) {
    const std::int64_t rows = std::min(chunk, n - r0);
    for (std::size_t i = 0; i < p.adapters.size(); ++i) {
      const Adapter& a = *p.adapters[i];
      const std::vector<float> f = stack.read(a.parts[1], a.row0 + r0, rows);
      for (std::int64_t r = 0; r < rows; ++r) {
        std::copy_n(f.begin() + r * a.rank, a.rank, u.begin() + r * p.rank + p.bounds[i]);
      }
    }
    MI_CUDA_CHECK(cudaMemcpyAsync(up, u.data(), static_cast<std::size_t>(rows * p.rank) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
    std::int8_t* target_q = q + r0 * k;
    const float* target_scale = scale + r0;
    const std::size_t qbytes = static_cast<std::size_t>(rows) * k;
    const std::size_t sbytes = static_cast<std::size_t>(rows) * sizeof(float);
    if (host_weight) {
      MI_CUDA_CHECK(cudaMemcpyAsync(dq, target_q, qbytes, cudaMemcpyHostToDevice, stream));
      MI_CUDA_CHECK(cudaMemcpyAsync(ds, target_scale, sbytes, cudaMemcpyHostToDevice, stream));
      target_q = dq;
      target_scale = ds;
    }
    if (delta) {
      kernels::lora::merge_delta_int8_convrot256(target_q, target_scale, static_cast<int>(r0), rows, k, up, p.rank,
                                                 pr.down, p.k, pr.bounds, pr.coef, pr.coef_old, adapters, dither, bad,
                                                 stream);
    } else {
      kernels::lora::merge_total_int8_convrot256(target_q, target_scale, static_cast<int>(r0), rows, k, up, p.rank,
                                                 pr.down, p.k, pr.bounds, pr.coef, adapters, bad, stream);
    }
    if (host_weight) {
      MI_CUDA_CHECK(cudaStreamSynchronize(stream));
      MI_CUDA_CHECK(cudaMemcpyAsync(q + r0 * k, dq, qbytes, cudaMemcpyDeviceToHost, stream));
    }
  }
  int flag = 0;
  MI_CUDA_CHECK(cudaMemcpyAsync(&flag, bad, sizeof(int), cudaMemcpyDeviceToHost, stream));
  MI_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (flag != 0) fail("merged weight of '" + std::string(module) + "' is not finite");
  return adapters;
}

}  // namespace

int merge_int8_total_device(const LoraStack& stack, std::string_view module, std::int8_t* q, const float* scale,
                            std::int64_t n, std::int64_t k, int group, bool host_weight, void* scratch,
                            std::size_t scratch_bytes, cudaStream_t stream) {
  return merge_int8_steps_device(stack, module, q, scale, n, k, group, false, {}, false, host_weight, scratch,
                                 scratch_bytes, stream);
}

int merge_int8_delta_device(const LoraStack& stack, std::string_view module, std::int8_t* q, const float* scale,
                            std::int64_t n, std::int64_t k, int group, std::span<const float> old_strengths,
                            bool dither, bool host_weight, void* scratch, std::size_t scratch_bytes,
                            cudaStream_t stream) {
  if (old_strengths.size() != static_cast<std::size_t>(stack.files())) {
    fail("merge_int8_delta_device: expected " + std::to_string(stack.files()) + " old strengths, got " +
         std::to_string(old_strengths.size()));
  }
  return merge_int8_steps_device(stack, module, q, scale, n, k, group, true, old_strengths, dither, host_weight,
                                 scratch, scratch_bytes, stream);
}

namespace {

// ---- block base (quant::BlockTensor) -----------------------------------------------------------------------------

std::size_t block_scale_row_bytes(const quant::BlockSpec& spec, std::int64_t nb) {
  return spec.scale == quant::BlockScale::kF16 ? static_cast<std::size_t>(nb) * 2 : 2;
}
std::size_t block_frac_row_bytes(const quant::BlockSpec& spec, std::int64_t nb) {
  switch (spec.scale) {
    case quant::BlockScale::kRel8: return static_cast<std::size_t>(nb);
    case quant::BlockScale::kRel4: return static_cast<std::size_t>((nb + 1) / 2);
    case quant::BlockScale::kF16:
    case quant::BlockScale::kRow: return 0;
  }
  return 0;
}
bool block_spec_device_ok(const quant::BlockSpec& spec) {
  return spec.value_bits == 8 && spec.residual_bits == 0 && spec.group == kernels::lora::kMergeConvRotGroup;
}
kernels::lora::BlockStepKind block_step_kind(quant::BlockScale s) {
  switch (s) {
    case quant::BlockScale::kF16: return kernels::lora::BlockStepKind::kF16;
    case quant::BlockScale::kRel8: return kernels::lora::BlockStepKind::kRel8;
    case quant::BlockScale::kRel4: return kernels::lora::BlockStepKind::kRel4;
    case quant::BlockScale::kRow: return kernels::lora::BlockStepKind::kRow;
  }
  return kernels::lora::BlockStepKind::kF16;
}
// quant::merge_block's clip limit for the 8-bit plane (MI_LORA_BLOCK_CLIP, 0 = the spec's grid).
int block_clip_for(const quant::BlockSpec& spec) {
  const int clip = block_merge_clip();
  return clip == 0 ? static_cast<int>(spec.range) : std::min(clip, 127);
}

// The block scratch's chunk regions: [up [rows, R] | (host weight) q [rows, k] int8 | scale bytes | frac bytes].
std::size_t chunk_bytes_block(const Plan& p, const quant::BlockSpec& spec, std::int64_t rows, bool host_weight) {
  std::size_t bytes = align_up(static_cast<std::size_t>(rows * p.rank) * sizeof(float));
  if (host_weight) {
    const std::int64_t nb = p.k / spec.block;
    bytes += align_up(static_cast<std::size_t>(rows * p.k));
    bytes += align_up(static_cast<std::size_t>(rows) * block_scale_row_bytes(spec, nb));
    bytes += align_up(static_cast<std::size_t>(rows) * block_frac_row_bytes(spec, nb));
  }
  return bytes;
}

// Rows per block chunk. A device target is one chunk: the block-major scale arrays cannot be rebased. A host target
// stages its rows, so it chunks by row tiles like the INT8 merges.
std::int64_t chunk_rows_block(const Plan& p, const quant::BlockSpec& spec, std::int64_t n, bool host_weight,
                              std::size_t scratch_bytes) {
  const std::size_t fixed = fixed_bytes(p);
  if (scratch_bytes < fixed) return 0;
  if (!host_weight) return fixed + chunk_bytes_block(p, spec, n, false) <= scratch_bytes ? n : 0;
  const std::int64_t nb = p.k / spec.block;
  const std::size_t per_row = static_cast<std::size_t>(p.rank) * sizeof(float) + static_cast<std::size_t>(p.k) +
                              block_scale_row_bytes(spec, nb) + block_frac_row_bytes(spec, nb);
  if (per_row == 0) return n;
  std::int64_t chunk = std::min(n, static_cast<std::int64_t>((scratch_bytes - fixed) / per_row));
  if (chunk < n) chunk = chunk / kRowTile * kRowTile;
  while (chunk > 0 && fixed + chunk_bytes_block(p, spec, chunk, true) > scratch_bytes) {
    chunk = chunk % kRowTile == 0 ? chunk - kRowTile : chunk / kRowTile * kRowTile;
  }
  return chunk;
}

// The block merge's shared body: total / delta / full, one CTA per row, the block kernels.
int merge_block_device_impl(const LoraStack& stack, std::string_view module, std::int8_t* q, const std::uint16_t* scale,
                            const std::uint8_t* frac, const quant::BlockSpec& spec, bool delta, bool full,
                            std::span<const float> old_strengths, bool dither, bool host_weight, void* scratch,
                            std::size_t scratch_bytes, cudaStream_t stream) {
  const TargetModule* t = stack.model().find(module);
  if (t == nullptr) fail("no module '" + std::string(module) + "' in the model");
  if (t->n <= 0 || t->k <= 0) fail("module '" + std::string(module) + "' has no weight");
  if (!block_spec_device_ok(spec)) {
    fail("module '" + std::string(module) + "' has a block base the device merge does not take (value_bits 8, no residual, ConvRot group " +
         std::to_string(kernels::lora::kMergeConvRotGroup) + " only)");
  }
  if (t->k % spec.block != 0) {
    fail("module '" + std::string(module) + "' has k=" + std::to_string(t->k) + ", not a multiple of block " +
         std::to_string(spec.block));
  }
  const Plan p = plan_of(stack, module, delta ? old_strengths : std::span<const float>{});
  if (!p.ok || p.any_dora) {
    fail("'" + std::string(module) + "' has adapters the block device merge does not take (DoRA, not low rank, or a bias delta)");
  }
  if (p.adapters.empty()) return 0;
  const bool needs_frac = spec.scale == quant::BlockScale::kRel8 || spec.scale == quant::BlockScale::kRel4;
  if (q == nullptr || scale == nullptr || (needs_frac && frac == nullptr) || scratch == nullptr ||
      reinterpret_cast<std::uintptr_t>(scratch) % kAlign != 0) {
    fail("block device merge: null weight/scale/frac or unaligned scratch for '" + std::string(module) + "'");
  }
  if (full && block_merge_refresh() != quant::MergeOptions::Refresh::kKeep) {
    fail("block device merge: refresh refit/headroom needs the host merge for '" + std::string(module) + "'");
  }
  const std::int64_t n = t->n;
  const std::int64_t k = t->k;
  const std::size_t fixed = fixed_bytes(p);
  const std::int64_t chunk = chunk_rows_block(p, spec, n, host_weight, scratch_bytes);
  if (chunk <= 0) {
    fail("block device merge: " + std::to_string(scratch_bytes) + " bytes of scratch are too few for '" +
         std::string(module) + "' (" + std::to_string(device_merge_block_min_scratch(stack, module, spec, host_weight)) +
         " needed)");
  }
  auto* const base = static_cast<std::byte*>(scratch);
  int* const bad = reinterpret_cast<int*>(base);
  const Params pr = params_at(base, p);
  float* const up = reinterpret_cast<float*>(base + fixed);
  const std::size_t up_bytes = align_up(static_cast<std::size_t>(chunk * p.rank) * sizeof(float));
  const std::int64_t nb = k / spec.block;
  const std::size_t scale_row_bytes = block_scale_row_bytes(spec, nb);
  const std::size_t frac_row_bytes = block_frac_row_bytes(spec, nb);
  auto* const dq = host_weight ? reinterpret_cast<std::int8_t*>(base + fixed + up_bytes) : nullptr;
  auto* const ds = host_weight ? reinterpret_cast<std::uint16_t*>(base + fixed + up_bytes +
                                                                  align_up(static_cast<std::size_t>(chunk * p.k)))
                               : nullptr;
  auto* const df = host_weight
                       ? reinterpret_cast<std::uint8_t*>(base + fixed + up_bytes +
                                                         align_up(static_cast<std::size_t>(chunk * p.k)) +
                                                         align_up(static_cast<std::size_t>(chunk) * scale_row_bytes))
                       : nullptr;
  struct SyncOnThrow {
    cudaStream_t stream;
    int pending = std::uncaught_exceptions();
    ~SyncOnThrow() {
      if (std::uncaught_exceptions() > pending) static_cast<void>(cudaStreamSynchronize(stream));
    }
  } sync_on_throw{stream};
  MI_CUDA_CHECK(cudaMemsetAsync(bad, 0, sizeof(int), stream));
  upload_params(stack, p, pr, stream);
  upload_down(stack, p, pr, stream);
  std::vector<float> u(static_cast<std::size_t>(chunk * p.rank));
  std::vector<std::uint16_t> hscale;
  std::vector<std::uint8_t> hfrac;
  const int adapters = static_cast<int>(p.adapters.size());
  const kernels::lora::BlockStepKind step_kind = block_step_kind(spec.scale);
  const int clip = block_clip_for(spec);
  for (std::int64_t r0 = 0; r0 < n; r0 += chunk) {
    const std::int64_t rows = std::min(chunk, n - r0);
    for (std::size_t i = 0; i < p.adapters.size(); ++i) {
      const Adapter& a = *p.adapters[i];
      const std::vector<float> f = stack.read(a.parts[1], a.row0 + r0, rows);
      for (std::int64_t r = 0; r < rows; ++r) {
        std::copy_n(f.begin() + r * a.rank, a.rank, u.begin() + r * p.rank + p.bounds[i]);
      }
    }
    MI_CUDA_CHECK(cudaMemcpyAsync(up, u.data(), static_cast<std::size_t>(rows * p.rank) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
    std::int8_t* target_q = q + r0 * k;
    const std::uint16_t* target_scale = scale;
    const std::uint8_t* target_frac = frac;
    const std::size_t qbytes = static_cast<std::size_t>(rows) * k;
    if (host_weight) {
      MI_CUDA_CHECK(cudaMemcpyAsync(dq, target_q, qbytes, cudaMemcpyHostToDevice, stream));
      // The block-major arrays (f16 scale, rel8 frac) are [nb, n] over the module's rows: stage a [nb, rows] chunk.
      if (spec.scale == quant::BlockScale::kF16) {
        hscale.resize(static_cast<std::size_t>(nb * rows));
        for (std::int64_t b = 0; b < nb; ++b) {
          std::memcpy(hscale.data() + b * rows, scale + b * n + r0, static_cast<std::size_t>(rows) * 2);
        }
      } else {
        hscale.assign(scale + r0, scale + r0 + rows);
      }
      MI_CUDA_CHECK(cudaMemcpyAsync(ds, hscale.data(), hscale.size() * 2, cudaMemcpyHostToDevice, stream));
      if (frac_row_bytes > 0) {
        if (spec.scale == quant::BlockScale::kRel8) {
          hfrac.resize(static_cast<std::size_t>(nb * rows));
          for (std::int64_t b = 0; b < nb; ++b) {
            std::memcpy(hfrac.data() + b * rows, frac + b * n + r0, static_cast<std::size_t>(rows));
          }
        } else {
          const std::size_t stride = static_cast<std::size_t>((nb + 1) / 2);
          hfrac.assign(frac + static_cast<std::size_t>(r0) * stride,
                       frac + (static_cast<std::size_t>(r0) + static_cast<std::size_t>(rows)) * stride);
        }
        MI_CUDA_CHECK(cudaMemcpyAsync(df, hfrac.data(), hfrac.size(), cudaMemcpyHostToDevice, stream));
      }
      target_q = dq;
      target_scale = ds;
      target_frac = df;
    }
    if (delta) {
      kernels::lora::merge_block_delta_convrot256(target_q, target_scale, target_frac, static_cast<int>(r0), rows, k,
                                                  spec.block, step_kind, clip, up, p.rank, pr.down, p.k, pr.bounds,
                                                  pr.coef, pr.coef_old, adapters, dither, bad, stream);
    } else if (full) {
      kernels::lora::merge_block_full_convrot256(target_q, target_scale, target_frac, static_cast<int>(r0), rows, k,
                                                 spec.block, step_kind, clip, up, p.rank, pr.down, p.k, pr.bounds,
                                                 pr.coef, adapters, bad, stream);
    } else {
      kernels::lora::merge_block_total_convrot256(target_q, target_scale, target_frac, static_cast<int>(r0), rows, k,
                                                  spec.block, step_kind, clip, up, p.rank, pr.down, p.k, pr.bounds,
                                                  pr.coef, adapters, dither, bad, stream);
    }
    if (host_weight) {
      MI_CUDA_CHECK(cudaStreamSynchronize(stream));
      MI_CUDA_CHECK(cudaMemcpyAsync(q + r0 * k, dq, qbytes, cudaMemcpyDeviceToHost, stream));
    }
  }
  int flag = 0;
  MI_CUDA_CHECK(cudaMemcpyAsync(&flag, bad, sizeof(int), cudaMemcpyDeviceToHost, stream));
  MI_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (flag != 0) fail("merged weight of '" + std::string(module) + "' is not finite");
  return adapters;
}

}  // namespace

bool device_mergeable_block(const LoraStack& stack, std::string_view module, const quant::BlockSpec& spec) {
  if (!block_spec_device_ok(spec)) return false;
  const Plan p = plan_of(stack, module);
  return p.ok && !p.any_dora && p.k > 0 && p.k % spec.block == 0 &&
         p.k % kernels::lora::kMergeConvRotGroup == 0;
}

std::size_t device_merge_block_min_scratch(const LoraStack& stack, std::string_view module, const quant::BlockSpec& spec,
                                           bool host_weight) {
  const Plan p = plan_of(stack, module);
  const std::int64_t n = rows_of(stack, module);
  const std::int64_t rows = host_weight ? std::min(kRowTile, n) : n;
  return fixed_bytes(p) + chunk_bytes_block(p, spec, rows, host_weight);
}

std::size_t device_merge_block_full_scratch(const LoraStack& stack, std::string_view module, const quant::BlockSpec& spec,
                                            bool host_weight) {
  const Plan p = plan_of(stack, module);
  return fixed_bytes(p) + chunk_bytes_block(p, spec, rows_of(stack, module), host_weight);
}

std::size_t device_merge_block_delta_min_scratch(const LoraStack& stack, std::string_view module,
                                                 const quant::BlockSpec& spec, bool host_weight,
                                                 std::span<const float> old_strengths) {
  const Plan p = plan_of(stack, module, old_strengths);
  const std::int64_t n = rows_of(stack, module);
  const std::int64_t rows = host_weight ? std::min(kRowTile, n) : n;
  return fixed_bytes(p) + chunk_bytes_block(p, spec, rows, host_weight);
}

std::size_t device_merge_block_delta_full_scratch(const LoraStack& stack, std::string_view module,
                                                  const quant::BlockSpec& spec, bool host_weight,
                                                  std::span<const float> old_strengths) {
  const Plan p = plan_of(stack, module, old_strengths);
  return fixed_bytes(p) + chunk_bytes_block(p, spec, rows_of(stack, module), host_weight);
}

std::int64_t device_merge_block_chunk_rows(const LoraStack& stack, std::string_view module,
                                           const quant::BlockSpec& spec, bool host_weight, std::size_t scratch_bytes) {
  return chunk_rows_block(plan_of(stack, module), spec, rows_of(stack, module), host_weight, scratch_bytes);
}

int merge_block_total_device(const LoraStack& stack, std::string_view module, std::int8_t* q, const std::uint16_t* scale,
                             const std::uint8_t* frac, const quant::BlockSpec& spec, bool dither, bool host_weight,
                             void* scratch, std::size_t scratch_bytes, cudaStream_t stream) {
  return merge_block_device_impl(stack, module, q, scale, frac, spec, false, false, {}, dither, host_weight, scratch,
                                 scratch_bytes, stream);
}

int merge_block_delta_device(const LoraStack& stack, std::string_view module, std::int8_t* q, const std::uint16_t* scale,
                             const std::uint8_t* frac, const quant::BlockSpec& spec,
                             std::span<const float> old_strengths, bool dither, bool host_weight, void* scratch,
                             std::size_t scratch_bytes, cudaStream_t stream) {
  if (old_strengths.size() != static_cast<std::size_t>(stack.files())) {
    fail("merge_block_delta_device: expected " + std::to_string(stack.files()) + " old strengths, got " +
         std::to_string(old_strengths.size()));
  }
  return merge_block_device_impl(stack, module, q, scale, frac, spec, true, false, old_strengths, dither, host_weight,
                                 scratch, scratch_bytes, stream);
}

int merge_block_full_device(const LoraStack& stack, std::string_view module, std::int8_t* q, const std::uint16_t* scale,
                            const std::uint8_t* frac, const quant::BlockSpec& spec, bool host_weight, void* scratch,
                            std::size_t scratch_bytes, cudaStream_t stream) {
  return merge_block_device_impl(stack, module, q, scale, frac, spec, false, true, {}, false, host_weight, scratch,
                                 scratch_bytes, stream);
}

}  // namespace mi::lora
