// Volta (sm_70) tensor-core kernels. The SIMT conversions and fp16 cuBLASLt path are shared with sm75; attention
// and quantized linears use Volta's fp16 MMA, with fp32 accumulation and the engine's bf16 epilogue rounding.
#pragma once

#include <atomic>
#include <cstddef>
#include <mutex>
#include <vector>

#include "core/cuda_check.h"
#include "core/tensor.h"
#include "kernels/quant/quant.h"

namespace mi::kernels::sm70 {

// Raises a kernel's dynamic shared-memory limit once per device and per kernel: cudaFuncSetAttribute is a driver call
// under a lock, so doing it on every launch is waste. Call it from the host launcher, where `kBytes` is that launch's
// constexpr shared-memory size; the early return covers the sizes the default limit already allows. The mark is the
// kernel pointer, not the instantiation: the epilogue is not in a kernel's signature, so a tile's plain and
// gated-residual kernels are one function-pointer type and one kBytes, and a flag keyed on those two is what left the
// 128x128 tile's residual kernel at 48 KiB, where its 64 KiB launch fails with cudaErrorInvalidValue. Same key as
// src/kernels/gdn/chunk_rule.cu, but lock-free after a kernel's first launch.
template <std::size_t kBytes, class Kernel>
inline void set_max_dynamic_smem(Kernel kernel) {
  if constexpr (kBytes <= 48 * 1024) return;  // the default limit already covers it
  constexpr int kMaxDevices = 64;
  constexpr int kMaxKernels = 8;  // the kernels one instantiation can stand for: a tile's epilogues, say
  struct Raised {
    std::atomic<const void*> kernel[kMaxKernels];  // nullptr until that kernel's limit is raised
  };
  static Raised done[kMaxDevices] = {};  // static storage: zero-initialised, so every slot starts empty
  static std::mutex raise_mutex;
  const void* self = reinterpret_cast<const void*>(kernel);
  const auto raised = [self](const Raised& r) {
    for (const auto& slot : r.kernel) if (slot.load(std::memory_order_acquire) == self) return true;
    return false;
  };
  int device = 0;
  MI_CUDA_CHECK(cudaGetDevice(&device));
  const bool cached = device >= 0 && device < kMaxDevices;
  if (cached && raised(done[device])) return;
  const std::lock_guard<std::mutex> lock(raise_mutex);  // only a kernel's first launch gets here
  if (cached && raised(done[device])) return;
  MI_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kBytes)));
  if (!cached) return;  // no slot to remember it: set it every time
  for (auto& slot : done[device].kernel) {
    const void* empty = nullptr;
    if (slot.compare_exchange_strong(empty, self, std::memory_order_release)) return;
  }
  // The table is full: this kernel is not remembered, so its next launch sets the attribute again.
}

bool available();
// Cached per device; true only on compute capability 7.0/7.2 in a build carrying the Volta kernel family.
bool volta();

// The INT8 mainloop tile this build selects for a shape, as a name: `MI_SM70_INT8_TILE` overrides the rule, so a report
// that names the sm_80 rule's tile (quant::int8_tile_for) names a kernel sm_70 cannot run.
const char* int8_tile_name(std::int64_t m);

void flash_fwd(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out, const Tensor& cu_seqlens_q,
               const Tensor& cu_seqlens_k, int max_seqlen, bool causal, float scale, void* workspace,
               std::size_t workspace_bytes, cudaStream_t stream);

// INT8 inputs are converted exactly to fp16 in shared memory. Partial integer dot products fit fp32 exactly;
// periodically folding them into int32 preserves the native INT8 path's bits for every supported K.
void int8_gemm(const quant::Int8Operands& op, const __nv_bfloat16* bias, __nv_bfloat16* out, std::int64_t ldo,
               cudaStream_t stream);
// `exact` reproduces the reference's rounding of the epilogue (see quant::EpilogueRounding); this backend implements both.
void int8_gemm_gated_residual(const quant::Int8Operands& op, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                              __nv_bfloat16* residual, std::int64_t ldr, cudaStream_t stream,
                              quant::EpilogueRounding rounding);
void int8_gemm_situ_glu(const quant::Int8Operands& op, __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream);

// What ptxas allocated for one kernel, as the driver reports it. A spill is the failure this family cannot afford, a
// spilled tile costing about half its throughput before anything else, and a register count that crosses 128 or 256
// quietly halves the CTAs per SM, so the test that gates the kernels reads these numbers instead of a hand-run
// `cuobjdump -res-usage` and prints them. `shared_bytes` is the dynamic shared memory the launch asks for, which
// cudaFuncAttributes cannot report: it knows only the static part.
struct KernelFacts {
  const char* name = "";
  int threads = 0;
  int registers = 0;
  int spill_bytes = 0;   // local memory per thread, i.e. ptxas's stack frame
  int shared_bytes = 0;  // per launch, dynamic
};

// One entry per built kernel. Empty unless a 7.x device is current (`volta()`): the sm_70 cubins are not loaded
// elsewhere and the query would fail.
std::vector<KernelFacts> int8_kernel_facts();
std::vector<KernelFacts> attention_kernel_facts();

}  // namespace mi::kernels::sm70
