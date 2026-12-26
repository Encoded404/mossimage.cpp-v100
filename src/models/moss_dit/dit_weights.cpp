#include "models/moss_dit/dit_weights.h"

#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <utility>

#include <cuda_fp16.h>

#include "core/cuda_check.h"
#include "kernels/sm75/sm75.h"
#include "models/moss_dit/moss_dit.h"
#include "weights/file_reader.h"
#include "weights/quant/nvfp4_codec.h"

namespace mi::moss_dit {
namespace {

using weights::Component;
using weights::TensorMap;
using weights::WeightGroup;

constexpr std::int64_t kQkvDim = 3 * kDim;
constexpr std::int64_t kUpGateDim = 2 * kFfnDim;
// A wait on the compute stream shorter than this is event overhead, not a stall.
constexpr double kStallMs = 0.05;

const WeightGroup& block_group(const weights::ModelIndex& index, int block) {
  const WeightGroup* g = index.find_group(Component::kTransformer, "block." + std::to_string(block));
  if (g == nullptr) throw std::runtime_error("mi::moss_dit: transformer group 'block." + std::to_string(block) + "' missing from the index");
  return *g;
}

std::string prefix(int block) { return "layers." + std::to_string(block) + "."; }

std::vector<std::string> fused_qkv(int block) {
  const std::string p = prefix(block);
  return {p + "proj.q.weight", p + "proj.k.weight", p + "proj.v.weight"};
}

constexpr const char* kQkvParts[3] = {"proj.q", "proj.k", "proj.v"};

// The spec of block linear `module` in a quantized index: bf16, INT8 ConvRot G = 256, INT4 ConvRot G = 256, NVFP4 or
// the block-scaled INT8 format, the five the block runs.
quant::QuantSpec linear_spec(const quant::QuantIndex& q, const std::string& module) {
  const quant::QuantSpec* s = q.find_spec(module);
  if (s == nullptr) throw std::runtime_error("mi::moss_dit: linear '" + module + "' missing from the DiT file");
  if (*s != quant::QuantSpec::bf16() && *s != quant::QuantSpec::int8_convrot(256) && *s != quant::QuantSpec::int4_convrot(256) &&
      *s != quant::QuantSpec::nvfp4() && s->format != quant::QuantFormat::kInt8Block) {
    throw std::runtime_error("mi::moss_dit: linear '" + module + "' is stored as " + quant::describe(*s) +
                             "; the DiT runs bf16, int8_convrot256, int4_convrot256, nvfp4 and int8_block linears");
  }
  return *s;
}

// An NVFP4 linear's tensor scale (the index holds every NVFP4 linear's).
float tensor_scale(const quant::QuantIndex& q, const std::string& module) {
  const auto it = q.tensor_scales.find(module);
  if (it == q.tensor_scales.end()) throw std::runtime_error("mi::moss_dit: linear '" + module + "' has no NVFP4 tensor scale");
  return it->second;
}

// Views of tensors uploaded back to back: one [rows * parts, cols] (cols 0: [rows * parts]) view of the first.
Tensor concat_rows(const std::vector<Tensor>& parts, DType dt, std::int64_t rows, std::int64_t cols, const std::string& what) {
  for (std::size_t i = 1; i < parts.size(); ++i) {
    if (static_cast<const char*>(parts[i].data) != static_cast<const char*>(parts[i - 1].data) + parts[i - 1].nbytes()) {
      throw std::runtime_error("mi::moss_dit: weights to fuse are not contiguous: " + what);
    }
  }
  const auto n = static_cast<std::int64_t>(parts.size()) * rows;
  return cols > 0 ? Tensor::view(parts[0].data, dt, Device::kCUDA, {n, cols}) : Tensor::view(parts[0].data, dt, Device::kCUDA, {n});
}

void check_residency(const Residency& r) {
  if (r.resident_blocks < 0 || r.resident_blocks > kNumBlocks) {
    throw std::invalid_argument("mi::moss_dit: resident_blocks must be in [0, 42]");
  }
  if (r.streamed() && (r.buffers < 2 || r.reader_threads < 1 || r.ring_slots < 1 || r.chunk_bytes == 0)) {
    throw std::invalid_argument("mi::moss_dit: streaming needs >= 2 buffers and positive reader_threads, ring_slots, chunk_bytes");
  }
  if (r.source == StreamSource::kFile && r.host_blocks.any()) {
    throw std::invalid_argument("mi::moss_dit: a file source cannot have host blocks");
  }
  if (r.source == StreamSource::kMixed) {
    const std::bitset<kNumBlocks> resident = resident_mask(r.resident_blocks);
    if ((r.host_blocks & resident).any()) {
      throw std::invalid_argument("mi::moss_dit: a mixed source's host blocks must be streamed, not resident");
    }
  }
}

std::size_t ring_slot_bytes(const Residency& r) {
  return runtime::align_up(r.chunk_bytes + weights::kDirectAlign, weights::kDirectAlign);
}

bool has_file_blocks(const Residency& r) {
  if (r.source == StreamSource::kFile) return true;
  if (r.source == StreamSource::kMixed) {
    const std::bitset<kNumBlocks> host = resident_mask(r.resident_blocks);
    for (int i = 0; i < kNumBlocks; ++i) {
      if (!host.test(static_cast<std::size_t>(i)) && !r.host_blocks.test(static_cast<std::size_t>(i))) return true;
    }
    return false;
  }
  return false;
}
bool host_block(const Residency& r, int i) {
  return r.source == StreamSource::kHostPinned ||
         (r.source == StreamSource::kMixed && r.host_blocks.test(static_cast<std::size_t>(i)));
}
int reader_count(const Residency& r) { return has_file_blocks(r) ? r.reader_threads : 1; }

// Device block buffers a pass carves: no more than there are streamed blocks.
int buffer_count(const Residency& r) { return r.streamed() ? std::min(r.buffers, kNumBlocks - r.resident_blocks) : 0; }

// Submits the stream's enqueued work before this thread blocks on a host-side wait. WDDM batches submissions in the
// driver: work another thread (or the GPU) is waited for must not sit unsubmitted. cudaErrorNotReady (still running)
// is the expected answer, and real errors surface at the next checked call.
void flush(cudaStream_t s) { static_cast<void>(cudaStreamQuery(s)); }

float elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0;
  MI_CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  return ms;
}

// The kRow linears' stored F16 [n] row steps, widened to F32 once and kept in the persistent arena for the model's life
// (the legacy per-row INT8 GEMM's scale). They are tiny (4 bytes per output row), so they stay resident even when the
// block streams. `module` -> F32 [n] device view.
void build_row_scale_f32(const quant::QuantIndex& q, runtime::DeviceArena& arena,
                         std::map<std::string, Tensor>& out) {
  struct Item {
    const weights::IndexedTensor* t;
    std::string module;
  };
  std::vector<Item> items;
  for (const auto& [module, spec] : q.specs) {
    if (spec.format != quant::QuantFormat::kInt8Block || !spec.block.has_value() ||
        spec.block->scale != quant::BlockScale::kRow) {
      continue;
    }
    const weights::IndexedTensor* found = nullptr;
    for (const weights::WeightGroup& g : q.index.groups) {
      for (const weights::IndexedTensor& t : g.tensors) {
        if (t.name == module + ".weight_scale") found = &t;
      }
    }
    if (found == nullptr) throw std::runtime_error("mi::moss_dit: kRow linear '" + module + "' has no stored row scale");
    items.push_back({found, module});
  }
  if (items.empty()) return;
  // q, k, v of one block must be allocated q then k then v, back to back: a fused qkv's F32 row scale is concatenated
  // by rows, and concat_rows requires the parts contiguous in memory in that order.
  const auto rank_of = [](const std::string& module) {
    for (int i = 0; i < 3; ++i) {
      if (module.ends_with(std::string(".") + kQkvParts[i])) return i;
    }
    return module.ends_with(".proj.o") ? 3 : module.ends_with(".proj.ffn_up_gate") ? 4 : 5;
  };
  const auto block_of = [](const std::string& module) { return module.substr(0, module.find(".proj.")); };
  std::sort(items.begin(), items.end(), [&](const Item& a, const Item& b) {
    const std::string ba = block_of(a.module), bb = block_of(b.module);
    if (ba != bb) return ba < bb;
    if (rank_of(a.module) != rank_of(b.module)) return rank_of(a.module) < rank_of(b.module);
    return a.module < b.module;
  });
  std::size_t total = 0;
  for (const Item& it : items) total += runtime::align_up(static_cast<std::size_t>(4 * it.t->numel()), 16);
  auto* base = static_cast<std::byte*>(arena.alloc_persistent(total));
  std::size_t off = 0;
  std::vector<std::uint16_t> stored;
  std::vector<float> widened;
  for (const Item& it : items) {
    const std::int64_t n = it.t->numel();
    if (it.t->nbytes != static_cast<std::uint64_t>(n) * sizeof(std::uint16_t)) {
      throw std::runtime_error("mi::moss_dit: kRow linear '" + it.module + "' has a malformed row scale");
    }
    stored.resize(static_cast<std::size_t>(n));
    weights::FileReader(q.index.file_path(it.t->file)).read_at(it.t->offset, stored.data(), stored.size() * 2);
    widened.resize(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) widened[static_cast<std::size_t>(i)] = __half2float(__ushort_as_half(stored[static_cast<std::size_t>(i)]));
    MI_CUDA_CHECK(cudaMemcpy(base + off, widened.data(), widened.size() * sizeof(float), cudaMemcpyHostToDevice));
    out.emplace(it.module, Tensor::view(base + off, DType::kF32, Device::kCUDA, {n}));
    off += runtime::align_up(static_cast<std::size_t>(4 * n), 16);
  }
}

}  // namespace

const char* stream_source_name(StreamSource s) {
  switch (s) {
    case StreamSource::kFile: return "file";
    case StreamSource::kHostPinned: return "host_pinned";
    case StreamSource::kMixed: return "mixed";
  }
  return "?";
}

std::bitset<kNumBlocks> resident_mask(int resident_blocks) {
  std::bitset<kNumBlocks> m;
  const int s = kNumBlocks - std::clamp(resident_blocks, 0, kNumBlocks);
  for (int i = 0; i < kNumBlocks; ++i) {
    if ((i + 1) * s / kNumBlocks == i * s / kNumBlocks) m.set(static_cast<std::size_t>(i));
  }
  return m;
}

std::bitset<kNumBlocks> host_block_mask(int resident_blocks, int host_blocks, const std::bitset<kNumBlocks>& required) {
  if (resident_blocks < 0 || resident_blocks > kNumBlocks) {
    throw std::invalid_argument("mi::moss_dit: resident_blocks must be in [0, 42]");
  }
  const int streamed = kNumBlocks - resident_blocks;
  if (host_blocks < 0 || host_blocks > streamed) {
    throw std::invalid_argument("mi::moss_dit: host_blocks must be in [0, streamed]");
  }
  const std::bitset<kNumBlocks> resident = resident_mask(resident_blocks);
  std::bitset<kNumBlocks> host = required & ~resident;
  const int mandatory = static_cast<int>(host.count());
  const int total = std::max(host_blocks, mandatory);  // never drop a required block
  int remaining = total - mandatory;
  for (int i = 0; i < kNumBlocks && remaining > 0; ++i) {
    const auto b = static_cast<std::size_t>(i);
    if (resident.test(b) || host.test(b)) continue;
    host.set(b);
    --remaining;
  }
  return host;
}

void StreamStats::add(const StreamStats& o) {
  streamed_blocks += o.streamed_blocks;
  bytes += o.bytes;
  copy_s += o.copy_s;
  stall_s += o.stall_s;
  stalls += o.stalls;
  forward_s += o.forward_s;
}

namespace detail {

WeightGroup with_front(const WeightGroup& g, const std::vector<std::string>& names) {
  WeightGroup out = g;
  out.tensors.clear();
  for (const auto& n : names) {
    auto it = std::find_if(g.tensors.begin(), g.tensors.end(), [&](const auto& t) { return t.name == n; });
    if (it == g.tensors.end()) throw std::runtime_error("mi::moss_dit: tensor '" + n + "' missing from group " + g.name);
    out.tensors.push_back(*it);
  }
  for (const auto& t : g.tensors) {
    if (std::find(names.begin(), names.end(), t.name) == names.end()) out.tensors.push_back(t);
  }
  return out;
}

Tensor take(const TensorMap& m, const std::string& name, std::initializer_list<std::int64_t> shape) {
  auto it = m.find(name);
  if (it == m.end()) throw std::runtime_error("mi::moss_dit: weight '" + name + "' missing");
  const Tensor& t = it->second;
  bool ok = t.dtype == DType::kBF16 && t.rank == static_cast<int>(shape.size());
  int i = 0;
  for (std::int64_t d : shape) ok = ok && t.dim(i++) == d;
  if (!ok) throw std::runtime_error("mi::moss_dit: weight '" + name + "' has unexpected type/shape " + t.describe());
  return t;
}

Tensor fuse(const TensorMap& m, const std::vector<std::string>& names, std::int64_t rows, std::int64_t cols) {
  std::vector<Tensor> parts;
  for (const auto& n : names) parts.push_back(cols > 0 ? take(m, n, {rows, cols}) : take(m, n, {rows}));
  for (std::size_t i = 1; i < parts.size(); ++i) {
    if (static_cast<const char*>(parts[i].data) != static_cast<const char*>(parts[i - 1].data) + parts[i - 1].nbytes()) {
      throw std::runtime_error("mi::moss_dit: weights to fuse are not contiguous: " + names.front());
    }
  }
  const auto n = static_cast<std::int64_t>(parts.size()) * rows;
  return cols > 0 ? Tensor::view(parts[0].data, DType::kBF16, Device::kCUDA, {n, cols})
                  : Tensor::view(parts[0].data, DType::kBF16, Device::kCUDA, {n});
}

bool qkv_fused(int block, const quant::QuantIndex* quant) {
  if (quant == nullptr) return true;
  const std::string p = prefix(block);
  const quant::QuantSpec q = linear_spec(*quant, p + kQkvParts[0]);
  bool same = true;
  for (const char* part : kQkvParts) same = same && linear_spec(*quant, p + part) == q;
  if (same && q.format == quant::QuantFormat::kNvfp4) {
    // One GEMM has one w_scale2.
    const float s2 = tensor_scale(*quant, p + kQkvParts[0]);
    for (const char* part : kQkvParts) same = same && tensor_scale(*quant, p + part) == s2;
  }
  return same;
}

std::vector<std::string> block_front(int block, const quant::QuantIndex* quant) {
  std::vector<std::string> front = fused_qkv(block);
  if (quant == nullptr) return front;
  const std::string p = prefix(block);
  const quant::QuantSpec first = linear_spec(*quant, p + kQkvParts[0]);
  if (!first.quantized() || !qkv_fused(block, quant)) return front;
  // Every part-major block sidecar must be contiguous across q/k/v for block_views' fused concat; the output-row-major
  // ones (rel4 nibbles, kRow row scale) concatenate as rows too.
  std::vector<const char*> suffixes = {".weight_scale"};
  if (first.format == quant::QuantFormat::kInt8Block && first.block.has_value()) {
    if (first.block->scale == quant::BlockScale::kRel8 || first.block->scale == quant::BlockScale::kRel4) {
      suffixes.push_back(".weight_scale_rel");
    }
    if (first.block->residual_bits > 0) {
      suffixes.push_back(".weight_residual");
      suffixes.push_back(".weight_residual_scale");
    }
  }
  for (const char* suffix : suffixes) {
    for (const char* part : kQkvParts) front.push_back(p + part + suffix);
  }
  return front;
}

BlockLinear block_linear(const std::string& module, const quant::QuantWeights& v, const Tensor* row_scale_f32) {
  if (!v.block.has_value()) throw std::runtime_error("mi::moss_dit: linear '" + module + "' is int8_block without a block spec");
  const quant::BlockSpec& bs = *v.block;
  if (bs.value_bits != 8) {
    throw std::runtime_error("mi::moss_dit: linear '" + module + "' is stored with " + std::to_string(bs.value_bits) +
                             "-bit packed codes; the block GEMM decodes 8-bit codes only");
  }
  BlockLinear l;
  l.spec = bs;
  l.n = v.n;
  l.k = v.k;
  const std::int64_t nb = l.nb();
  l.w = Tensor::view(const_cast<void*>(v.weight), DType::kI8, v.device, {l.n, l.k});
  if (bs.scale == quant::BlockScale::kF16) {
    l.scale = Tensor::view(const_cast<std::uint16_t*>(v.block_scale_f16), DType::kF16, v.device, {nb, l.n});
  } else {
    l.scale = Tensor::view(const_cast<std::uint16_t*>(v.block_scale_f16), DType::kF16, v.device, {l.n});
  }
  if (v.block_frac != nullptr) {
    if (bs.scale == quant::BlockScale::kRel8) {
      l.frac = Tensor::view(const_cast<std::uint8_t*>(v.block_frac), DType::kU8, v.device, {nb, l.n});
    } else {
      l.frac = Tensor::view(const_cast<std::uint8_t*>(v.block_frac), DType::kU8, v.device, {l.n, (nb + 1) / 2});
    }
  }
  if (v.residual != nullptr) {
    l.residual = Tensor::view(const_cast<std::uint8_t*>(v.residual), DType::kU8, v.device,
                              {l.n, (l.k * bs.residual_bits + 7) / 8});
    l.residual_scale = Tensor::view(const_cast<std::uint16_t*>(v.residual_scale), DType::kF16, v.device, {nb, l.n});
  }
  if (bs.scale == quant::BlockScale::kRow) {
    if (row_scale_f32 == nullptr || row_scale_f32->numel() != l.n || row_scale_f32->dtype != DType::kF32) {
      throw std::runtime_error("mi::moss_dit: linear '" + module +
                               "' is int8_block scale 'row', which runs the per-row GEMM and needs its F32 row scale");
    }
    l.row_scale_f32 = *row_scale_f32;
  }
  return l;
}

BlockTensors block_views(int block, const TensorMap& m, const quant::QuantIndex* quant,
                         const std::map<std::string, Tensor>* row_scale_f32) {
  const std::string p = prefix(block);
  BlockTensors b;
  b.norm1 = take(m, p + "norm1.weight", {kDim});
  b.norm2 = take(m, p + "norm2.weight", {kDim});
  b.q_norm = take(m, p + "q_norm.weight", {kHeadDim});
  b.k_norm = take(m, p + "k_norm.weight", {kHeadDim});
  if (quant == nullptr) {
    b.qkv = fuse(m, fused_qkv(block), kDim, kDim);
    b.o = take(m, p + "proj.o.weight", {kDim, kDim});
    b.up_gate = take(m, p + "proj.ffn_up_gate.weight", {kUpGateDim, kDim});
    b.down = take(m, p + "proj.ffn_down.weight", {kDim, kFfnDim});
    return b;
  }
  // Every linear through quant::view with the spec the GEMM implements (dtype, shape, scale, alignment checks).
  const auto checked = [&](const std::string& module, const quant::QuantSpec& spec, std::int64_t n, std::int64_t k) {
    const quant::QuantWeights v = quant::view(*quant, m, module, spec);
    if (v.n != n || v.k != k || v.device != Device::kCUDA) {
      throw std::runtime_error("mi::moss_dit: linear '" + module + "' has an unexpected shape");
    }
    if (v.bias != nullptr) throw std::runtime_error("mi::moss_dit: linear '" + module + "' has a bias the DiT does not use");
    return v;
  };
  const auto int8 = [&](const std::string& module, std::int64_t n, std::int64_t k) {
    const quant::QuantWeights v = checked(module, quant::QuantSpec::int8_convrot(256), n, k);
    return Int8Linear{Tensor::view(const_cast<void*>(v.weight), DType::kI8, Device::kCUDA, {n, k}),
                      Tensor::view(const_cast<float*>(v.scale), DType::kF32, Device::kCUDA, {n})};
  };
  const auto int4 = [&](const std::string& module, std::int64_t n, std::int64_t k) {
    const quant::QuantWeights v = checked(module, quant::QuantSpec::int4_convrot(256), n, k);
    return Int4Linear{Tensor::view(const_cast<void*>(v.weight), DType::kI8, Device::kCUDA, {n, k / 2}),
                      Tensor::view(const_cast<float*>(v.scale), DType::kF32, Device::kCUDA, {n})};
  };
  const auto nvfp4 = [&](const std::string& module, std::int64_t n, std::int64_t k) {
    const quant::QuantWeights v = checked(module, quant::QuantSpec::nvfp4(), n, k);
    return Nvfp4Linear{Tensor::view(const_cast<void*>(v.weight), DType::kU8, Device::kCUDA, {n, k / 2}),
                       Tensor::view(const_cast<std::uint8_t*>(v.block_scale), DType::kU8, Device::kCUDA,
                                    {quant::nvfp4_scale_rows(n), quant::nvfp4_scale_cols(k / quant::kNvfp4Block)}),
                       v.tensor_scale};
  };
  // A block-scaled linear: the stored code plane and its F16 / U8 sidecars as quant::view validated them. The kRow
  // row step has no block factor, so the GEMM's legacy per-row path needs it as F32; BlockWeights widens it once.
  const auto blocklin = [&](const std::string& module, std::int64_t n, std::int64_t k) {
    const quant::QuantSpec* sp = quant->find_spec(module);
    if (sp == nullptr || sp->format != quant::QuantFormat::kInt8Block || !sp->block.has_value()) {
      throw std::runtime_error("mi::moss_dit: linear '" + module + "' is not an int8_block linear with a block spec");
    }
    const quant::QuantWeights v = checked(module, *sp, n, k);
    const Tensor* widened = nullptr;
    if (v.block->scale == quant::BlockScale::kRow && row_scale_f32 != nullptr) {
      const auto it = row_scale_f32->find(module);
      if (it != row_scale_f32->end()) widened = &it->second;
    }
    return block_linear(module, v, widened);
  };
  const auto linear = [&](const char* name, std::int64_t n, std::int64_t k, Tensor& bf16, Int8Linear& q8, Int4Linear& q4,
                          Nvfp4Linear& f4, BlockLinear& blk) {
    const std::string module = p + name;
    const quant::QuantSpec spec = linear_spec(*quant, module);
    if (spec.format == quant::QuantFormat::kNvfp4) {
      f4 = nvfp4(module, n, k);
    } else if (spec.format == quant::QuantFormat::kInt4ConvRot) {
      q4 = int4(module, n, k);
    } else if (spec.format == quant::QuantFormat::kInt8Block) {
      blk = blocklin(module, n, k);
    } else if (spec.quantized()) {
      q8 = int8(module, n, k);
    } else {
      checked(module, quant::QuantSpec::bf16(), n, k);
      bf16 = take(m, module + ".weight", {n, k});
    }
  };
  const quant::QuantSpec q_spec = linear_spec(*quant, p + kQkvParts[0]);
  const bool same = qkv_fused(block, quant);
  if (same && !q_spec.quantized()) {
    for (const char* part : kQkvParts) checked(p + part, quant::QuantSpec::bf16(), kDim, kDim);
    b.qkv = fuse(m, fused_qkv(block), kDim, kDim);
  } else if (same && q_spec.format == quant::QuantFormat::kNvfp4) {
    // The parts' weights and block scales were uploaded back to back (block_front); each part's scales are whole
    // 128-row tiles, so together they are the fused matrix's swizzled scales.
    std::vector<Tensor> w, s;
    for (const char* part : kQkvParts) {
      const Nvfp4Linear l = nvfp4(p + part, kDim, kDim);
      w.push_back(l.w);
      s.push_back(l.sf);
    }
    b.qkv_nvfp4 = {concat_rows(w, DType::kU8, kDim, kDim / 2, p + "proj.q/k/v"),
                   concat_rows(s, DType::kU8, s[0].dim(0), s[0].dim(1), p + "proj.q/k/v block scales"),
                   tensor_scale(*quant, p + kQkvParts[0])};
  } else if (same && q_spec.format == quant::QuantFormat::kInt8Block) {
    // One block spec for q, k and v: their weights and sidecars were uploaded back to back (block_front). The fused
    // block linear takes the arrays whole: the f16/rel8/residual-scale sidecars are part-major ([3 * nb, dim]), the
    // weight, row scale, rel4 nibbles and residual output-row major.
    std::vector<BlockLinear> parts;
    for (const char* part : kQkvParts) parts.push_back(blocklin(p + part, kDim, kDim));
    const quant::BlockSpec& bs = parts[0].spec;
    const std::int64_t nb = kDim / bs.block;
    BlockLinear f;
    f.spec = bs;
    f.n = 3 * kDim;
    f.k = kDim;
    f.parts = 3;
    f.rows = kDim;
    std::vector<Tensor> w, scale, frac, residual, residual_scale, row_scale;
    for (const BlockLinear& l : parts) {
      w.push_back(l.w);
      scale.push_back(l.scale);
      if (l.frac.data != nullptr) frac.push_back(l.frac);
      if (l.residual.data != nullptr) residual.push_back(l.residual);
      if (l.residual_scale.data != nullptr) residual_scale.push_back(l.residual_scale);
      if (l.row_scale_f32.data != nullptr) row_scale.push_back(l.row_scale_f32);
    }
    f.w = concat_rows(w, DType::kI8, kDim, kDim, p + "proj.q/k/v");
    if (bs.scale == quant::BlockScale::kF16) {
      // The f16 block step is part-major ([3 * nb, dim]); the rel8/rel4/row step is the output-row-major [3 * dim].
      f.scale = concat_rows(scale, DType::kF16, nb, kDim, p + "proj.q/k/v block steps");
    } else {
      f.scale = concat_rows(scale, DType::kF16, kDim, 0, p + "proj.q/k/v row scale");
    }
    if (!frac.empty()) {
      f.frac = bs.scale == quant::BlockScale::kRel8
                   ? concat_rows(frac, DType::kU8, nb, kDim, p + "proj.q/k/v fractions")
                   : concat_rows(frac, DType::kU8, kDim, (nb + 1) / 2, p + "proj.q/k/v nibbles");
    }
    if (!residual.empty()) {
      f.residual = concat_rows(residual, DType::kU8, kDim, (kDim * bs.residual_bits + 7) / 8, p + "proj.q/k/v residual");
      f.residual_scale = concat_rows(residual_scale, DType::kF16, nb, kDim, p + "proj.q/k/v residual scales");
    }
    if (!row_scale.empty()) f.row_scale_f32 = concat_rows(row_scale, DType::kF32, kDim, 0, p + "proj.q/k/v row scale");
    b.qkv_blk = f;
  } else if (same) {
    // One spec for q, k and v: their weights and scales were uploaded back to back (block_front), one fused GEMM.
    const bool four = q_spec.format == quant::QuantFormat::kInt4ConvRot;
    std::vector<Tensor> w, s;
    for (const char* part : kQkvParts) {
      Tensor lw, ls;
      if (four) {
        const Int4Linear l = int4(p + part, kDim, kDim);
        lw = l.w;
        ls = l.scale;
      } else {
        const Int8Linear l = int8(p + part, kDim, kDim);
        lw = l.w;
        ls = l.scale;
      }
      w.push_back(lw);
      s.push_back(ls);
    }
    const Tensor fw = concat_rows(w, DType::kI8, kDim, four ? kDim / 2 : kDim, p + "proj.q/k/v");
    const Tensor fs = concat_rows(s, DType::kF32, kDim, 0, p + "proj.q/k/v scales");
    if (four) {
      b.qkv4 = {fw, fs};
    } else {
      b.qkv8 = {fw, fs};
    }
  } else {
    b.qkv_split = true;
    for (int i = 0; i < 3; ++i) {
      linear(kQkvParts[i], kDim, kDim, b.qkv_part[i], b.qkv8_part[i], b.qkv4_part[i], b.qkv_nvfp4_part[i],
             b.qkv_blk_part[i]);
    }
  }
  linear("proj.o", kDim, kDim, b.o, b.o8, b.o4, b.o_nvfp4, b.o_blk);
  linear("proj.ffn_up_gate", kUpGateDim, kDim, b.up_gate, b.up_gate8, b.up_gate4, b.up_gate_nvfp4, b.up_gate_blk);
  linear("proj.ffn_down", kDim, kFfnDim, b.down, b.down8, b.down4, b.down_nvfp4, b.down_blk);
  return b;
}

}  // namespace detail

// One reader thread's copy stream, ring and events.
struct BlockWeights::Reader {
  cudaStream_t stream = nullptr;
  std::unique_ptr<runtime::PinnedRing> ring;  // kFile
  std::vector<cudaEvent_t> copy_done;         // per buffer
  std::vector<cudaEvent_t> copy_begin, copy_end;  // timing, per sequence index
};

// Host-side handshake of one pass. CUDA waits bind to the record current when cudaStreamWaitEvent is called, so each
// side waits here until the other has recorded the event it is about to wait on: a reader refilling a buffer for
// sequence index j waits until block j - buffers was released (its compute-done event recorded); the compute thread
// waits until every reader recorded block j's copy-done event.
// abort is also read without the lock by the readers between chunks, and a reader that sees the cancel flag stops the
// pass, so a cancel lands within one chunk even while the compute thread waits for a block on slow storage.
struct BlockWeights::Sync {
  struct Aborted {};
  std::mutex mu;
  std::condition_variable cv;
  int released = 0;
  std::vector<int> enqueued;
  std::atomic<bool> abort{false};
  std::atomic<bool> cancel_seen{false};  // a reader stopped the pass for the cancel flag
  std::exception_ptr error;
  const std::atomic<bool>* cancel = nullptr;

  Sync(std::size_t readers, const std::atomic<bool>* cancel_flag) : enqueued(readers, 0), cancel(cancel_flag) {}

  bool cancelled() const { return cancel != nullptr && cancel->load(); }
  void fail(std::exception_ptr e) {
    std::lock_guard<std::mutex> lock(mu);
    if (!error) error = e;
    abort = true;
    cv.notify_all();
  }
  void stop() {
    std::lock_guard<std::mutex> lock(mu);
    abort = true;
    cv.notify_all();
  }
  // Between chunks (reader threads): throws Aborted once the pass stops or the cancel flag is set (then stopping it).
  void check() {
    if (abort.load()) throw Aborted{};
    if (cancelled()) {
      cancel_seen = true;
      stop();
      throw Aborted{};
    }
  }
  void wait_released(int n) {
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [&] { return abort.load() || released >= n; });
    if (abort.load()) throw Aborted{};
  }
  void set_released(int n) {
    std::lock_guard<std::mutex> lock(mu);
    released = n;
    cv.notify_all();
  }
  void set_enqueued(std::size_t reader, int n) {
    std::lock_guard<std::mutex> lock(mu);
    enqueued[reader] = n;
    cv.notify_all();
  }
  void wait_enqueued(int n) {
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [&] { return abort.load() || std::all_of(enqueued.begin(), enqueued.end(), [&](int e) { return e >= n; }); });
    if (error) std::rethrow_exception(error);
    if (abort.load()) {
      if (cancel_seen.load()) throw Cancelled();
      throw std::runtime_error("mi::moss_dit: block streaming aborted");
    }
  }
};

void BlockWeights::set_direct_io(bool direct) {
  if (residency_.direct_io == direct) return;
  residency_.direct_io = direct;
  if (readers_) readers_->set_direct(direct);
}

std::size_t BlockWeights::block_device_bytes(const weights::ModelIndex& index) {
  std::size_t bytes = 0;
  for (int i = 0; i < kNumBlocks; ++i) bytes = std::max(bytes, weights::group_device_bytes(block_group(index, i)));
  return bytes;
}

std::size_t BlockWeights::row_scale_f32_bytes(const weights::ModelIndex& index) {
  // F16 [n] .weight_scale tensors are the rel8 / rel4 / row block row steps; only kRow widens one to F32, but the
  // reservation is per index (no file read here), so rel8 / rel4 files hold the same slack in the persistent arena.
  std::size_t total = 0;
  for (const weights::WeightGroup& g : index.groups) {
    if (g.component != weights::Component::kTransformer) continue;  // the DiT's blocks only (never the TE / VAE)
    for (const weights::IndexedTensor& t : g.tensors) {
      if (t.dtype == weights::DType::kF16 && t.shape.size() == 1 &&
          std::string_view(t.name).ends_with(".weight_scale")) {
        total += runtime::align_up(static_cast<std::size_t>(4 * t.numel()), 16);
      }
    }
  }
  return total;
}

std::size_t BlockWeights::resident_bytes(const weights::ModelIndex& index, const Residency& residency) {
  check_residency(residency);
  const auto mask = resident_mask(residency.resident_blocks);
  std::size_t total = row_scale_f32_bytes(index);  // every block's kRow row scales, resident or streamed
  for (int i = 0; i < kNumBlocks; ++i) {
    if (mask.test(static_cast<std::size_t>(i))) total += weights::group_device_bytes(block_group(index, i));
  }
  return total;
}

std::size_t BlockWeights::buffer_bytes(const weights::ModelIndex& index, const Residency& residency) {
  check_residency(residency);
  return static_cast<std::size_t>(buffer_count(residency)) * runtime::align_up(block_device_bytes(index));
}

std::size_t BlockWeights::ring_bytes(const weights::ModelIndex& index, const Residency& residency) {
  (void)index;
  check_residency(residency);
  if (!residency.streamed() || !has_file_blocks(residency)) return 0;
  return static_cast<std::size_t>(residency.reader_threads) * static_cast<std::size_t>(residency.ring_slots) *
         ring_slot_bytes(residency);
}

std::size_t BlockWeights::host_copy_bytes(const weights::ModelIndex& index, const Residency& residency) {
  check_residency(residency);
  if (!residency.streamed() || residency.source == StreamSource::kFile) return 0;
  const auto resident = resident_mask(residency.resident_blocks);
  std::size_t total = 0;
  for (int i = 0; i < kNumBlocks; ++i) {
    if (!resident.test(static_cast<std::size_t>(i)) && host_block(residency, i)) {
      total += weights::host_group_bytes(block_group(index, i));
    }
  }
  return total;
}

std::size_t BlockWeights::host_bytes(const weights::ModelIndex& index, const Residency& residency) {
  return ring_bytes(index, residency) + host_copy_bytes(index, residency);
}

BlockWeights::BlockWeights(const weights::ModelIndex& index, runtime::DeviceArena& arena, const Residency& residency,
                           const Upload& upload, const std::function<void(const WeightGroup&)>& before_group,
                           const quant::QuantIndex* quant, const std::function<void(const TensorMap&)>& host_transform,
                           const std::bitset<kNumBlocks>& required_host, bool load_direct_io)
    : index_(index), quant_(quant), arena_(arena), residency_(residency) {
  check_residency(residency);
  if (quant != nullptr && &quant->index != &index) {
    throw std::invalid_argument("mi::moss_dit: a quantized DiT's block weights must come from its own index");
  }
  mask_ = resident_mask(residency_.resident_blocks);
  nbuf_ = buffer_count(residency);
  block_bytes_ = runtime::align_up(block_device_bytes(index));
  seq_of_.assign(kNumBlocks, -1);
  resident_.resize(kNumBlocks);
  try {
    if (quant != nullptr) build_row_scale_f32(*quant, arena_, row_scale_f32_);
    // The eager host-copy reads follow the load's direct_io choice; after them the same cache serves the streamed file
    // blocks, whose readers follow the per-step residency.direct_io decision.
    if (residency.streamed()) readers_ = std::make_unique<weights::ReaderCache>(index, load_direct_io);
    for (int i = 0; i < kNumBlocks; ++i) {
      ordered_.push_back(detail::with_front(block_group(index, i), detail::block_front(i, quant)));
      if (resident(i)) {
        resident_[static_cast<std::size_t>(i)] = make_views(i, upload(ordered_.back()));
        continue;
      }
      if (before_group) before_group(ordered_.back());
      {
        // The views a pass will make, on the device layout at a placeholder address (never dereferenced): checks
        // every tensor a streamed block needs up front.
        std::vector<weights::UploadPiece> pieces;
        detail::block_views(i, weights::plan_group_upload(ordered_.back(), reinterpret_cast<void*>(std::uintptr_t{1} << 30),
                                                          block_bytes_, pieces),
                            quant, &row_scale_f32_);
      }
      seq_of_[static_cast<std::size_t>(i)] = static_cast<int>(streamed_.size());
      streamed_.push_back(i);
      if (host_block(residency_, i)) {
        try {
          host_.push_back(weights::load_group_to_host(*readers_, ordered_.back(), weights::HostMemory::kPinned));
          host_copy_read_bytes_ += ordered_.back().total_bytes;
          if (host_transform) host_transform(host_.back().tensors);
        } catch (const CudaError& e) {
          const auto b = static_cast<std::size_t>(i);
          // Only a pinned allocation failure can degrade to the file; an I/O/checksum error or a mandatory LoRA block
          // stays fatal.
          if (std::string(e.what()).find("cudaHostAlloc") == std::string::npos || required_host.test(b)) throw;
          if (residency_.source == StreamSource::kHostPinned) {
            // Keep the all-host source's bits only after it degrades to mixed; a healthy kHostPinned residency leaves
            // host_blocks empty, matching the planner's mapping.
            residency_.host_blocks = host_block_mask(residency_.resident_blocks, kNumBlocks - residency_.resident_blocks);
            residency_.source = StreamSource::kMixed;
          }
          // Drop optional host blocks from the failed block onward. The actual set stays the required blocks plus the
          // earliest optional blocks, so host_block_mask(resident, count, required) reconstructs it from the plan.
          for (int j = i; j < kNumBlocks; ++j) {
            const auto bj = static_cast<std::size_t>(j);
            if (!required_host.test(bj)) residency_.host_blocks.reset(bj);
          }
          host_pin_degraded_ = true;
          host_.emplace_back();
        }
      } else {
        host_.emplace_back();
      }
    }
    if (residency.streamed()) {
      host_copy_readers_direct_ = host_copy_read_bytes_ == 0 || !readers_ || readers_->all_direct();
      host_copy_direct_refused_ = load_direct_io && host_copy_read_bytes_ > 0 && readers_ && !readers_->all_direct();
      if (residency_.direct_io != load_direct_io) readers_->set_direct(residency_.direct_io);
      create_streaming_resources();
    }
  } catch (...) {
    release();
    throw;
  }
}

BlockWeights::~BlockWeights() { release(); }

namespace {
// sm_75: the bf16 linear weights of one block, converted to fp16 in place (the views are marked kF16). The quantized
// linears (qkv8/... , qkv_nvfp4/...) are not bf16 and are left alone; the fused bf16 qkv view covers its parts.
void convert_linear_to_f16(Tensor& t, cudaStream_t stream) {
  if (t.data == nullptr) return;
  kernels::sm75::convert_weight_storage_inplace(t, stream);
}

void convert_block_to_f16(BlockTensors& b, cudaStream_t stream) {
  convert_linear_to_f16(b.qkv, stream);
  convert_linear_to_f16(b.o, stream);
  convert_linear_to_f16(b.up_gate, stream);
  convert_linear_to_f16(b.down, stream);
  for (Tensor& t : b.qkv_part) convert_linear_to_f16(t, stream);
}
}  // namespace

void BlockWeights::convert_weights_to_f16(cudaStream_t stream) {
  if (!kernels::sm75::fp16_weights()) return;
  for (int i = 0; i < kNumBlocks; ++i) {
    if (!resident(i)) continue;
    convert_block_to_f16(resident_[static_cast<std::size_t>(i)], stream);
  }
}

void BlockWeights::create_streaming_resources() {
  const auto n = static_cast<std::size_t>(reader_count(residency_));
  const std::size_t s = streamed_.size();
  for (std::size_t r = 0; r < n; ++r) {
    rd_.push_back(std::make_unique<Reader>());
    Reader& me = *rd_.back();
    MI_CUDA_CHECK(cudaStreamCreateWithFlags(&me.stream, cudaStreamNonBlocking));
    for (int b = 0; b < nbuf_; ++b) {
      MI_CUDA_CHECK(cudaEventCreateWithFlags(&me.copy_done.emplace_back(), cudaEventDisableTiming));
    }
    for (std::size_t j = 0; j < s; ++j) {
      MI_CUDA_CHECK(cudaEventCreate(&me.copy_begin.emplace_back()));
      MI_CUDA_CHECK(cudaEventCreate(&me.copy_end.emplace_back()));
    }
    if (has_file_blocks(residency_)) {
      me.ring = std::make_unique<runtime::PinnedRing>(me.stream, static_cast<std::size_t>(residency_.ring_slots),
                                                      ring_slot_bytes(residency_));
    }
  }
  for (int b = 0; b < nbuf_; ++b) {
    MI_CUDA_CHECK(cudaEventCreateWithFlags(&compute_done_.emplace_back(), cudaEventDisableTiming));
  }
  MI_CUDA_CHECK(cudaEventCreateWithFlags(&buffers_free_, cudaEventDisableTiming));
  for (std::size_t j = 0; j < s; ++j) {
    MI_CUDA_CHECK(cudaEventCreate(&wait_begin_.emplace_back()));
    MI_CUDA_CHECK(cudaEventCreate(&wait_end_.emplace_back()));
  }
  MI_CUDA_CHECK(cudaEventCreate(&loop_begin_));
  MI_CUDA_CHECK(cudaEventCreate(&loop_end_));
}

void BlockWeights::release() noexcept {
  // Errors are not actionable here. Rings first (they wait for their own in-flight copies).
  for (auto& r : rd_) {
    r->ring.reset();
    if (r->stream != nullptr) cudaStreamSynchronize(r->stream);
    for (auto* v : {&r->copy_done, &r->copy_begin, &r->copy_end}) {
      for (cudaEvent_t e : *v) cudaEventDestroy(e);
    }
    if (r->stream != nullptr) cudaStreamDestroy(r->stream);
  }
  rd_.clear();
  for (auto* v : {&compute_done_, &wait_begin_, &wait_end_}) {
    for (cudaEvent_t e : *v) cudaEventDestroy(e);
    v->clear();
  }
  for (cudaEvent_t* e : {&buffers_free_, &loop_begin_, &loop_end_}) {
    if (*e != nullptr) cudaEventDestroy(*e);
    *e = nullptr;
  }
  host_.clear();
}

std::size_t BlockWeights::host_resident_bytes() const {
  std::size_t total = 0;
  for (const auto& g : host_) total += g.storage_bytes;
  return total;
}

bool BlockWeights::readers_direct() const { return host_copy_readers_direct_; }

bool BlockWeights::direct_refused() const { return host_copy_direct_refused_; }

BlockTensors BlockWeights::make_views(int block, const TensorMap& m) const {
  return detail::block_views(block, m, quant_, &row_scale_f32_);
}

void BlockWeights::reader_loop(std::size_t r, const std::vector<std::vector<Chunk>>& chunks, Sync& sync) {
  Reader& me = *rd_[r];
  const int nbuf = nbuf_;
  const std::size_t stride = rd_.size();
  // The buffers were just carved out of the arena stack: work queued earlier on the compute stream may still use that
  // memory, so no copy may land before it is done.
  MI_CUDA_CHECK(cudaStreamWaitEvent(me.stream, buffers_free_, 0));
  for (std::size_t j = 0; j < chunks.size(); ++j) {
    const auto b = j % static_cast<std::size_t>(nbuf);
    if (j >= static_cast<std::size_t>(nbuf)) {
      flush(me.stream);
      sync.wait_released(static_cast<int>(j) - nbuf + 1);
      MI_CUDA_CHECK(cudaStreamWaitEvent(me.stream, compute_done_[b], 0));
    }
    MI_CUDA_CHECK(cudaEventRecord(me.copy_begin[j], me.stream));
    for (std::size_t i = r; i < chunks[j].size(); i += stride) {
      sync.check();
      if (hook_) hook_(static_cast<int>(r), streamed_[j]);
      const Chunk& c = chunks[j][i];
      if (c.host != nullptr) {
        MI_CUDA_CHECK(cudaMemcpyAsync(c.dst, c.host, c.size, cudaMemcpyHostToDevice, me.stream));
      } else {
        me.ring->copy_range(readers_->get(c.tensor->file), c.tensor->offset + c.rel, c.size, c.dst);
      }
    }
    MI_CUDA_CHECK(cudaEventRecord(me.copy_end[j], me.stream));
    MI_CUDA_CHECK(cudaEventRecord(me.copy_done[b], me.stream));
    flush(me.stream);  // the compute stream waits on copy_done once the compute thread sees it enqueued
    sync.set_enqueued(r, static_cast<int>(j) + 1);
  }
}

void BlockWeights::collect_stats() {
  stats_pending_ = false;
  StreamStats s;
  s.streamed_blocks = static_cast<int>(streamed_.size());
  MI_CUDA_CHECK(cudaEventSynchronize(loop_end_));
  for (const auto& r : rd_) {
    if (!r->copy_end.empty()) MI_CUDA_CHECK(cudaEventSynchronize(r->copy_end.back()));
  }
  // Copy busy time: the union of the blocks' copy intervals (first reader start to last reader end of each block).
  double busy_ms = 0, cover_end = -1e30;
  for (std::size_t j = 0; j < streamed_.size(); ++j) {
    double begin = 1e30, end = -1e30;
    for (const auto& r : rd_) {
      begin = std::min<double>(begin, elapsed_ms(loop_begin_, r->copy_begin[j]));
      end = std::max<double>(end, elapsed_ms(loop_begin_, r->copy_end[j]));
    }
    begin = std::max(begin, cover_end);
    if (end > begin) busy_ms += end - begin;
    cover_end = std::max(cover_end, end);
    const double wait = elapsed_ms(wait_begin_[j], wait_end_[j]);
    s.stall_s += wait / 1e3;
    s.stalls += wait > kStallMs ? 1 : 0;
    for (const auto& t : ordered_[static_cast<std::size_t>(streamed_[j])].tensors) s.bytes += t.nbytes;
  }
  s.copy_s = busy_ms / 1e3;
  s.forward_s = elapsed_ms(loop_begin_, loop_end_) / 1e3;
  last_ = s;
  total_.add(s);
}

const StreamStats& BlockWeights::last_stats() {
  if (stats_pending_) collect_stats();
  return last_;
}

const StreamStats& BlockWeights::total_stats() {
  if (stats_pending_) collect_stats();
  return total_;
}

void BlockWeights::reset_total() {
  if (stats_pending_) collect_stats();
  total_ = StreamStats{};
}

BlockWeights::Pass::Pass(BlockWeights& w, cudaStream_t stream, const std::atomic<bool>* cancel) : w_(w), stream_(stream) {
  if (!w.residency_.streamed()) return;
  if (w.stats_pending_) w.collect_stats();  // the previous pass's events are about to be re-recorded
  const auto nbuf = static_cast<std::size_t>(w.nbuf_);
  std::vector<void*> bufs;
  for (std::size_t b = 0; b < nbuf; ++b) bufs.push_back(w.arena_.alloc_stack(w.block_bytes_));
  chunks_.resize(w.streamed_.size());
  std::vector<weights::UploadPiece> pieces;
  for (std::size_t j = 0; j < w.streamed_.size(); ++j) {
    const int block = w.streamed_[j];
    const WeightGroup& g = w.ordered_[static_cast<std::size_t>(block)];
    views_.push_back(w.make_views(block, weights::plan_group_upload(g, bufs[j % nbuf], w.block_bytes_, pieces)));
    for (const weights::UploadPiece& piece : pieces) {
      const std::byte* host = nullptr;
      if (!w.host_[j].tensors.empty()) host = static_cast<const std::byte*>(w.host_[j].tensors.at(piece.tensor->name).data);
      for (std::uint64_t rel = 0; rel < piece.tensor->nbytes; rel += w.residency_.chunk_bytes) {
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(w.residency_.chunk_bytes, piece.tensor->nbytes - rel));
        chunks_[j].push_back({piece.tensor, rel, n, piece.dst + rel, host == nullptr ? nullptr : host + rel});
      }
    }
  }
  w.sync_ = std::make_unique<Sync>(w.rd_.size(), cancel);
  int device = 0;
  MI_CUDA_CHECK(cudaGetDevice(&device));
  // Recorded before the readers start, so their waits bind to these records.
  MI_CUDA_CHECK(cudaEventRecord(w.buffers_free_, stream));
  MI_CUDA_CHECK(cudaEventRecord(w.loop_begin_, stream));
  try {
    for (std::size_t r = 0; r < w.rd_.size(); ++r) {
      threads_.emplace_back([this, r, device]() {
        Sync& sync = *w_.sync_;
        try {
          MI_CUDA_CHECK(cudaSetDevice(device));
          w_.reader_loop(r, chunks_, sync);
        } catch (const Sync::Aborted&) {
        } catch (...) {
          sync.fail(std::current_exception());
        }
      });
    }
  } catch (...) {
    abort();
    throw;
  }
}

BlockWeights::Pass::~Pass() {
  if (!finished_) abort();
}

void BlockWeights::Pass::abort() noexcept {
  finished_ = true;
  if (!w_.residency_.streamed()) return;
  if (w_.sync_) w_.sync_->stop();
  for (std::thread& t : threads_) t.join();
  threads_.clear();
  // Copies may still target buffers the caller is about to roll back; kernels may still read them.
  for (const auto& r : w_.rd_) cudaStreamSynchronize(r->stream);
  cudaStreamSynchronize(stream_);
  w_.sync_.reset();
  w_.stats_pending_ = false;
}

const BlockTensors& BlockWeights::Pass::acquire(int block) {
  if (w_.resident(block)) return w_.resident_[static_cast<std::size_t>(block)];
  const int j = w_.seq_of_[static_cast<std::size_t>(block)];
  const auto b = static_cast<std::size_t>(j % w_.nbuf_);
  // Recorded before the host waits for the readers to enqueue the block: the stall then covers the whole time the
  // compute stream is ready and the block is not (a transfer-bound reader enqueues its last chunk only just before
  // the copy completes, so a wait recorded after the enqueue would miss most of it).
  MI_CUDA_CHECK(cudaEventRecord(w_.wait_begin_[static_cast<std::size_t>(j)], stream_));
  flush(stream_);  // the previous blocks' kernels run (and release their buffers) while this thread waits
  w_.sync_->wait_enqueued(j + 1);
  for (const auto& r : w_.rd_) MI_CUDA_CHECK(cudaStreamWaitEvent(stream_, r->copy_done[b], 0));
  MI_CUDA_CHECK(cudaEventRecord(w_.wait_end_[static_cast<std::size_t>(j)], stream_));
  // sm_75: the block's bf16 linear weights just landed; convert them to fp16 on the compute stream, before the block's
  // kernels read them (the copy itself moves the stored bf16 bytes, so this runs for every refill).
  if (kernels::sm75::fp16_weights()) convert_block_to_f16(views_[static_cast<std::size_t>(j)], stream_);
  return views_[static_cast<std::size_t>(j)];
}

void BlockWeights::Pass::release(int block) {
  if (w_.resident(block)) return;
  const int j = w_.seq_of_[static_cast<std::size_t>(block)];
  MI_CUDA_CHECK(cudaEventRecord(w_.compute_done_[static_cast<std::size_t>(j % w_.nbuf_)], stream_));
  w_.sync_->set_released(j + 1);
}

void BlockWeights::Pass::stop_early() {
  if (finished_) return;
  std::exception_ptr e;
  if (w_.residency_.streamed() && w_.sync_) {
    w_.sync_->stop();
    for (std::thread& t : threads_) t.join();
    threads_.clear();
    std::lock_guard<std::mutex> lock(w_.sync_->mu);
    e = w_.sync_->error;
  }
  abort();
  if (e) std::rethrow_exception(e);
}

void BlockWeights::Pass::finish() {
  if (!w_.residency_.streamed()) {
    finished_ = true;
    return;
  }
  for (std::thread& t : threads_) t.join();
  threads_.clear();
  // A reader can still fail after the compute thread's last wait: not lost.
  if (w_.sync_->error) {
    const std::exception_ptr e = w_.sync_->error;
    abort();
    std::rethrow_exception(e);
  }
  MI_CUDA_CHECK(cudaEventRecord(w_.loop_end_, stream_));
  w_.sync_.reset();
  w_.stats_pending_ = true;
  finished_ = true;
}

}  // namespace mi::moss_dit
