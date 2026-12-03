// The block-scaled INT8 DiT path (docs/block-format.md): the loader's BlockLinear views, the block operands the GEMM
// takes, the block GEMM against a host reference (Volta only; it skips elsewhere), and one converter -> loader -> view
// -> operands integration on a small synthetic bf16 DiT.
//
// None of this changes a default: a bf16, int8_convrot, int4 or nvfp4 file never builds a BlockLinear.
#include <gtest/gtest.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/cuda_check.h"
#include "core/tensor.h"
#include "kernels/sm70/sm70.h"
#include "kernels/quant/quant.h"
#include "models/moss_dit/dit_block_quant.h"
#include "models/moss_dit/dit_weights.h"
#include "models/moss_dit/moss_dit.h"
#include "runtime/pinned_ring.h"
#include "test_util.h"
#include "weights/file_reader.h"
#include "weights/quant/block_format.h"
#include "weights/quant/quant_codec.h"
#include "weights/quant/quant_convert.h"
#include "weights/quant/quant_model.h"
#include "weights/safetensors.h"
#include "weights/upload.h"

namespace {

namespace fs = std::filesystem;
namespace md = mi::moss_dit;
namespace weights = mi::weights;
using mi::DType;
using mi::Tensor;
using mi::quant::BlockScale;
using mi::quant::BlockSpec;

constexpr std::int64_t kDim = md::kDim;        // 3072
constexpr std::int64_t kFfn = md::kFfnDim;     // 8192
constexpr std::int64_t kHead = md::kHeadDim;   // 128

BlockSpec spec_of(int block, BlockScale scale) {
  BlockSpec s;
  s.block = block;
  s.scale = scale;
  s.value_bits = 8;
  s.residual_bits = 0;
  s.range = 127.0f;
  return s;
}

// A Tensor view over `p` for tests that only read the views' fields (never the storage).
Tensor fake(void* p, DType dt, std::initializer_list<std::int64_t> shape, mi::Device dev = mi::Device::kCUDA) {
  return Tensor::view(p, dt, dev, shape);
}

Tensor dev_view(void* p, weights::DType dt, const std::vector<std::int64_t>& shape, mi::Device dev) {
  return Tensor::view(p, weights::to_engine_dtype(dt), dev, shape.data(), static_cast<int>(shape.size()));
}

std::int64_t numel(const std::vector<std::int64_t>& shape) {
  std::int64_t n = 1;
  for (std::int64_t d : shape) n *= d;
  return n;
}

double half_to_float(std::uint16_t h) { return __half2float(__ushort_as_half(h)); }
std::uint16_t f16_bits(float f) { return __half_as_ushort(__float2half_rn(f)); }

// ---- Operands fields (host; no storage is dereferenced) -----------------------------------------------------------

TEST(DitBlock, OperandsFields) {
  std::int8_t w[3 * 128]{};
  std::int8_t xq[128]{};
  float xs[4]{};
  std::uint16_t scale[3 * 128]{};
  std::uint8_t frac[3 * 128]{};
  std::uint8_t residual[3 * 128]{};
  std::uint16_t residual_scale[3 * 128]{};
  float row[3 * 128]{};

  // f16 block step: the whole [nb, n] plane is w_frac, no row scale.
  {
    md::BlockLinear l;
    l.spec = spec_of(64, BlockScale::kF16);
    l.n = 64;
    l.k = 128;
    l.w = fake(w, DType::kI8, {64, 128});
    l.scale = fake(scale, DType::kF16, {2, 64});
    const mi::kernels::quant::Int8Operands op = md::block_operands(l, xq, 128, xs, 3);
    EXPECT_EQ(op.w, w);
    EXPECT_EQ(op.w_frac, static_cast<const void*>(scale));
    EXPECT_EQ(op.w_scale, nullptr);
    EXPECT_EQ(op.w_row_scale, nullptr);
    EXPECT_EQ(op.block, 64);
    EXPECT_EQ(op.frac_kind, 0);
    EXPECT_EQ(op.value_bits, 8);
    EXPECT_EQ(op.frac_parts, 1);
    EXPECT_EQ(op.frac_rows, 0);
    EXPECT_EQ(op.n, 64);
    EXPECT_EQ(op.k, 128);
    EXPECT_EQ(op.m, 3);
  }
  // rel8: U8 fractions plus the F16 row step.
  {
    md::BlockLinear l;
    l.spec = spec_of(64, BlockScale::kRel8);
    l.n = 64;
    l.k = 128;
    l.w = fake(w, DType::kI8, {64, 128});
    l.scale = fake(scale, DType::kF16, {64});
    l.frac = fake(frac, DType::kU8, {2, 64});
    const mi::kernels::quant::Int8Operands op = md::block_operands(l, xq, 128, xs, 1);
    EXPECT_EQ(op.w_frac, static_cast<const void*>(frac));
    EXPECT_EQ(op.w_row_scale, scale);
    EXPECT_EQ(op.w_scale, nullptr);
    EXPECT_EQ(op.frac_kind, 1);
  }
  // rel4: output-row-major nibbles, F16 row step, never part-major.
  {
    md::BlockLinear l;
    l.spec = spec_of(64, BlockScale::kRel4);
    l.n = 64;
    l.k = 128;
    l.parts = 3;  // a fused qkv rel4 still passes frac_parts = 1
    l.w = fake(w, DType::kI8, {64, 128});
    l.scale = fake(scale, DType::kF16, {64});
    l.frac = fake(frac, DType::kU8, {64, 1});
    const mi::kernels::quant::Int8Operands op = md::block_operands(l, xq, 128, xs, 2);
    EXPECT_EQ(op.w_frac, static_cast<const void*>(frac));
    EXPECT_EQ(op.w_row_scale, scale);
    EXPECT_EQ(op.frac_kind, 2);
    EXPECT_EQ(op.frac_parts, 1);
    EXPECT_EQ(op.frac_rows, 0);
  }
  // kRow: the legacy per-row float scale path; no block fields.
  {
    md::BlockLinear l;
    l.spec = spec_of(64, BlockScale::kRow);
    l.n = 64;
    l.k = 128;
    l.w = fake(w, DType::kI8, {64, 128});
    l.scale = fake(scale, DType::kF16, {64});
    l.row_scale_f32 = fake(row, DType::kF32, {64});
    const mi::kernels::quant::Int8Operands op = md::block_operands(l, xq, 128, xs, 3);
    EXPECT_EQ(op.w_frac, nullptr);
    EXPECT_EQ(op.w_scale, row);
    EXPECT_EQ(op.w_row_scale, nullptr);
    EXPECT_EQ(op.block, 0);
    EXPECT_EQ(op.frac_kind, 0);
    EXPECT_EQ(op.frac_parts, 1);
  }
  // A fused qkv: the whole [3n, k] weight and part-major sidecars, frac_parts = 3, frac_rows = rows per part.
  {
    md::BlockLinear l;
    l.spec = spec_of(64, BlockScale::kRel8);
    l.n = 3 * 64;
    l.k = 128;
    l.parts = 3;
    l.rows = 64;
    l.w = fake(w, DType::kI8, {3 * 64, 128});
    l.scale = fake(scale, DType::kF16, {3 * 64});
    l.frac = fake(frac, DType::kU8, {3 * 2, 64});
    const mi::kernels::quant::Int8Operands op = md::block_operands(l, xq, 128, xs, 3);
    EXPECT_EQ(op.n, 3 * 64);
    EXPECT_EQ(op.frac_parts, 3);
    EXPECT_EQ(op.frac_rows, 64);
    EXPECT_EQ(op.w_frac, static_cast<const void*>(frac));
  }
  // The block tensors mark the block, and nothing else.
  md::BlockTensors b;
  EXPECT_FALSE(b.block());
  EXPECT_FALSE(b.quantized());
  b.o_blk = md::BlockLinear{};
  b.o_blk.w = fake(w, DType::kI8, {64, 128});
  EXPECT_TRUE(b.block());
  EXPECT_TRUE(b.quantized());
}

// ---- block_front and block_views (fake CUDA pointers; the layout checks are what is tested) -----------------------

struct SynthIndex {
  mi::quant::QuantIndex qi;
  std::vector<std::byte> storage;
  weights::TensorMap map;
  std::int64_t nb = 0;
};

// A one-block index (block 0) with the six DiT linears stored as `spec`, laid out for upload exactly as block_front
// orders it. The tensors are never read: block_views checks names, dtypes, shapes, contiguity and alignment.
SynthIndex synth_index(const BlockSpec& spec) {
  SynthIndex out;
  const std::int64_t nb = kDim / spec.block;
  out.nb = nb;
  const char* parts[3] = {"proj.q", "proj.k", "proj.v"};
  const struct {
    const char* name;
    std::int64_t n, k;
  } linears[] = {{"proj.o", kDim, kDim},
                 {"proj.ffn_up_gate", 2 * kFfn, kDim},
                 {"proj.ffn_down", kDim, kFfn}};

  weights::WeightGroup g;
  g.component = weights::Component::kTransformer;
  g.name = "block.0";
  auto add = [&](const std::string& name, weights::DType dt, std::vector<std::int64_t> shape) {
    weights::IndexedTensor t;
    t.name = name;
    t.dtype = dt;
    t.shape = std::move(shape);
    t.nbytes = static_cast<std::uint64_t>(numel(t.shape)) * weights::dtype_size(dt);
    g.tensors.push_back(std::move(t));
  };
  auto add_linear = [&](const std::string& module, std::int64_t n, std::int64_t k) {
    out.qi.specs.emplace(module, mi::quant::QuantSpec::int8_block(spec));
    add(module + ".weight", weights::DType::kI8, {n, k});
    if (spec.scale == BlockScale::kF16) {
      add(module + ".weight_scale", weights::DType::kF16, {k / spec.block, n});
    } else {
      add(module + ".weight_scale", weights::DType::kF16, {n});
    }
    if (spec.scale == BlockScale::kRel8) add(module + ".weight_scale_rel", weights::DType::kU8, {k / spec.block, n});
    if (spec.scale == BlockScale::kRel4) add(module + ".weight_scale_rel", weights::DType::kU8, {n, (k / spec.block + 1) / 2});
    if (spec.residual_bits > 0) {
      add(module + ".weight_residual", weights::DType::kU8, {n, (k * spec.residual_bits + 7) / 8});
      add(module + ".weight_residual_scale", weights::DType::kF16, {k / spec.block, n});
    }
  };
  for (const char* part : parts) add_linear(std::string("layers.0.") + part, kDim, kDim);
  for (const auto& l : linears) add_linear(std::string("layers.0.") + l.name, l.n, l.k);
  add("layers.0.norm1.weight", weights::DType::kBF16, {kDim});
  add("layers.0.norm2.weight", weights::DType::kBF16, {kDim});
  add("layers.0.q_norm.weight", weights::DType::kBF16, {kHead});
  add("layers.0.k_norm.weight", weights::DType::kBF16, {kHead});
  for (auto& t : g.tensors) t.file = 0;

  // The upload order: block_front then everything else, packed back to back on a 256-byte boundary (as the runtime
  // upload does). Every DiT tensor size is a multiple of 16, so each view stays aligned.
  const std::vector<std::string> front = md::detail::block_front(0, &out.qi);
  std::vector<weights::IndexedTensor> ordered;
  for (const std::string& name : front) {
    const auto it = std::find_if(g.tensors.begin(), g.tensors.end(), [&](const auto& t) { return t.name == name; });
    if (it == g.tensors.end()) throw std::runtime_error("block_front names a tensor the group lacks: " + name);
    ordered.push_back(*it);
  }
  for (const auto& t : g.tensors) {
    if (std::find(front.begin(), front.end(), t.name) == front.end()) ordered.push_back(t);
  }
  std::uint64_t total = 0;
  for (const auto& t : ordered) total += t.nbytes;
  out.storage.assign(static_cast<std::size_t>(total) + 256, std::byte{0});
  auto* base = reinterpret_cast<std::byte*>((reinterpret_cast<std::uintptr_t>(out.storage.data()) + 255) & ~std::uintptr_t{255});
  std::uint64_t off = 0;
  out.qi.index.groups.push_back(g);
  for (int i = 1; i < md::kNumBlocks; ++i) {
    weights::WeightGroup empty;
    empty.component = weights::Component::kTransformer;
    empty.name = "block." + std::to_string(i);
    out.qi.index.groups.push_back(std::move(empty));
  }
  for (const auto& t : ordered) {
    out.map.emplace(t.name, dev_view(base + off, t.dtype, t.shape, mi::Device::kCUDA));
    off += t.nbytes;
  }
  return out;
}

TEST(DitBlock, FrontOrderAndViews) {
  const BlockSpec spec = spec_of(64, BlockScale::kRel8);
  SynthIndex s = synth_index(spec);
  const std::vector<std::string> front = md::detail::block_front(0, &s.qi);
  // q, k, v weights first; then each sidecar part by part, so every part-major array is contiguous across the parts.
  const std::vector<std::string> want = {"layers.0.proj.q.weight", "layers.0.proj.k.weight", "layers.0.proj.v.weight",
                                         "layers.0.proj.q.weight_scale", "layers.0.proj.k.weight_scale",
                                         "layers.0.proj.v.weight_scale", "layers.0.proj.q.weight_scale_rel",
                                         "layers.0.proj.k.weight_scale_rel", "layers.0.proj.v.weight_scale_rel"};
  EXPECT_EQ(front, want);

  const md::BlockTensors b = md::detail::block_views(0, s.map, &s.qi);
  ASSERT_TRUE(b.block());
  EXPECT_TRUE(b.quantized());
  EXPECT_FALSE(b.qkv_split);
  ASSERT_FALSE(b.qkv_blk.empty());
  EXPECT_EQ(b.qkv_blk.n, 3 * kDim);
  EXPECT_EQ(b.qkv_blk.k, kDim);
  EXPECT_EQ(b.qkv_blk.parts, 3);
  EXPECT_EQ(b.qkv_blk.rows, kDim);
  EXPECT_EQ(b.qkv_blk.spec, spec);
  // rel8: the fraction is part-major [3 * nb, dim], the row step output-row major [3 * dim].
  EXPECT_EQ(b.qkv_blk.scale.dim(0), 3 * kDim);
  EXPECT_EQ(b.qkv_blk.frac.dim(0), 3 * s.nb);
  EXPECT_EQ(b.qkv_blk.frac.dim(1), kDim);
  EXPECT_EQ(b.qkv_blk.w.dim(0), 3 * kDim);
  EXPECT_EQ(b.qkv_blk.w.dim(1), kDim);
  const mi::kernels::quant::Int8Operands op = md::block_operands(b.qkv_blk, nullptr, 0, nullptr, 1);
  EXPECT_EQ(op.frac_parts, 3);
  EXPECT_EQ(op.frac_rows, kDim);
  EXPECT_EQ(op.frac_kind, 1);
  EXPECT_EQ(op.w_frac, b.qkv_blk.frac.data);

  ASSERT_FALSE(b.o_blk.empty());
  EXPECT_EQ(b.o_blk.n, kDim);
  EXPECT_EQ(b.o_blk.k, kDim);
  EXPECT_EQ(b.o_blk.parts, 1);
  EXPECT_EQ(b.o_blk.scale.numel(), kDim);
  EXPECT_EQ(b.o_blk.frac.dim(0), s.nb);
  EXPECT_EQ(b.up_gate_blk.w.dim(0), 2 * kFfn);
  EXPECT_EQ(b.up_gate_blk.w.dim(1), kDim);
  EXPECT_EQ(b.down_blk.w.dim(0), kDim);
  EXPECT_EQ(b.down_blk.w.dim(1), kFfn);

  // The block sidecars are group tensors already: block_device_bytes and host_bytes count them, and the kRow row-scale
  // reservation sees the F16 [n] row steps.
  const std::size_t weights = static_cast<std::size_t>(3 * kDim * kDim + kDim * kDim + 2 * kFfn * kDim + kDim * kFfn);
  EXPECT_GT(md::BlockWeights::block_device_bytes(s.qi.index), weights);
  md::Residency pinned;
  pinned.resident_blocks = 0;
  pinned.source = md::StreamSource::kHostPinned;
  EXPECT_GT(md::BlockWeights::host_bytes(s.qi.index, pinned), weights);
  EXPECT_GT(md::BlockWeights::row_scale_f32_bytes(s.qi.index), 0u);
}

TEST(DitBlock, ViewsOfEveryBlockScale) {
  for (const BlockScale scale : {BlockScale::kF16, BlockScale::kRel8, BlockScale::kRel4, BlockScale::kRow}) {
    SCOPED_TRACE(mi::quant::block_scale_name(scale));
    SynthIndex s = synth_index(spec_of(64, scale));
    std::map<std::string, Tensor> row;
    if (scale == BlockScale::kRow) {
      // The kRow linears' F32 row scale, as BlockWeights keeps it: one per part, back to back for the fused concat.
      std::vector<float> f32(static_cast<std::size_t>(3 * kDim));
      std::vector<float> f32o(static_cast<std::size_t>(kDim));
      for (float& v : f32) v = 0.5f;
      for (float& v : f32o) v = 0.5f;
      row.emplace("layers.0.proj.q", fake(f32.data() + 0 * kDim, DType::kF32, {kDim}));
      row.emplace("layers.0.proj.k", fake(f32.data() + 1 * kDim, DType::kF32, {kDim}));
      row.emplace("layers.0.proj.v", fake(f32.data() + 2 * kDim, DType::kF32, {kDim}));
      row.emplace("layers.0.proj.o", fake(f32o.data(), DType::kF32, {kDim}));
      static std::vector<float> up(static_cast<std::size_t>(2 * kFfn)), down(static_cast<std::size_t>(kDim));
      for (float& v : up) v = 0.5f;
      for (float& v : down) v = 0.5f;
      row.emplace("layers.0.proj.ffn_up_gate", fake(up.data(), DType::kF32, {2 * kFfn}));
      row.emplace("layers.0.proj.ffn_down", fake(down.data(), DType::kF32, {kDim}));
    }
    const md::BlockTensors b = md::detail::block_views(0, s.map, &s.qi, scale == BlockScale::kRow ? &row : nullptr);
    ASSERT_TRUE(b.block());
    const mi::kernels::quant::Int8Operands op =
        md::block_operands(b.qkv_blk, nullptr, 0, nullptr, 1);
    if (scale == BlockScale::kF16) {
      EXPECT_EQ(op.frac_kind, 0);
      EXPECT_EQ(op.w_row_scale, nullptr);
      EXPECT_EQ(op.frac_parts, 3);
      EXPECT_EQ(b.qkv_blk.scale.dim(0), 3 * s.nb);
    } else if (scale == BlockScale::kRel8) {
      EXPECT_EQ(op.frac_kind, 1);
      EXPECT_NE(op.w_row_scale, nullptr);
      EXPECT_EQ(op.frac_parts, 3);
      EXPECT_EQ(b.qkv_blk.scale.dim(0), 3 * kDim);
      EXPECT_EQ(b.qkv_blk.frac.dim(0), 3 * s.nb);
    } else if (scale == BlockScale::kRel4) {
      EXPECT_EQ(op.frac_kind, 2);
      EXPECT_EQ(op.frac_parts, 1);
      EXPECT_EQ(b.qkv_blk.frac.dim(0), 3 * kDim);
      EXPECT_EQ(b.qkv_blk.frac.dim(1), (s.nb + 1) / 2);
    } else {
      EXPECT_EQ(op.w_frac, nullptr);
      EXPECT_NE(op.w_scale, nullptr);
      EXPECT_EQ(b.qkv_blk.row_scale_f32.numel(), 3 * kDim);
      EXPECT_EQ(b.qkv_blk.scale.dim(0), 3 * kDim);
    }
    // A kRow block linear without its F32 row scale is refused by name.
    if (scale == BlockScale::kRow) {
      try {
        md::detail::block_views(0, s.map, &s.qi);
        ADD_FAILURE() << "a kRow linear without its F32 row scale was accepted";
      } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("row"), std::string::npos) << e.what();
      }
    }
  }
}

// ---- Converter -> loader -> view -> operands on a small synthetic bf16 DiT --------------------------------------

struct T {
  std::string name;
  weights::DType dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> data;
};

template <typename V>
T make(std::string name, weights::DType d, std::vector<std::int64_t> shape, const std::vector<V>& v) {
  T t{std::move(name), d, std::move(shape), {}};
  t.data.resize(v.size() * sizeof(V));
  std::memcpy(t.data.data(), v.data(), t.data.size());
  return t;
}

void write_st(const fs::path& path, const std::vector<T>& ts) {
  std::string h = "{";
  std::uint64_t off = 0;
  for (const T& t : ts) {
    if (h.size() > 1) h += ",";
    h += "\"" + t.name + "\":{\"dtype\":\"" + weights::dtype_name(t.dtype) + "\",\"shape\":[";
    for (std::size_t i = 0; i < t.shape.size(); ++i) h += (i ? "," : "") + std::to_string(t.shape[i]);
    h += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.data.size()) + "]}";
    off += t.data.size();
  }
  h += "}";
  h.append((8 - h.size() % 8) % 8, ' ');
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  const std::uint64_t len = h.size();
  for (int i = 0; i < 8; ++i) out.put(static_cast<char>((len >> (8 * i)) & 0xFF));
  out.write(h.data(), static_cast<std::streamsize>(h.size()));
  for (const T& t : ts) out.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
}

std::vector<std::uint16_t> rand_bf16(std::size_t n, std::uint32_t seed) {
  std::uint32_t x = seed;
  std::vector<std::uint16_t> v(n);
  for (auto& b : v) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    b = static_cast<std::uint16_t>(0x3C00 | (x & 0x3FF));  // 1.0 .. 2.0, exact bf16
  }
  return v;
}

// The tiny one-block DiT from test_quant_block: six [kD, kD] linears (the converter takes any shapes with
// any_model_shapes), the norms block_views needs, and the globals a DiT index keeps.
std::vector<T> tiny_dit(std::int64_t kd) {
  std::vector<T> ts;
  std::uint32_t seed = 100;
  for (const char* name : {"proj.q", "proj.k", "proj.v", "proj.o", "proj.ffn_up_gate", "proj.ffn_down"}) {
    ts.push_back(make(std::string("layers.0.") + name + ".weight", weights::DType::kBF16, {kd, kd},
                      rand_bf16(static_cast<std::size_t>(kd * kd), seed++)));
  }
  ts.push_back(make("layers.0.norm1.weight", weights::DType::kBF16, {kd}, rand_bf16(static_cast<std::size_t>(kd), seed++)));
  ts.push_back(make("layers.0.norm2.weight", weights::DType::kBF16, {kd}, rand_bf16(static_cast<std::size_t>(kd), seed++)));
  ts.push_back(make("layers.0.q_norm.weight", weights::DType::kBF16, {kHead}, rand_bf16(static_cast<std::size_t>(kHead), seed++)));
  ts.push_back(make("layers.0.k_norm.weight", weights::DType::kBF16, {kHead}, rand_bf16(static_cast<std::size_t>(kHead), seed++)));
  return ts;
}

TEST(DitBlock, ConverterLoaderViewOperands) {
  const mi::testing::AnyModelShapes any_shapes;
  const std::int64_t kd = 256;  // one ConvRot group
  mi::testing::TempDir dir("dit_block_convert");
  write_st(dir.path() / "transformer" / "diffusion_pytorch_model.safetensors", tiny_dit(kd));
  const BlockSpec spec = spec_of(64, BlockScale::kRel8);
  mi::quant::ConvertOptions opt;
  opt.block = spec;
  opt.threads = 2;
  const fs::path out = dir.path() / "block.safetensors";
  const mi::quant::ConvertStats st = mi::quant::convert(dir.path(), out, opt);
  ASSERT_EQ(st.block, 6);

  const mi::quant::QuantModel model = mi::quant::open_quant_model(out);
  const mi::quant::QuantIndex qi = mi::quant::to_model_index(model);
  EXPECT_TRUE(md::has_block_linears(&qi));
  EXPECT_TRUE(md::has_quantized_linears(&qi));
  EXPECT_FALSE(md::has_int4_linears(&qi));
  EXPECT_DOUBLE_EQ(md::int8_block_gemm_fraction(&qi), 1.0);  // every block GEMM of the tiny file is int8_block
  EXPECT_DOUBLE_EQ(md::int8_gemm_fraction(&qi), 0.0);
  EXPECT_NE(md::describe_linears(&qi).find("int8_block"), std::string::npos);
  const weights::WeightGroup* group = qi.index.find_group(weights::Component::kTransformer, "block.0");
  ASSERT_NE(group, nullptr);
  weights::ReaderCache readers(qi.index, false);
  const weights::HostGroup host = weights::load_group_to_host(readers, *group);

  std::int8_t xq[256]{};
  float xs[1]{};
  for (const char* part : {"proj.q", "proj.k", "proj.v", "proj.o", "proj.ffn_up_gate", "proj.ffn_down"}) {
    const std::string module = std::string("layers.0.") + part;
    SCOPED_TRACE(module);
    const mi::quant::QuantWeights v = mi::quant::view(qi, host.tensors, module, mi::quant::QuantSpec::int8_block(spec));
    const md::BlockLinear l = md::detail::block_linear(module, v);
    EXPECT_EQ(l.spec, spec);
    EXPECT_EQ(l.n, kd);
    EXPECT_EQ(l.k, kd);
    EXPECT_EQ(l.parts, 1);
    EXPECT_EQ(l.nb(), kd / spec.block);
    EXPECT_EQ(l.scale.numel(), kd);
    ASSERT_NE(l.frac.data, nullptr);
    const mi::kernels::quant::Int8Operands op = md::block_operands(l, xq, 256, xs, 1);
    EXPECT_EQ(op.w, v.weight);
    EXPECT_EQ(op.w_frac, v.block_frac);
    EXPECT_EQ(op.w_row_scale, v.block_scale_f16);
    EXPECT_EQ(op.w_scale, nullptr);
    EXPECT_EQ(op.block, spec.block);
    EXPECT_EQ(op.frac_kind, 1);
    EXPECT_EQ(op.value_bits, 8);
    EXPECT_EQ(op.n, kd);
    EXPECT_EQ(op.k, kd);
  }
}

// ---- Small block GEMM against a host reference (Volta only) -------------------------------------------------------

#if MOSSINFER_HAVE_SM70
namespace {

struct Gpu {
  void* p = nullptr;
  std::size_t bytes = 0;
  const char* name = "?";
  Gpu() = default;
  explicit Gpu(std::size_t n, const char* what = "?") : bytes(n == 0 ? 1 : n), name(what) {
    MI_CUDA_CHECK(cudaMalloc(&p, bytes));
  }
  ~Gpu() {
    if (p != nullptr) cudaFree(p);
  }
  Gpu(const Gpu&) = delete;
  Gpu& operator=(const Gpu&) = delete;
  template <typename T>
  void upload(const std::vector<T>& v) {
    if (v.empty()) throw std::runtime_error("Gpu::upload: empty vector");
    if (v.size() * sizeof(T) > bytes) {
      throw std::runtime_error(std::string("Gpu::upload ") + name + ": " + std::to_string(v.size() * sizeof(T)) +
                               " bytes into a " + std::to_string(bytes) + "-byte allocation");
    }
    MI_CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
};

struct HostCase {
  int m = 0, n = 0, k = 0, block = 64;
  std::int64_t ldx = 0;
  std::vector<std::int8_t> x, w;
  std::vector<float> xs;
  std::vector<std::uint16_t> scale_f16, row_f16;
  std::vector<std::uint8_t> frac8;
  std::vector<float> row_f32;
};

std::vector<std::uint16_t> host_gemm(const HostCase& h, bool row_scale) {
  const int nb = h.k / h.block;
  std::vector<std::uint16_t> out(static_cast<std::size_t>(h.m * h.n));
  for (int r = 0; r < h.m; ++r) {
    for (int col = 0; col < h.n; ++col) {
      float acc = 0.0f;
      if (row_scale) {
        int dot = 0;
        for (int c = 0; c < h.k; ++c) dot += static_cast<int>(h.x[static_cast<std::size_t>(r * h.ldx + c)]) * h.w[static_cast<std::size_t>(col * h.k + c)];
        // dequant(acc, x_scale, row_scale): ((acc * x_scale) * row_scale).
        const float y = (static_cast<float>(dot) * h.xs[static_cast<std::size_t>(r)]) * h.row_f32[static_cast<std::size_t>(col)];
        out[static_cast<std::size_t>(r * h.n + col)] = mi::quant::float_to_bf16(y);
        continue;
      }
      for (int b = 0; b < nb; ++b) {
        int dot = 0;
        for (int c = 0; c < h.block; ++c) {
          const int kk = b * h.block + c;
          dot += static_cast<int>(h.x[static_cast<std::size_t>(r * h.ldx + kk)]) * h.w[static_cast<std::size_t>(col * h.k + kk)];
        }
        const bool rel8 = !h.frac8.empty();
        const float f = rel8 ? static_cast<float>(h.frac8[static_cast<std::size_t>(b * h.n + col)]) / 255.0f
                             : static_cast<float>(half_to_float(h.scale_f16[static_cast<std::size_t>(b * h.n + col)]));
        acc = std::fmaf(static_cast<float>(dot), f, acc);
      }
      const float ws = h.frac8.empty() ? 1.0f : static_cast<float>(half_to_float(h.row_f16[static_cast<std::size_t>(col)]));
      const float y = (acc * h.xs[static_cast<std::size_t>(r)]) * ws;
      out[static_cast<std::size_t>(r * h.n + col)] = mi::quant::float_to_bf16(y);
    }
  }
  return out;
}

}  // namespace

TEST(DitBlock, SmallBlockGemmMatchesHost) {
  if (!mi::kernels::sm70::volta()) GTEST_SKIP() << "needs a Volta device and the sm_70 block GEMM";
  HostCase h;
  h.m = 3;
  h.n = 64;
  h.k = 256;
  h.block = 64;
  h.ldx = 256;
  std::uint32_t seed = 7;
  auto rnd = [&] {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
  };
  h.x.resize(static_cast<std::size_t>(h.m * h.ldx));
  h.w.resize(static_cast<std::size_t>(h.n * h.k));
  for (auto& v : h.x) v = static_cast<std::int8_t>(static_cast<int>(rnd() % 255) - 127);
  for (auto& v : h.w) v = static_cast<std::int8_t>(static_cast<int>(rnd() % 255) - 127);
  h.xs.resize(static_cast<std::size_t>(h.m));
  for (int r = 0; r < h.m; ++r) h.xs[static_cast<std::size_t>(r)] = 0.01f * static_cast<float>(r + 1);

  for (const BlockScale scale : {BlockScale::kF16, BlockScale::kRel8}) {
    const int nb = h.k / h.block;
    h.scale_f16.assign(static_cast<std::size_t>(nb * h.n), 0);
    h.frac8.clear();
    h.row_f16.clear();
    h.row_f32.clear();
    for (int c = 0; c < h.n; ++c) {
      for (int b = 0; b < nb; ++b) {
        const float f = 0.0005f * static_cast<float>((c % 5) + 1) * static_cast<float>((b % 3) + 1);
        if (scale == BlockScale::kF16) h.scale_f16[static_cast<std::size_t>(b * h.n + c)] = f16_bits(f);
      }
      if (scale == BlockScale::kRel8) {
        if (h.row_f16.empty()) {
          h.row_f16.resize(static_cast<std::size_t>(h.n));
          h.frac8.resize(static_cast<std::size_t>(nb * h.n));
        }
        h.row_f16[static_cast<std::size_t>(c)] = f16_bits(0.02f * static_cast<float>(c % 7 + 1));
      }
    }
    if (scale == BlockScale::kRel8) {
      for (std::size_t i = 0; i < h.frac8.size(); ++i) h.frac8[i] = static_cast<std::uint8_t>(rnd() % 256);
    }

    Gpu dw(static_cast<std::size_t>(h.w.size()), "w"), dx(static_cast<std::size_t>(h.x.size()), "x");
    Gpu dxs(static_cast<std::size_t>(h.xs.size() * sizeof(float)), "xs");
    Gpu dscale(static_cast<std::size_t>(std::max<std::size_t>(h.scale_f16.size(), h.row_f16.size()) * sizeof(std::uint16_t)), "scale");
    Gpu dfrac(static_cast<std::size_t>(std::max<std::size_t>(h.frac8.size(), 1)), "frac");
    Gpu dout(static_cast<std::size_t>(h.m * (h.n + 8) * sizeof(std::uint16_t)), "out");
    dw.upload(h.w);
    dx.upload(h.x);
    dxs.upload(h.xs);
    if (scale == BlockScale::kF16) {
      dscale.upload(h.scale_f16);
    } else {
      dscale.upload(h.row_f16);
    }
    if (!h.frac8.empty()) dfrac.upload(h.frac8);

    md::BlockLinear l;
    l.spec = spec_of(h.block, scale);
    l.n = h.n;
    l.k = h.k;
    l.w = Tensor::view(dw.p, DType::kI8, mi::Device::kCUDA, {h.n, h.k});
    if (scale == BlockScale::kF16) {
      l.scale = Tensor::view(dscale.p, DType::kF16, mi::Device::kCUDA, {nb, h.n});
    } else {
      l.scale = Tensor::view(dscale.p, DType::kF16, mi::Device::kCUDA, {h.n});
      l.frac = Tensor::view(dfrac.p, DType::kU8, mi::Device::kCUDA, {nb, h.n});
    }
    const std::int64_t ldo = h.n + 8;
    mi::kernels::quant::int8_gemm(md::block_operands(l, static_cast<const std::int8_t*>(dx.p), h.ldx, static_cast<const float*>(dxs.p), h.m),
                                  nullptr, static_cast<__nv_bfloat16*>(dout.p), ldo, nullptr);
    MI_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::uint16_t> got(static_cast<std::size_t>(h.m * ldo));
    MI_CUDA_CHECK(cudaMemcpy(got.data(), dout.p, got.size() * 2, cudaMemcpyDeviceToHost));
    const std::vector<std::uint16_t> want = host_gemm(h, false);
    for (int r = 0; r < h.m; ++r) {
      for (int c = 0; c < h.n; ++c) {
        EXPECT_EQ(got[static_cast<std::size_t>(r * ldo + c)], want[static_cast<std::size_t>(r * h.n + c)])
            << mi::quant::block_scale_name(scale) << " row " << r << " col " << c;
      }
    }
  }
}

TEST(DitBlock, SmallRowScaleGemmMatchesHost) {
  if (!mi::kernels::sm70::volta()) GTEST_SKIP() << "needs a Volta device";
  HostCase h;
  h.m = 3;
  h.n = 64;
  h.k = 256;
  h.block = 64;
  h.ldx = 256;
  std::uint32_t seed = 11;
  auto rnd = [&] {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
  };
  h.x.resize(static_cast<std::size_t>(h.m * h.ldx));
  h.w.resize(static_cast<std::size_t>(h.n * h.k));
  for (auto& v : h.x) v = static_cast<std::int8_t>(static_cast<int>(rnd() % 255) - 127);
  for (auto& v : h.w) v = static_cast<std::int8_t>(static_cast<int>(rnd() % 255) - 127);
  h.xs.resize(static_cast<std::size_t>(h.m));
  for (int r = 0; r < h.m; ++r) h.xs[static_cast<std::size_t>(r)] = 0.01f * static_cast<float>(r + 1);
  h.row_f16.resize(static_cast<std::size_t>(h.n));
  h.row_f32.resize(static_cast<std::size_t>(h.n));
  for (int c = 0; c < h.n; ++c) {
    h.row_f16[static_cast<std::size_t>(c)] = f16_bits(0.02f * static_cast<float>(c % 7 + 1));
    h.row_f32[static_cast<std::size_t>(c)] = static_cast<float>(half_to_float(h.row_f16[static_cast<std::size_t>(c)]));
  }
  Gpu dw(static_cast<std::size_t>(h.w.size())), dx(static_cast<std::size_t>(h.x.size()));
  Gpu dxs(static_cast<std::size_t>(h.xs.size() * sizeof(float)));
  Gpu dscale(static_cast<std::size_t>(h.row_f16.size() * 2));
  Gpu drow(static_cast<std::size_t>(h.row_f32.size() * sizeof(float)));
  Gpu dout(static_cast<std::size_t>(h.m * (h.n + 8) * 2));
  dw.upload(h.w);
  dx.upload(h.x);
  dxs.upload(h.xs);
  dscale.upload(h.row_f16);
  drow.upload(h.row_f32);

  md::BlockLinear l;
  l.spec = spec_of(h.block, BlockScale::kRow);
  l.n = h.n;
  l.k = h.k;
  l.w = Tensor::view(dw.p, DType::kI8, mi::Device::kCUDA, {h.n, h.k});
  l.scale = Tensor::view(dscale.p, DType::kF16, mi::Device::kCUDA, {h.n});
  l.row_scale_f32 = Tensor::view(drow.p, DType::kF32, mi::Device::kCUDA, {h.n});
  const std::int64_t ldo = h.n + 8;
  mi::kernels::quant::int8_gemm(
      md::block_operands(l, static_cast<const std::int8_t*>(dx.p), h.ldx, static_cast<const float*>(dxs.p), h.m), nullptr,
      static_cast<__nv_bfloat16*>(dout.p), ldo, nullptr);
  MI_CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<std::uint16_t> got(static_cast<std::size_t>(h.m * ldo));
  MI_CUDA_CHECK(cudaMemcpy(got.data(), dout.p, got.size() * 2, cudaMemcpyDeviceToHost));
  const std::vector<std::uint16_t> want = host_gemm(h, true);
  for (int r = 0; r < h.m; ++r) {
    for (int c = 0; c < h.n; ++c) {
      EXPECT_EQ(got[static_cast<std::size_t>(r * ldo + c)], want[static_cast<std::size_t>(r * h.n + c)])
          << "row " << r << " col " << c;
    }
  }
}
#endif  // MOSSINFER_HAVE_SM70

}  // namespace
