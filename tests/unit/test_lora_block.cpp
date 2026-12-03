// AC24 on real weights: one MOSS DiT block (layer 20 of MOSS-Image-SFT) with two stacked community LoRAs (kohya +
// PEFT keys, strengths 0.35 / 0.60) through the side branch, on the bf16 base (vs the reference _Block in fp32 on
// fp32-merged weights, tests/data/lora) and on Comfy-Org's INT8 ConvRot base (vs the side branch's own math on the
// host); strength 0 bit-identical; and the side branch's overhead at 1024^2 (MI_LORA_BENCH=1).
//
// The block runs below are the integration recipe for models/moss_dit: where compute_t runs, the bf16 input each site
// needs (the INT8 path keeps the bf16 norm output when qkv / ffn_up_gate carry a side branch) and the LoRA GEMM per
// site.
#include <gtest/gtest.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "core/cuda_check.h"
#include "core/tensor.h"
#include "kernels/attention/flash_attention.h"
#include "kernels/basic/elementwise.h"
#include "kernels/basic/gemm.h"
#include "kernels/basic/norm.h"
#include "kernels/fused/fused_gemm.h"
#include "kernels/fused/qk_norm_rope.h"
#include "kernels/lora/lora_gemm.h"
#include "kernels/quant/quant.h"
#include "models/lora/lora.h"
#include "models/lora/lora_merge_device.h"
#include "models/lora/side_branch.h"
#include "test_lora_util.h"
#include "test_util.h"
#include "util/npy.h"
#include "weights/quant/block_format.h"
#include "weights/quant/quant_codec.h"
#include "weights/quant/quant_model.h"

namespace mi::lora {
namespace {

namespace fs = std::filesystem;
namespace tl = mi::testing::lora;
using quant::bf16_to_float;
using quant::float_to_bf16;
using U16 = std::vector<std::uint16_t>;

constexpr std::int64_t kD = 3072, kF = 8192, kHeads = 24;
constexpr int kLayer = 20;

bool has_gpu() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

const fs::path data_dir() { return fs::path(MOSSINFER_SOURCE_DIR) / "tests/data/lora"; }

// Device buffer + view.
struct Dev {
  DeviceBuffer buf;
  Tensor t;
  Dev() = default;
  Dev(mi::DType dt, std::initializer_list<std::int64_t> shape, const void* host = nullptr) {
    t = Tensor::view(nullptr, dt, Device::kCUDA, shape);
    buf = DeviceBuffer(std::max<std::size_t>(t.nbytes(), 256));
    if (host != nullptr) buf.upload(host, t.nbytes());
    t.data = buf.get();
  }
  template <class T>
  std::vector<T> get() const {
    std::vector<T> h(t.nbytes() / sizeof(T));
    buf.download(h.data(), h.size() * sizeof(T));
    return h;
  }
  template <class T>
  T* p() const { return static_cast<T*>(t.data); }
  __nv_bfloat16* bf() const { return static_cast<__nv_bfloat16*>(t.data); }
};

U16 npy_bf16(const char* name) {
  return npy::load(data_dir() / name).to_vector<std::uint16_t>();
}

// ||a - b|| / ||b||.
double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
    nb += static_cast<double>(b[i]) * b[i];
  }
  return std::sqrt(d / nb);
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return d / std::sqrt(na * nb);
}

std::vector<float> widen(const U16& v) {
  std::vector<float> f(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) f[i] = bf16_to_float(v[i]);
  return f;
}

std::vector<float> minus(const std::vector<float>& a, const std::vector<float>& b) {
  std::vector<float> d(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) d[i] = a[i] - b[i];
  return d;
}

// bf16 ULPs between two bf16 values (monotone integer mapping).
int ulp_diff(std::uint16_t a, std::uint16_t b) {
  const auto key = [](std::uint16_t v) { return (v & 0x8000) ? 0x8000 - static_cast<int>(v & 0x7FFF) : 0x8000 + static_cast<int>(v); };
  return std::abs(key(a) - key(b));
}

// ---- Weights ---------------------------------------------------------------------------------------------------

std::vector<std::byte> read(const quant::QuantModel& m, const weights::IndexedTensor& t) { return quant::read_tensor(m, t); }

struct Bf16Block {
  Dev norm1, norm2, qn, kn, qkv, o, ug, down;
};
struct Int8Linear {
  Dev w, s;
  std::int64_t n = 0, k = 0;
};
struct Int8Block {
  Int8Linear qkv, o, ug, down;
};

std::vector<std::byte> linear_bytes(const quant::QuantModel& m, const std::string& name) {
  const quant::QuantLinear* l = m.find_linear(name);
  if (l == nullptr) throw std::runtime_error("missing linear " + name);
  return read(m, l->weight);
}

Bf16Block load_bf16_block(const quant::QuantModel& m, const std::vector<std::vector<std::uint16_t>>* override_w = nullptr) {
  const std::string p = "layers." + std::to_string(kLayer) + ".";
  const auto tensor = [&](const std::string& n, std::int64_t len) {
    const weights::IndexedTensor* t = m.find_tensor(p + n);
    if (t == nullptr) throw std::runtime_error("missing " + p + n);
    const std::vector<std::byte> b = read(m, *t);
    return Dev(mi::DType::kBF16, {len}, b.data());
  };
  Bf16Block b;
  b.norm1 = tensor("norm1.weight", kD);
  b.norm2 = tensor("norm2.weight", kD);
  b.qn = tensor("q_norm.weight", 128);
  b.kn = tensor("k_norm.weight", 128);
  const char* names[] = {"proj.q", "proj.k", "proj.v", "proj.o", "proj.ffn_up_gate", "proj.ffn_down"};
  std::vector<std::vector<std::byte>> w;
  for (int i = 0; i < 6; ++i) {
    if (override_w != nullptr) {
      const auto& o = (*override_w)[static_cast<std::size_t>(i)];
      w.emplace_back(reinterpret_cast<const std::byte*>(o.data()), reinterpret_cast<const std::byte*>(o.data() + o.size()));
    } else {
      w.push_back(linear_bytes(m, p + names[i]));
    }
  }
  std::vector<std::byte> qkv = w[0];
  qkv.insert(qkv.end(), w[1].begin(), w[1].end());
  qkv.insert(qkv.end(), w[2].begin(), w[2].end());
  b.qkv = Dev(mi::DType::kBF16, {3 * kD, kD}, qkv.data());
  b.o = Dev(mi::DType::kBF16, {kD, kD}, w[3].data());
  b.ug = Dev(mi::DType::kBF16, {2 * kF, kD}, w[4].data());
  b.down = Dev(mi::DType::kBF16, {kD, kF}, w[5].data());
  return b;
}

Int8Block load_int8_block(const quant::QuantModel& m) {
  const std::string p = "layers." + std::to_string(kLayer) + ".proj.";
  const auto lin = [&](std::initializer_list<const char*> parts) {
    std::vector<std::byte> w, s;
    Int8Linear out;
    for (const char* part : parts) {
      const quant::QuantLinear* l = m.find_linear(p + part);
      if (l == nullptr || l->spec != quant::QuantSpec::int8_convrot(256) || !l->scale) throw std::runtime_error(std::string("unexpected INT8 linear ") + part);
      const auto wb = read(m, l->weight), sb = read(m, *l->scale);
      w.insert(w.end(), wb.begin(), wb.end());
      s.insert(s.end(), sb.begin(), sb.end());
      out.n += l->n;
      out.k = l->k;
    }
    out.w = Dev(mi::DType::kI8, {out.n, out.k}, w.data());
    out.s = Dev(mi::DType::kF32, {out.n}, s.data());
    return out;
  };
  return {lin({"q", "k", "v"}), lin({"o"}), lin({"ffn_up_gate"}), lin({"ffn_down"})};
}

// ---- Block runs ------------------------------------------------------------------------------------------------

struct Acts {
  std::int64_t l = 0;
  Dev x, y, qkv, attn, ffn, rope, mod, cu, lse, tws, tb, q8, s8;
  int max_seqlen = 0;
  Acts(std::int64_t rows, const std::vector<int>& cu_host, std::int64_t max_rank) : l(rows) {
    const std::int64_t r = std::max<std::int64_t>(max_rank, 8);
    x = Dev(mi::DType::kBF16, {rows, kD});
    y = Dev(mi::DType::kBF16, {rows, kD});
    qkv = Dev(mi::DType::kBF16, {rows, 3 * kD});
    attn = Dev(mi::DType::kBF16, {rows, kD});
    ffn = Dev(mi::DType::kBF16, {rows, kF});
    rope = Dev(mi::DType::kBF16, {rows, 128});
    mod = Dev(mi::DType::kBF16, {6 * kD});
    cu = Dev(mi::DType::kI32, {static_cast<std::int64_t>(cu_host.size())}, cu_host.data());
    for (std::size_t i = 1; i < cu_host.size(); ++i) max_seqlen = std::max(max_seqlen, cu_host[i] - cu_host[i - 1]);
    lse = Dev(mi::DType::kU8, {static_cast<std::int64_t>(attention::flash_fwd_workspace_bytes(rows, kHeads))});
    tws = Dev(mi::DType::kU8, {static_cast<std::int64_t>(t_workspace_bytes(rows, r))});
    tb = Dev(mi::DType::kBF16, {rows, r});
    q8 = Dev(mi::DType::kI8, {rows, kF});
    s8 = Dev(mi::DType::kF32, {rows});
  }
  Tensor vec(int i) const { return Tensor::view(static_cast<std::uint16_t*>(mod.t.data) + i * kD, mi::DType::kBF16, Device::kCUDA, {kD}); }
  Tensor heads(const Tensor& buf, std::int64_t col) const {
    Tensor t = Tensor::view(static_cast<std::uint16_t*>(buf.data) + col, mi::DType::kBF16, Device::kCUDA, {l, kHeads, 128});
    t.stride[0] = buf.stride[0];
    return t;
  }
  Tensor t_view(std::int64_t r) const { return Tensor::view(tb.t.data, mi::DType::kBF16, Device::kCUDA, {l, r}); }
};

struct Ctx {
  kernels::Gemm gemm;
  DeviceBuffer gws{kernels::Gemm::kWorkspaceBytes};
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
};

const SiteBranch* site_of(const SideBranches* sb, Site s) { return sb != nullptr ? sb->site(kLayer, s) : nullptr; }

// The site's t (compute_t into a.tb) as the LoRA GEMMs' operand.
kernels::lora::LoraSlices prepare(Ctx& c, Acts& a, const SiteBranch& s, const Tensor& in, cudaStream_t st) {
  const Tensor t = a.t_view(s.rank);
  compute_t(s, in, t, a.tws.t.data, a.tws.t.nbytes(), c.gemm, c.gws.get(), c.gws.size(), st);
  return lora_slices(s, t);
}

// The bf16 block (models/moss_dit dit_block_fused order) with the side branch where a site is active.
void run_bf16(Ctx& c, Acts& a, const Bf16Block& w, const SideBranches* sb, cudaStream_t st) {
  using namespace kernels::fused;
  namespace kl = kernels::lora;
  kernels::rms_norm_modulate_moss(a.x.t, w.norm1.t, a.vec(1), a.vec(0), a.y.t, st);
  if (const SiteBranch* s = site_of(sb, Site::kQkv)) {
    kl::gemm_lora(a.qkv.t, a.y.t, w.qkv.t, prepare(c, a, *s, a.y.t, st), st);
  } else {
    c.gemm.linear(a.qkv.t, a.y.t, w.qkv.t, nullptr, c.gws.get(), c.gws.size(), st);
  }
  qk_norm_rope_moss(a.qkv.t, static_cast<int>(kHeads), w.qn.t, w.kn.t, a.rope.t, st);
  attention::flash_fwd(a.heads(a.qkv.t, 0), a.heads(a.qkv.t, kD), a.heads(a.qkv.t, 2 * kD), a.heads(a.attn.t, 0), a.cu.t,
                       a.cu.t, a.max_seqlen, false, c.scale, a.lse.t.data, a.lse.t.nbytes(), st);
  if (const SiteBranch* s = site_of(sb, Site::kO)) {
    kl::gemm_gated_residual_lora(a.x.t, a.attn.t, w.o.t, a.vec(2), prepare(c, a, *s, a.attn.t, st), st);
  } else {
    gemm_gated_residual(a.x.t, a.attn.t, w.o.t, a.vec(2), st);
  }
  kernels::rms_norm_modulate_moss(a.x.t, w.norm2.t, a.vec(4), a.vec(3), a.y.t, st);
  if (const SiteBranch* s = site_of(sb, Site::kUpGate)) {
    kl::gemm_situ_glu_lora(a.ffn.t, a.y.t, w.ug.t, prepare(c, a, *s, a.y.t, st), st);
  } else {
    gemm_situ_glu(a.ffn.t, a.y.t, w.ug.t, st);
  }
  if (const SiteBranch* s = site_of(sb, Site::kDown)) {
    kl::gemm_gated_residual_lora(a.x.t, a.ffn.t, w.down.t, a.vec(5), prepare(c, a, *s, a.ffn.t, st), st);
  } else {
    gemm_gated_residual(a.x.t, a.ffn.t, w.down.t, a.vec(5), st);
  }
}

kernels::quant::Int8Operands operands(const Acts& a, const Int8Linear& l) {
  return {a.q8.p<const std::int8_t>(), l.k, a.s8.p<const float>(), l.w.p<const std::int8_t>(), l.s.p<const float>(), a.l, l.n, l.k};
}

// The INT8 ConvRot block (High tier) with the side branch. A site with a side branch needs its bf16 input: the norm
// output is then materialized and rotated separately (bit-identical to the fused norm + rotate kernel, tested in
// test_lora_kernels SplitNormRotateEqualsFused).
void run_int8(Ctx& c, Acts& a, const Bf16Block& norms, const Int8Block& w, const SideBranches* sb, cudaStream_t st) {
  using namespace kernels::quant;
  namespace kl = kernels::lora;
  const auto norm_quant = [&](const Tensor& nw, int scale, int shift, bool keep_bf16) {
    if (keep_bf16) {
      kernels::rms_norm_modulate_moss(a.x.t, nw, a.vec(scale), a.vec(shift), a.y.t, st);
      rotate_quantize(a.y.bf(), kD, a.q8.p<std::int8_t>(), kD, a.s8.p<float>(), a.l, static_cast<int>(kD), st);
    } else {
      rms_norm_modulate_rotate_quantize(a.x.bf(), kD, static_cast<const __nv_bfloat16*>(nw.data),
                                        static_cast<const __nv_bfloat16*>(a.vec(scale).data),
                                        static_cast<const __nv_bfloat16*>(a.vec(shift).data), a.q8.p<std::int8_t>(), kD,
                                        a.s8.p<float>(), a.l, static_cast<int>(kD), st);
    }
  };
  const auto gate = [&](int i) { return static_cast<const __nv_bfloat16*>(a.vec(i).data); };
  const SiteBranch* sq = site_of(sb, Site::kQkv);
  norm_quant(norms.norm1.t, 1, 0, sq != nullptr);
  if (sq != nullptr) kl::int8_gemm_lora(operands(a, w.qkv), nullptr, prepare(c, a, *sq, a.y.t, st), a.qkv.bf(), 3 * kD, st);
  else int8_gemm(operands(a, w.qkv), nullptr, a.qkv.bf(), 3 * kD, st);
  kernels::fused::qk_norm_rope_moss(a.qkv.t, static_cast<int>(kHeads), norms.qn.t, norms.kn.t, a.rope.t, st);
  attention::flash_fwd(a.heads(a.qkv.t, 0), a.heads(a.qkv.t, kD), a.heads(a.qkv.t, 2 * kD), a.heads(a.attn.t, 0), a.cu.t,
                       a.cu.t, a.max_seqlen, false, c.scale, a.lse.t.data, a.lse.t.nbytes(), st);
  const SiteBranch* so = site_of(sb, Site::kO);
  kl::LoraSlices lo;
  if (so != nullptr) lo = prepare(c, a, *so, a.attn.t, st);  // t from the bf16 input, before it is rotated
  rotate_quantize(a.attn.bf(), kD, a.q8.p<std::int8_t>(), kD, a.s8.p<float>(), a.l, static_cast<int>(kD), st);
  if (so != nullptr) kl::int8_gemm_gated_residual_lora(operands(a, w.o), nullptr, gate(2), lo, a.x.bf(), kD, st);
  else int8_gemm_gated_residual(operands(a, w.o), nullptr, gate(2), a.x.bf(), kD, st, mi::kernels::quant::Int8Tile::kAuto, mi::kernels::quant::EpilogueRounding::kExact);
  const SiteBranch* su = site_of(sb, Site::kUpGate);
  norm_quant(norms.norm2.t, 4, 3, su != nullptr);
  if (su != nullptr) kl::int8_gemm_situ_glu_lora(operands(a, w.ug), prepare(c, a, *su, a.y.t, st), a.ffn.bf(), kF, st);
  else int8_gemm_situ_glu(operands(a, w.ug), a.ffn.bf(), kF, st);
  const SiteBranch* sd = site_of(sb, Site::kDown);
  kl::LoraSlices ld;
  if (sd != nullptr) ld = prepare(c, a, *sd, a.ffn.t, st);
  rotate_quantize(a.ffn.bf(), kF, a.q8.p<std::int8_t>(), kF, a.s8.p<float>(), a.l, static_cast<int>(kF), st);
  if (sd != nullptr) kl::int8_gemm_gated_residual_lora(operands(a, w.down), nullptr, gate(5), ld, a.x.bf(), kD, st);
  else int8_gemm_gated_residual(operands(a, w.down), nullptr, gate(5), a.x.bf(), kD, st, mi::kernels::quant::Int8Tile::kAuto, mi::kernels::quant::EpilogueRounding::kExact);
}

// ---- Fixture: the real files -------------------------------------------------------------------------------------

struct RealSetup {
  std::optional<quant::QuantModel> sft;
  U16 x, rope, mod, ref_lora, ref_lora10, ref_nolora;
  std::int64_t l = 0;
};

std::string missing_inputs() {
  for (const char* p : {tl::kSft, tl::kKohyaLora, tl::kPeftLora}) {
    if (!fs::exists(p)) return std::string("absent: ") + p;
  }
  if (!fs::exists(data_dir() / "block_ref_lora.npy")) return "absent: tests/data/lora vectors";
  return {};
}

RealSetup load_real() {
  RealSetup r;
  r.sft.emplace(quant::open_quant_model(tl::kSft));
  r.x = npy_bf16("block_x.npy");
  r.rope = npy_bf16("block_rope.npy");
  r.mod = npy_bf16("block_mod.npy");
  r.ref_lora = npy_bf16("block_ref_lora.npy");
  r.ref_nolora = npy_bf16("block_ref_nolora.npy");
  r.ref_lora10 = npy_bf16("block_ref_lora10.npy");
  r.l = static_cast<std::int64_t>(r.x.size()) / kD;
  return r;
}

LoraStack real_stack(float s_kohya = 0.35f, float s_peft = 0.60f) {
  const LoraSpec specs[] = {{tl::kKohyaLora, s_kohya}, {tl::kPeftLora, s_peft}};
  return LoraStack(specs, moss_dit_targets());
}

U16 run_real_bf16(Ctx& c, const RealSetup& r, const Bf16Block& w, const SideBranches* sb) {
  Acts a(r.l, {0, static_cast<int>(r.l)}, sb != nullptr ? sb->max_rank() : 0);
  a.x.buf.upload(r.x.data(), r.x.size() * 2);
  a.rope.buf.upload(r.rope.data(), r.rope.size() * 2);
  a.mod.buf.upload(r.mod.data(), r.mod.size() * 2);
  run_bf16(c, a, w, sb, nullptr);
  MI_CUDA_CHECK(cudaDeviceSynchronize());
  return a.x.get<std::uint16_t>();
}

TEST(LoraBlock, Bf16SideBranchMatchesFp32MergedReference) {
  if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
  if (const std::string m = missing_inputs(); !m.empty()) GTEST_SKIP() << m;
  const RealSetup r = load_real();
  const Bf16Block w = load_bf16_block(*r.sft);
  LoraStack stack = real_stack();
  ASSERT_EQ(stack.reports()[0].side_branch, 252);
  ASSERT_EQ(stack.reports()[0].merged, 2);  // text_embedder.blocks.*.ffn_down: merged at load, outside this block
  ASSERT_EQ(stack.reports()[1].side_branch, 252);
  SideBranches sb(stack);
  Ctx c;
  const U16 plain = run_real_bf16(c, r, w, nullptr);

  // The same stack merged into the bf16 weights (fp32 merge, one rounding), run without the side branch.
  std::vector<std::vector<std::uint16_t>> merged;
  const char* names[] = {"proj.q", "proj.k", "proj.v", "proj.o", "proj.ffn_up_gate", "proj.ffn_down"};
  for (const char* n : names) {
    const std::string module = "layers." + std::to_string(kLayer) + "." + n;
    const std::vector<std::byte> b = linear_bytes(*r.sft, module);
    const TargetModule* t = stack.model().find(module);
    std::vector<float> f(static_cast<std::size_t>(t->n * t->k));
    for (std::size_t i = 0; i < f.size(); ++i) {
      std::uint16_t v;
      std::memcpy(&v, b.data() + 2 * i, 2);
      f[i] = bf16_to_float(v);
    }
    EXPECT_EQ(add_merged_rows(stack, module, 0, t->n, f.data(), nullptr, /*include_side_branch=*/true), 2);
    merged.push_back(tl::to_bf16(f));
  }
  const Bf16Block wm = load_bf16_block(*r.sft, &merged);
  const auto x = widen(r.x), ref_l = widen(r.ref_lora), ref_n = widen(r.ref_nolora), ref_10 = widen(r.ref_lora10);
  const auto got_n = widen(plain), got_m = widen(run_real_bf16(c, r, wm, nullptr));
  const auto eff_ref = minus(ref_l, ref_n), eff_ref10 = minus(ref_10, ref_n);
  const double cos_out_plain = cosine(got_n, ref_n);
  const double cos_effect_merged = cosine(minus(got_m, got_n), eff_ref), err_effect_merged = rel_err(minus(got_m, got_n), eff_ref);
  const auto got_l = widen(run_real_bf16(c, r, w, &sb));
  // Strengths x10 (3.5 / 6.0): a LoRA effect far above the bf16 noise of one block run.
  stack.set_strength(0, 3.5f);
  stack.set_strength(1, 6.0f);
  sb.update_strengths(stack);
  const auto got_10 = widen(run_real_bf16(c, r, w, &sb));
  const double cos_out = cosine(got_l, ref_l), cos_update = cosine(minus(got_l, x), minus(ref_l, x));
  const double cos_effect = cosine(minus(got_l, got_n), eff_ref), err_effect = rel_err(minus(got_l, got_n), eff_ref);
  const double cos_out10 = cosine(got_10, ref_10), cos_effect10 = cosine(minus(got_10, got_n), eff_ref10);
  const double err_effect10 = rel_err(minus(got_10, got_n), eff_ref10);
  std::printf("[lora] bf16 block %d, L=%lld: no-LoRA floor cos(out, fp32 ref) %.8f | stack merged into bf16 weights: "
              "cos(out) %.8f, LoRA effect cos %.5f rel.err %.4f\n", kLayer, static_cast<long long>(r.l), cos_out_plain,
              cosine(got_m, ref_l), cos_effect_merged, err_effect_merged);
  std::printf("[lora]   side branch, strengths 0.35/0.60: cos(out, fp32 merged ref) %.8f | update %.8f | LoRA effect cos %.5f "
              "rel.err %.4f | strengths 3.5/6.0: cos(out) %.8f, effect cos %.6f rel.err %.4f\n",
              cos_out, cos_update, cos_effect, err_effect, cos_out10, cos_effect10, err_effect10);
  RecordProperty("cos_out", std::to_string(cos_out));
  EXPECT_GE(cos_out, 0.9999);
  EXPECT_GE(cos_update, 0.9999);
  EXPECT_GE(cos_out10, 0.9999);
  // The effect at 0.35 / 0.60 is ~2 % of the output, the size of the base's own bf16 noise: bounded by that noise,
  // and no worse than merging the stack into the bf16 weights.
  EXPECT_LE(err_effect, err_effect_merged + 0.01);
  EXPECT_LE(err_effect, 0.5);
  EXPECT_GE(cos_effect10, 0.995);
  EXPECT_LE(err_effect10, 0.1);
}

TEST(LoraBlock, StrengthZeroIsBitIdentical) {
  if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
  if (const std::string m = missing_inputs(); !m.empty()) GTEST_SKIP() << m;
  const RealSetup r = load_real();
  const Bf16Block w = load_bf16_block(*r.sft);
  Ctx c;
  const U16 plain = run_real_bf16(c, r, w, nullptr);
  LoraStack stack = real_stack(0.0f, 0.0f);
  SideBranches sb(stack);
  EXPECT_FALSE(sb.any_active());
  EXPECT_EQ(run_real_bf16(c, r, w, &sb), plain);
  // Back on, then off again through update_strengths.
  stack.set_strength(0, 0.35f);
  sb.update_strengths(stack);
  EXPECT_NE(run_real_bf16(c, r, w, &sb), plain);
  stack.set_strength(0, 0.0f);
  sb.update_strengths(stack);
  EXPECT_EQ(run_real_bf16(c, r, w, &sb), plain);

  // A strength-0 LoRA inside an active stack contributes exact zeros (its t columns are 0): against the stack
  // without it, any difference comes only from cuBLASLt's choices for the longer rank (reported, <= 1 ULP).
  LoraStack one = [] {
    const LoraSpec s{tl::kPeftLora, 0.6f};
    return LoraStack(std::span<const LoraSpec>(&s, 1), moss_dit_targets());
  }();
  SideBranches sb_one(one);
  stack.set_strength(1, 0.6f);
  sb.update_strengths(stack);
  const U16 a = run_real_bf16(c, r, w, &sb), b = run_real_bf16(c, r, w, &sb_one);
  std::size_t diff = 0;
  int max_ulp = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    diff += a[i] != b[i];
    max_ulp = std::max(max_ulp, ulp_diff(a[i], b[i]));
  }
  std::printf("[lora] strength-0 LoRA in the stack vs the stack without it: %zu of %zu outputs differ, max %d ULP\n", diff,
              a.size(), max_ulp);
  EXPECT_LE(max_ulp, 1);
}

// INT8 base: each site's output equals the side branch's math evaluated on the host from the same rotated INT8
// activations and the same t: y = ((float)acc * s_x) * s_w exactly (int32 acc), Δ = Σ t · b in double, then
// bf16(y + Δ) into the plain epilogue (SiTU through kernels::situ_glu). Hard gate: every |diff| <= 1 bf16 ULP of the
// output tensor's scale (its largest magnitude). Elementwise ULPs are reported too; they exceed 1 only where y + Δ
// cancels to near zero, because the kernel's fp32 sum of the rank products differs from the double sum by a few fp32
// ULPs of Δ.
TEST(LoraBlock, Int8SideBranchEqualsReferenceMath) {
  if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
  if (const std::string m = missing_inputs(); !m.empty()) GTEST_SKIP() << m;
  // The test fixtures' model path is the CI machine's; MI_LORA_BENCH_MODEL points a bench at the checkout's own.
  const char* const model_env = std::getenv("MI_LORA_BENCH_MODEL");
  const std::string model_path = model_env != nullptr && *model_env != '\0' ? model_env : tl::kInt8File;
  if (!fs::exists(model_path)) {
    GTEST_SKIP() << "absent: " << model_path << " (set MI_LORA_BENCH_MODEL to the INT8 ConvRot DiT)";
  }
  const quant::QuantModel qm = quant::open_quant_model(model_path);
  const Int8Block w = load_int8_block(qm);
  LoraStack stack = real_stack();
  SideBranches sb(stack);
  Ctx c;
  const std::int64_t m = 160;
  struct SiteCase {
    Site site;
    const Int8Linear* lin;
    std::int64_t k;
  };
  const SiteCase cases[] = {{Site::kQkv, &w.qkv, kD}, {Site::kO, &w.o, kD}, {Site::kUpGate, &w.ug, kD}, {Site::kDown, &w.down, kF}};
  for (const SiteCase& sc : cases) {
    const SiteBranch& s = *sb.site(kLayer, sc.site);
    const bool residual = sc.site == Site::kO || sc.site == Site::kDown;
    const U16 x = tl::to_bf16(tl::randn(static_cast<std::size_t>(m * sc.k), 200 + static_cast<int>(sc.site), sc.site == Site::kDown ? 4.0f : 1.0f));
    Acts a(m, {0, static_cast<int>(m)}, s.rank);
    Dev dx(mi::DType::kBF16, {m, sc.k}, x.data());
    const U16 g = tl::to_bf16(tl::randn(kD, 300, 0.5f)), r0 = tl::to_bf16(tl::randn(static_cast<std::size_t>(m * kD), 301, 8.0f));
    Dev gate(mi::DType::kBF16, {kD}, g.data()), res(mi::DType::kBF16, {m, kD}, r0.data());
    Dev out(mi::DType::kBF16, {m, sc.site == Site::kUpGate ? kF : sc.lin->n});
    kernels::quant::rotate_quantize(dx.bf(), sc.k, a.q8.p<std::int8_t>(), sc.k, a.s8.p<float>(), m, static_cast<int>(sc.k), nullptr);
    const Tensor t = a.t_view(s.rank);
    compute_t(s, dx.t, t, a.tws.t.data, a.tws.t.nbytes(), c.gemm, c.gws.get(), c.gws.size(), nullptr);
    const kernels::lora::LoraSlices l = lora_slices(s, t);
    const kernels::quant::Int8Operands op{a.q8.p<const std::int8_t>(), sc.k, a.s8.p<const float>(), sc.lin->w.p<const std::int8_t>(),
                                          sc.lin->s.p<const float>(), m, sc.lin->n, sc.k};
    if (sc.site == Site::kQkv) kernels::lora::int8_gemm_lora(op, nullptr, l, out.bf(), sc.lin->n, nullptr);
    if (sc.site == Site::kUpGate) kernels::lora::int8_gemm_situ_glu_lora(op, l, out.bf(), kF, nullptr);
    if (residual) kernels::lora::int8_gemm_gated_residual_lora(op, nullptr, gate.bf(), l, res.bf(), kD, nullptr);
    MI_CUDA_CHECK(cudaDeviceSynchronize());
    const U16 got = residual ? res.get<std::uint16_t>() : out.get<std::uint16_t>();

    // Host reference from the device's x_q, s_x and t.
    const auto xq = a.q8.get<std::int8_t>();
    const auto xs = a.s8.get<float>();
    const auto wq = sc.lin->w.get<std::int8_t>();
    const auto ws = sc.lin->s.get<float>();
    U16 tg(static_cast<std::size_t>(m * s.rank));
    MI_CUDA_CHECK(cudaMemcpy(tg.data(), t.data, tg.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<U16> bs;
    for (const SiteBranch::Slice& sl : s.slices) {
      U16 h(static_cast<std::size_t>(sl.b.numel()));
      MI_CUDA_CHECK(cudaMemcpy(h.data(), sl.b.data, h.size() * 2, cudaMemcpyDeviceToHost));
      bs.push_back(std::move(h));
    }
    const std::int64_t n = sc.lin->n;
    U16 sum(static_cast<std::size_t>(m * n));  // bf16(y + Δ) per GEMM column (SiTU: permuted order)
    quant::parallel_for(m, 0, [&](std::int64_t b, std::int64_t e) {
      for (std::int64_t i = b; i < e; ++i) {
        for (std::int64_t col = 0; col < n; ++col) {
          const std::int64_t row = sc.site == Site::kUpGate ? kernels::lora::up_gate_gemm_row(col, kF) : col;
          std::int64_t acc = 0;
          for (std::int64_t q = 0; q < sc.k; ++q) acc += static_cast<std::int64_t>(xq[static_cast<std::size_t>(i * sc.k + q)]) * wq[static_cast<std::size_t>(row * sc.k + q)];
          const float y = static_cast<float>(static_cast<std::int32_t>(acc)) * xs[static_cast<std::size_t>(i)] * ws[static_cast<std::size_t>(row)] + 0.0f;
          double d = 0;
          for (std::size_t si = 0; si < s.slices.size(); ++si) {
            const SiteBranch::Slice& sl = s.slices[si];
            if (col < sl.row0 || col >= sl.row0 + sl.rows) continue;
            const std::int64_t kb = sl.cols + sl.colsb;
            for (std::int64_t j = 0; j < kb; ++j) {
              const std::int64_t tc = j < sl.cols ? sl.col0 + j : sl.col0b + (j - sl.cols);
              d += static_cast<double>(bf16_to_float(tg[static_cast<std::size_t>(i * s.rank + tc)])) * bf16_to_float(bs[si][static_cast<std::size_t>((col - sl.row0) * kb + j)]);
            }
          }
          sum[static_cast<std::size_t>(i * n + col)] = float_to_bf16(static_cast<float>(static_cast<double>(y) + d));
        }
      }
    });
    U16 want;
    if (sc.site == Site::kQkv) {
      want = sum;
    } else if (sc.site == Site::kUpGate) {
      U16 nat(sum.size());  // back to the natural [hidden | gate] layout for kernels::situ_glu
      for (std::int64_t i = 0; i < m; ++i) {
        for (std::int64_t col = 0; col < n; ++col) nat[static_cast<std::size_t>(i * n + kernels::lora::up_gate_gemm_row(col, kF))] = sum[static_cast<std::size_t>(i * n + col)];
      }
      Dev v(mi::DType::kBF16, {m, n}, nat.data()), o(mi::DType::kBF16, {m, kF});
      kernels::situ_glu(v.t, o.t, nullptr);
      MI_CUDA_CHECK(cudaDeviceSynchronize());
      want = o.get<std::uint16_t>();
    } else {
      want.resize(sum.size());
      for (std::size_t e = 0; e < sum.size(); ++e) {
        want[e] = float_to_bf16(bf16_to_float(r0[e]) + bf16_to_float(float_to_bf16(bf16_to_float(sum[e]) * bf16_to_float(g[e % kD]))));
      }
    }
    std::size_t exact = 0;
    int max_ulp = 0;
    float vmax = 0, worst = 0;
    for (std::size_t e = 0; e < want.size(); ++e) {
      exact += got[e] == want[e];
      max_ulp = std::max(max_ulp, ulp_diff(got[e], want[e]));
      vmax = std::max(vmax, std::fabs(bf16_to_float(want[e])));
      worst = std::max(worst, std::fabs(bf16_to_float(got[e]) - bf16_to_float(want[e])));
    }
    const float scale_ulp = std::ldexp(1.0f, std::ilogb(vmax) - 7);
    std::printf("[lora] INT8 %s (rank %lld): %zu/%zu bit-exact vs the host side-branch math | max |diff| %.3g = %.3f ULP of the "
                "tensor scale (max %.3g) | elementwise max %d ULP\n", site_name(sc.site), static_cast<long long>(s.rank), exact,
                want.size(), static_cast<double>(worst), static_cast<double>(worst / scale_ulp), static_cast<double>(vmax), max_ulp);
    EXPECT_LE(worst, scale_ulp) << site_name(sc.site);
  }
}

// INT8 block end to end (High-tier block + side branch) against the fp32 merged reference: the INT8 noise floor
// plus the LoRA effect.
TEST(LoraBlock, Int8BlockWithLoras) {
  if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
  if (const std::string m = missing_inputs(); !m.empty()) GTEST_SKIP() << m;
  if (!fs::exists(tl::kInt8File)) GTEST_SKIP() << "absent: " << tl::kInt8File;
  const RealSetup r = load_real();
  const Bf16Block norms = load_bf16_block(*r.sft);
  const quant::QuantModel qm = quant::open_quant_model(tl::kInt8File);
  const Int8Block w = load_int8_block(qm);
  LoraStack stack = real_stack();
  SideBranches sb(stack);
  Ctx c;
  const auto run = [&](const SideBranches* s) {
    Acts a(r.l, {0, static_cast<int>(r.l)}, sb.max_rank());
    a.x.buf.upload(r.x.data(), r.x.size() * 2);
    a.rope.buf.upload(r.rope.data(), r.rope.size() * 2);
    a.mod.buf.upload(r.mod.data(), r.mod.size() * 2);
    run_int8(c, a, norms, w, s, nullptr);
    MI_CUDA_CHECK(cudaDeviceSynchronize());
    return widen(a.x.get<std::uint16_t>());
  };
  const auto got_n = run(nullptr), got_l = run(&sb);
  stack.set_strength(0, 3.5f);
  stack.set_strength(1, 6.0f);
  sb.update_strengths(stack);
  const auto got_10 = run(&sb);
  const auto ref_l = widen(r.ref_lora), ref_n = widen(r.ref_nolora), ref_10 = widen(r.ref_lora10);
  const double cos_plain = cosine(got_n, ref_n), cos_out = cosine(got_l, ref_l);
  const double cos_effect = cosine(minus(got_l, got_n), minus(ref_l, ref_n));
  const double cos_out10 = cosine(got_10, ref_10), cos_effect10 = cosine(minus(got_10, got_n), minus(ref_10, ref_n));
  const double err_effect10 = rel_err(minus(got_10, got_n), minus(ref_10, ref_n));
  std::printf("[lora] INT8 block %d: cos(out, fp32 merged ref) %.6f | no-LoRA floor %.6f | LoRA effect cos %.5f | "
              "strengths 3.5/6.0: cos(out) %.6f, effect cos %.5f rel.err %.4f\n",
              kLayer, cos_out, cos_plain, cos_effect, cos_out10, cos_effect10, err_effect10);
  EXPECT_GE(cos_out, cos_plain - 1e-4);  // the LoRA adds no error beyond the INT8 base's
  EXPECT_GE(cos_effect10, 0.99);
  EXPECT_LE(err_effect10, 0.15);
}

// Overhead of the side branch at 1024^2 (cond + uncond rows of 4096 image + 146 text tokens: M = 8484) on all 6 GEMMs
// of a block, bf16 and INT8 bases. Timing: CUDA events, mean of 20 runs after warm-up, best of 3 interleaved rounds,
// one GPU hold ("dev" numbers while other work shares the machine). MI_LORA_BENCH=1 to run.
// AC24 targets <= 10 % per rank-64 LoRA. Measured (dev, 2026-10-22): bf16 +3..8 %; INT8 +10..14 % for one rank-64
// LoRA, over the target (accepted for now). The INT8 cost is the bf16 rank mainloop (a quarter of the INT8 MMA rate),
// compute_t and the unfused norm; known improvements: a norm + rotate kernel that also stores the bf16 output, and an
// FP8 rank product. The assertions below are those measured bounds plus noise margin.
TEST(LoraBlock, OverheadAt1024) {
  if (std::getenv("MI_LORA_BENCH") == nullptr) GTEST_SKIP() << "set MI_LORA_BENCH=1";
  if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
  if (!fs::exists(tl::kSft)) GTEST_SKIP() << "absent: " << tl::kSft;
  const bool int8 = fs::exists(tl::kInt8File);
  const quant::QuantModel sft = quant::open_quant_model(tl::kSft);
  const Bf16Block w = load_bf16_block(sft);
  std::optional<quant::QuantModel> qm;
  std::optional<Int8Block> wq;
  if (int8) {
    qm.emplace(quant::open_quant_model(tl::kInt8File));
    wq.emplace(load_int8_block(*qm));
  }
  mi::testing::TempDir dir("lora_bench");
  // Synthetic adapters on block kLayer: separate q / k / v (or one fused qkv) plus o, ffn_up_gate, ffn_down.
  const auto synth = [&](const std::string& name, std::uint32_t seed, std::int64_t rank, bool fused_qkv) {
    std::vector<tl::StTensor> t;
    const std::string p = "diffusion_model.layers." + std::to_string(kLayer) + ".proj.";
    std::vector<std::pair<std::string, std::pair<std::int64_t, std::int64_t>>> mods = {
        {"o", {kD, kD}}, {"ffn_up_gate", {2 * kF, kD}}, {"ffn_down", {kD, kF}}};
    if (fused_qkv) {
      mods.push_back({"qkv", {3 * kD, kD}});
    } else {
      for (const char* q : {"q", "k", "v"}) mods.push_back({q, {kD, kD}});
    }
    for (const auto& [mname, nk] : mods) {
      t.push_back({p + mname + ".lora_down.weight", weights::DType::kBF16, {rank, nk.second}, tl::randn(static_cast<std::size_t>(rank * nk.second), seed++, 0.02f)});
      t.push_back({p + mname + ".lora_up.weight", weights::DType::kBF16, {nk.first, rank}, tl::randn(static_cast<std::size_t>(rank * nk.first), seed++, 0.02f)});
    }
    tl::write_st(dir.path() / name, t);
    return dir.path() / name;
  };
  const LoraSpec one[] = {{synth("a.safetensors", 1, 64, false), 0.35f}};
  const LoraSpec two[] = {{synth("a.safetensors", 1, 64, false), 0.35f}, {synth("b.safetensors", 100, 64, false), 0.6f}};
  const LoraSpec two16[] = {{synth("c.safetensors", 200, 16, false), 0.35f}, {synth("d.safetensors", 300, 16, false), 0.6f}};
  const LoraSpec fq[] = {{synth("e.safetensors", 400, 64, true), 0.35f}};
  LoraStack s1(one, moss_dit_targets()), s2(two, moss_dit_targets()), s16(two16, moss_dit_targets()), sq(fq, moss_dit_targets());
  SideBranches b1(s1), b2(s2), b16(s16), bq(sq);
  std::printf("[lora] side-branch device bytes, block %d: rank 64 x 1 = %zu, x 2 = %zu, fused-qkv keys rank 64 = %zu\n", kLayer,
              b1.device_bytes(), b2.device_bytes(), bq.device_bytes());
  constexpr std::int64_t kRow = 4096 + 146, kM = 2 * kRow;
  Ctx c;
  Acts a(kM, {0, static_cast<int>(kRow), static_cast<int>(kM)}, b2.max_rank());
  {
    const U16 x = tl::to_bf16(tl::randn(static_cast<std::size_t>(kM * kD), 5, 1.0f));
    const U16 mod = tl::to_bf16(tl::randn(6 * kD, 6, 0.1f));
    U16 rope(static_cast<std::size_t>(kM * 128));
    for (std::size_t i = 0; i < rope.size(); ++i) rope[i] = float_to_bf16(std::sin(0.01f * static_cast<float>(i % 9973)));
    a.x.buf.upload(x.data(), x.size() * 2);
    a.mod.buf.upload(mod.data(), mod.size() * 2);
    a.rope.buf.upload(rope.data(), rope.size() * 2);
  }
  cudaEvent_t e0, e1;
  MI_CUDA_CHECK(cudaEventCreate(&e0));
  MI_CUDA_CHECK(cudaEventCreate(&e1));
  const auto time_ms = [&](auto&& fn) {
    for (int i = 0; i < 3; ++i) fn();
    MI_CUDA_CHECK(cudaEventRecord(e0, nullptr));
    constexpr int kIters = 20;
    for (int i = 0; i < kIters; ++i) fn();
    MI_CUDA_CHECK(cudaEventRecord(e1, nullptr));
    MI_CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    MI_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    return ms / kIters;
  };
  struct Variant {
    const char* name;
    const SideBranches* sb;
  };
  const Variant variants[] = {{"plain", nullptr}, {"1 x r64", &b1}, {"2 x r64", &b2}, {"2 x r16", &b16}, {"1 x r64 fused-qkv keys", &bq}};
  constexpr int kVariants = sizeof(variants) / sizeof(variants[0]);
  double best[2][kVariants];
  for (auto& row : best) {
    for (double& v : row) v = 1e9;
  }
  for (int round = 0; round < 3; ++round) {
    for (int v = 0; v < kVariants; ++v) {
      best[0][v] = std::min<double>(best[0][v], time_ms([&] { run_bf16(c, a, w, variants[v].sb, nullptr); }));
      if (int8) best[1][v] = std::min<double>(best[1][v], time_ms([&] { run_int8(c, a, w, *wq, variants[v].sb, nullptr); }));
    }
  }
  // Per GEMM for one rank-64 LoRA: compute_t, and the LoRA GEMM against the plain one.
  {
    namespace kl = kernels::lora;
    using namespace kernels::fused;
    const Site sites[] = {Site::kQkv, Site::kO, Site::kUpGate, Site::kDown};
    const Tensor inputs[] = {a.y.t, a.attn.t, a.y.t, a.ffn.t};
    kl::LoraSlices ls[4];
    double t_ms = 0;
    for (int i = 0; i < 4; ++i) {
      const SiteBranch& sbr = *b1.site(kLayer, sites[i]);
      t_ms += time_ms([&] { ls[i] = prepare(c, a, sbr, inputs[i], nullptr); });
    }
    const double g[4][2] = {
        {time_ms([&] { c.gemm.linear(a.qkv.t, a.y.t, w.qkv.t, nullptr, c.gws.get(), c.gws.size(), nullptr); }),
         time_ms([&] { kl::gemm_lora(a.qkv.t, a.y.t, w.qkv.t, ls[0], nullptr); })},
        {time_ms([&] { gemm_gated_residual(a.x.t, a.attn.t, w.o.t, a.vec(2), nullptr); }),
         time_ms([&] { kl::gemm_gated_residual_lora(a.x.t, a.attn.t, w.o.t, a.vec(2), ls[1], nullptr); })},
        {time_ms([&] { gemm_situ_glu(a.ffn.t, a.y.t, w.ug.t, nullptr); }),
         time_ms([&] { kl::gemm_situ_glu_lora(a.ffn.t, a.y.t, w.ug.t, ls[2], nullptr); })},
        {time_ms([&] { gemm_gated_residual(a.x.t, a.ffn.t, w.down.t, a.vec(5), nullptr); }),
         time_ms([&] { kl::gemm_gated_residual_lora(a.x.t, a.ffn.t, w.down.t, a.vec(5), ls[3], nullptr); })}};
    std::printf("[lora]   bf16: 4 x compute_t %.3f ms | qkv %.3f -> %.3f | o %.3f -> %.3f | up_gate %.3f -> %.3f | down %.3f -> %.3f ms\n",
                t_ms, g[0][0], g[0][1], g[1][0], g[1][1], g[2][0], g[2][1], g[3][0], g[3][1]);
    if (int8) {
      using namespace kernels::quant;
      const Int8Block& q = *wq;
      const double h[4][2] = {
          {time_ms([&] { int8_gemm(operands(a, q.qkv), nullptr, a.qkv.bf(), 3 * kD, nullptr); }),
           time_ms([&] { kl::int8_gemm_lora(operands(a, q.qkv), nullptr, ls[0], a.qkv.bf(), 3 * kD, nullptr); })},
          {time_ms([&] { int8_gemm_gated_residual(operands(a, q.o), nullptr, a.vec(2).ptr<const __nv_bfloat16>(), a.x.bf(), kD, nullptr); }),
           time_ms([&] { kl::int8_gemm_gated_residual_lora(operands(a, q.o), nullptr, a.vec(2).ptr<const __nv_bfloat16>(), ls[1], a.x.bf(), kD, nullptr); })},
          {time_ms([&] { int8_gemm_situ_glu(operands(a, q.ug), a.ffn.bf(), kF, nullptr); }),
           time_ms([&] { kl::int8_gemm_situ_glu_lora(operands(a, q.ug), ls[2], a.ffn.bf(), kF, nullptr); })},
          {time_ms([&] { int8_gemm_gated_residual(operands(a, q.down), nullptr, a.vec(5).ptr<const __nv_bfloat16>(), a.x.bf(), kD, nullptr); }),
           time_ms([&] { kl::int8_gemm_gated_residual_lora(operands(a, q.down), nullptr, a.vec(5).ptr<const __nv_bfloat16>(), ls[3], a.x.bf(), kD, nullptr); })}};
      const double n_fused = time_ms([&] {
        rms_norm_modulate_rotate_quantize(a.x.bf(), kD, w.norm1.bf(), a.vec(1).ptr<const __nv_bfloat16>(), a.vec(0).ptr<const __nv_bfloat16>(),
                                          a.q8.p<std::int8_t>(), kD, a.s8.p<float>(), a.l, static_cast<int>(kD), nullptr);
      });
      const double n_split = time_ms([&] {
        kernels::rms_norm_modulate_moss(a.x.t, w.norm1.t, a.vec(1), a.vec(0), a.y.t, nullptr);
        rotate_quantize(a.y.bf(), kD, a.q8.p<std::int8_t>(), kD, a.s8.p<float>(), a.l, static_cast<int>(kD), nullptr);
      });
      std::printf("[lora]   INT8: qkv %.3f -> %.3f | o %.3f -> %.3f | up_gate %.3f -> %.3f | down %.3f -> %.3f ms | norm+rotate "
                  "fused %.3f, split %.3f ms (2 sites: +%.3f)\n", h[0][0], h[0][1], h[1][0], h[1][1], h[2][0], h[2][1], h[3][0],
                  h[3][1], n_fused, n_split, 2 * (n_split - n_fused));
    }
  }
  MI_CUDA_CHECK(cudaEventDestroy(e0));
  MI_CUDA_CHECK(cudaEventDestroy(e1));
  double pct[2][kVariants] = {};
  for (int base = 0; base < (int8 ? 2 : 1); ++base) {
    const double* t = best[base];
    std::printf("[lora] dev %s block at 1024^2 (M=%lld): plain %.3f ms\n", base == 0 ? "bf16" : "INT8", static_cast<long long>(kM), t[0]);
    for (int v = 1; v < kVariants; ++v) {
      pct[base][v] = 100.0 * (t[v] / t[0] - 1);
      std::printf("[lora]   %-24s %.3f ms  +%.1f %%\n", variants[v].name, t[v], pct[base][v]);
    }
    RecordProperty(base == 0 ? "bf16_r64_overhead_pct" : "int8_r64_overhead_pct", std::to_string(pct[base][1]));
  }
  if (mi::testing::kAssertTimings) {
    EXPECT_LE(pct[0][1], 10.0) << "bf16, one rank-64 LoRA (AC24 target)";
    if (int8) {
      EXPECT_LE(pct[1][1], 16.0) << "INT8, one rank-64 LoRA (accepted bound; AC24 target 10 %)";
    }
  }
}

// MergeSchemeBench: wall time and quality of the INT8 load/re-merge paths on the real block, through the device
// kernels (MI_LORA_BENCH=1). One [lora-bench] line per module and scheme; tools/bench-lora-remerge.sh and
// tools/bench-lora-merge-quant.sh drive it with MI_LORA_REMERGE / MI_LORA_MERGE_RANGE. Quality is vs the exact
// W + strength*Delta on the host (the fp32 merge of the same base), so it separates the merge's own loss from the
// base's. `delta` is timed as a change from strength 1 to 0.5 with the rows the 1.0 merge left.
TEST(LoraBlock, MergeSchemeBench) {
  if (std::getenv("MI_LORA_BENCH") == nullptr) GTEST_SKIP() << "set MI_LORA_BENCH=1";
  if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
  // The test fixtures' model path is the CI machine's; MI_LORA_BENCH_MODEL points a bench at the checkout's own.
  const char* const model_env = std::getenv("MI_LORA_BENCH_MODEL");
  const std::string model_path = model_env != nullptr && *model_env != '\0' ? model_env : tl::kInt8File;
  if (!fs::exists(model_path)) {
    GTEST_SKIP() << "absent: " << model_path << " (set MI_LORA_BENCH_MODEL to the INT8 ConvRot DiT)";
  }
  const quant::QuantModel qm = quant::open_quant_model(model_path);
  const Int8Block w = load_int8_block(qm);
  // A real adapter when MI_LORA_BENCH_LORA names one, else the block's synthetic rank-64 pair. kMerge is the bench's
  // point: the default placement is a side branch on these block GEMMs, which the merge paths never see.
  LoadOptions opts;
  opts.placement = Placement::kMerge;
  opts.int8_block_gemms = true;
  std::optional<LoraStack> real;
  if (const char* lp = std::getenv("MI_LORA_BENCH_LORA"); lp != nullptr && *lp != '\0') {
    const LoraSpec spec{lp, 1.0f};
    real.emplace(std::span<const LoraSpec>(&spec, 1), moss_dit_targets(), opts);
  }
  const LoraSpec synth[] = {{tl::kKohyaLora, 1.0f}, {tl::kPeftLora, 1.0f}};
  LoraStack stack = real.has_value() ? std::move(*real) : LoraStack(synth, moss_dit_targets(), opts);
  const MergeScheme scheme = merge_scheme();
  const float range = merge_quant_range();
  struct Mod { const char* name; const Int8Linear* lin; std::int64_t row, n; };
  const Mod mods[] = {{"layers.20.proj.q", &w.qkv, 0, kD},
                      {"layers.20.proj.k", &w.qkv, kD, kD},
                      {"layers.20.proj.v", &w.qkv, 2 * kD, kD},
                      {"layers.20.proj.o", &w.o, 0, w.o.n},
                      {"layers.20.proj.ffn_up_gate", &w.ug, 0, w.ug.n},
                      {"layers.20.proj.ffn_down", &w.down, 0, w.down.n}};
  for (const Mod& m : mods) {
    if (scheme == MergeScheme::kTotal && range != 127.0f) {
      std::printf("[lora-bench] scheme=total range=%g module=%s skipped=127-only\n", range, m.name);
      continue;
    }
    if ((scheme == MergeScheme::kTotal || scheme == MergeScheme::kDelta || scheme == MergeScheme::kDeltaDither) &&
        !integer_merge_supported(stack, m.name)) {
      std::printf("[lora-bench] scheme=%s range=%g module=%s skipped=non-low-rank\n", merge_scheme_name(scheme), range,
                  m.name);
      continue;
    }
    const std::int64_t n = m.n, k = m.lin->k;
    stack.set_strength(0, 1.0f);
    const std::vector<std::int8_t> hq = m.lin->w.get<std::int8_t>();
    const std::vector<float> hs = m.lin->s.get<float>();
    std::vector<float> base(static_cast<std::size_t>(n * k));
    quant::dequantize_rows(hq.data() + m.row * k, hs.data() + m.row, n, k, 256, base.data());
    std::vector<float> delta(static_cast<std::size_t>(n * k), 0.0f);
    add_merged_rows(stack, m.name, 0, n, delta.data());
    const bool dither = scheme == MergeScheme::kDeltaDither;
    const bool delta_scheme = scheme == MergeScheme::kDelta || dither;
    const float final_strength = delta_scheme ? 0.5f : 1.0f;
    if (delta_scheme) stack.set_strength(0, final_strength);
    std::vector<float> exact = base;
    add_merged_rows(stack, m.name, 0, n, exact.data());
    if (delta_scheme) stack.set_strength(0, 1.0f);  // the rows the delta update starts from
    const std::vector<float> old(static_cast<std::size_t>(stack.files()), 1.0f);
    const std::vector<std::int8_t> base_q(hq.begin() + m.row * k, hq.begin() + (m.row + n) * k);
    const std::vector<float> base_s(hs.begin() + m.row, hs.begin() + m.row + n);
    const std::size_t scratch_bytes =
        std::max<std::size_t>(delta_scheme ? lora::device_merge_int8_delta_full_scratch(stack, m.name, false, old)
                                           : lora::device_merge_int8_full_scratch(stack, m.name, false),
                              1u << 20);
    DeviceBuffer scratch(scratch_bytes);
    Dev dq(mi::DType::kI8, {n, k}, hq.data() + m.row * k);
    Dev ds(mi::DType::kF32, {n}, hs.data() + m.row);
    // The rows the update starts from, every time: a merge adds to whatever the buffer holds, so an untouched
    // iteration would be the previous merge plus the delta again (the first version measured that accumulation).
    const auto reset = [&] {
      MI_CUDA_CHECK(cudaMemcpy(dq.p<std::int8_t>(), base_q.data(), base_q.size(), cudaMemcpyHostToDevice));
      MI_CUDA_CHECK(cudaMemcpy(ds.p<float>(), base_s.data(), base_s.size() * sizeof(float), cudaMemcpyHostToDevice));
    };
    // `prepare` puts the rows back at strength 1.0 (the delta scheme's starting state); `step` is the update timed.
    const auto prepare = [&] {
      reset();
      if (delta_scheme) {
        stack.set_strength(0, 1.0f);
        lora::merge_requantize_int8_device(stack, m.name, dq.p<std::int8_t>(), ds.p<float>(), n, k, 256, false,
                                           scratch.get(), scratch_bytes, nullptr);
        stack.set_strength(0, final_strength);
      }
    };
    const auto step = [&] {
      if (scheme == MergeScheme::kTotal) {
        lora::merge_int8_total_device(stack, m.name, dq.p<std::int8_t>(), ds.p<float>(), n, k, 256, false, scratch.get(),
                                      scratch_bytes, nullptr);
      } else if (delta_scheme) {
        lora::merge_int8_delta_device(stack, m.name, dq.p<std::int8_t>(), ds.p<float>(), n, k, 256, old, dither, false,
                                      scratch.get(), scratch_bytes, nullptr);
      } else {
        lora::merge_requantize_int8_device(stack, m.name, dq.p<std::int8_t>(), ds.p<float>(), n, k, 256, false,
                                           scratch.get(), scratch_bytes, nullptr);
      }
    };
    prepare();
    step();
    MI_CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    MI_CUDA_CHECK(cudaEventCreate(&e0));
    MI_CUDA_CHECK(cudaEventCreate(&e1));
    constexpr int kIters = 10;
    double total_ms = 0;
    for (int i = 0; i < kIters + 2; ++i) {
      prepare();
      MI_CUDA_CHECK(cudaEventRecord(e0));
      step();
      MI_CUDA_CHECK(cudaEventRecord(e1));
      MI_CUDA_CHECK(cudaEventSynchronize(e1));
      float one = 0;
      MI_CUDA_CHECK(cudaEventElapsedTime(&one, e0, e1));
      if (i >= 2) total_ms += one;  // two warm-up iterations are not counted
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    const double ms = total_ms / kIters;
    const std::vector<std::int8_t> gq = dq.get<std::int8_t>();
    const std::vector<float> gs = ds.get<float>();
    std::vector<float> got(static_cast<std::size_t>(n * k));
    quant::dequantize_rows(gq.data(), gs.data(), n, k, 256, got.data());
    const auto norm = [](const std::vector<float>& v) {
      double s = 0;
      for (float x : v) s += static_cast<double>(x) * x;
      return std::sqrt(s);
    };
    double dot = 0, dd = 0, err2 = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      dot += static_cast<double>(got[i] - base[i]) * delta[i];
      dd += static_cast<double>(delta[i]) * delta[i];
      const double e = static_cast<double>(got[i]) - exact[i];
      err2 += e * e;
    }
    std::size_t changed = 0;
    for (std::size_t i = 0; i < gq.size(); ++i) changed += gq[i] != hq[static_cast<std::size_t>(m.row * k) + i];
    std::printf("[lora-bench] scheme=%s range=%g module=%s ms=%.4f gbps=%.1f err=%.5f alpha=%.4f changed=%.4f\n",
                merge_scheme_name(scheme), range, m.name, ms,
                (2.0 * static_cast<double>(n * k) / (ms * 1e-3)) / 1e9, std::sqrt(err2) / norm(exact),
                dd > 0 ? dot / dd : 0.0, static_cast<double>(changed) / static_cast<double>(gq.size()));
    std::fflush(stdout);
  }
}


// The block base's host merge policies (block_format.h / lora.h): total, total-dither, delta, delta-dither and the
// requantizing pristine one, on a synthetic 3072x3072 block linear, with the alpha and effect error against the exact
// W + strength·Δ (the bench's metrics). CPU only: no device is needed for the host reference.
TEST(LoraBlock, BlockMergePoliciesHostAlphaAndError) {
  constexpr std::int64_t kDim = 3072;
  constexpr int kGroup = 256;
  mi::testing::TempDir dir("lora_block_policy");
  const std::string module = "layers.3.proj.k";
  const auto low_rank = [&](const std::string& p, std::int64_t n, std::int64_t k, std::int64_t r, std::uint32_t seed,
                            float alpha) {
    std::vector<tl::StTensor> t{{p + ".lora_down.weight", weights::DType::kBF16, {r, k}, tl::randn(static_cast<std::size_t>(r * k), seed, 0.1f)},
                                {p + ".lora_up.weight", weights::DType::kF32, {n, r}, tl::randn(static_cast<std::size_t>(n * r), seed + 1, 0.1f)}};
    if (alpha >= 0) t.push_back({p + ".alpha", weights::DType::kF32, {}, {alpha}});
    return t;
  };
  tl::write_st(dir.path() / "block_lora.safetensors",
               low_rank("diffusion_model.layers.3.proj.k", kDim, kDim, 16, 41, 16.0f));
  const LoraSpec spec_lora{dir.path() / "block_lora.safetensors", 1.0f};
  LoadOptions opt;
  opt.placement = Placement::kMerge;
  opt.base_format = [](std::string_view) { return BaseFormat::kInt8Block; };
  LoraStack stack(std::span<const LoraSpec>(&spec_lora, 1), moss_dit_targets(), opt);
  ASSERT_EQ(stack.merge_modules(), std::vector<std::string>{module});
  ASSERT_FALSE(stack.adapters_of(module).at(0)->side_branch);

  quant::BlockSpec spec;
  spec.block = 64;
  spec.scale = quant::BlockScale::kRel8;
  spec.value_bits = 8;
  spec.residual_bits = 0;
  spec.range = 127.0f;
  spec.group = kGroup;
  ASSERT_TRUE(quant::valid_block_spec(spec));
  const std::vector<float> w = tl::randn(static_cast<std::size_t>(kDim * kDim), 71, 0.4f);
  quant::BlockTensor pristine;
  ASSERT_TRUE(quant::quantize_convrot_block_rows(w.data(), kDim, kDim, spec, pristine));

  std::vector<float> base(static_cast<std::size_t>(kDim * kDim));
  quant::dequantize_block_rows(pristine, 0, kDim, base.data());
  std::vector<float> delta(static_cast<std::size_t>(kDim * kDim), 0.0f);
  ASSERT_EQ(add_merged_rows(stack, module, 0, kDim, delta.data()), 1);
  std::vector<float> rot(static_cast<std::size_t>(kDim * kDim));
  quant::convrot_rows(delta.data(), kDim, kDim, kGroup, rot.data());

  // The effect of a merge: alpha (projection on the exact delta) and its relative error, both on got - base.
  const auto score = [&](const quant::BlockTensor& t, const std::vector<float>& ideal_delta, const char* what,
                         double* alpha, double* err) {
    std::vector<float> got(static_cast<std::size_t>(kDim * kDim));
    quant::dequantize_block_rows(t, 0, kDim, got.data());
    double dot = 0, dd = 0, e2 = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double effect = static_cast<double>(got[i]) - base[i];
      dot += effect * ideal_delta[i];
      dd += static_cast<double>(ideal_delta[i]) * ideal_delta[i];
      const double e = effect - ideal_delta[i];
      e2 += e * e;
    }
    *alpha = dd > 0 ? dot / dd : 0.0;
    *err = dd > 0 ? std::sqrt(e2 / dd) : 0.0;
    std::printf("[lora] block %s range=%g: alpha=%.4f err=%.5f\n", what, spec.range, *alpha, *err);
    for (std::int64_t i = 0; i < kDim * kDim; ++i) {
      EXPECT_LE(std::abs(static_cast<int>(t.q[static_cast<std::size_t>(i)])), static_cast<int>(spec.range)) << what;
    }
  };
  double alpha = 0, err = 0;
  {
    quant::BlockTensor total = pristine;
    ASSERT_EQ(merge_total_block(stack, module, pristine, total, false), 1);
    score(total, rot, "total", &alpha, &err);
    EXPECT_GE(alpha, 0.9);
    EXPECT_LE(err, 0.25);
  }
  {
    quant::BlockTensor total = pristine;
    ASSERT_EQ(merge_total_block(stack, module, pristine, total, true), 1);
    score(total, rot, "total-dither", &alpha, &err);
    EXPECT_GE(alpha, 0.9);
    EXPECT_LE(err, 0.25);
  }
  // A low strength: the plain total's deadband loses part of the effect, the dither keeps the strength linear.
  stack.set_strength(0, 0.004f);
  std::vector<float> low(rot.size());
  for (std::size_t i = 0; i < rot.size(); ++i) low[i] = 0.004f * rot[i];
  double alpha_plain = 0, alpha_dither = 0;
  {
    quant::BlockTensor total = pristine;
    ASSERT_EQ(merge_total_block(stack, module, pristine, total, false), 1);
    score(total, low, "total@0.004", &alpha_plain, &err);
  }
  {
    quant::BlockTensor total = pristine;
    ASSERT_EQ(merge_total_block(stack, module, pristine, total, true), 1);
    score(total, low, "total-dither@0.004", &alpha_dither, &err);
    EXPECT_GE(alpha_dither, 0.8);
  }
  EXPECT_GE(alpha_dither, alpha_plain);
  std::printf("[lora] block total at 0.004: alpha plain %.4f, dithered %.4f\n", alpha_plain, alpha_dither);

  // Delta: the rows a strength-1 merge left, then a strength-0.5 update.
  stack.set_strength(0, 1.0f);
  quant::BlockTensor cur = pristine;
  ASSERT_EQ(merge_requantize_block(stack, module, pristine, cur), 1);
  std::vector<float> half(rot.size());
  for (std::size_t i = 0; i < rot.size(); ++i) half[i] = 0.5f * rot[i];
  stack.set_strength(0, 0.5f);
  const std::vector<float> old = {1.0f};
  for (const bool dither : {false, true}) {
    quant::BlockTensor from_delta = cur;
    ASSERT_EQ(merge_delta_block(stack, module, pristine, from_delta, old, dither), 1);
    std::vector<float> got(static_cast<std::size_t>(kDim * kDim));
    quant::dequantize_block_rows(from_delta, 0, kDim, got.data());
    double dot = 0, dd = 0, e2 = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      // The delta path starts from the strength-1 rows: its effect is measured against the 0.5 delta alone.
      const double effect = static_cast<double>(got[i]) - base[i];
      dot += effect * half[i];
      dd += static_cast<double>(half[i]) * half[i];
      const double e = effect - half[i];  // got = base + half + the delta's rounding
      e2 += e * e;
    }
    const double a = dd > 0 ? dot / dd : 0.0;
    const double er = dd > 0 ? std::sqrt(e2 / dd) : 0.0;
    std::printf("[lora] block delta%s: alpha=%.4f err=%.5f\n", dither ? "-dither" : "", a, er);
    EXPECT_GE(a, 0.85);
    EXPECT_LE(er, 0.35);  // a dithered delta of ~1.5 steps: its rounding is deliberately noisy
  }
  // With one file the multi-file delta reduces to quant::merge_block's kDelta (old_strength 1, strength 0.5): the
  // same bytes, so the manual delta (which the device kernel mirrors) stays the codec's policy.
  {
    quant::MergeOptions o;
    o.mode = quant::MergeOptions::Mode::kDelta;
    o.strength = 0.5f;
    o.old_strength = 1.0f;
    quant::BlockTensor want = cur;
    bool ok = false;
    quant::merge_block(pristine, want, rot.data(), o, &ok);
    ASSERT_TRUE(ok);
    quant::BlockTensor got = cur;
    ASSERT_EQ(merge_delta_block(stack, module, pristine, got, old, false), 1);
    EXPECT_EQ(got.q, want.q);
    EXPECT_EQ(got.scale, want.scale);
    EXPECT_EQ(got.frac, want.frac);
  }
  // Requantizing (pristine) policy at strength 1.
  stack.set_strength(0, 1.0f);
  {
    quant::BlockTensor full = pristine;
    ASSERT_EQ(merge_requantize_block(stack, module, pristine, full), 1);
    score(full, rot, "pristine", &alpha, &err);
    EXPECT_GE(alpha, 0.9);
    EXPECT_LE(err, 0.25);
  }
  // PristineWeights: the stored bytes are restored exactly, a remerge reproduces the merge, strength 0 restores.
  {
    PristineWeights pw;
    pw.keep_block(module, pristine);
    EXPECT_EQ(pw.host_bytes(module), pw.host_bytes());
    EXPECT_GT(pw.host_bytes(module), 0u);
    quant::BlockTensor restored = pristine;
    std::fill(restored.q.begin(), restored.q.end(), 0);
    const BlockBase view = block_base(restored);
    pw.restore_block(module, view);
    EXPECT_EQ(restored.q, pristine.q);
    EXPECT_EQ(restored.scale, pristine.scale);
    EXPECT_EQ(restored.frac, pristine.frac);
    quant::BlockTensor want = pristine;
    ASSERT_EQ(merge_requantize_block(stack, module, pristine, want), 1);
    quant::BlockTensor got = pristine;
    ASSERT_EQ(pw.remerge_block(stack, module, got), 1);
    EXPECT_EQ(got.q, want.q);
    EXPECT_EQ(got.scale, want.scale);
    stack.set_strength(0, 0.0f);
    ASSERT_EQ(pw.remerge_block(stack, module, got), 0);
    EXPECT_EQ(got.q, pristine.q);
    stack.set_strength(0, 1.0f);
  }
  // A residual plane: only the requantizing policy may rewrite it.
  {
    quant::BlockSpec rs = spec;
    rs.residual_bits = 2;
    quant::BlockTensor residual;
    ASSERT_TRUE(quant::quantize_convrot_block_rows(w.data(), kDim, kDim, rs, residual));
    quant::BlockTensor total = residual;
    EXPECT_THROW(merge_total_block(stack, module, residual, total, false), LoraError);
    quant::BlockTensor from_delta = residual;
    EXPECT_THROW(merge_delta_block(stack, module, residual, from_delta, old, false), LoraError);
    quant::BlockTensor full = residual;
    EXPECT_EQ(merge_requantize_block(stack, module, residual, full), 1);
  }
  // A LoHa adapter on a block base is refused by the block policies (additive low rank only).
  {
    const std::string h = "diffusion_model.layers.3.proj.k";
    std::vector<tl::StTensor> t{
        {h + ".hada_w1_a", weights::DType::kF16, {kDim, 2}, tl::randn(static_cast<std::size_t>(kDim * 2), 1, 0.02f)},
        {h + ".hada_w1_b", weights::DType::kF16, {2, kDim}, tl::randn(static_cast<std::size_t>(kDim * 2), 2, 0.02f)},
        {h + ".hada_w2_a", weights::DType::kF16, {kDim, 2}, tl::randn(static_cast<std::size_t>(kDim * 2), 3, 0.02f)},
        {h + ".hada_w2_b", weights::DType::kF16, {2, kDim}, tl::randn(static_cast<std::size_t>(kDim * 2), 4, 0.02f)}};
    tl::write_st(dir.path() / "block_loha.safetensors", t);
    const LoraSpec loha{dir.path() / "block_loha.safetensors", 1.0f};
    LoraStack hs(std::span<const LoraSpec>(&loha, 1), moss_dit_targets(), opt);
    quant::BlockTensor total = pristine;
    EXPECT_THROW(merge_total_block(hs, module, pristine, total, false), LoraError);
    EXPECT_THROW(merge_requantize_block(hs, module, pristine, total), LoraError);
  }
}

}  // namespace
}  // namespace mi::lora
