// DoRA (weight-decomposed) adapters: the parser (magnitude spellings, shapes, placement), the host merge's
// decomposition (bf16 and INT8 ConvRot), its strength, the converter's baked form, and the device merge's parity
// (skipped without a CUDA device). Compiled with the strict-FP options: the references repeat the merges' own fp32
// sequence, which FMA contraction would fuse.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "core/cuda_check.h"
#include "core/tensor.h"
#include "kernels/lora/lora_merge.h"
#include "models/lora/lora.h"
#include "models/lora/lora_merge_device.h"
#include "test_lora_util.h"
#include "test_util.h"
#include "weights/quant/quant_codec.h"
#include "weights/quant/quant_convert.h"

namespace mi::lora {
namespace {

using mi::testing::TempDir;
using mi::testing::lora::randn;
using mi::testing::lora::StTensor;
using mi::testing::lora::write_st;
using weights::DType;
namespace fs = std::filesystem;

constexpr std::int64_t kD = 3072, kF = 8192;

const TargetModel& model() {
  static const TargetModel m = moss_dit_targets();
  return m;
}

LoraStack open1(const fs::path& p, float strength = 1.0f, LoadOptions opt = {}) {
  const LoraSpec s{p, strength};
  return LoraStack(std::span<const LoraSpec>(&s, 1), model(), opt);
}

// A low-rank adapter with its magnitude: positive values around 1, so a merge that dropped the magnitude would show.
std::vector<StTensor> dora(const std::string& prefix, const std::string& mag_suffix, std::int64_t n, std::int64_t k,
                           std::int64_t r, std::uint32_t seed, float mag_scale = 1.0f, DType dt = DType::kBF16) {
  std::vector<StTensor> t{{prefix + ".lora_down.weight", dt, {r, k}, randn(static_cast<std::size_t>(r * k), seed, 0.02f)},
                          {prefix + ".lora_up.weight", dt, {n, r}, randn(static_cast<std::size_t>(n * r), seed + 1, 0.02f)}};
  std::vector<float> m = randn(static_cast<std::size_t>(n), seed + 2, 0.3f);
  for (float& v : m) v = std::fabs(v) * mag_scale + 1.0f;
  t.push_back({prefix + mag_suffix, dt, {n, 1}, std::move(m)});
  return t;
}

// The reference decomposition of one row (the merge's arithmetic, op by op).
void dora_row_ref(float* w, std::int64_t k, const float* up_row, const float* down, std::int64_t rank, float alpha_scale,
                  float strength, float magnitude) {
  std::vector<float> e(static_cast<std::size_t>(k));
  std::vector<double> acc(static_cast<std::size_t>(k));
  std::fill(acc.begin(), acc.end(), 0.0);
  for (std::int64_t r = 0; r < rank; ++r) {
    const double u = up_row[r];
    const float* d = down + r * k;
    for (std::int64_t c = 0; c < k; ++c) acc[static_cast<std::size_t>(c)] += u * static_cast<double>(d[c]);
  }
  for (std::int64_t c = 0; c < k; ++c) {
    e[static_cast<std::size_t>(c)] = w[c] + alpha_scale * static_cast<float>(acc[static_cast<std::size_t>(c)]);
  }
  const float norm = static_cast<float>(std::sqrt(quant::dora_row_norm_sq(e.data(), k)));
  const float s = magnitude / norm;
  for (std::int64_t c = 0; c < k; ++c) {
    const float scaled = s * e[static_cast<std::size_t>(c)];
    if (strength == 1.0f) {
      w[c] = scaled;
    } else {
      w[c] = w[c] + strength * (scaled - w[c]);
    }
  }
}

// Every magnitude spelling, on a module whose factors are shared: the parser takes all four, and the module is merged
// whatever the placement.
TEST(LoraDora, KeySpellings) {
  TempDir dir("dora_keys");
  std::vector<StTensor> t;
  for (auto& x : dora("lora_unet_layers_0_proj_q", ".dora_scale", kD, kD, 4, 1)) t.push_back(x);
  for (auto& x : dora("diffusion_model.layers.1.proj.o", ".lora_magnitude_vector.weight", kD, kD, 4, 3)) t.push_back(x);
  for (auto& x : dora("layers.2.proj.v", ".lora_magnitude_vector", kD, kD, 4, 5)) t.push_back(x);
  write_st(dir.path() / "a.safetensors", t);
  const LoraStack s = open1(dir.path() / "a.safetensors");
  ASSERT_EQ(s.adapters().size(), 3u);
  for (const Adapter& a : s.adapters()) {
    EXPECT_TRUE(a.dora.has_value()) << a.module;
    EXPECT_FALSE(a.side_branch) << a.module;  // a magnitude scales the base weight: never a side branch
    EXPECT_EQ(a.kind, AdapterKind::kLowRank);
  }
  EXPECT_EQ(s.reports()[0].side_branch, 0);
  EXPECT_EQ(s.reports()[0].merged, 3);
  EXPECT_TRUE(s.reports()[0].unknown.empty());
  ASSERT_EQ(s.reports()[0].notes.size(), 1u);
  EXPECT_NE(s.reports()[0].notes[0].find("DoRA"), std::string::npos);
  // Placement: the side branch cannot apply a magnitude.
  LoadOptions side;
  side.placement = Placement::kSideBranch;
  EXPECT_THROW(open1(dir.path() / "a.safetensors", 1.0f, side), LoraError);
}

// A magnitude's shape must match the target's output rows, [n] or [n, 1]; [1, n] (a per-input-column scale) is
// refused, and so is a magnitude without the factors it would scale.
TEST(LoraDora, MagnitudeShapes) {
  TempDir dir("dora_shapes");
  int n = 0;
  const auto expect_bad = [&](std::vector<StTensor> t, const char* what) {
    const fs::path p = dir.path() / ("b" + std::to_string(n++) + ".safetensors");
    write_st(p, t);
    EXPECT_THROW(open1(p), weights::FormatError) << what;
  };
  {  // [n] is the same magnitude as [n, 1].
    auto t = dora("layers.0.proj.q", ".dora_scale", kD, kD, 2, 1);
    t[2].shape = {kD};
    write_st(dir.path() / "flat.safetensors", t);
    const LoraStack s = open1(dir.path() / "flat.safetensors");
    ASSERT_EQ(s.adapters().size(), 1u);
    EXPECT_TRUE(s.adapters()[0].dora.has_value());
  }
  {  // [1, n]: a per-input-column scale, which the row merge does not implement.
    auto t = dora("layers.0.proj.q", ".dora_scale", kD, kD, 2, 3);
    t[2].shape = {1, kD};
    expect_bad(std::move(t), "[1, n]");
  }
  {  // Rows that are not the target's.
    auto t = dora("layers.0.proj.q", ".dora_scale", kD - 1, kD, 2, 5);
    expect_bad(std::move(t), "short magnitude");
  }
  {  // A magnitude with no factors.
    expect_bad({{"layers.0.proj.q.dora_scale", DType::kBF16, {kD, 1}, randn(kD, 7)}}, "magnitude alone");
  }
  {  // A magnitude on a LoHa module: not a low-rank adapter.
    std::vector<StTensor> t{{"layers.0.proj.q.hada_w1_a", DType::kBF16, {kD, 2}, randn(kD * 2, 1, 0.1f)},
                            {"layers.0.proj.q.hada_w1_b", DType::kBF16, {2, kD}, randn(2 * kD, 2, 0.1f)},
                            {"layers.0.proj.q.hada_w2_a", DType::kBF16, {kD, 2}, randn(kD * 2, 3, 0.1f)},
                            {"layers.0.proj.q.hada_w2_b", DType::kBF16, {2, kD}, randn(2 * kD, 4, 0.1f)},
                            {"layers.0.proj.q.dora_scale", DType::kBF16, {kD, 1}, randn(kD, 5)}};
    expect_bad(std::move(t), "LoHa + magnitude");
  }
  {  // A non-finite magnitude.
    auto t = dora("layers.0.proj.q", ".dora_scale", kD, kD, 2, 9);
    t[2].values[3] = std::numeric_limits<float>::infinity();
    expect_bad(std::move(t), "non-finite magnitude");
  }
}

// A base format that cannot take a merge refuses the adapter, naming it as DoRA rather than as a placement problem.
TEST(LoraDora, RefusesPacked4Bases) {
  TempDir dir("dora_packed4");
  write_st(dir.path() / "a.safetensors", dora("layers.0.proj.q", ".dora_scale", kD, kD, 2, 1));
  LoadOptions packed4;
  packed4.base_format = [](std::string_view) { return BaseFormat::kNvfp4; };
  EXPECT_THROW(open1(dir.path() / "a.safetensors", 1.0f, packed4), LoraError);
  LoadOptions int8;
  int8.int8_block_gemms = true;
  const LoraStack s = open1(dir.path() / "a.safetensors", 1.0f, int8);  // INT8 ConvRot can be merged into
  EXPECT_EQ(s.reports()[0].merged, 1);
  ASSERT_EQ(s.reports()[0].warnings.size(), 1u);
  EXPECT_NE(s.reports()[0].warnings[0].find("INT8"), std::string::npos);
}

// The merge decomposes each row: strength 1 writes the decomposed row, 0 leaves the bits untouched, a fraction moves
// linearly toward the base, and the delta alone (a plain LoRA of the same factors) is not the same weight.
TEST(LoraDora, MergeIsADecomposition) {
  TempDir dir("dora_merge");
  const std::string h = "diffusion_model.text_embedder.blocks.0.ffn_up";
  const std::int64_t n = kF, k = kD, r = 4;
  std::vector<StTensor> t = dora(h, ".dora_scale", n, k, r, 1);
  write_st(dir.path() / "a.safetensors", t);
  const std::vector<float> base = randn(static_cast<std::size_t>(n * k), 11, 0.05f);

  for (const float strength : {1.0f, 0.5f, 0.0f}) {
    const LoraStack s = open1(dir.path() / "a.safetensors", strength);
    ASSERT_EQ(s.adapters().size(), 1u);
    const Adapter& a = s.adapters()[0];
    ASSERT_TRUE(a.dora.has_value());
    const std::vector<float> down = s.read(a.parts[0]), up = s.read(a.parts[1]), mag_file = s.read(*a.dora, a.row0, a.n);
    std::vector<float> got = base;
    // Strength 0 keeps every bit: nothing is merged.
    EXPECT_EQ(add_merged_rows(s, "text_embedder.blocks.0.ffn_up", 0, n, got.data()), strength == 0.0f ? 0 : 1);
    std::size_t bad = 0;
    for (std::int64_t i = 0; i < n; ++i) {
      std::vector<float> want(base.begin() + i * k, base.begin() + (i + 1) * k);
      dora_row_ref(want.data(), k, up.data() + i * r, down.data(), r, 1.0f /* alpha / rank = 1 */, strength,
                   mag_file[static_cast<std::size_t>(i)]);
      for (std::int64_t c = 0; c < k; ++c) bad += want[static_cast<std::size_t>(c)] != got[static_cast<std::size_t>(i * k + c)];
    }
    EXPECT_EQ(bad, 0u) << "strength " << strength;
    if (strength == 0.0f) {
      EXPECT_EQ(got, base);
    }
  }

  // bf16: the merged bits are the fp32 result rounded once.
  {
    const LoraStack s = open1(dir.path() / "a.safetensors", 1.0f);
    std::vector<std::uint16_t> w = mi::testing::lora::to_bf16(base);
    EXPECT_EQ(merge_bf16(s, "text_embedder.blocks.0.ffn_up", w.data(), n, k, nullptr, 3), 1);
    std::vector<float> fp32 = base;
    add_merged_rows(s, "text_embedder.blocks.0.ffn_up", 0, n, fp32.data());
    std::size_t diff = 0;
    for (std::size_t i = 0; i < w.size(); ++i) diff += w[i] != quant::float_to_bf16(fp32[i]);
    EXPECT_EQ(diff, 0u);
    // The decomposed row is not the plain delta: the magnitude scales the base row too.
    std::vector<float> additive = base;
    std::vector<double> acc(static_cast<std::size_t>(k));
    const Adapter& a = s.adapters()[0];
    const std::vector<float> down = s.read(a.parts[0]), up = s.read(a.parts[1]);
    for (std::int64_t i = 0; i < n; ++i) {
      quant::lora_merge_row(additive.data() + i * k, k, up.data() + i * r, down.data(), r, 1.0f, acc.data());
    }
    std::size_t same = 0;
    for (std::size_t i = 0; i < fp32.size(); ++i) same += fp32[i] == additive[i];
    EXPECT_LT(same, fp32.size() / 10);
  }

  // A zero row has no direction to keep: the merge refuses it instead of writing zeros.
  {
    std::vector<StTensor> z = t;
    z[0].values.assign(static_cast<std::size_t>(r * k), 0.0f);  // down = 0
    z[1].values.assign(static_cast<std::size_t>(n * r), 0.0f);  // up = 0
    write_st(dir.path() / "zero.safetensors", z);
    const LoraStack s = open1(dir.path() / "zero.safetensors", 1.0f);
    std::vector<float> w(k, 0.0f);  // an all-zero row: the norm is 0
    EXPECT_THROW(add_merged_rows(s, "text_embedder.blocks.0.ffn_up", 0, 1, w.data()), LoraError);
  }
}

// DoRA into an INT8 ConvRot base: dequantize, decompose, requantize: the reference sequence of quant_codec calls.
TEST(LoraDora, RequantizeInt8ConvRot) {
  TempDir dir("dora_int8");
  const std::string h = "diffusion_model.layers.3.proj.ffn_down";
  const std::int64_t n = kD, k = kF, r = 4;
  std::vector<StTensor> t = dora(h, ".dora_scale", n, k, r, 2);
  write_st(dir.path() / "a.safetensors", t);
  const LoraStack s = open1(dir.path() / "a.safetensors", 0.75f);
  const std::vector<float> w = randn(static_cast<std::size_t>(n * k), 5, 0.02f);
  std::vector<std::int8_t> q(static_cast<std::size_t>(n * k));
  std::vector<float> sc(static_cast<std::size_t>(n));
  ASSERT_TRUE(quant::quantize_convrot_rows(w.data(), n, k, 256, q.data(), sc.data()));

  std::vector<float> deq(static_cast<std::size_t>(n * k));
  quant::dequantize_rows(q.data(), sc.data(), n, k, 256, deq.data());
  const Adapter& a = s.adapters()[0];
  const std::vector<float> down = s.read(a.parts[0]), up = s.read(a.parts[1]), mag = s.read(*a.dora, a.row0, a.n);
  for (std::int64_t i = 0; i < n; ++i) {
    dora_row_ref(deq.data() + i * k, k, up.data() + i * r, down.data(), r, 1.0f, 0.75f, mag[static_cast<std::size_t>(i)]);
  }
  std::vector<std::int8_t> want_q(q.size());
  std::vector<float> want_s(sc.size());
  // The merge requantizes on merge_quant_range() (125 by default), not the quantizer's 127 default.
  ASSERT_TRUE(quant::quantize_convrot_rows(deq.data(), n, k, 256, want_q.data(), want_s.data(), merge_quant_range()));
  std::vector<std::int8_t> got_q = q;
  std::vector<float> got_s = sc;
  EXPECT_EQ(merge_requantize_int8(s, "layers.3.proj.ffn_down", got_q.data(), got_s.data(), n, k, 256, 4), 1);
  EXPECT_EQ(got_q, want_q);
  EXPECT_EQ(got_s, want_s);
}

// A strength change re-merges from the pristine bits and gives the strength it names (the pristine copy is taken
// before the first merge).
TEST(LoraDora, StrengthChangeRemerges) {
  TempDir dir("dora_strength");
  const std::string h = "diffusion_model.layers.5.proj.o";
  write_st(dir.path() / "a.safetensors", dora(h, ".dora_scale", kD, kD, 2, 7));
  LoraStack s = open1(dir.path() / "a.safetensors", 1.0f);
  const std::vector<std::uint16_t> base = mi::testing::lora::to_bf16(randn(static_cast<std::size_t>(kD * kD), 13, 0.05f));
  PristineWeights pristine;
  std::vector<std::uint16_t> merged = base;
  pristine.keep_bf16("layers.5.proj.o", base.data(), kD, kD);
  EXPECT_EQ(pristine.remerge_bf16(s, "layers.5.proj.o", merged.data()), 1);

  s.set_strength(0, 0.25f);
  std::vector<std::uint16_t> again = base;
  EXPECT_EQ(pristine.remerge_bf16(s, "layers.5.proj.o", again.data()), 1);
  // The same as merging the base at that strength, and not the strength-1 result.
  std::vector<std::uint16_t> want = base;
  EXPECT_EQ(merge_bf16(s, "layers.5.proj.o", want.data(), kD, kD), 1);
  EXPECT_EQ(again, want);
  std::size_t diff = 0;
  for (std::size_t i = 0; i < merged.size(); ++i) diff += merged[i] != again[i];
  EXPECT_GT(diff, merged.size() / 2);
  // Strength 0 restores the pristine bits.
  s.set_strength(0, 0.0f);
  std::vector<std::uint16_t> off = base;
  EXPECT_EQ(pristine.remerge_bf16(s, "layers.5.proj.o", off.data()), 0);
  EXPECT_EQ(off, base);
}

// A DoRA adapter and a plain LoRA on one module apply in stack order, each to the weight the other left.
TEST(LoraDora, MixedWithPlainLora) {
  TempDir dir("dora_mixed");
  write_st(dir.path() / "a.safetensors", dora("diffusion_model.layers.2.proj.q", ".dora_scale", kD, kD, 2, 1));
  write_st(dir.path() / "b.safetensors", {{"diffusion_model.layers.2.proj.q.lora_down.weight", DType::kBF16, {2, kD}, randn(2 * kD, 21, 0.02f)},
                                          {"diffusion_model.layers.2.proj.q.lora_up.weight", DType::kBF16, {kD, 2}, randn(2 * kD, 22, 0.02f)}});
  const LoraSpec specs[] = {{dir.path() / "a.safetensors", 0.8f}, {dir.path() / "b.safetensors", 1.0f}};
  LoadOptions merge;  // the plain adapter would be a side branch under the default placement
  merge.placement = Placement::kMerge;
  const LoraStack s(specs, model(), merge);
  const std::string module = "layers.2.proj.q";
  ASSERT_EQ(s.adapters_of(module).size(), 2u);

  const std::vector<float> base = randn(static_cast<std::size_t>(kD * kD), 31, 0.05f);
  std::vector<float> got = base;
  EXPECT_EQ(add_merged_rows(s, module, 0, kD, got.data()), 2);
  std::vector<float> want = base;
  std::vector<double> acc(static_cast<std::size_t>(kD));
  for (const Adapter* a : s.adapters_of(module)) {
    const std::vector<float> down = s.read(a->parts[0]), up = s.read(a->parts[1]);
    if (a->dora) {
      const std::vector<float> mag = s.read(*a->dora, a->row0, a->n);
      for (std::int64_t i = 0; i < kD; ++i) {
        dora_row_ref(want.data() + i * kD, kD, up.data() + i * a->rank, down.data(), a->rank,
                     static_cast<float>(a->alpha_scale), s.strength(a->lora), mag[static_cast<std::size_t>(i)]);
      }
    } else {
      for (std::int64_t i = 0; i < kD; ++i) {
        quant::lora_merge_row(want.data() + i * kD, kD, up.data() + i * a->rank, down.data(), a->rank, s.coef(*a), acc.data());
      }
    }
  }
  EXPECT_EQ(got, want);
}

// The converter bakes a DoRA file into the weights it writes (quantize --lora), with the runtime merge's arithmetic.
TEST(LoraDora, ConverterBakesTheDecomposition) {
  const std::vector<float> base = randn(64 * 128, 41, 0.2f);
  const std::vector<float> down = randn(4 * 128, 42, 0.02f);
  const std::vector<float> up = randn(64 * 4, 43, 0.02f);
  std::vector<float> mag = randn(64, 44, 0.3f);
  for (float& v : mag) v = std::fabs(v) + 1.0f;
  std::vector<double> acc(128);
  for (std::int64_t r = 0; r < 64; ++r) {
    std::vector<float> row(base.begin() + r * 128, base.begin() + (r + 1) * 128);
    std::vector<float> want = row;
    quant::lora_dora_row(want.data(), 128, up.data() + r * 4, down.data(), 4, 1.0f, 0.75f, mag[static_cast<std::size_t>(r)], acc.data());
    // The runtime's row scale and decomposition agree op for op.
    dora_row_ref(row.data(), 128, up.data() + r * 4, down.data(), 4, 1.0f, 0.75f, mag[static_cast<std::size_t>(r)]);
    EXPECT_EQ(want, row) << r;
  }
  // Strength 1 writes the decomposed row; 0 leaves it untouched.
  std::vector<float> row(base.begin(), base.begin() + 128);
  const std::vector<float> keep = row;
  quant::lora_dora_row(row.data(), 128, up.data(), down.data(), 4, 1.0f, 0.0f, mag[0], acc.data());
  EXPECT_EQ(row, keep);
}

// The bf16 DoRA kernel's row loop, on the host: one CTA per row, thread t owning the contiguous columns
// [t * chunk, min(k, (t + 1) * chunk)) of chunk = ceil(k / threads), its partial sum over them ascending, the partials
// added in ascending thread order. At the launcher's tiling (kDoraNormThreads) it gives merge_bf16's bits, so the
// device kernel's equality is structural. Other tilings agree on this data too, the fp64 sums differing below bf16
// resolution: the shared tiling is the contract, not slack in the check.
TEST(LoraDora, KernelTilingMatchesHostMerge) {
  TempDir dir("dora_tiling");
  const std::string h = "layers.4.proj.q";
  const std::int64_t n = kD, k = kD, r = 2;
  write_st(dir.path() / "a.safetensors", dora("diffusion_model." + h, ".dora_scale", n, k, r, 3));
  const std::vector<float> base = randn(static_cast<std::size_t>(n * k), 17, 0.05f);
  const std::vector<std::uint16_t> base16 = mi::testing::lora::to_bf16(base);

  // The kernel, row by row, with `threads` threads and the adapter sequence of the stack.
  const auto kernel_model = [&](const LoraStack& s, float strength, int threads, std::int64_t row0, std::int64_t rows,
                                const std::vector<std::uint16_t>& w) {
    std::vector<std::uint16_t> out(w);
    const Adapter& a = s.adapters()[0];
    const std::vector<float> down = s.read(a.parts[0]), up = s.read(a.parts[1]), mag = s.read(*a.dora, a.row0, a.n);
    const std::int64_t chunk = (k + threads - 1) / threads;
    for (std::int64_t i = 0; i < rows; ++i) {
      std::vector<float> v(static_cast<std::size_t>(k));
      for (std::int64_t c = 0; c < k; ++c) v[static_cast<std::size_t>(c)] = quant::bf16_to_float(w[static_cast<std::size_t>((row0 + i) * k + c)]);
      std::vector<double> partial(static_cast<std::size_t>(threads), 0.0);
      for (int t = 0; t < threads; ++t) {
        const std::int64_t c0 = t * chunk, c1 = std::min(k, c0 + chunk);
        double part = 0.0;
        for (std::int64_t c = c0; c < c1; ++c) {
          double acc = 0.0;
          for (std::int64_t j = 0; j < a.rank; ++j) {
            acc = std::fma(static_cast<double>(up[static_cast<std::size_t>(i * a.rank + j)]),
                           static_cast<double>(down[static_cast<std::size_t>(j * k + c)]), acc);
          }
          const float e = v[static_cast<std::size_t>(c)] + static_cast<float>(a.alpha_scale) * static_cast<float>(acc);
          const double x = static_cast<double>(e);
          part += x * x;
        }
        partial[static_cast<std::size_t>(t)] = part;
      }
      double norm2 = 0.0;
      for (int t = 0; t < threads; ++t) norm2 += partial[static_cast<std::size_t>(t)];
      const float scale = mag[static_cast<std::size_t>(i)] / static_cast<float>(std::sqrt(norm2));
      for (std::int64_t c = 0; c < k; ++c) {
        double acc = 0.0;
        for (std::int64_t j = 0; j < a.rank; ++j) {
          acc = std::fma(static_cast<double>(up[static_cast<std::size_t>(i * a.rank + j)]),
                         static_cast<double>(down[static_cast<std::size_t>(j * k + c)]), acc);
        }
        const float e = v[static_cast<std::size_t>(c)] + static_cast<float>(a.alpha_scale) * static_cast<float>(acc);
        const float scaled = scale * e;
        const float y = strength == 1.0f ? scaled : v[static_cast<std::size_t>(c)] + strength * (scaled - v[static_cast<std::size_t>(c)]);
        out[static_cast<std::size_t>((row0 + i) * k + c)] = quant::float_to_bf16(y);
      }
    }
    return out;
  };

  const std::int64_t rows = 96;
  for (const float strength : {1.0f, 0.5f}) {
    const LoraStack s = open1(dir.path() / "a.safetensors", strength);
    std::vector<std::uint16_t> want = base16;
    ASSERT_EQ(merge_bf16(s, h, want.data(), n, k), 1);
    const std::vector<std::uint16_t> model = kernel_model(s, strength, kDoraNormThreads, 0, rows, base16);
    std::size_t differs = 0;
    for (std::int64_t i = 0; i < rows; ++i) {
      for (std::int64_t c = 0; c < k; ++c) {
        const std::size_t e = static_cast<std::size_t>(i * k + c);
        differs += model[e] != want[e];
      }
    }
    EXPECT_EQ(differs, 0u) << "strength " << strength;
  }
}

// A real exported adapter (a kohakumoss `comfy` DoRA file, e.g. a rank-64 block adapter) parses completely: every
// key applies, every module merges, and each magnitude has its target's rows. Skipped unless MI_LORA_DORA_FILE names
// one (the repository carries no adapter of its own).
TEST(LoraDora, RealFile) {
  const char* path = std::getenv("MI_LORA_DORA_FILE");
  if (path == nullptr || *path == '\0') GTEST_SKIP() << "set MI_LORA_DORA_FILE to a DoRA adapter";
  const LoraStack s = open1(fs::path(path));
  const std::vector<FileReport>& reps = s.reports();
  ASSERT_EQ(reps.size(), 1u);
  EXPECT_TRUE(reps[0].unknown.empty());
  EXPECT_EQ(reps[0].side_branch, 0);
  EXPECT_EQ(reps[0].merged, reps[0].adapters);
  EXPECT_GT(reps[0].adapters, 0);
  std::int64_t merged = 0;
  for (const Adapter& a : s.adapters()) {
    EXPECT_TRUE(a.dora.has_value()) << a.module;
    EXPECT_FALSE(a.side_branch) << a.module;
    const std::vector<float> m = s.read(*a.dora, a.row0, a.n);
    ASSERT_EQ(static_cast<std::int64_t>(m.size()), a.n) << a.module;
    for (float v : m) {
      ASSERT_TRUE(std::isfinite(v) && v > 0.0f) << a.module;  // a magnitude, not a signed scale
    }
    ++merged;
  }
  EXPECT_EQ(merged, reps[0].adapters);
  // The file's own factors and magnitudes merge on the host (a synthetic base of that module's shape): the
  // decomposition moves every row and stays finite.
  const Adapter& a = s.adapters()[0];
  const std::vector<std::uint16_t> base = mi::testing::lora::to_bf16(randn(static_cast<std::size_t>(a.n * a.k), 5, 0.05f));
  std::vector<std::uint16_t> w = base;
  EXPECT_EQ(merge_bf16(s, a.module, w.data(), a.n, a.k), 1);
  std::size_t changed = 0, bad = 0;
  for (std::size_t i = 0; i < w.size(); ++i) {
    changed += w[i] != base[i];
    bad += !std::isfinite(quant::bf16_to_float(w[i]));
  }
  EXPECT_GT(changed, w.size() / 2) << a.module;
  EXPECT_EQ(bad, 0u) << a.module;
}

// The device merge gives the host merge's bits for a DoRA adapter (one CTA per row, its whole width), and for a mixed
// stack of a DoRA and a plain adapter; the INT8 ConvRot kernel does the same.
TEST(LoraDora, DeviceMergeEqualsHostMerge) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP() << "no CUDA device";
  TempDir dir("dora_device");
  const std::string module = "layers.3.proj.k";
  std::vector<StTensor> t = dora("diffusion_model.layers.3.proj.k", ".dora_scale", kD, kD, 40, 51);
  write_st(dir.path() / "a.safetensors", t);
  write_st(dir.path() / "b.safetensors", {{"diffusion_model.layers.3.proj.k.lora_down.weight", DType::kBF16, {5, kD}, randn(5 * kD, 61, 0.02f)},
                                          {"diffusion_model.layers.3.proj.k.lora_up.weight", DType::kBF16, {kD, 5}, randn(kD * 5, 62, 0.02f)}});
  const LoraSpec specs[] = {{dir.path() / "a.safetensors", 0.6f}, {dir.path() / "b.safetensors", 0.9f}};
  LoadOptions merge;  // the plain adapter would be a side branch under the default placement, and merge_bf16 skips those
  merge.placement = Placement::kMerge;
  const LoraStack s(specs, model(), merge);
  ASSERT_EQ(s.adapters_of(module).size(), 2u);
  ASSERT_TRUE(device_mergeable(s, module));
  ASSERT_TRUE(device_mergeable_int8(s, module, 256));

  const mi::testing::lora::StTensor& src = t[2];
  (void)src;
  std::vector<std::uint16_t> base = mi::testing::lora::to_bf16(randn(static_cast<std::size_t>(kD * kD), 71, 0.5f));
  std::vector<std::uint16_t> want = base;
  ASSERT_EQ(merge_bf16(s, module, want.data(), kD, kD), 2);

  const std::size_t full = device_merge_full_scratch(s, module, false);
  DeviceBuffer scratch(full);
  DeviceBuffer wb(base.size() * 2);
  wb.upload(base.data(), base.size() * 2);
  EXPECT_EQ(merge_bf16_device(s, module, static_cast<std::uint16_t*>(wb.get()), kD, kD, false, scratch.get(), full,
                              nullptr), 2);
  std::vector<std::uint16_t> got(base.size());
  wb.download(got.data(), got.size() * 2);
  EXPECT_EQ(got, want);

  // INT8 ConvRot: the dequantized row is decomposed in the kernel, then requantized.
  const std::vector<float> w32 = randn(static_cast<std::size_t>(kD * kD), 72, 0.02f);
  std::vector<std::int8_t> q(static_cast<std::size_t>(kD * kD));
  std::vector<float> sc(static_cast<std::size_t>(kD));
  ASSERT_TRUE(quant::quantize_convrot_rows(w32.data(), kD, kD, 256, q.data(), sc.data()));
  std::vector<std::int8_t> want_q = q;
  std::vector<float> want_s = sc;
  ASSERT_EQ(merge_requantize_int8(s, module, want_q.data(), want_s.data(), kD, kD, 256), 2);

  const std::size_t full8 = device_merge_int8_full_scratch(s, module, false);
  DeviceBuffer scratch8(full8);
  DeviceBuffer dq(static_cast<std::size_t>(kD * kD));
  DeviceBuffer ds(static_cast<std::size_t>(kD) * sizeof(float));
  dq.upload(q.data(), q.size());
  ds.upload(sc.data(), sc.size() * sizeof(float));
  EXPECT_EQ(merge_requantize_int8_device(s, module, static_cast<std::int8_t*>(dq.get()),
                                         static_cast<float*>(ds.get()), kD, kD, 256, false, scratch8.get(), full8, nullptr), 2);
  std::vector<std::int8_t> got_q(q.size());
  std::vector<float> got_s(sc.size());
  dq.download(got_q.data(), got_q.size());
  ds.download(got_s.data(), got_s.size() * sizeof(float));
  EXPECT_EQ(got_q, want_q);
  EXPECT_EQ(got_s, want_s);
}

}  // namespace
}  // namespace mi::lora
