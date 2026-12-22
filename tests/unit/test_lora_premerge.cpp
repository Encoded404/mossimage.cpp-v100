// The merged-DiT cache's guards: unsupported bases leave the normal runtime-LoRA path untouched.
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "pipeline/lora_premerge.h"
#include "test_lora_util.h"
#include "weights/file_reader.h"
#include "weights/quant/quant_model.h"
#include "weights/quant/quant_codec.h"
#include "test_util.h"
#include "weights/safetensors.h"

namespace mi::pipeline {
namespace {

using mi::testing::TempDir;
using mi::testing::lora::StTensor;
using mi::testing::lora::write_st;
using mi::testing::write_safetensors;
using weights::DType;

TEST(LoraPremerge, MergesSmallBf16File) {
  TempDir dir("lora_premerge_merge");
  constexpr std::int64_t n = 8, k = 8, r = 2;
  const std::string module = "m";
  const std::filesystem::path base = dir.path() / "base.safetensors";
  const std::filesystem::path lora = dir.path() / "adapter.safetensors";
  const std::filesystem::path out = dir.path() / "merged.safetensors";
  std::vector<float> w = mi::testing::lora::randn(static_cast<std::size_t>(n * k), 7, 0.2f);
  write_st(base, {{module + ".weight", DType::kBF16, {n, k}, w}});
  const std::vector<float> down = mi::testing::lora::randn(static_cast<std::size_t>(r * k), 11, 0.05f);
  const std::vector<float> up = mi::testing::lora::randn(static_cast<std::size_t>(n * r), 13, 0.05f);
  write_st(lora, {{module + ".lora_A.weight", DType::kBF16, {r, k}, down},
                  {module + ".lora_B.weight", DType::kBF16, {n, r}, up}});

  mi::lora::TargetModel target;
  target.blocks = 0;
  target.modules.push_back({module, n, k, false, -1, mi::lora::BlockGemm::kQ});
  const mi::lora::LoraSpec spec{lora, 1.0f};
  mi::lora::LoadOptions lo;
  lo.placement = mi::lora::Placement::kMerge;
  lo.keep_pristine = false;
  const mi::lora::LoraStack stack(std::span<const mi::lora::LoraSpec>(&spec, 1), target, lo);

  // The quant model's public structs let this test use a small one-linear DiT; the production path opens a real file.
  const weights::SafetensorsFile st(base);
  const weights::TensorInfo* wt = st.find(module + ".weight");
  ASSERT_NE(wt, nullptr);
  quant::QuantModel qm;
  qm.kind = quant::ModelKind::kDiT;
  qm.base_dir = dir.path();
  qm.files.push_back({base.filename().string(), st.file_size(), 0});
  quant::QuantLinear l;
  l.name = module;
  l.spec = quant::QuantSpec::bf16();
  l.encoding = quant::Encoding::kRaw;
  l.n = n;
  l.k = k;
  l.weight = {wt->name, wt->dtype, wt->shape, 0, wt->offset, wt->nbytes};
  qm.linears.push_back(l);

  premerge_file(base, out, qm, stack);

  std::vector<std::uint16_t> want = mi::testing::lora::to_bf16(w);
  mi::lora::merge_bf16(stack, module, want.data(), n, k);
  const weights::SafetensorsFile merged(out);
  const weights::TensorInfo* mt = merged.find(module + ".weight");
  ASSERT_NE(mt, nullptr);
  std::vector<std::uint16_t> got(static_cast<std::size_t>(n * k));
  weights::FileReader(out).read_at(mt->offset, got.data(), got.size() * sizeof(got[0]));
  EXPECT_EQ(got, want);
}

TEST(LoraPremerge, MergesSmallInt8File) {
  TempDir dir("lora_premerge_int8");
  constexpr std::int64_t n = 8, k = 256, r = 2;
  const std::string module = "layers.0.proj.q";
  const std::filesystem::path base = dir.path() / "base.safetensors";
  const std::filesystem::path lora = dir.path() / "adapter.safetensors";
  const std::filesystem::path out = dir.path() / "merged.safetensors";
  std::vector<float> q(static_cast<std::size_t>(n * k));
  for (std::size_t i = 0; i < q.size(); ++i) q[i] = static_cast<float>(static_cast<int>((i * 37 + 11) % 255) - 127);
  std::vector<float> scale(static_cast<std::size_t>(n), 0.01f);
  write_st(base, {{module + ".weight", DType::kI8, {n, k}, q},
                  {module + ".weight_scale", DType::kF32, {n}, scale}});
  write_st(lora, {{module + ".lora_A.weight", DType::kBF16, {r, k},
                   mi::testing::lora::randn(static_cast<std::size_t>(r * k), 21, 0.02f)},
                  {module + ".lora_B.weight", DType::kBF16, {n, r},
                   mi::testing::lora::randn(static_cast<std::size_t>(n * r), 23, 0.02f)}});

  mi::lora::TargetModel target;
  target.blocks = 0;
  target.modules.push_back({module, n, k, false, -1, mi::lora::BlockGemm::kQ});
  const mi::lora::LoraSpec spec{lora, 1.0f};
  mi::lora::LoadOptions lo;
  lo.placement = mi::lora::Placement::kMerge;
  lo.keep_pristine = false;
  const mi::lora::LoraStack stack(std::span<const mi::lora::LoraSpec>(&spec, 1), target, lo);

  const weights::SafetensorsFile st(base);
  const weights::TensorInfo* wt = st.find(module + ".weight");
  const weights::TensorInfo* sc = st.find(module + ".weight_scale");
  ASSERT_NE(wt, nullptr);
  ASSERT_NE(sc, nullptr);
  quant::QuantModel qm;
  qm.kind = quant::ModelKind::kDiT;
  qm.base_dir = dir.path();
  qm.files.push_back({base.filename().string(), st.file_size(), 0});
  quant::QuantLinear l;
  l.name = module;
  l.spec = quant::QuantSpec::int8_convrot(256);
  l.encoding = quant::Encoding::kRaw;
  l.n = n;
  l.k = k;
  l.weight = {wt->name, wt->dtype, wt->shape, 0, wt->offset, wt->nbytes};
  l.scale = weights::IndexedTensor{sc->name, sc->dtype, sc->shape, 0, sc->offset, sc->nbytes};
  qm.linears.push_back(l);

  premerge_file(base, out, qm, stack);

  std::vector<std::int8_t> want_q(static_cast<std::size_t>(n * k));
  for (std::size_t i = 0; i < want_q.size(); ++i) want_q[i] = static_cast<std::int8_t>(q[i]);
  std::vector<float> want_s = scale;
  mi::lora::merge_requantize_int8(stack, module, want_q.data(), want_s.data(), n, k, 256);
  const weights::SafetensorsFile merged(out);
  const weights::TensorInfo* mq = merged.find(module + ".weight");
  const weights::TensorInfo* ms = merged.find(module + ".weight_scale");
  ASSERT_NE(mq, nullptr);
  ASSERT_NE(ms, nullptr);
  std::vector<std::int8_t> got_q(want_q.size());
  std::vector<float> got_s(want_s.size());
  weights::FileReader(out).read_at(mq->offset, got_q.data(), got_q.size());
  weights::FileReader(out).read_at(ms->offset, got_s.data(), got_s.size() * sizeof(float));
  EXPECT_EQ(got_q, want_q);
  EXPECT_EQ(got_s, want_s);
}

TEST(LoraPremerge, MergesSmallBlockFile) {
  TempDir dir("lora_premerge_block");
  constexpr std::int64_t n = 8, k = 256, r = 2, block = 32;
  constexpr std::int64_t nb = k / block;
  const std::string module = "layers.0.proj.q";
  const std::filesystem::path base = dir.path() / "base.safetensors";
  const std::filesystem::path lora = dir.path() / "adapter.safetensors";
  const std::filesystem::path out = dir.path() / "merged.safetensors";
  std::vector<float> q(static_cast<std::size_t>(n * k));
  for (std::size_t i = 0; i < q.size(); ++i) q[i] = static_cast<float>(static_cast<int>((i * 29 + 5) % 125) - 62);
  std::vector<float> scale(static_cast<std::size_t>(n * nb));
  for (std::size_t i = 0; i < scale.size(); ++i) scale[i] = 0.02f + 0.001f * static_cast<float>(i % 7);
  write_st(base, {{module + ".weight", DType::kI8, {n, k}, q},
                  {module + ".weight_scale", DType::kF16, {nb, n}, scale}});
  write_st(lora, {{module + ".lora_A.weight", DType::kBF16, {r, k},
                   mi::testing::lora::randn(static_cast<std::size_t>(r * k), 31, 0.02f)},
                  {module + ".lora_B.weight", DType::kBF16, {n, r},
                   mi::testing::lora::randn(static_cast<std::size_t>(n * r), 33, 0.02f)}});

  quant::BlockSpec bs;
  bs.block = block;
  bs.scale = quant::BlockScale::kF16;
  bs.value_bits = 8;
  bs.residual_bits = 0;
  bs.range = 127.0f;
  bs.group = 256;
  mi::lora::TargetModel target;
  target.blocks = 1;
  target.dim = n;
  target.modules.push_back({module, n, k, false, 0, mi::lora::BlockGemm::kQ});
  const mi::lora::LoraSpec spec{lora, 1.0f};
  mi::lora::LoadOptions lo;
  lo.placement = mi::lora::Placement::kMerge;
  lo.keep_pristine = false;
  lo.base_format = [](std::string_view) { return mi::lora::BaseFormat::kInt8Block; };
  const mi::lora::LoraStack stack(std::span<const mi::lora::LoraSpec>(&spec, 1), target, lo);

  const weights::SafetensorsFile st(base);
  const weights::TensorInfo* wt = st.find(module + ".weight");
  const weights::TensorInfo* sc = st.find(module + ".weight_scale");
  ASSERT_NE(wt, nullptr);
  ASSERT_NE(sc, nullptr);
  quant::QuantModel qm;
  qm.kind = quant::ModelKind::kDiT;
  qm.base_dir = dir.path();
  qm.files.push_back({base.filename().string(), st.file_size(), 0});
  quant::QuantLinear l;
  l.name = module;
  l.spec = quant::QuantSpec::int8_block(bs);
  l.encoding = quant::Encoding::kInt8BlockRaw;
  l.n = n;
  l.k = k;
  l.weight = {wt->name, wt->dtype, wt->shape, 0, wt->offset, wt->nbytes};
  l.scale = weights::IndexedTensor{sc->name, sc->dtype, sc->shape, 0, sc->offset, sc->nbytes};
  qm.linears.push_back(l);

  premerge_file(base, out, qm, stack);

  quant::BlockTensor pristine;
  pristine.spec = bs;
  pristine.n = n;
  pristine.k = k;
  pristine.nb = nb;
  pristine.q.resize(static_cast<std::size_t>(pristine.q_bytes()));
  weights::FileReader(base).read_at(wt->offset, pristine.q.data(), pristine.q.size());
  pristine.scale.resize(static_cast<std::size_t>(pristine.scale_count()));
  weights::FileReader(base).read_at(sc->offset, pristine.scale.data(), pristine.scale.size() * sizeof(std::uint16_t));
  quant::BlockTensor want = pristine;
  mi::lora::merge_total_block(stack, module, pristine, want, true);
  const weights::SafetensorsFile merged(out);
  const weights::TensorInfo* mq = merged.find(module + ".weight");
  const weights::TensorInfo* ms = merged.find(module + ".weight_scale");
  ASSERT_NE(mq, nullptr);
  ASSERT_NE(ms, nullptr);
  std::vector<std::int8_t> got_q(want.q.size());
  std::vector<std::uint16_t> got_s(want.scale.size());
  weights::FileReader(out).read_at(mq->offset, got_q.data(), got_q.size());
  weights::FileReader(out).read_at(ms->offset, got_s.data(), got_s.size() * sizeof(std::uint16_t));
  EXPECT_EQ(got_q, want.q);
  EXPECT_EQ(got_s, want.scale);
}

TEST(LoraPremerge, ProbeReportsReadinessAndCacheIsReused) {
  TempDir dir("lora_premerge_probe");
  constexpr std::int64_t n = 3072, k = 3072, r = 2;
  const std::filesystem::path base = dir.path() / "base.safetensors";
  const std::filesystem::path lora = dir.path() / "adapter.safetensors";
  const std::filesystem::path cache = dir.path() / "cache";
  write_st(base, {{"layers.0.proj.q.weight", DType::kBF16, {n, k}, std::vector<float>(static_cast<std::size_t>(n * k), 0.0f)}});
  write_st(lora, {{"layers.0.proj.q.lora_A.weight", DType::kBF16, {r, k}, std::vector<float>(static_cast<std::size_t>(r * k), 0.0f)},
                  {"layers.0.proj.q.lora_B.weight", DType::kBF16, {n, r}, std::vector<float>(static_cast<std::size_t>(n * r), 0.0f)}});
  const mi::lora::LoraSpec spec{lora, 1.0f};
  const std::span<const mi::lora::LoraSpec> loras(&spec, 1);

  const auto probe = probe_lora_premerge(base, cache, loras, false);
  ASSERT_TRUE(probe.has_value());
  EXPECT_FALSE(probe->ready);
  EXPECT_FALSE(probe->reused);
  EXPECT_FALSE(std::filesystem::exists(cache));  // the probe is read-only

  const auto built = premerge_lora_cache(base, cache, loras, false, true);
  ASSERT_TRUE(built.has_value());
  EXPECT_TRUE(built->ready);
  EXPECT_FALSE(built->reused);
  EXPECT_TRUE(std::filesystem::is_regular_file(built->file));

  const auto hit = probe_lora_premerge(base, cache, loras, false);
  ASSERT_TRUE(hit.has_value());
  EXPECT_TRUE(hit->ready);
  EXPECT_TRUE(hit->reused);
  EXPECT_EQ(hit->file, built->file);
}

TEST(LoraPremerge, LeavesUnsupportedBasesOnRuntimePath) {
  TempDir dir("lora_premerge");
  const std::filesystem::path lora = dir.path() / "adapter.safetensors";
  write_st(lora, {{"layers.0.proj.q.lora_A.weight", DType::kBF16, {2, 3072}, std::vector<float>(6144, 0.0f)},
                  {"layers.0.proj.q.lora_B.weight", DType::kBF16, {3072, 2}, std::vector<float>(6144, 0.0f)}});
  const mi::lora::LoraSpec spec{lora, 1.0f};
  const std::span<const mi::lora::LoraSpec> loras(&spec, 1);
  const std::filesystem::path cache = dir.path() / "cache";

  // A directory and a missing file are not single-file DiTs.
  EXPECT_FALSE(premerge_lora_cache(dir.path(), cache, loras, false, true).has_value());
  EXPECT_FALSE(premerge_lora_cache(dir.path() / "missing.safetensors", cache, loras, false, true).has_value());

  // A safetensors file that is not a MOSS-Image DiT is refused by the quant model; the helper returns nullopt and the
  // caller keeps the normal runtime path.
  const std::filesystem::path base = dir.path() / "not_a_dit.safetensors";
  write_safetensors(base, {{"some.weight", DType::kBF16, {1, 1}}});
  EXPECT_FALSE(premerge_lora_cache(base, cache, loras, false, true).has_value());

  // An empty cache directory and an empty LoRA list never build anything.
  EXPECT_FALSE(premerge_lora_cache(base, {}, loras, false, true).has_value());
  const std::span<const mi::lora::LoraSpec> none;
  EXPECT_FALSE(premerge_lora_cache(base, cache, none, false, true).has_value());

  // The read-only planning probe refuses the same bases and never creates its cache folder.
  const std::filesystem::path probe_cache = dir.path() / "probe_cache";
  EXPECT_FALSE(probe_lora_premerge(base, probe_cache, loras, false).has_value());
  EXPECT_FALSE(probe_lora_premerge(dir.path(), probe_cache, loras, false).has_value());
  EXPECT_FALSE(std::filesystem::exists(probe_cache));
}

}  // namespace
}  // namespace mi::pipeline
