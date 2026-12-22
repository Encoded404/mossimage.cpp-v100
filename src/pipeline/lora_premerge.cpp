#include "pipeline/lora_premerge.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "models/control/control.h"
#include "util/path.h"
#include "util/regular_file.h"
#include "util/rename_replace.h"
#include "util/xxh64.h"
#include "weights/gguf.h"
#include "weights/quant/block_format.h"
#include "weights/quant/quant_model.h"
#include "weights/safetensors.h"

namespace mi::pipeline {

namespace {

namespace fs = std::filesystem;
using weights::DType;

constexpr int kPremergeVersion = 1;

std::string hex64(std::uint64_t v) {
  char b[17];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
  return b;
}

std::string safe_stem(const fs::path& file) {
  std::string s = util::path_utf8(file.stem());
  if (s.size() > 48) s.resize(48);
  for (char& c : s) {
    const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' ||
                    c == '_' || c == '-';
    if (!ok) c = '_';
  }
  return "lora-" + (s.empty() ? std::string("dit") : s);
}

std::string stamp(const util::FileInfo& f) {
  return std::to_string(f.size) + ":" + std::to_string(f.mtime_ns) + ":" + std::to_string(f.volume) + ":" +
         std::to_string(f.id) + ":" + std::to_string(f.id_high);
}

lora::BaseFormat base_format(const quant::QuantSpec& s) {
  switch (s.format) {
    case quant::QuantFormat::kBF16: return lora::BaseFormat::kBf16;
    case quant::QuantFormat::kInt8ConvRot: return lora::BaseFormat::kInt8;
    case quant::QuantFormat::kInt8Plain: return lora::BaseFormat::kInt8Plain;
    case quant::QuantFormat::kInt4ConvRot: return lora::BaseFormat::kInt4;
    case quant::QuantFormat::kNvfp4: return lora::BaseFormat::kNvfp4;
    case quant::QuantFormat::kInt8Block: return lora::BaseFormat::kInt8Block;
  }
  throw std::logic_error("unknown QuantFormat");
}

// A base format a merge can write. Others (INT4, NVFP4, int8_plain) may have a side-branch runtime path; return
// nullopt for the cache so the normal load tries it.
bool mergeable(const quant::QuantModel& qm) {
  for (const quant::QuantLinear& l : qm.linears) {
    if (l.spec.format != quant::QuantFormat::kBF16 && l.spec.format != quant::QuantFormat::kInt8ConvRot &&
        l.spec.format != quant::QuantFormat::kInt8Block) {
      return false;
    }
    if (l.encoding != quant::Encoding::kRaw && l.encoding != quant::Encoding::kInt8BlockRaw) return false;
  }
  return true;
}

std::vector<std::byte> read(const quant::QuantModel& qm, const weights::IndexedTensor& t) {
  return quant::read_tensor(qm, t);
}

void patch(std::fstream& out, const weights::IndexedTensor& t, const void* data, std::size_t n) {
  out.seekp(static_cast<std::streamoff>(t.offset));
  if (!out) throw weights::IoError("premerge: cannot seek to " + t.name);
  out.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
  if (!out) throw weights::IoError("premerge: cannot write " + t.name);
}

template <class T>
std::vector<T> typed(const std::vector<std::byte>& b) {
  if (b.size() % sizeof(T) != 0) throw weights::FormatError({}, "", "premerge: tensor size is not a multiple of its element");
  std::vector<T> out(b.size() / sizeof(T));
  if (!b.empty()) std::memcpy(out.data(), b.data(), b.size());
  return out;
}

void write_typed(std::fstream& out, const weights::IndexedTensor& t, const auto& data) {
  patch(out, t, data.data(), data.size() * sizeof(data[0]));
}

void merge_bf16(std::fstream& out, const quant::QuantModel& qm, const lora::LoraStack& stack, const std::string& module,
                const quant::QuantLinear& l) {
  std::vector<std::uint16_t> w = typed<std::uint16_t>(read(qm, l.weight));
  std::vector<std::uint16_t> b;
  if (l.bias) b = typed<std::uint16_t>(read(qm, *l.bias));
  lora::merge_bf16(stack, module, w.data(), l.n, l.k, b.empty() ? nullptr : b.data());
  write_typed(out, l.weight, w);
  if (l.bias) write_typed(out, *l.bias, b);
}

void merge_int8(std::fstream& out, const quant::QuantModel& qm, const lora::LoraStack& stack, const std::string& module,
                const quant::QuantLinear& l) {
  if (!l.scale) throw weights::FormatError(qm.base_dir, l.name, "INT8 linear has no scale");
  std::vector<std::int8_t> q = typed<std::int8_t>(read(qm, l.weight));
  std::vector<float> s = typed<float>(read(qm, *l.scale));
  if (lora::merge_scheme() == lora::MergeScheme::kTotal && lora::merge_quant_range() == 127.0f &&
      lora::integer_merge_supported(stack, module)) {
    lora::merge_total_int8(stack, module, q.data(), s.data(), l.n, l.k, l.spec.group);
  } else {
    lora::merge_requantize_int8(stack, module, q.data(), s.data(), l.n, l.k, l.spec.group);
  }
  write_typed(out, l.weight, q);
  write_typed(out, *l.scale, s);
}

void merge_block(std::fstream& out, const quant::QuantModel& qm, const lora::LoraStack& stack,
                 const std::string& module, const quant::QuantLinear& l) {
  if (!l.spec.block) throw weights::FormatError(qm.base_dir, l.name, "int8_block linear has no block spec");
  if (!l.scale) throw weights::FormatError(qm.base_dir, l.name, "int8_block linear has no scale");
  quant::BlockTensor t;
  t.spec = *l.spec.block;
  t.n = l.n;
  t.k = l.k;
  t.nb = l.k / t.spec.block;
  t.q = typed<std::int8_t>(read(qm, l.weight));
  if (t.q.size() != static_cast<std::size_t>(t.q_bytes())) {
    throw weights::FormatError(qm.base_dir, l.name, "int8_block weight has the wrong byte count");
  }
  t.scale = typed<std::uint16_t>(read(qm, *l.scale));
  if (t.scale.size() != static_cast<std::size_t>(t.scale_count())) {
    throw weights::FormatError(qm.base_dir, l.name, "int8_block scale has the wrong byte count");
  }
  if (l.block_frac) {
    t.frac = typed<std::uint8_t>(read(qm, *l.block_frac));
  } else if (t.frac_bytes() != 0) {
    throw weights::FormatError(qm.base_dir, l.name, "int8_block linear has no fraction plane");
  }
  if (l.residual) t.residual = typed<std::uint8_t>(read(qm, *l.residual));
  if (l.residual_scale) t.residual_scale = typed<std::uint16_t>(read(qm, *l.residual_scale));
  quant::BlockTensor pristine = t;
  if (lora::merge_scheme() == lora::MergeScheme::kTotal || lora::merge_scheme() == lora::MergeScheme::kTotalDither) {
    if (t.spec.residual_bits != 0) {
      lora::merge_requantize_block(stack, module, pristine, t);
    } else {
      lora::merge_total_block(stack, module, pristine, t, lora::merge_scheme() == lora::MergeScheme::kTotalDither);
    }
  } else {
    lora::merge_requantize_block(stack, module, pristine, t);
  }
  write_typed(out, l.weight, t.q);
  write_typed(out, *l.scale, t.scale);
  if (l.block_frac) write_typed(out, *l.block_frac, t.frac);
  if (l.residual) write_typed(out, *l.residual, t.residual);
  if (l.residual_scale) write_typed(out, *l.residual_scale, t.residual_scale);
}

bool patch_module(std::fstream& out, const quant::QuantModel& qm, const lora::LoraStack& stack,
                  const std::string& module) {
  const quant::QuantLinear* l = qm.find_linear(module);
  if (l == nullptr) return false;
  switch (l->spec.format) {
    case quant::QuantFormat::kBF16:
      merge_bf16(out, qm, stack, module, *l);
      return true;
    case quant::QuantFormat::kInt8ConvRot:
      merge_int8(out, qm, stack, module, *l);
      return true;
    case quant::QuantFormat::kInt8Block:
      merge_block(out, qm, stack, module, *l);
      return true;
    default: return false;
  }
}

std::string key_text(const fs::path& base, const util::FileInfo& base_info, std::span<const lora::LoraSpec> loras) {
  std::string k = "mossinfer-lora-premerge-" + std::to_string(kPremergeVersion) + "|base=" +
                  util::path_utf8(util::path_key(base)) + "#" + stamp(base_info) + "|merge=" +
                  lora::merge_scheme_name(lora::merge_scheme()) + ":" + std::to_string(lora::merge_quant_range()) + ":" +
                  std::to_string(lora::block_merge_clip()) + ":" + std::to_string(static_cast<int>(lora::block_merge_refresh())) +
                  ":" + std::to_string(lora::block_merge_headroom());
  for (const lora::LoraSpec& s : loras) {
    k += "|lora=" + util::path_utf8(util::path_key(s.path)) + "#" + stamp(util::file_info(s.path)) + "@" +
         std::to_string(s.strength);
  }
  return k;
}

}  // namespace

void premerge_file(const fs::path& base_file, const fs::path& out_file, const quant::QuantModel& qm,
                   const lora::LoraStack& stack) {
  std::error_code ec;
  fs::copy_file(base_file, out_file, fs::copy_options::overwrite_existing, ec);
  if (ec) throw weights::IoError(util::path_utf8(out_file) + ": cannot copy the DiT for the premerge cache");
  // Model stores are often read-only; the copy inherits those permissions and must be writable to patch the tensors.
  fs::permissions(out_file, fs::perms::owner_write, fs::perm_options::add, ec);
  ec.clear();  // a file system without POSIX permissions: the open below decides whether the copy can be patched
  std::fstream out(out_file, std::ios::binary | std::ios::in | std::ios::out);
  if (!out) throw weights::IoError(util::path_utf8(out_file) + ": cannot open the premerge output");
  for (const std::string& module : stack.merge_modules()) {
    if (!patch_module(out, qm, stack, module)) {
      throw std::invalid_argument("premerge: unsupported base format for '" + module + "'");
    }
  }
  out.flush();
  if (!out) throw weights::IoError(util::path_utf8(out_file) + ": cannot write the premerge output");
}

namespace {
struct PreparedPremerge {
  fs::path file;
  util::FileInfo base_info;
  std::unique_ptr<quant::QuantModel> qm;
  std::unique_ptr<lora::LoraStack> stack;
};

std::optional<PreparedPremerge> prepare_premerge(const fs::path& base_file, const fs::path& cache_dir,
                                                  std::span<const lora::LoraSpec> loras, bool strict) {
  if (base_file.empty() || cache_dir.empty() || loras.empty()) return std::nullopt;
  const util::FileInfo base_info = util::file_info(base_file);
  if (!base_info.regular() || weights::is_gguf_file(base_file)) return std::nullopt;
  for (const lora::LoraSpec& s : loras) {
    if (control::is_control_file(s.path)) return std::nullopt;
  }

  // The cache only makes sense for a single-file DiT the merge can rewrite. Opening the model before any copy keeps a
  // refused base (INT4, NVFP4, a bundle directory) on the normal runtime path.
  std::unique_ptr<quant::QuantModel> qm;
  try {
    qm = std::make_unique<quant::QuantModel>(quant::open_quant_model(base_file));
  } catch (const std::exception&) {
    return std::nullopt;
  }
  if (!mergeable(*qm)) return std::nullopt;

  lora::LoadOptions lo;
  lo.strict = strict;
  lo.placement = lora::Placement::kMerge;
  lo.int8_block_gemms = true;
  lo.keep_pristine = false;
  lo.base_format = [&](std::string_view module) {
    const quant::QuantLinear* l = qm->find_linear(module);
    return l != nullptr ? base_format(l->spec) : lora::BaseFormat::kBf16;
  };
  lora::LoraStack stack(loras, lora::moss_dit_targets(), lo);
  for (const lora::FileReport& rep : stack.reports()) {
    if (rep.format == "moss-edit-lora") return std::nullopt;  // the metadata that marks it edit-capable is not copied
  }
  for (const lora::Adapter& a : stack.adapters()) {
    if (a.side_branch) return std::nullopt;
    if (a.keep_pristine) return std::nullopt;  // only the low-RAM merge path needs no pristine copy
  }
  // Every module the stack would rewrite must actually be a supported linear of this base; a sparse header without
  // the MOSS linears is not a DiT the cache can serve.
  for (const std::string& module : stack.merge_modules()) {
    if (qm->find_linear(module) == nullptr) return std::nullopt;
  }

  const fs::path dir = cache_dir / "lora";
  const std::string key = key_text(base_file, base_info, loras);
  const std::string h = hex64(xxh64(key.data(), key.size()));
  PreparedPremerge out;
  out.file = dir / (safe_stem(base_file) + "-" + h + ".safetensors");
  out.base_info = base_info;
  out.qm = std::move(qm);
  out.stack = std::make_unique<lora::LoraStack>(std::move(stack));
  return out;
}

bool cached_file_ready(const PreparedPremerge& p) {
  const util::FileInfo cached = util::file_info(p.file);
  if (!cached.regular() || cached.size != p.base_info.size) return false;
  try {
    const weights::SafetensorsFile check(p.file);
    (void)check;
    return true;
  } catch (const std::exception&) {
    return false;
  }
}
}  // namespace

std::optional<LoraPremerge> probe_lora_premerge(const fs::path& base_file, const fs::path& cache_dir,
                                                std::span<const lora::LoraSpec> loras, bool strict) {
  std::optional<PreparedPremerge> p = prepare_premerge(base_file, cache_dir, loras, strict);
  if (!p) return std::nullopt;
  const bool ready = cached_file_ready(*p);
  LoraPremerge out;
  out.file = p->file;
  out.reports = p->stack->reports();
  out.reused = ready;
  out.ready = ready;
  return out;
}

std::optional<LoraPremerge> premerge_lora_cache(const fs::path& base_file, const fs::path& cache_dir,
                                                std::span<const lora::LoraSpec> loras, bool strict, bool allow_write) {
  std::optional<PreparedPremerge> p = prepare_premerge(base_file, cache_dir, loras, strict);
  if (!p) return std::nullopt;
  if (cached_file_ready(*p)) {
    LoraPremerge out;
    out.file = p->file;
    out.reports = p->stack->reports();
    out.reused = true;
    out.ready = true;
    return out;
  }
  if (!allow_write) return std::nullopt;
  std::error_code ec;
  // A corrupt or half-replaced entry is rebuilt below; remove it first when overwriting is allowed.
  if (util::file_info(p->file).regular()) fs::remove(p->file, ec);
  if (!util::make_directories(p->file.parent_path())) return std::nullopt;

  const auto unique = static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                      static_cast<unsigned long long>(std::random_device{}());
  const fs::path tmp = p->file.parent_path() / (p->file.filename().string() + ".tmp-" + hex64(unique));
  struct Remove {
    fs::path p;
    ~Remove() {
      std::error_code e;
      fs::remove(p, e);
    }
  } remove_tmp{tmp};
  try {
    premerge_file(base_file, tmp, *p->qm, *p->stack);
    // Validate the rewritten container before publishing it.
    { const weights::SafetensorsFile check(tmp); (void)check; }
    util::rename_replace(tmp, p->file, ec);
    if (ec) return std::nullopt;
  } catch (const std::exception&) {
    return std::nullopt;
  }
  LoraPremerge out;
  out.file = p->file;
  out.reports = p->stack->reports();
  out.reused = false;
  out.ready = true;
  return out;
}

}  // namespace mi::pipeline
