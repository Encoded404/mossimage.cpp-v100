// File-backed merged DiT cache for runtime LoRAs: apply a LoRA stack to a single-file DiT once and keep the result
// under <cache_dir>/lora/, so later loads stream it as any other merged DiT (no pristine host copy, no mandatory pinned
// merged copy, no per-step merge; optional streamed host caching follows the normal policy). The cache key covers the
// base file's identity, every adapter file's identity and strength, and the merge-policy knobs; a missing or unreadable
// cache is rebuilt atomically.
#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "models/lora/lora.h"
#include "weights/quant/quant_model.h"

namespace mi::pipeline {

struct LoraPremerge {
  std::filesystem::path file;
  std::vector<lora::FileReport> reports;
  bool reused = false;  // the file already existed; no merge was run
  bool ready = true;    // false only from probe_lora_premerge when the cache is missing/corrupt
};

// Returns the cached merged file for `base_file` plus `loras`, building it when `allow_write` is true. `std::nullopt`
// when the base is not a single-file bf16 / INT8 ConvRot / int8_block DiT, the stack has a side branch or an edit
// adapter (whose metadata cannot be carried by the byte copy), the cache directory is empty or cannot be used, or the
// file is not there yet and `allow_write` is false. Malformed adapters still throw as LoraStack does; a refused base
// format returns nullopt so the caller can use the normal runtime path.
std::optional<LoraPremerge> premerge_lora_cache(const std::filesystem::path& base_file,
                                                const std::filesystem::path& cache_dir,
                                                std::span<const lora::LoraSpec> loras, bool strict, bool allow_write);

// Read-only support/cache lookup for planning: no directory is created and no file is written or removed. Returns
// nullopt when the base/stack cannot be premerged; otherwise `ready` says whether the cache file can be used now.
std::optional<LoraPremerge> probe_lora_premerge(const std::filesystem::path& base_file,
                                                const std::filesystem::path& cache_dir,
                                                std::span<const lora::LoraSpec> loras, bool strict);

// The cache's inner step, exposed for tests: copy the single-file `base_file` to `out_file` and merge every module of
// `stack` into it using `model`'s linear layout. The stack must be built with Placement::kMerge and every adapter merged
// (no side branch); the base formats must be ones the merge writes. The caller owns atomic publication.
void premerge_file(const std::filesystem::path& base_file, const std::filesystem::path& out_file,
                   const quant::QuantModel& model, const lora::LoraStack& stack);

}  // namespace mi::pipeline
