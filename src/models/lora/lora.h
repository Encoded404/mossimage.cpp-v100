// Runtime LoRA stack (P6 step 42): any number of adapter files with per-file strengths on the MOSS DiT, bf16 or INT8
// base, resident or streamed.
//
// Files are the training ecosystem's safetensors formats, read as file formats only:
//   - low rank: kohya `lora_unet_<module_with_underscores>.lora_{down,up}.weight` (+ `.alpha`) and its dotted form
//     with `diffusion_model.` / `model.diffusion_model.` prefixes; PEFT / diffusers / ai-toolkit `transformer.` /
//     `base_model.model.` / unprefixed `<module>.lora_{A,B}.weight`, plus diffusers' `.lora.{down,up}.weight` and
//     `.lora_linear_layer.{down,up}.weight` spellings;
//   - LyCORIS LoHa (`.hada_w{1,2}_{a,b}`, + `.alpha`) and LoKr (`.lokr_w{1,2}` or their `_a`/`_b` factors, + `.alpha`);
//   - full deltas `.diff` (weights) and `.diff_b` (biases);
//   - DoRA (weight-decomposed) low rank: a low-rank adapter plus its magnitude, `.dora_scale` (kohya / kohakumoss /
//     ComfyUI) or `.lora_magnitude_vector` / `.lora_magnitude_vector.weight` (PEFT), [n] or [n, 1] over the target's
//     output rows.
// A fused DiT `layers.N.proj.qkv` target (the ComfyUI layout) is split by rows onto proj.q / proj.k / proj.v.
//
// Scaling follows each file format's own definition: Δ = strength · (alpha / rank) · B·A for low rank, alpha from the
// module's `.alpha` tensor, else (diffusers / PEFT files) from the `lora_adapter_metadata` header's lora_alpha, which
// is then noted in FileReport::notes, else alpha / rank = 1 (quant::lora_metadata_alpha, the rule the converter
// shares). ComfyUI reads only the alpha tensors and ignores the metadata alpha; in every file surveyed the two agree.
// LoHa: strength · (alpha / w1_b rows) · (w1a·w1b) ⊙ (w2a·w2b); LoKr: strength · (alpha / dim) · kron(w1, w2), dim the
// rank of the last factored w (1 when neither is factored); full: strength · diff. coef = f32(strength · alpha / rank).
//
// DoRA: the magnitude scales the whole row, the base weight included, so it cannot be a side branch and is always
// merged (lora_merge.cpp's apply() has the exact arithmetic):
//   W' = W + strength · (s ⊙ (W + (alpha / rank) B A) − W),  s_i = magnitude_i / ||W_i + (alpha / rank)(BA)_i||
// the strength moving the decomposed weight linearly toward the base (ComfyUI's weight_decompose, which the
// kohakumoss trainer's comfy exports follow), so strength 0 is the base weight bit for bit. The norm is the
// decomposed weight's, over the row (PEFT's and the paper's rule; ComfyUI's output-axis shortcut uses ||W|| alone,
// which for the published MOSS adapters differs below bf16 resolution).
//
// Placement (where each adapter is applied):
//   - low-rank adapters on the 6 GEMMs of a DiT block -> the bf16 side branch (side_branch.h): Δ = Σ coef_i B_i (A_i x)
//     added before the GEMM's epilogue op, so strengths change instantly and the base weights stay untouched
//     (INT8 included, no requantization);
//   - everything else (LoHa / LoKr / full deltas anywhere; any adapter on text_embedder, the modulation and time
//     linears, the embedders and the final layer; every DoRA adapter) -> merged into the base weight at load
//     (merge_bf16, or merge_requantize_int8 for an INT8 block GEMM, which adds the requantization error: with
//     LoadOptions::int8_block_gemms each such adapter gets a FileReport warning; bf16 low-rank merges run on the GPU
//     with the same bits, lora_merge_device.h). A strength change re-merges from the pristine base weights kept by
//     PristineWeights, and only the modules whose adapters' coefficients changed (remerge_modules): an unchanged
//     module's bits are already the ones a merge would write, so skipping it is exact.
//
// Untrusted input: every name, dtype, shape and value is validated (weights::FormatError / LoraError); keys that are
// not understood or do not match a module of the model are reported per file (FileReport::unknown), never silently
// dropped, and a file in which nothing matches is an error. LoadOptions::strict turns every unknown key and warning
// into an error.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "weights/quant/block_format.h"
#include "weights/safetensors.h"

namespace mi::lora {

struct LoraError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// ---- Target model ---------------------------------------------------------------------------------------------

// The 6 GEMMs of a DiT block (P:126-148), "layers.N.proj.<name>".
enum class BlockGemm : std::uint8_t { kQ, kK, kV, kO, kUpGate, kDown };
inline constexpr int kBlockGemms = 6;
const char* block_gemm_name(BlockGemm g);  // "q", "k", "v", "o", "ffn_up_gate", "ffn_down"

struct TargetModule {
  std::string name;           // canonical (diffusers) module name, e.g. "layers.3.proj.q", "text_embedder.proj"
  std::int64_t n = 0, k = 0;  // weight [n, k]
  bool has_bias = false;
  int block = -1;             // the DiT block of a block GEMM, else -1
  BlockGemm gemm = BlockGemm::kQ;  // when block >= 0
};

struct TargetModel {
  std::vector<TargetModule> modules;  // sorted by name
  int blocks = 0;
  std::int64_t dim = 0;               // model width (the fused qkv split: rows [0, dim), [dim, 2 dim), [2 dim, 3 dim))
  const TargetModule* find(std::string_view name) const;
};

// The MOSS-Image DiT (config.json: dim 3072, ffn_dim 8192, num_layers 42, num_heads 24, text_dim 4096, freq_dim 256,
// latent_channels 128; 2 text-refiner blocks): every linear of the transformer, as weights::moss_dit_linears lists
// them.
TargetModel moss_dit_targets();

// ---- Parsed adapters ------------------------------------------------------------------------------------------

enum class AdapterKind : std::uint8_t { kLowRank, kLoHa, kLoKr, kFull };
const char* kind_name(AdapterKind k);

struct TensorRef {  // one tensor of a LoRA file (header facts; bytes read on demand)
  int file = -1;
  std::string name;
  weights::DType dtype = weights::DType::kF32;
  std::vector<std::int64_t> shape;
  std::uint64_t offset = 0, nbytes = 0;
};

// One adapter on one target module. Factors are stored as in the file; a fused-qkv adapter becomes three adapters
// (one per target) that share the file's tensors and select rows [row0, row0 + n) of the stored delta.
struct Adapter {
  AdapterKind kind = AdapterKind::kLowRank;
  int lora = 0;               // index of its file in the stack (its strength)
  std::string module;         // target module
  std::string source;         // module name as written in the file
  std::int64_t n = 0, k = 0;  // target weight shape
  std::int64_t row0 = 0;      // first row of the target within the stored delta
  std::int64_t stored_rows = 0;  // rows of the stored delta (n, or 3n for a fused qkv)
  std::int64_t rank = 0;      // kLowRank: r; kLoHa: r1; kLoKr: the scale divisor (0 = none); kFull: 0
  double alpha_scale = 1.0;   // alpha / rank (1 without alpha), in double as ComfyUI's Python float
  bool side_branch = false;   // applied by the side branch (else merged at load)
  // Merged without a pristine copy of its module (a block module of a merged moss-edit-lora file: its strength or
  // placement changes reload the model instead of re-merging). `pristine_eligible` is false for that intrinsic case;
  // a runtime memory policy may set `keep_pristine` false and later restore it only when this is true.
  bool keep_pristine = true;
  bool pristine_eligible = true;
  // kLowRank: {down [r, k], up [stored_rows, r]}
  // kLoHa:    {w1a [stored_rows, r1], w1b [r1, k], w2a [stored_rows, r2], w2b [r2, k]}
  // kLoKr:    w1 = {w1 [a, b]} or {w1a [a, r], w1b [r, b]}, then w2 = {w2 [c, d]} or {w2a [c, r'], w2b [r', d]},
  //           a * c = stored_rows, b * d = k (lokr_split says which are factored)
  // kFull:    {diff [stored_rows, k]}, or nothing for a bias-only delta
  std::vector<TensorRef> parts;
  bool lokr_split[2] = {false, false};
  std::optional<TensorRef> bias_diff;  // diff_b [stored_rows]
  // DoRA: the module's magnitude (`.dora_scale`), a float [stored_rows] or [stored_rows, 1] (one value per output
  // row; a fused-qkv adapter's rows slice like `parts`, by row0). Its presence makes the adapter a DoRA one:
  // always merged, never a side branch, and its merge needs the base weight (see the file comment).
  std::optional<TensorRef> dora;
};

struct LoraSpec {
  std::filesystem::path path;
  float strength = 1.0f;
  // Tensors of the file that another component reads (a control adapter's replacement input embedder,
  // models/control): neither applied nor reported unknown, but noted in FileReport::notes.
  std::vector<std::string> consumed = {};
};

struct FileReport {
  std::string file;
  std::string format;    // its adapter_config format ("moss-edit-lora": a Moss-Image-Edit adapter), "" for none
  int adapters = 0;      // after the fused-qkv split
  int side_branch = 0;   // of them on the side branch
  int merged = 0;        // of them merged at load
  std::vector<std::string> unknown;   // "<tensor>: <reason>" for every key not applied
  std::vector<std::string> warnings;  // "<module>: <reason>" for adapters applied with a loss (INT8 requantization)
  std::vector<std::string> notes;     // how the file was read (e.g. the metadata alpha applied)
};

// Where low-rank adapters on the block GEMMs go (the request's lora_placement), a fixed rule per module, decided when
// the stack is parsed:
//   kDefault     every low-rank block adapter on the side branch (strength changes are instant and loads fast), except
//                a moss-edit-lora file's (Moss-Image-Edit) on bf16 modules, which are merged (on the GPU at load: about a
//                second more than the side branch's load, ~5 % faster per step; its strength or placement changes
//                reload the DiT); an edit adapter on INT8, INT4 or NVFP4 modules stays on the side branch (a DiT file
//                with the adapter baked in, moss-infer quantize --lora, has no per-step cost)
//   kMerge       every low-rank block adapter merged (no per-step cost, a slower load; an edit adapter's strength or
//                placement change reloads the DiT); one on a module that cannot take a merge (INT8 without ConvRot,
//                INT4, NVFP4) is a LoraError naming the module and its format
//   kSideBranch  every low-rank block adapter on the side branch; a DoRA adapter (Adapter::dora) is a LoraError (its
//                magnitude multiplies the base weight, which the side branch never reads)
// Other adapters (LoHa / LoKr / full deltas, non-block modules, DoRA) are merged whatever the placement.
enum class Placement : std::uint8_t { kDefault, kMerge, kSideBranch };
const char* placement_name(Placement p);  // "default", "merge", "side_branch"
Placement parse_placement(std::string_view name);  // one of those; std::invalid_argument otherwise

// How a re-merge writes the merged rows of a merged module (env MI_LORA_REMERGE, read once per process):
//   kPristine     restore the pristine base and requantize the whole merged row (the default; the original path).
//   kTotal        restore the pristine base and add the total delta's rounded integer steps on the base grid: one
//                 rotation instead of two and no scale change. The base has to be on the file's 127 grid, so this is
//                 skipped when MI_LORA_MERGE_RANGE is not 127 (at 125 there is no such base: the 125 result comes from
//                 re-estimating the scale, which is the pristine path).
//   kDelta        add (new - old) integer steps to the rows as they are, without reading the pristine: the cheapest
//                 path, exact from the state the last merge left, and it needs the coefficients that state used.
//   kDeltaDither  kDelta with a fixed per-element dither, which makes the strength response linear instead of a
//                 deadband (the same total delta, rounded stochastically).
// kTotal and kDelta write only integer steps on the row's existing scale; kPristine re-estimates the scale (and is
// the only one that takes merge_quant_range(). bf16, non-ConvRot, DoRA and non-device modules fall back to kPristine.
// kTotalDither is kTotal with the fixed merge_dither(): its strength response is linear instead of a deadband. It is
// the block base's total policy (block_format.h); a legacy per-row INT8 base falls back to the requantizing merge
// (its total kernel has no dither).
enum class MergeScheme : std::uint8_t { kPristine, kTotal, kDelta, kDeltaDither, kTotalDither };
const char* merge_scheme_name(MergeScheme s);  // "pristine", "total", "delta", "delta-dither", "total-dither"
// MI_LORA_REMERGE; throws LoraError for an unknown value. "full" is an alias for "pristine" (the block format's name
// for the requantizing policy).
MergeScheme merge_scheme();
// MI_LORA_MERGE_RANGE (default 125; 127 is the file grid): the re-quantizing merge's absmax/L. L < 127 coarsens the
// step by 127/L and moves the values already on the 127 grid off the new one, which dithers the rounded delta (125
// measured enough to recover the full strength of a merged LoRA, at ~0.1 pp more noise). Only the requantizing merge
// uses it to set the grid; kTotal only checks it (its base must be the file's 127 grid). A block base uses its own
// stored grid instead (quant::BlockSpec::range): MI_LORA_MERGE_RANGE never enters a block merge.
float merge_quant_range();

// How the base stores a block linear, one value per quant::QuantFormat (merges need kBf16, kInt8 ConvRot or kInt8Block).
enum class BaseFormat : std::uint8_t { kBf16, kInt8, kInt8Plain, kInt4, kNvfp4, kInt8Block };

struct LoadOptions {
  bool strict = false;            // throw LoraError instead of reporting unknown keys or warnings
  bool int8_block_gemms = false;  // the base stores the block GEMMs as INT8: merged adapters there are requantized
  // Keep the pristine base weights of merged modules for in-place re-merges. False: merge the loaded base in place and
  // let a strength or placement change reload the DiT (the low-RAM path; no whole-model host copy).
  bool keep_pristine = true;
  Placement placement = Placement::kDefault;
  // Each block linear's stored format (empty: every block linear INT8 with int8_block_gemms, else bf16).
  std::function<BaseFormat(std::string_view module)> base_format{};
};

class LoraStack {
 public:
  // Parses and validates every file's header (and alpha tensors). Throws weights::FormatError / IoError for a broken
  // container or an invalid adapter, LoraError for a file with no applicable key, a non-finite strength, or (strict)
  // any unknown key.
  LoraStack(std::span<const LoraSpec> specs, const TargetModel& model, const LoadOptions& options = {});
  ~LoraStack();
  LoraStack(LoraStack&&) noexcept;
  LoraStack& operator=(LoraStack&&) noexcept;

  int files() const { return static_cast<int>(specs_.size()); }
  const LoraSpec& spec(int lora) const { return specs_.at(static_cast<std::size_t>(lora)); }
  const std::vector<Adapter>& adapters() const { return adapters_; }
  const std::vector<FileReport>& reports() const { return reports_; }
  const TargetModel& model() const { return model_; }

  float strength(int lora) const { return specs_.at(static_cast<std::size_t>(lora)).strength; }
  // A merged adapter only follows a strength change when its module is merged again from the base weights.
  void set_strength(int lora, float strength);
  // Runtime memory policy: keep or drop pristine copies of every merged module that is eligible to keep one. An adapter
  // that cannot keep a pristine copy (a merged block module of an edit adapter) stays ineligible.
  void set_keep_pristine(bool keep);
  // strength * alpha_scale, the delta's coefficient of an additive adapter. A DoRA adapter's delta uses its
  // alpha_scale alone (its strength moves the decomposed row instead: see the merge helpers below).
  float coef(const Adapter& a) const;

  // Modules with adapters to merge at load (sorted, unique), and whether `module` has any.
  std::vector<std::string> merge_modules() const;
  // The modules whose merged bits depend on the strength of one of `loras` (indices into files()): the subset of
  // merge_modules() a strength change of those files alone has to merge again (sorted, unique). Exact: every other
  // module's adapters keep their coefficients, so merging it again from its pristine copy would reproduce the bits it
  // already holds. Throws LoraError for an index outside [0, files()).
  std::vector<std::string> remerge_modules(std::span<const int> loras) const;
  bool has_merge(std::string_view module) const;
  // Whether a merged `module` keeps a pristine copy (false when an adapter on it has Adapter::keep_pristine false).
  bool keeps_pristine(std::string_view module) const;
  // Whether every merged adapter on `module` is intrinsically allowed to keep a pristine copy (the edit-block case is
  // always ineligible, independent of the current runtime policy).
  bool pristine_eligible(std::string_view module) const;
  // Adapters on `module` in stack order (file order, then the file's own order).
  std::vector<const Adapter*> adapters_of(std::string_view module) const;

  // A factor's values (F32 / F16 / BF16 widened to fp32), rows [row0, row0 + rows) of its leading dim (rows < 0:
  // all). Throws weights::FormatError for a non-finite value. Thread-safe.
  std::vector<float> read(const TensorRef& t, std::int64_t row0 = 0, std::int64_t rows = -1) const;

 private:
  struct File;
  TargetModel model_;
  std::vector<LoraSpec> specs_;
  std::vector<std::unique_ptr<File>> files_;
  std::vector<Adapter> adapters_;
  std::vector<FileReport> reports_;
};

// f32(strength * alpha_scale) with the product in double, as ComfyUI's Python-float scalar rounded by the fp32
// tensor multiply (quant::lora_coef's value); infinity when it is outside the fp32 range.
float lora_coef(float strength, double alpha_scale);

// ---- Merges (host, fp32 math; lora_merge.cpp) ------------------------------------------------------------------
// Per adapter in stack order: w = w + coef * delta, each delta element a sum of products in double rounded to fp32
// (LoHa: f32(m1) * f32(m2); LoKr: f32(w1) * f32(w2)), one fp32 multiply and one fp32 add: the converter's (and
// ComfyUI's fp32) order. A DoRA adapter instead decomposes the row it is on (Adapter::dora, the rule in the file
// comment): the delta is added to a copy e of the row, the row's norm is taken, and w becomes the decomposed row moved
// toward the base by the strength, always from the whole row, so it applies to a row's full width.
// The helpers work in place on row blocks across threads: when one throws (a non-finite factor or result), the buffer
// is left partially merged, and the caller must discard it (reload it, or restore it from PristineWeights).

// Threads per row of the DoRA norm, and so the norm's summation order: the row's k columns are split into blocks of
// ceil(k / kDoraNormThreads) (the leading dimension of the device merge's CTA, which must use this many threads), each
// summed in double ascending over its columns, the block sums added in ascending block order. The host merge and
// kernels::lora::merge_dora_bf16 (kernels/lora/lora_merge.h) agree bit for bit only by tiling alike.
inline constexpr int kDoraNormThreads = 256;

// The DoRA row scale of `row` (k fp32 values) and its magnitude: f32(magnitude / f32(sqrt(norm2))) with norm2 the row's
// squared norm summed as above. Throws LoraError for a row whose norm is zero or not finite (a magnitude over such a
// row has no meaning and would silently zero it). Exposed for tests and for kernels/lora's parity.
float dora_row_scale(const float* row, std::int64_t k, float magnitude);

// Adds the merged adapters of `module` (all of them with include_side_branch, for references) to rows
// [row0, row0 + rows) of its fp32 weight w [rows, k]; bias (length rows, or null) gets the diff_b terms. Returns the
// number of adapters added.
int add_merged_rows(const LoraStack& stack, std::string_view module, std::int64_t row0, std::int64_t rows, float* w,
                    float* bias = nullptr, bool include_side_branch = false);

// A bf16 weight [n, k] (and bias [n] or null) in host memory, merged in place: w = bf16(f32(w) + ...). Returns the
// number of adapters merged (0: untouched). threads 0 = all cores.
int merge_bf16(const LoraStack& stack, std::string_view module, std::uint16_t* w, std::int64_t n, std::int64_t k,
               std::uint16_t* bias = nullptr, int threads = 0);

// An INT8 weight q [n, k] with per-row scale [n] (ConvRot group `group`, 0 = unrotated) in host memory: dequantized
// (quant::dequantize_rows), merged, and requantized round-to-nearest (quant::quantize_convrot_rows), in place. Returns
// the number of adapters merged (0: untouched). Throws LoraError when a merged row is not finite. A ConvRot group of 256
// on a GPU takes the device merge instead (lora_merge_device.h), which gives these bits.
int merge_requantize_int8(const LoraStack& stack, std::string_view module, std::int8_t* q, float* scale,
                          std::int64_t n, std::int64_t k, int group, int threads = 0);

// The integer-step re-merges (MergeScheme kTotal / kDelta), on the row's existing scale (ConvRot `group`, or 0 for a
// plain per-row INT8 grid):
//   kTotal: q = clamp(q + rne(rot(coef * B A) / s)), the pristine grid and scale unchanged.
//   kDelta: q = clamp(q + rne(rot(new) / s + u) - rne(rot(old) / s + u)), `old_strengths` per file (the strengths the
//           current rows were merged with), u the fixed dither or 0.
// Only low-rank additive adapters are taken (DoRA / LoHa / LoKr / full deltas throw a LoraError; callers fall back to
// merge_requantize_int8). The scale is not written. Returns the number of adapters merged (0: untouched).
int merge_total_int8(const LoraStack& stack, std::string_view module, std::int8_t* q, const float* scale, std::int64_t n,
                     std::int64_t k, int group, int threads = 0, bool dither = false);
int merge_delta_int8(const LoraStack& stack, std::string_view module, std::int8_t* q, const float* scale, std::int64_t n,
                     std::int64_t k, int group, std::span<const float> old_strengths, bool dither, int threads = 0);
// True when every merged adapter on `module` is additive low rank (the integer re-merges' subset).
bool integer_merge_supported(const LoraStack& stack, std::string_view module);

// ---- Block base (experimental: quant::BlockSpec / quant::BlockTensor, block_format.h) ------------------------------
// A block-quantized linear's storage borrowed from its owner (a host staging copy, or a device target's bytes): exactly
// quant::BlockTensor's arrays without the owning vectors. nb = k / spec.block; the arrays' sizes are the spec's layout.
struct BlockBase {
  quant::BlockSpec spec;
  std::int64_t n = 0, k = 0, nb = 0;
  void* q = nullptr;               // [n, k] int8 (value_bits 8) or packed [n, ceil(k*bits/8)]
  void* scale = nullptr;           // raw F16 bits: [nb, n] block steps (f16) or [n] row scale (rel8/rel4/row)
  void* frac = nullptr;            // rel8 [nb, n] or rel4 [n, ceil(nb/2)] nibbles; null when the spec has none
  void* residual = nullptr;        // optional residual plane; null when residual_bits == 0
  void* residual_scale = nullptr;  // F16 [nb, n], with `residual`
};
// The borrowing view of an owning tensor (the merge writes through it; a const tensor's view is the same bytes).
BlockBase block_base(const quant::BlockTensor& t);

// The block merges. Only additive low-rank adapters are taken (the integer-step subset): a DoRA, LoHa, LoKr or bias
// delta is a LoraError, as on the integer-step paths (a block base cannot express their per-row/per-element rule
// through quant::merge_block's single total delta).
//   merge_requantize_block  kPristine / kFull: dequant(pristine) + Σ coef·BA, requantized by quant::merge_block with
//                           the block refresh policy: MI_LORA_BLOCK_REFRESH keep|refit|headroom (default keep),
//                           MI_LORA_BLOCK_HEADROOM (default 1) and MI_LORA_BLOCK_CLIP (0 = the spec's limit).
//   merge_total_block       kTotal / kTotalDither: pristine codes + rne(Σ coef·BA / step_b) (+ the dither); the scale
//                           is not written and the base grid is the file's (no 127 requirement).
//   merge_delta_block       kDelta / kDeltaDither: current codes + rne(new / step_b + u) - rne(old / step_b + u), no
//                           scale write; `old_strengths` per file are the strengths the current rows were merged with.
// `cur` must have the pristine base's shape and spec (merge_total_block/merge_requantize_block overwrite it with the
// pristine base first). The total/delta policies cannot rewrite the residual plane (a LoraError; callers fall back to
// the requantizing one). Returns the number of adapters merged (0: `cur` untouched).
int merge_requantize_block(const LoraStack& stack, std::string_view module, const quant::BlockTensor& pristine,
                           quant::BlockTensor& cur, int threads = 0);
int merge_total_block(const LoraStack& stack, std::string_view module, const quant::BlockTensor& pristine,
                      quant::BlockTensor& cur, bool dither = false, int threads = 0);
int merge_delta_block(const LoraStack& stack, std::string_view module, const quant::BlockTensor& pristine,
                      quant::BlockTensor& cur, std::span<const float> old_strengths, bool dither, int threads = 0);

// The block merges' env knobs, read once per process. Defaults are the block format's own: clip 0 (the spec's 8-bit
// limit, range or 2^(bits-1)-1), refresh keep (the pristine scale), headroom 1.
int block_merge_clip();                          // MI_LORA_BLOCK_CLIP
quant::MergeOptions::Refresh block_merge_refresh();  // MI_LORA_BLOCK_REFRESH: keep | refit | headroom
float block_merge_headroom();                    // MI_LORA_BLOCK_HEADROOM (>= 1)

// Pristine base weights of the merged modules (LoraStack::merge_modules()), kept on the host so that a strength
// change can merge again from them: a merge is not invertible (bf16 rounding, INT8 requantization). Usage: keep_*()
// each module once from the base weights before its first merge, then remerge_*() into the weights the model uses,
// at load and after every strength change of a LoRA with merged adapters. The destination is any host buffer of the
// module's size: for a resident module the staging copy that is then uploaded, for a streamed block the pinned host
// copy the block streams from (weights streamed from the file would bypass the merge). With every strength 0, the
// destination receives the pristine bits.
class PristineWeights {
 public:
  void keep_bf16(const std::string& module, const std::uint16_t* w, std::int64_t n, std::int64_t k,
                 const std::uint16_t* bias = nullptr);
  void keep_int8(const std::string& module, const std::int8_t* q, const float* scale, std::int64_t n, std::int64_t k,
                 int group);
  // A block base: q, the raw scale bytes (F16 bits, never re-derived), frac and the residual plane are kept verbatim.
  void keep_block(const std::string& module, const BlockBase& b);
  void keep_block(const std::string& module, const quant::BlockTensor& t);
  bool has(std::string_view module) const;
  void drop(std::string_view module);  // forgets `module`'s copy (no-op when not kept)
  std::size_t host_bytes() const;
  std::size_t host_bytes(std::string_view module) const;  // `module`'s copy (0 when not kept)
  // dst = merge(pristine) for `stack`'s current strengths; returns the adapters merged. Throws LoraError for a module
  // not kept (or kept in the other format) or a size mismatch; on a merge error dst must be discarded (see above).
  int remerge_bf16(const LoraStack& stack, std::string_view module, std::uint16_t* dst, std::uint16_t* dst_bias = nullptr,
                   int threads = 0) const;
  int remerge_int8(const LoraStack& stack, std::string_view module, std::int8_t* q, float* scale, int threads = 0) const;
  // The block policy's remerge into `dst` (the staging copy): restores the pristine arrays, then runs the scheme's
  // merge (merge_requantize_block / merge_total_block / merge_delta_block). kDelta without the matching old strengths
  // (or a total/delta on a residual plane) falls back to the requantizing merge, as the INT8 paths do. Throws LoraError
  // as remerge_bf16.
  int remerge_block(const LoraStack& stack, std::string_view module, const BlockBase& dst, int threads = 0) const;
  int remerge_block(const LoraStack& stack, std::string_view module, quant::BlockTensor& dst, int threads = 0) const;
  // dst (and dst_bias, null exactly when the module has no bias) = the pristine bf16 bits of `module`, unmerged (a
  // device merge follows). Throws LoraError as remerge_bf16.
  void restore_bf16(std::string_view module, std::uint16_t* dst, std::uint16_t* dst_bias = nullptr) const;
  // q and scale = the pristine INT8 bits of `module`, unmerged (a device merge follows). Throws LoraError as
  // remerge_int8.
  void restore_int8(std::string_view module, std::int8_t* q, float* scale) const;
  // The pristine block arrays into `dst` (every array the spec has; no re-derivation of the scale/frac bytes).
  void restore_block(std::string_view module, const BlockBase& dst) const;

 private:
  struct Entry {
    enum class Kind : std::uint8_t { kBf16, kInt8, kBlock };
    std::int64_t n = 0, k = 0;
    int group = 0;
    Kind kind = Kind::kBf16;
    std::vector<std::uint16_t> w, bias;  // bf16
    std::vector<std::int8_t> q;          // int8
    std::vector<float> scale;
    quant::BlockTensor block;            // kBlock: owns q/scale/frac/residual/residual_scale
  };
  const Entry& entry(std::string_view module, Entry::Kind kind) const;
  std::vector<std::pair<std::string, Entry>> entries_;
};

}  // namespace mi::lora
