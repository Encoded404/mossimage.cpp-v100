// Static device memory whose size is fixed by the source and counted in the VRAM ledger.
#pragma once

#include <cstddef>
#include <cstdint>

namespace mi::kernels {

// One SiTU-GLU factor-table pair: two bf16 values for every bf16 input. The architecture paths (kernels/quant for
// sm_80+, kernels/sm70, kernels/sm75) each own a copy; the device uses its path's pair.
inline constexpr std::size_t kSituFactorTableBytes = std::size_t{2} * 65'536 * sizeof(std::uint16_t);
// kernels::lora's bit-packed hadamard sign table (lora_merge_int8.cu).
inline constexpr std::size_t kLoraMergeSignTableBytes = std::size_t{256} * 8 * sizeof(std::uint32_t);

inline constexpr std::size_t static_device_bytes() { return kSituFactorTableBytes + kLoraMergeSignTableBytes; }

}  // namespace mi::kernels
