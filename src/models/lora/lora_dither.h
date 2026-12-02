// The fixed per-element dither of MergeScheme::kDeltaDither (models/lora/lora.h): a counter-based hash of (row, column)
// in [-0.5, 0.5), the same bits on the host and in the kernel, so a delta re-merge can be reproduced on either.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
__device__ __forceinline__
#else
inline
#endif
float merge_dither(int row, int col) {
  std::uint32_t h = static_cast<std::uint32_t>(row) * 0x9E3779B1u + static_cast<std::uint32_t>(col) * 0x85EBCA77u;
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return static_cast<float>(h >> 8) * (1.0f / 16777216.0f) - 0.5f;  // 2^24 steps, exact
}
