// Bringing the next tile's operand rows into L2 ahead of the pipeline that will read them. Volta has no cp.async, so
// this hint is the only way to overlap a global fetch with compute that does not go through shared memory.
#pragma once

#if defined(__CUDACC__)
// One 128-byte line per instruction; the caller spreads the lines over the block.
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
#else
// Host builds include this header through the kernel declarations above it; nothing on the host prefetches.
inline void prefetch_l2(const void*) {}
#endif
