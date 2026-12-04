// The banded output-tile order of the Volta INT8 GEMM, as a pure function of the grid so that a host test can prove it
// is a bijection (every output tile computed exactly once) without a GPU. quant::detail::BandedSwizzle is the same
// order for the sm_80/sm_75 kernels; band 1 is the plain x-fastest order.
#pragma once

#if defined(__CUDACC__)
#define MI_SM70_HD __host__ __device__
#else
#define MI_SM70_HD
#endif

namespace mi::kernels::sm70 {

// The tile (mt, nt) the CTA at blockIdx (x, y) computes in a grid of m_tiles x n_tiles. `band` is clamped by the caller;
// any value >= 1 maps the grid onto itself exactly once.
MI_SM70_HD inline void banded_tile(int band, int m_tiles, int n_tiles, int x, int y, int& mt, int& nt) {
  long long m = x, n = y;
  if (band > 1) {
    const long long per_band = static_cast<long long>(m_tiles) * band;
    const long long id = static_cast<long long>(y) * m_tiles + x;
    const long long b = id / per_band, r = id - b * per_band;
    const long long left = n_tiles - b * static_cast<long long>(band);
    const long long width = band < left ? band : left;
    m = r / width;
    n = b * static_cast<long long>(band) + r % width;
  }
  mt = static_cast<int>(m);
  nt = static_cast<int>(n);
}

// The band order is chosen in int8_gemm_sm70.cu's launches: the L2 model's band (`int8_band`) everywhere, including
// the block path's `launch_block`. The old `default_band` exception for wide grids is gone: on the V100 band 8
// measured up_gate 15.34 -> 14.27 ms and the four sites 32.56 -> 31.45 ms, so the exception cost the row path ~3.4 %.

}  // namespace mi::kernels::sm70

#undef MI_SM70_HD
