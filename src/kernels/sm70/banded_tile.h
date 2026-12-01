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

// The band an unset MI_SM70_INT8_BAND selects: the L2 model's band while the grid is narrower than the device in N
// tiles, the plain x-fastest order at or above that width. Banding trades the weight-tile sharing inside a wave, where
// the plain order's CTAs all read the same weight tile, for activation reuse across waves, and the second only pays
// while the grid is narrow: on a V100 at the 8484-row DiT shapes band 8 measured qkv (72 N tiles) 5.8%, o and down (24)
// 9.2% and 4.8% faster, and up_gate (128 N tiles) 1.2% slower, which is -2.9% over the four. The threshold is the
// device's width because that is the only boundary the measured cases leave open (72 <= 80 < 128): this is a measured
// split, not a model of one. MI_SM70_INT8_BAND=auto keeps the model's band everywhere, =1 the plain order everywhere.
inline int default_band(int n_tiles, int sm_count, int model_band) {
  if (sm_count <= 0) return model_band;  // no device attribute to compare against
  return n_tiles >= sm_count ? 1 : model_band;
}

}  // namespace mi::kernels::sm70

#undef MI_SM70_HD
