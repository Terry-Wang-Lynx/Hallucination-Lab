#pragma once
// Opt-in short, masked Ada grids. Adapted from gridInK and flashGridHalf in
// the vendored AF3 kernels. No weights, new data types or alternate score functions.
#if defined(HL_CUDA_ADA352)
namespace fused352 {
// One activation per pair. Same warp-order layer norm, K16 projection and
// rounded bias as gridInK. The normalized rows are shared by all four heads.

__global__ void normHeads352(const float* __restrict__ pair, const float* __restrict__ sc,
                             const float* __restrict__ off, const half* __restrict__ wb, half* __restrict__ norm,
                             half* __restrict__ bias, bool tr, bool swap) {
  constexpr int NW = 8, C = 128, R = 16 * NW;
  static_assert(352 * 352 % R == 0);
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31, tig = lane & 3, o = blockIdx.x * R;
  __shared__ __align__(16) half x[R][136], w[128][24];
  for (int k = tx; k < 256; k += NW * 32) cpAsync16(w[k / 2] + (k % 2) * 8, wb + k * 8, true);
  cpCommit();
  lnRowsToShared<C, R, NW, __nv_bfloat16>(
      pair,
      [&](int r) {
        unsigned q = o + r;
        return size_t(tr ? q % 352 * 352 + q / 352 : q);
      },
      sc, off, &x[0][0], 136, warp, lane);
  cpWait<0>();
  __syncthreads();
  float score[4] = {};
#pragma unroll
  for (int k = 0; k < 8; k++) {
    uint32_t a[4], b[4];
    ldsm4(a, x[warp * 16 + (lane & 15)] + k * 16 + (lane >> 4) * 8);
    ldsm4t(b, w[k * 16 + (lane & 15)] + (lane >> 4) * 8);
    {
      const unsigned j = ((o / 16 + warp) * 8 + k) * 32 + lane;
      reinterpret_cast<uint4*>(norm)[j] = make_uint4(a[0], a[1], a[2], a[3]);
    }
    mma16816(score, a, b[0], b[1]);
  }
  if ((lane & 3) < 2) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
      int q = o + warp * 16 + (lane >> 2) + 8 * i;
      int j = tr == swap ? q : (q % 352) * 352 + q / 352;
      int h = 2 * (lane & 3);
      bias[h * 352 * 352 + j] = __float2half(LOG2E * score[2 * i]);
      bias[(h + 1) * 352 * 352 + j] = __float2half(LOG2E * score[2 * i + 1]);
    }
  }
}

// 352 query rows per head. 22 warps compute the Q/K/V/gate projection
// before reusing the same shared buffers for the bias and output.

__global__ void __launch_bounds__(704, 1)
    localHead352(const half* __restrict__ x, const half* __restrict__ w, const half* __restrict__ bias,
                 const float* __restrict__ mask, half* __restrict__ out, bool tr, float scale) {
  constexpr int D = 32, BK = 48, LDB = 56, N = 352, NK = 384;
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31, g = lane >> 2, tig = lane & 3;
  const int h = blockIdx.x % 4;
  const int r = blockIdx.x / 4;
  extern __shared__ __align__(16) unsigned char dataHead[];
  // Arena in bytes: padded K and V (49152), weights then bias (39424), mask (1536).
  auto* ks = reinterpret_cast<half*>(dataHead);
  auto* vs = ks + NK * D;
  auto* B = vs + NK * D;
  auto* rowMask = reinterpret_cast<float*>(B + N * LDB);
  const half* bh = bias + h * N * N;
  if (tx < NK) rowMask[tx] = tx < N ? (mask[tr ? tx * N + r : r * N + tx] > 0 ? 0.f : -1e9f) : -INFINITY;
  if (tx < 128) {
    *reinterpret_cast<uint4*>(ks + N * D + tx * 8) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(vs + N * D + tx * 8) = make_uint4(0, 0, 0, 0);
  }
  uint32_t qa[2][4], gate[8];
  {
    constexpr int ld = 136;
    static_assert(128 * ld <= N * LDB);
    for (int j = tx; j < 128 * 16; j += 704) {
      const int i = j / 16, k = j % 16;
      cpAsync16(B + i * ld + 8 * k, w + i * 512 + (k / 4) * 128 + h * 32 + (k % 4) * 8, true);
    }
    cpCommit();
    uint32_t xa[8][4];
    // The normalization kernel emits register fragments in ldmatrix order.
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint4 z = reinterpret_cast<const uint4*>(x)[((r * 22 + warp) * 8 + k) * 32 + lane];
      xa[k][0] = z.x;
      xa[k][1] = z.y;
      xa[k][2] = z.z;
      xa[k][3] = z.w;
    }
    cpWait<0>();
    __syncthreads();
#pragma unroll
    for (int step = 0; step < 4; step++) {
      const int op = step;
      float acc[4][4] = {};
#pragma unroll
      for (int k = 0; k < 8; k++) {
#pragma unroll
        for (int t = 0; t < 2; t++) {
          uint32_t ww[4];
          ldsm4t(ww, B + (k * 16 + (lane & 15)) * ld + op * 32 + t * 16 + (lane >> 4) * 8);
          mma16816(acc[t * 2], xa[k], ww[0], ww[1]);
          mma16816(acc[t * 2 + 1], xa[k], ww[2], ww[3]);
        }
      }
#pragma unroll
      for (int et = 0; et < 4; et++) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
          uint32_t y = pack2(acc[et][2 * i], acc[et][2 * i + 1]);
          if (op == 0) {
            qa[et / 2][(et % 2) * 2 + i] = y;
          } else if (op == 3)
            gate[2 * et + i] = y;
          else {
            half* target = op == 1 ? ks : vs;
            int idx = fa2Kv<32>(16 * warp + g + 8 * i, et * 8 + 2 * tig);
            *reinterpret_cast<uint32_t*>(target + idx) = y;
          }
        }
      }
    }
  }
  __syncthreads();
  // K/V are now complete, including zero padding in [352,384).
  // Every warp owns 16 complete bias rows. Do not overwrite a row before
  // the last warp-local ldmatrix has consumed it.
  auto prefetch = [&](int tile) {
#pragma unroll
    for (int i = 0; i < 3; i++) {
      const int p = i * 32 + lane, q = 16 * warp + p / 6, col = tile * 48 + (p % 6) * 8;
      cpAsync16(B + q * LDB + (p % 6) * 8, col < N ? bh + q * N + col : bh, col < N);
    }
    cpCommit();
  };
  prefetch(0);
  {
#pragma unroll
    for (int k = 0; k < 2; k++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float2 v = __half22float2(asH2(qa[k][i]));
        qa[k][i] = pack2(v.x * scale * LOG2E, v.y * scale * LOG2E);
      }
  }
  float o[4][4] = {};
  float m0 = -INFINITY, m1 = -INFINITY, lsum0 = 0.f, lsum2 = 0.f;
#pragma unroll 1
  for (int tile = 0; tile < 8; tile++) {
    const half *K = ks + tile * 48 * D, *V = vs + tile * 48 * D;
    const float* Ms = rowMask + tile * 48;

    cpWait<0>();
    __syncwarp();
    const half* rowp = B + (warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDB + (lane >> 4) * 8;
    // Keep the same BK=48, FP32 score addition, softmax order and FP16 gate rounding as flashGridHalf.
    float sv[BK / 8][4];
#pragma unroll
    for (int nt = 0; nt < BK / 8; nt += 2) {
      uint32_t r4[4];
      ldsm4(r4, rowp + nt * 8);
#pragma unroll
      for (int s = 0; s < 2; s++) {
        int jj = (nt + s) * 8 + tig * 2;
        float2 u = __half22float2(asH2(r4[2 * s])), v = __half22float2(asH2(r4[2 * s + 1]));
        float ma = Ms[jj], mb = Ms[jj + 1];
        sv[nt + s][0] = u.x + ma;
        sv[nt + s][1] = u.y + mb;
        sv[nt + s][2] = v.x + ma;
        sv[nt + s][3] = v.y + mb;
      }
#pragma unroll
      for (int s = 0; s < 2; s++) {
        uint32_t kb[4];
        ldsm4(kb, K + fa2Kv<D>((nt + s) * 8 + (lane & 7), (lane >> 3) * 8));
        mma16816(sv[nt + s], qa[0], kb[0], kb[1]);
        mma16816(sv[nt + s], qa[1], kb[2], kb[3]);
      }
    }
    __syncwarp();
    if (tile < 7) prefetch(tile + 1);

    float r0m[BK / 8], r1m[BK / 8];
#pragma unroll
    for (int nt = 0; nt < BK / 8; ++nt) {
      r0m[nt] = fmaxf(sv[nt][0], sv[nt][1]);
      r1m[nt] = fmaxf(sv[nt][2], sv[nt][3]);
    }
    // (folding the ends together, so a tile of 6 n8 columns reduces as well as one of 8)
#pragma unroll
    for (int cnt = BK / 8; cnt > 1; cnt = (cnt + 1) / 2) {
#pragma unroll
      for (int nt = 0; nt < cnt / 2; ++nt) {
        r0m[nt] = fmaxf(r0m[nt], r0m[cnt - 1 - nt]);
        r1m[nt] = fmaxf(r1m[nt], r1m[cnt - 1 - nt]);
      }
    }
    float t0 = r0m[0], t1 = r1m[0];
    t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
    t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
    t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
    t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
    uint32_t vb[2][4];
    ldsm4t(vb[0], V + fa2Kv<D>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
    float n0, n1;
    if (tile == 0) {
      n0 = t0;
      n1 = t1;
      m0 = n0;
      m1 = n1;
    } else {
      n0 = fmaxf(m0, t0);
      n1 = fmaxf(m1, t1);
      float c0 = exp2f(m0 - n0), c1 = exp2f(m1 - n1);
      m0 = n0;
      m1 = n1;
#pragma unroll
      for (int et = 0; et < D / 8; ++et) {
        o[et][0] *= c0;
        o[et][1] *= c0;
        o[et][2] *= c1;
        o[et][3] *= c1;
      }
      lsum0 *= c0;
      lsum2 *= c1;
    }
#pragma unroll
    for (int t = 0; t < BK / 16; ++t) {
      uint32_t pa[4] = {ex2h2(pack2(sv[2 * t][0] - n0, sv[2 * t][1] - n0)),
                        ex2h2(pack2(sv[2 * t][2] - n1, sv[2 * t][3] - n1)),
                        ex2h2(pack2(sv[2 * t + 1][0] - n0, sv[2 * t + 1][1] - n0)),
                        ex2h2(pack2(sv[2 * t + 1][2] - n1, sv[2 * t + 1][3] - n1))};
      mma16816_lsum(lsum0, lsum2, pa, ONES_H2, ONES_H2);
#pragma unroll
      for (int et = 0; et < D / 8; et += 2) {
        const int cur = (t * (D / 16) + (et >> 1)) & 1;
        if (et + 2 < D / 8)
          ldsm4t(vb[cur ^ 1],
                 V + fa2Kv<D>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8));
        else if (t + 1 < BK / 16)
          ldsm4t(vb[cur ^ 1], V + fa2Kv<D>((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
        mma16816(o[et], pa, vb[cur][0], vb[cur][1]);
        mma16816(o[et + 1], pa, vb[cur][2], vb[cur][3]);
      }
    }
  }
  float inv0 = 1.f / lsum0, inv1 = 1.f / lsum2;
  __syncwarp();
  half* G = B + warp * 16 * LDB;  // Reuse only this warp's own bias rows.
#pragma unroll
  for (int et = 0; et < 4; et++) {
    auto aa = __half22float2(asH2(gate[2 * et])), bb = __half22float2(asH2(gate[2 * et + 1]));
    int e = et * 8 + 2 * tig;
    *reinterpret_cast<half2*>(G + g * 32 + e) =
        __floats2half2_rn(o[et][0] * inv0 * sigm(aa.x), o[et][1] * inv0 * sigm(aa.y));
    *reinterpret_cast<half2*>(G + (g + 8) * 32 + e) =
        __floats2half2_rn(o[et][2] * inv1 * sigm(bb.x), o[et][3] * inv1 * sigm(bb.y));
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 2; j++) {
    int u = lane + 32 * j, i = warp * 16 + u / 4;
    *reinterpret_cast<uint4*>(out + (r * N + i) * 128 + h * 32 + (u % 4) * 8) =
        *reinterpret_cast<uint4*>(G + u * 8);
  }
}

inline void compactHead352(const half* x, const half* w, const half* bias, const float* mask, half* out, bool tr,
                           float scale) {
  constexpr int sm = 384 * 4 + 384 * 32 * 4 + 352 * 56 * 2;
  static_assert(sm == 90112);
  // Dynamic shared memory is configured on the current device.
  static LF_TLS int configured = -1;
  int device;
  CK(cudaGetDevice(&device));
  if (configured != device) {
    smemAttr(localHead352, sm);
    configured = device;
  }
  localHead352<<<4 * 352, 704, sm, STREAM>>>(x, w, bias, mask, out, tr, scale);
}

__global__ void __launch_bounds__(128, 2)
    gridTransition352(const half* __restrict__ gathered, const half* __restrict__ weight, float* __restrict__ pair,
                      const float* __restrict__ sc, const float* __restrict__ off, const half* __restrict__ w1,
                      const half* __restrict__ w2) {
  extern __shared__ __align__(16) unsigned char arena[];
  // 64 x 128 BF16 residuals fit below the first projection's input tile.
  // Once every warp has its residual, reuse the rest for the transition.
  gridOutTile<128, 128, 4, __nv_bfloat16, 2, true>(gathered, weight, pair, 352, 0, 352 * 352, true, nullptr, arena);
  __syncthreads();
  transitionTile<128, 4, false, 1, 16, __nv_bfloat16, 2, true>(reinterpret_cast<float*>(arena), sc, off, w1, w2, 64,
                                                               512, nullptr, nullptr, arena + 64 * 128 * 2, pair);
}
inline void finishColumns(const half* gathered, const half* weight, float* pair, const std::string& pre) {
  constexpr int sm = 64 * 128 * 2 + ftStage<128, 16, false>() + 64 * 136 * 2;
  static_assert(sm >= 2 * 64 * 136 * 2 && sm <= 48 * 1024);
  const half* w1 = transitionW1Tiles<false>(Wh(pre + ".transition1"), 128, 512, 16);
  gridTransition352<<<352 * 352 / 64, 128, sm, STREAM>>>(gathered, weight, pair, W(pre + ".inputLayerNormScale"),
                                                         W(pre + ".inputLayerNormOffset"), w1,
                                                         Wh(pre + ".transition2"));
}
}  // namespace fused352
#endif
