// rf3's chirality term for its denoiser (af3denoise.cuh's chiralTerm), in its own header so test-of3loss can hold it to
// RF3's own function (rf3_loss_reference.py)
#pragma once
#include <cmath>

namespace rf3c {

// rf3's chirality term (foundry rf3/loss/loss.py calc_chiral_grads_flat_impl and calc_ddihedralmse_dxyz, transcribed
// in its own closed form - its eps placements and its transposes, not the exact derivative): per atom, over the
// (centre, corner) entries it is in, the gradient of (dihedral(a, b, c, d) - ideal)^2 at that corner, summed - then
// nan_to_num (NaN 0, an infinity float32's largest); one thread a (sample, atom), its positions [samples * atoms, 3]
__device__ inline void chCross(const double* a, const double* b, double* o) {
  o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}
__device__ inline double chDot(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
__device__ inline void chRowTimes(const double* r, const double M[3][3], double* o) {   // o = r^T M
  for (int j = 0; j < 3; ++j) o[j] = r[0] * M[0][j] + r[1] * M[1][j] + r[2] * M[2][j];
}
__device__ inline void chMul(const double A[3][3], const double B[3][3], double C[3][3]) {
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
}
__device__ inline void chiralCorner(const double* a, const double* bb, const double* c, const double* d, double ideal, int corner, double* g) {
  const double eps = 1e-6;
  double b0[3], b1[3], b2[3];
  for (int k = 0; k < 3; ++k) { b0[k] = a[k] - bb[k]; b1[k] = c[k] - bb[k]; b2[k] = d[k] - c[k]; }
  const double n1 = sqrt(chDot(b1, b1)), n2 = chDot(b1, b1);
  double b1n[3]; for (int k = 0; k < 3; ++k) b1n[k] = b1[k] / (n1 + eps);
  const double p0 = chDot(b0, b1n), p2 = chDot(b2, b1n);
  double v[3], w[3]; for (int k = 0; k < 3; ++k) { v[k] = b0[k] - p0 * b1n[k]; w[k] = b2[k] - p2 * b1n[k]; }
  double cv[3]; chCross(b1n, v, cv);
  const double x = chDot(v, w), y = chDot(cv, w);
  const double dih = atan2(y + eps, x + eps);
  const double dm = 2 * (dih - ideal), ddx = -y / (x * x + y * y + eps), ddy = x / (x * x + y * y + eps);
  double cw[3]; chCross(b1n, w, cw);
  double rv[3], rw[3];   // (ddx dx/dv + ddy dy/dv, and for w: dy/dv = -(b1n x w), dy/dw = b1n x v)
  for (int k = 0; k < 3; ++k) { rv[k] = ddx * w[k] - ddy * cw[k]; rw[k] = ddx * v[k] + ddy * cv[k]; }
  double P[3][3], D1[3][3], Tv[3][3], Tw[3][3];
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    const double I = i == j ? 1.0 : 0.0;
    P[i][j] = I - b1n[i] * b1n[j];
    D1[i][j] = (n1 + eps) * I / (n2 + eps) - b1[i] * b1[j] / (n2 + eps);
    Tv[i][j] = -p0 * I - b1n[i] * b0[j];   // (dv/db1n transposed: -(b0.b1n) I - b0 b1n^T, transposed)
    Tw[i][j] = -p2 * I - b1n[i] * b2[j];
  }
  double TvD[3][3], TwD[3][3]; chMul(Tv, D1, TvD); chMul(Tw, D1, TwD);
  double gv[3] = {0, 0, 0}, gw[3] = {0, 0, 0};
  if (corner == 0) chRowTimes(rv, P, gv);
  else if (corner == 3) chRowTimes(rw, P, gw);
  else {
    const double s = corner == 1 ? -1.0 : 1.0;   // (db1n/db = -D1, db1n/dc = D1)
    double DV[3][3], DW[3][3];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
      DV[i][j] = (corner == 1 ? -P[i][j] : 0.0) + s * TvD[i][j];
      DW[i][j] = (corner == 2 ? -P[i][j] : 0.0) + s * TwD[i][j];
    }
    chRowTimes(rv, DV, gv); chRowTimes(rw, DW, gw);
  }
  for (int k = 0; k < 3; ++k) g[k] = dm * (gv[k] + gw[k]);
}
template <class R> __global__ void chiralGradK(const R* pos, const int* centres, const R* angles, const int* offsets, const int* entries,
                            size_t atoms, size_t total, R* out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const size_t atom = i % atoms; const R* x = pos + (i / atoms) * atoms * 3;
  double g[3] = {0, 0, 0};
  for (int e = offsets[atom]; e < offsets[atom + 1]; ++e) {
    const int c = entries[e] >> 2, corner = entries[e] & 3;
    double q[4][3];
    for (int k = 0; k < 4; ++k) for (int j = 0; j < 3; ++j) q[k][j] = (double)x[(size_t)centres[c * 4 + k] * 3 + j];
    double one[3]; chiralCorner(q[0], q[1], q[2], q[3], (double)angles[c], corner, one);
    for (int j = 0; j < 3; ++j) g[j] += one[j];
  }
  for (int j = 0; j < 3; ++j) {
    double v = g[j];
    if (isnan(v)) v = 0; else if (isinf(v)) v = v > 0 ? 3.4028234663852886e38 : -3.4028234663852886e38;
    out[i * 3 + j] = (R)v;
  }
}

}  // namespace rf3c
