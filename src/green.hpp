// Free-surface part of the Green function in deep water, see pyhams/tables.py.
#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace hams {
using Cx = std::complex<double>;
constexpr double pi = 3.14159265358979323846;

// six-point Lagrange interpolation on a uniform grid of n nodes; returns the first node
inline int lagrange(double x, int n, double* w) {
  int i = std::min(std::max(static_cast<int>(x) - 2, 0), n - 6);
  double t = x - i, a = t, b = t - 1, c = t - 2, d = t - 3, e = t - 4, f = t - 5;
  double ab = a * b, cd = c * d, ef = e * f;
  w[0] = -b * cd * ef / 120;
  w[1] = a * cd * ef / 24;
  w[2] = -ab * d * ef / 12;
  w[3] = ab * c * ef / 12;
  w[4] = -ab * cd * f / 24;
  w[5] = ab * cd * e / 120;
  return i;
}

template <int M>
inline void lookup(const double* table, int ni, int nj, double x, double y, double* out) {
  double u[6], v[6];
  int i = lagrange(x, ni, u), j = lagrange(y, nj, v);
  for (int m = 0; m < M; ++m) out[m] = 0;
  for (int a = 0; a < 6; ++a) {
    const double* row = table + M * (static_cast<size_t>(i + a) * nj + j);
    double s[M] = {};
    for (int b = 0; b < 6; ++b)
      for (int m = 0; m < M; ++m) s[m] += v[b] * row[M * b + m];
    for (int m = 0; m < M; ++m) out[m] += u[a] * s[m];
  }
}

// value, first and second derivatives with respect to H and V
struct Wave {
  Cx f, fH, fV, fHH_, fHV, fVV;  // fHH_ is fH / H, from which fHH = -fHH_ - fVV
};

struct DeepWater {
  const double *polar, *cartesian, *bessel;
  int nd, nc, nx, nb;
  double near, far, step, step_d, step_c;

  // W = 2 L + 2 pi i exp(V) J0(H), so that G = 1/r + 1/r' + K W
  Wave operator()(double H, double V) const {
    double d = std::sqrt(H * H + V * V), J[4], w[6];
    if (!(d > 0)) throw std::domain_error("source and field point both lie at the same point of the free surface");
    int i = lagrange(H / step, nb, w);
    for (int m = 0; m < 4; ++m) {
      J[m] = 0;
      for (int a = 0; a < 6; ++a) J[m] += w[a] * bessel[4 * (i + a) + m];
    }
    double e = std::exp(V), L, slope;  // slope = L_H / H
    double J1_H = H > 1e-4 ? J[1] / H : 0.5;
    if (d < near) {
      double t[2], c = -V / d, log = std::log(d - V);
      lookup<2>(polar, nd, nc, d / step_d, c / step_c, t);
      L = t[0] - e * J[0] * log;
      slope = t[1] / d + e * J1_H * log - e * J[0] / (d * (d - V));
    } else if (d < far) {
      double t[2];
      lookup<2>(cartesian, nx, nx, H / step, -V / step, t);
      L = t[0];
      if (H > 1e-4) slope = t[1] / H;
      else {  // on the axis the slope is half the second derivative, (-L_VV) / 2
        slope = -0.5 * (L + 1 / d - V / (d * d * d));
      }
    } else {
      // -sum n! P_n(c) / d^(n+1), and its derivative
      double c = -V / d, p0 = 1, p1 = c, q0 = 0, q1 = 1, s = 1 / d, sum = 0, dsum = 0;
      for (int n = 0; n < 11; ++n) {
        sum += s * p0;
        dsum += s * q1;
        s *= (n + 1) / d;
        double p2 = ((2 * n + 3) * c * p1 - (n + 1) * p0) / (n + 2), q2 = q0 + (2 * n + 3) * p1;
        p0 = p1; p1 = p2; q0 = q1; q1 = q2;
      }
      L = -sum;
      slope = dsum / (d * d);
      if (H > 1) {
        L -= pi * e * J[2];
        slope += pi * e * J[3] / H;
      }
    }
    double d3 = d * d * d, LV = L + 1 / d;
    Wave o;
    double g = 2 * pi * e * J[0], g1 = -2 * pi * e * J1_H;
    o.f = {2 * L, g};
    o.fHH_ = {2 * slope, g1};
    o.fH = H * o.fHH_;
    o.fV = {2 * LV, g};
    o.fVV = {2 * (LV - V / d3), g};
    o.fHV = {2 * H * (slope - 1 / d3), H * g1};
    return o;
  }
};
}  // namespace hams
