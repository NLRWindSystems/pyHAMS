// Flat and slightly warped quadrilateral panels: geometry, and integrals of 1/r and its normal derivative.
#pragma once
#include <algorithm>
#include <cmath>

namespace hams {

// forward-mode dual number
template <int N>
struct Dual {
  double v = 0, d[N] = {};
  Dual() = default;
  Dual(double x) : v(x) {}
  static Dual seed(double x, int i) { Dual r(x); r.d[i] = 1; return r; }
  Dual scaled(double value, double slope) const { Dual r(value); for (int i = 0; i < N; ++i) r.d[i] = slope * d[i]; return r; }
  friend Dual operator+(const Dual& a, const Dual& b) { Dual r(a.v + b.v); for (int i = 0; i < N; ++i) r.d[i] = a.d[i] + b.d[i]; return r; }
  friend Dual operator-(const Dual& a, const Dual& b) { Dual r(a.v - b.v); for (int i = 0; i < N; ++i) r.d[i] = a.d[i] - b.d[i]; return r; }
  friend Dual operator*(const Dual& a, const Dual& b) { Dual r(a.v * b.v); for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i]; return r; }
  friend Dual operator/(const Dual& a, const Dual& b) { double q = 1 / b.v; Dual r(a.v * q); for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] - r.v * b.d[i]) * q; return r; }
};
template <int N> Dual<N> sqrt(const Dual<N>& a) { double s = std::sqrt(a.v); return a.scaled(s, 0.5 / s); }
template <int N> Dual<N> log(const Dual<N>& a) { return a.scaled(std::log(a.v), 1 / a.v); }
template <int N> Dual<N> atan2(const Dual<N>& y, const Dual<N>& x) {
  double q = 1 / (x.v * x.v + y.v * y.v);
  Dual<N> r(std::atan2(y.v, x.v));
  for (int i = 0; i < N; ++i) r.d[i] = (x.v * y.d[i] - y.v * x.d[i]) * q;
  return r;
}
inline double value(double x) { return x; }
template <int N> double value(const Dual<N>& x) { return x.v; }

template <class T>
struct Vec {
  T x, y, z;
  friend Vec operator+(const Vec& a, const Vec& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
  friend Vec operator-(const Vec& a, const Vec& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
  friend Vec operator*(const T& s, const Vec& a) { return {s * a.x, s * a.y, s * a.z}; }
};
template <class T> T dot(const Vec<T>& a, const Vec<T>& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <class T> Vec<T> cross(const Vec<T>& a, const Vec<T>& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
template <class T> T norm(const Vec<T>& a) { using std::sqrt; return sqrt(dot(a, a)); }
using V3 = Vec<double>;

// centroid, area vector, and a rule of four Gauss points, each with its share of the area vector
template <class T>
struct Shape {
  Vec<T> c, N, q[4], Nq[4];
};

template <class T>
Shape<T> shape(const Vec<T> v[4]) {
  Shape<T> s;
  const T quarter(0.25), third(1.0 / 3), half(0.5);
  Vec<T> m = quarter * (v[0] + v[1] + v[2] + v[3]);
  s.N = half * cross(v[2] - v[0], v[3] - v[1]);
  // centroid of the four triangles around m, with the areas projected on the plane of the panel
  T total(0.0);
  Vec<T> sum{T(0.0), T(0.0), T(0.0)};
  for (int i = 0; i < 4; ++i) {
    const Vec<T>&a = v[i], &b = v[(i + 1) % 4];
    T w = dot(cross(a - m, b - m), s.N);
    total = total + w;
    sum = sum + w * (third * (a + b + m));
  }
  s.c = (T(1.0) / total) * sum;
  const double g = 0.5 / std::sqrt(3.0);
  const double at[4][2] = {{0.5 - g, 0.5 - g}, {0.5 + g, 0.5 - g}, {0.5 + g, 0.5 + g}, {0.5 - g, 0.5 + g}};
  for (int k = 0; k < 4; ++k) {
    const T a(at[k][0]), b(at[k][1]), a1(1 - at[k][0]), b1(1 - at[k][1]);
    s.q[k] = (a1 * b1) * v[0] + (a * b1) * v[1] + (a * b) * v[2] + (a1 * b) * v[3];
    s.Nq[k] = quarter * cross(b1 * (v[1] - v[0]) + b * (v[2] - v[3]), a1 * (v[3] - v[0]) + a * (v[2] - v[1]));
  }
  return s;
}

// Integrals over the panel, seen as four triangles around its centroid c, of S = 1/|q - p| and of its derivative D along
// the normal at q.  With h the distance of p from the plane and Omega the solid angle, D = -Omega and
// S = sum over edges of d ln((r1 + r2 + l) / (r1 + r2 - l)) + h Omega.
template <class T>
void exact_integrals(const Vec<T>& p, const Vec<T>& c, const Vec<T> v[4], bool self, T& S, T& D) {
  using std::atan2;
  using std::log;
  S = T(0.0);
  D = T(0.0);
  for (int i = 0; i < 4; ++i) {
    const Vec<T> corner[3] = {c, v[i], v[(i + 1) % 4]};
    Vec<T> n = cross(corner[1] - c, corner[2] - c);
    const Vec<T> outer = corner[2] - corner[1], spoke = corner[1] - c;
    if (!(value(dot(outer, outer)) > 1e-20 * value(dot(spoke, spoke)))) continue;  // the repeated corner of a triangle
    T twice = norm(n);
    if (self) {
      T l = norm(outer), r = norm(corner[1] - c) + norm(corner[2] - c);
      S = S + twice / l * log((r + l) / (r - l));
      continue;
    }
    n = (T(1.0) / twice) * n;
    Vec<T> a[3];
    T r[3];
    for (int k = 0; k < 3; ++k) { a[k] = corner[k] - p; r[k] = norm(a[k]); }
    for (int k = 0; k < 3; ++k) {
      int m = (k + 1) % 3;
      Vec<T> e = a[m] - a[k];
      T l = norm(e), s = r[k] + r[m];
      if (!(value(s) - value(l) > 1e-14 * value(l))) continue;  // p lies on the edge, where the term vanishes
      S = S + dot(cross(e, n), a[k]) / l * log((s + l) / (s - l));
    }
    T det = dot(a[0], cross(a[1], a[2]));
    T den = r[0] * r[1] * r[2] + dot(a[0], a[1]) * r[2] + dot(a[1], a[2]) * r[0] + dot(a[2], a[0]) * r[1];
    T omega = T(2.0) * atan2(det, den);
    S = S - dot(n, a[0]) * omega;
    D = D - omega;
  }
}
}  // namespace hams
