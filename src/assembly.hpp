// Influence matrices of a panel mesh, and the reverse mode of their derivatives with respect to the vertices.
//
// Row p, column q: S = integral over panel q of G(centroid of p, x), and D the same for the derivative of G along the
// normal of q.  A mesh may have the planes of symmetry x = 0 and y = 0.  Then only a half or a quarter is given, and the
// problem falls apart in classes, in which the potential is even or odd about each plane.  Images are made by
// reflecting the field point, which is the same as reflecting the source.
#pragma once
#include "green.hpp"
#include "panels.hpp"
#include <atomic>
#include <thread>
#include <vector>

namespace hams {

template <class F>
void parallel(int n, int threads, F&& f) {  // f(row, thread)
  threads = std::max(1, std::min(threads, n));
  if (threads == 1) { for (int i = 0; i < n; ++i) f(i, 0); return; }
  std::atomic<int> next{0};
  std::vector<std::exception_ptr> error(threads);
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      try { for (int i; (i = next++) < n;) f(i, t); }
      catch (...) { error[t] = std::current_exception(); next = n; }
    });
  for (auto& t : pool) t.join();
  for (auto& e : error) if (e) std::rethrow_exception(e);
}

constexpr double EXACT = 2.5, FOUR = 8.0;  // distances, in panel diagonals, up to which each rule is used

struct Mesh {
  int n = 0, images = 1;
  double sx[4], sy[4], sign[4][4];  // reflections, and sign[class][image]
  std::vector<V3> v;                // four for each panel
  std::vector<Shape<double>> s;
  std::vector<double> size, area;

  Mesh(const double* x, int n_, bool xsym, bool ysym) : n(n_), v(4 * n_), s(n_), size(n_), area(n_) {
    images = (xsym ? 2 : 1) * (ysym ? 2 : 1);
    for (int g = 0; g < images; ++g) {
      int a = xsym ? g % 2 : 0, b = ysym ? (xsym ? g / 2 : g) : 0;
      sx[g] = a ? -1 : 1;
      sy[g] = b ? -1 : 1;
      for (int c = 0; c < images; ++c) {
        int ca = xsym ? c % 2 : 0, cb = ysym ? (xsym ? c / 2 : c) : 0;
        sign[c][g] = (a && ca ? -1 : 1) * (b && cb ? -1 : 1);
      }
    }
    for (int i = 0; i < 4 * n; ++i) v[i] = {x[3 * i], x[3 * i + 1], x[3 * i + 2]};
    for (int i = 0; i < n; ++i) {
      s[i] = shape(&v[4 * i]);
      size[i] = std::max(norm(v[4 * i + 2] - v[4 * i]), norm(v[4 * i + 3] - v[4 * i + 1]));
      area[i] = norm(s[i].N);
      if (!(area[i] > 0)) throw std::invalid_argument("panel without area");
    }
  }
  V3 image(int p, int g) const { return {sx[g] * s[p].c.x, sy[g] * s[p].c.y, s[p].c.z}; }
};

// adjoints of the geometry of each panel, carried to the vertices at the end
struct Bars {
  std::vector<double> b;  // (n, 42): c, N, q[4], Nq[4], v[4]
  explicit Bars(int n) : b(42 * static_cast<size_t>(n)) {}
  double* c(int i) { return &b[42 * static_cast<size_t>(i)]; }
  double* N(int i) { return c(i) + 3; }
  double* q(int i, int k) { return c(i) + 6 + 3 * k; }
  double* Nq(int i, int k) { return c(i) + 18 + 3 * k; }
  double* v(int i) { return c(i) + 30; }
  void add(const Bars& o) { for (size_t i = 0; i < b.size(); ++i) b[i] += o.b[i]; }
  void vertices(const Mesh& m, double* out) {  // (n, 12)
    using D = Dual<12>;
    for (int i = 0; i < m.n; ++i) {
      Vec<D> x[4];
      for (int k = 0; k < 4; ++k) {
        const V3& a = m.v[4 * i + k];
        x[k] = {D::seed(a.x, 3 * k), D::seed(a.y, 3 * k + 1), D::seed(a.z, 3 * k + 2)};
      }
      Shape<D> s = shape(x);
      const D* f = &s.c.x;  // 30 consecutive numbers
      const double* w = c(i);
      for (int j = 0; j < 12; ++j) {
        double r = w[30 + j];
        for (int k = 0; k < 30; ++k) r += w[k] * f[k].d[j];
        out[12 * i + j] = r;
      }
    }
  }
};
static_assert(sizeof(Shape<Dual<12>>) == 30 * sizeof(Dual<12>), "Shape must be contiguous");

inline void axpy(double* y, double a, const V3& x) { y[0] += a * x.x; y[1] += a * x.y; y[2] += a * x.z; }

// 1/|q - P| for a point source with area vector N; adds the adjoints for weights wS, wD when asked
inline void point(const V3& P, const V3& q, const V3& N, double& S, double& D) {
  V3 r = q - P;
  double i2 = 1 / dot(r, r), i1 = std::sqrt(i2);
  S += norm(N) * i1;
  D -= dot(N, r) * i1 * i2;
}
inline void point_reverse(const V3& P, const V3& q, const V3& N, double wS, double wD, double* Pb, double* qb, double* Nb) {
  V3 r = q - P;
  double i2 = 1 / dot(r, r), i1 = std::sqrt(i2), i3 = i1 * i2, A = norm(N), Nr = dot(N, r);
  double a = -wS * A * i3 + 3 * wD * Nr * i3 * i2;  // along r
  V3 g{a * r.x - wD * i3 * N.x, a * r.y - wD * i3 * N.y, a * r.z - wD * i3 * N.z};
  axpy(qb, 1, g);
  axpy(Pb, -1, g);
  axpy(Nb, wS * i1 / A, N);
  axpy(Nb, -wD * i3, r);
}

// Matrices of 1/r and of its reflections in the horizontal planes z = level.  S and D are (1 + levels, classes, n, n)
inline void rankine(const Mesh& m, const std::vector<double>& levels, double* S, double* D, int threads) {
  const size_t n = m.n, parts = levels.size() + 1, C = m.images;
  parallel(m.n, threads, [&](int p, int) {
    for (size_t part = 0; part < parts; ++part)
      for (int g = 0; g < m.images; ++g) {
        V3 P = m.image(p, g);
        if (part) P.z = 2 * levels[part - 1] - P.z;
        for (int q = 0; q < m.n; ++q) {
          const Shape<double>& s = m.s[q];
          double a = 0, b = 0, far = norm(s.c - P) / m.size[q];
          if (far > FOUR) point(P, s.c, s.N, a, b);
          else if (far > EXACT) for (int k = 0; k < 4; ++k) point(P, s.q[k], s.Nq[k], a, b);
          else exact_integrals(P, s.c, &m.v[4 * q], far < 1e-9, a, b);
          for (size_t c = 0; c < C; ++c) {
            size_t at = ((part * C + c) * n + p) * n + q;
            S[at] += m.sign[c][g] * a;
            D[at] += m.sign[c][g] * b;
          }
        }
      }
  });
}

// sum(wS dS + wD dD) for M sets of weights (M, 1 + levels, classes, n, n); out is (M, n, 4, 3)
inline void rankine_reverse(const Mesh& m, const std::vector<double>& levels, const double* wS, const double* wD, int M, double* out, int threads) {
  const size_t n = m.n, parts = levels.size() + 1, C = m.images, block = parts * C * n * n;
  threads = std::max(1, std::min(threads, m.n));
  std::vector<std::vector<Bars>> bars(threads, std::vector<Bars>(M, Bars(m.n)));
  parallel(m.n, threads, [&](int p, int t) {
    using Du = Dual<15>;
    for (size_t part = 0; part < parts; ++part)
      for (int g = 0; g < m.images; ++g) {
        V3 P = m.image(p, g);
        const double up = part ? -1 : 1;
        if (part) P.z = 2 * levels[part - 1] - P.z;
        for (int q = 0; q < m.n; ++q) {
          const Shape<double>& s = m.s[q];
          const double far = norm(s.c - P) / m.size[q];
          Du a, b;
          if (far <= EXACT) {
            auto var = [](const V3& x, int i) { return Vec<Du>{Du::seed(x.x, i), Du::seed(x.y, i + 1), Du::seed(x.z, i + 2)}; };
            Vec<Du> v[4];
            for (int k = 0; k < 4; ++k) v[k] = var(m.v[4 * q + k], 3 + 3 * k);
            exact_integrals(Vec<Du>{Du(P.x), Du(P.y), Du(P.z)}, var(s.c, 0), v, far < 1e-9, a, b);
          }
          for (int i = 0; i < M; ++i) {
            double x = 0, y = 0;
            for (size_t c = 0; c < C; ++c) {
              size_t at = i * block + ((part * C + c) * n + p) * n + q;
              x += m.sign[c][g] * wS[at];
              y += m.sign[c][g] * wD[at];
            }
            Bars& o = bars[t][i];
            double Pb[3] = {};
            if (far > FOUR) point_reverse(P, s.c, s.N, x, y, Pb, o.c(q), o.N(q));
            else if (far > EXACT) for (int k = 0; k < 4; ++k) point_reverse(P, s.q[k], s.Nq[k], x, y, Pb, o.q(q, k), o.Nq(q, k));
            else {
              const bool self = far < 1e-9;
              for (int j = 0; j < 15; ++j) {
                double w = x * a.d[j] + y * b.d[j];
                (j < 3 ? o.c(q)[j] : o.v(q)[j - 3]) += w;
                if (!self) Pb[j % 3] -= w;  // translation of everything changes nothing
              }
            }
            double* c = o.c(p);
            c[0] += m.sx[g] * Pb[0];
            c[1] += m.sy[g] * Pb[1];
            c[2] += up * Pb[2];
          }
        }
      }
  });
  for (int i = 0; i < M; ++i) {
    for (int t = 1; t < threads; ++t) bars[0][i].add(bars[t][i]);
    bars[0][i].vertices(m, out + i * 12 * n);
  }
}

// Potential of a point source and its derivatives with respect to the source: x, y, z, and second ones xx xy yy xz yz zz
struct Kernel {
  Cx g, x, y, z, xx, xy, yy, xz, yz, zz, k, xk, yk, zk;
};

struct DeepKernel {
  DeepWater w;
  double K;
  static constexpr int parts = 1;
  // The vertical coordinate of the field point enters with this sign of that of the source
  static double up(int) { return 1; }
  Kernel operator()(int, const V3& P, const V3& q, bool second) const {
    double dx = q.x - P.x, dy = q.y - P.y, R = std::sqrt(dx * dx + dy * dy), Z = std::min(q.z + P.z, 0.0);
    Wave f = w(K * R, K * Z);
    Kernel o;
    double K2 = K * K, K3 = K2 * K;
    o.g = K * f.f;
    o.x = K3 * dx * f.fHH_;
    o.y = K3 * dy * f.fHH_;
    o.z = K2 * f.fV;
    if (!second) return o;
    double ex = R > 0 ? dx / R : 1, ey = R > 0 ? dy / R : 0;
    Cx fHH = -f.fHH_ - f.fVV;
    o.xx = K3 * (fHH * ex * ex + f.fHH_ * ey * ey);
    o.yy = K3 * (fHH * ey * ey + f.fHH_ * ex * ex);
    o.xy = K3 * (fHH - f.fHH_) * ex * ey;
    o.xz = K3 * ex * f.fHV;
    o.yz = K3 * ey * f.fHV;
    o.zz = K3 * f.fVV;
    o.k = f.f + K * R * f.fH + K * Z * f.fV;
    Cx along = 2 * K * f.fH + K2 * (R * fHH + Z * f.fHV);
    o.xk = along * ex;
    o.yk = along * ey;
    o.zk = 2 * K * f.fV + K2 * (R * f.fHV + Z * f.fVV);
    return o;
  }
};

// Water of finite depth: see pyhams/depth.py.  Part 0 depends on z + zeta, part 1 on z - zeta.
struct Table {
  const Cx* data;
  int nR, nZ, m;  // m = 5 or 8 values at each point
  double R0, Z0, step;
  void operator()(double R, double Z, Cx* out) const {
    double x = (R - R0) / step, y = (Z - Z0) / step;
    const double* d = reinterpret_cast<const double*>(data);
    double* o = reinterpret_cast<double*>(out);
    if (m == 5) lookup<10>(d, nR, nZ, x, y, o); else lookup<16>(d, nR, nZ, x, y, o);
  }
};

struct FiniteKernel {
  DeepKernel deep;
  Table A, near, far;
  double h, limit;
  bool waves;
  static constexpr int parts = 2;
  static double up(int part) { return part ? -1 : 1; }
  Kernel operator()(int part, const V3& P, const V3& q, bool second) const {
    double dx = q.x - P.x, dy = q.y - P.y, R = std::sqrt(dx * dx + dy * dy);
    Cx t[8];
    Kernel o{};
    double side = 1;
    if (part) {
      double Z = q.z - P.z;
      side = Z < 0 ? -1 : 1;
      A(R, std::abs(Z), t);
    } else {
      double Z = q.z + P.z;
      if (R < limit) {
        near(R, Z + 2 * h, t);
        if (waves) o = deep(0, P, q, second);
      } else far(R, Z + 2 * h, t);
    }
    o.g += t[0];
    o.x += dx * t[1];
    o.y += dy * t[1];
    o.z += side * t[2];
    if (!second) return o;
    double ex = R > 0 ? dx / R : 1, ey = R > 0 ? dy / R : 0;
    Cx fRR = -t[1] - t[4];
    o.xx += fRR * ex * ex + t[1] * ey * ey;
    o.yy += fRR * ey * ey + t[1] * ex * ex;
    o.xy += (fRR - t[1]) * ex * ey;
    o.xz += side * dx * t[3];
    o.yz += side * dy * t[3];
    o.zz += t[4];
    o.k += t[5];
    o.xk += dx * t[6];
    o.yk += dy * t[6];
    o.zk += side * t[7];
    return o;
  }
};

// Matrices of the wave part, complex, (classes, n, n)
template <class G>
void wave(const Mesh& m, const G& green, Cx* S, Cx* D, int threads) {
  const size_t n = m.n, C = m.images;
  parallel(m.n, threads, [&](int p, int) {
    for (int g = 0; g < m.images; ++g) {
      V3 P = m.image(p, g), mirror{P.x, P.y, -P.z};
      for (int q = 0; q < m.n; ++q) {
        const Shape<double>& s = m.s[q];
        Cx a = 0, b = 0;
        auto add = [&](const V3& x, const V3& N, double A) {
          for (int part = 0; part < G::parts; ++part) {
            Kernel f = green(part, P, x, false);
            a += A * f.g;
            b += N.x * f.x + N.y * f.y + N.z * f.z;
          }
        };
        if (norm(s.c - mirror) > EXACT * m.size[q]) add(s.c, s.N, m.area[q]);
        else for (int k = 0; k < 4; ++k) add(s.q[k], s.Nq[k], norm(s.Nq[k]));
        for (size_t c = 0; c < C; ++c) {
          S[(c * n + p) * n + q] += m.sign[c][g] * a;
          D[(c * n + p) * n + q] += m.sign[c][g] * b;
        }
      }
    }
  });
}

// real part of sum(wS dS + wD dD), for M sets of complex weights (M, classes, n, n); K_bar is (M)
template <class G>
void wave_reverse(const Mesh& m, const G& green, const Cx* wS, const Cx* wD, int M, double* out, double* K_bar, int threads) {
  const size_t n = m.n, C = m.images, block = C * n * n;
  threads = std::max(1, std::min(threads, m.n));
  std::vector<std::vector<Bars>> bars(threads, std::vector<Bars>(M, Bars(m.n)));
  std::vector<std::vector<double>> kb(threads, std::vector<double>(M));
  parallel(m.n, threads, [&](int p, int t) {
    std::vector<Cx> w(2 * M);
    for (int g = 0; g < m.images; ++g) {
      V3 P = m.image(p, g), mirror{P.x, P.y, -P.z};
      for (int q = 0; q < m.n; ++q) {
        const Shape<double>& s = m.s[q];
        for (int i = 0; i < M; ++i) {
          w[2 * i] = w[2 * i + 1] = 0;
          for (size_t c = 0; c < C; ++c) {
            size_t at = i * block + (c * n + p) * n + q;
            w[2 * i] += m.sign[c][g] * wS[at];
            w[2 * i + 1] += m.sign[c][g] * wD[at];
          }
        }
        auto add = [&](const V3& x, const V3& N, double A, int k) {
         for (int part = 0; part < G::parts; ++part) {
          Kernel f = green(part, P, x, true);
          Cx Nk = N.x * f.xk + N.y * f.yk + N.z * f.zk;
          Cx Hx = N.x * f.xx + N.y * f.xy + N.z * f.xz, Hy = N.x * f.xy + N.y * f.yy + N.z * f.yz, Hz = N.x * f.xz + N.y * f.yz + N.z * f.zz;
          for (int i = 0; i < M; ++i) {
            Cx a = w[2 * i], b = w[2 * i + 1];
            Bars& o = bars[t][i];
            double *qb = k < 0 ? o.c(q) : o.q(q, k), *Nb = k < 0 ? o.N(q) : o.Nq(q, k), *c = o.c(p);
            double u[3] = {std::real(a * A * f.x + b * Hx), std::real(a * A * f.y + b * Hy), std::real(a * A * f.z + b * Hz)};
            for (int j = 0; j < 3; ++j) qb[j] += u[j];
            c[0] -= m.sx[g] * u[0];
            c[1] -= m.sy[g] * u[1];
            c[2] += G::up(part) * u[2];
            axpy(Nb, std::real(a * f.g) / A, N);
            axpy(Nb, 1, V3{std::real(b * f.x), std::real(b * f.y), std::real(b * f.z)});
            kb[t][i] += std::real(a * A * f.k + b * Nk);
          }
         }
        };
        if (norm(s.c - mirror) > EXACT * m.size[q]) add(s.c, s.N, m.area[q], -1);
        else for (int k = 0; k < 4; ++k) add(s.q[k], s.Nq[k], norm(s.Nq[k]), k);
      }
    }
  });
  for (int i = 0; i < M; ++i) {
    K_bar[i] = 0;
    for (int t = 0; t < threads; ++t) K_bar[i] += kb[t][i];
    for (int t = 1; t < threads; ++t) bars[0][i].add(bars[t][i]);
    bars[0][i].vertices(m, out + i * 12 * n);
  }
}
}  // namespace hams
