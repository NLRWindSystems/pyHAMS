#include "assembly.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;
using namespace hams;

template <class T> using In = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;

template <class T>
nb::object give(std::vector<T>&& v, std::initializer_list<size_t> shape) {
  auto* p = new std::vector<T>(std::move(v));
  nb::capsule owner(p, [](void* q) noexcept { delete static_cast<std::vector<T>*>(q); });
  return nb::cast(nb::ndarray<nb::numpy, T>(p->data(), shape, owner));
}
static void need(bool ok, const char* what) { if (!ok) throw std::invalid_argument(what); }

struct PyMesh : Mesh {
  PyMesh(const In<double>& v, bool x, bool y) : Mesh(check(v), static_cast<int>(v.shape(0)), x, y) {}
  static const double* check(const In<double>& v) {
    need(v.ndim() == 3 && v.shape(1) == 4 && v.shape(2) == 3, "vertices must have the shape (n, 4, 3)");
    return v.data();
  }
};

static DeepWater tables(const In<double>& polar, const In<double>& cartesian, const In<double>& bessel, const std::vector<double>& size) {
  need(polar.ndim() == 3 && polar.shape(2) == 2 && cartesian.ndim() == 3 && cartesian.shape(0) == cartesian.shape(1) && cartesian.shape(2) == 2 &&
       bessel.ndim() == 2 && bessel.shape(1) == 4 && size.size() == 5, "wrong tables");
  return {polar.data(), cartesian.data(), bessel.data(), (int)polar.shape(0), (int)polar.shape(1), (int)cartesian.shape(0), (int)bessel.shape(0),
          size[0], size[1], size[2], size[3], size[4]};
}
static void reach(const Mesh& m, const DeepWater& w, double K) {  // the table of Bessel functions must cover the mesh
  double x = 0, y = 0;
  for (auto& v : m.v) { x = std::max(x, std::abs(v.x)); y = std::max(y, std::abs(v.y)); }
  need(K > 0, "the wave number must be positive");
  need(2 * K * std::hypot(x, y) / w.step + 6 <= w.nb, "the table of Bessel functions is too short");
}

// numbers: step, depth, first Z of B, limit of near, first R of far
static FiniteKernel finite(const Mesh& m, double K, const In<double>& a, const In<double>& b, const In<double>& c, const std::vector<double>& size,
                           const In<Cx>& A, const In<Cx>& near, const In<Cx>& far, const std::vector<double>& x, int values) {
  need(x.size() == 5, "wrong tables");
  auto table = [&](const In<Cx>& t, double R0, double Z0) {
    need(t.ndim() == 3 && t.shape(2) == (size_t)values, "wrong tables");
    return Table{t.data(), (int)t.shape(0), (int)t.shape(1), values, R0, Z0, x[0]};
  };
  FiniteKernel k{{tables(a, b, c, size), K}, table(A, 0, 0), table(near, 0, x[2]), table(far, x[4], x[2]), x[1], x[3], std::isfinite(K)};
  double X = 0, Y = 0, low = 0;
  for (auto& v : m.v) { X = std::max(X, std::abs(v.x)); Y = std::max(Y, std::abs(v.y)); low = std::min(low, v.z); }
  double R = 2 * std::hypot(X, Y), s = x[0], e = 1e-6;
  auto last = [&](const Table& t) { return t.R0 + (t.nR - 1) * s + e; };
  need(-low <= x[1] * (1 + 1e-9), "the mesh reaches below the seabed");
  need(last(k.A) >= R && last(k.near) >= std::min(R, x[3]) && (R < x[3] || last(k.far) >= R) && k.A.Z0 + (k.A.nZ - 1) * s + e >= -low &&
       2 * x[1] + 2 * low >= x[2] - e && x[2] + (k.near.nZ - 1) * s + e >= 2 * x[1], "the tables do not cover the mesh");
  need(k.A.nR >= 6 && k.A.nZ >= 6 && k.near.nR >= 6 && k.near.nZ >= 6 && (R < x[3] || k.far.nR >= 6), "tables too small");
  if (k.waves) { need(K > 0, "the wave number must be positive"); need(K * std::min(R, x[3]) / size[2] + 6 <= k.deep.w.nb, "the table of Bessel functions is too short"); }
  return k;
}

NB_MODULE(_core, m) {
  nb::set_leak_warnings(false);
  nb::class_<PyMesh>(m, "Mesh")
      .def(nb::init<const In<double>&, bool, bool>(), "vertices"_a, "xsym"_a, "ysym"_a)
      .def_ro("n", &PyMesh::n)
      .def_ro("classes", &PyMesh::images)
      .def("shapes", [](const PyMesh& m) {
        std::vector<double> r;
        for (auto& s : m.s) for (double x : {s.c.x, s.c.y, s.c.z, s.N.x, s.N.y, s.N.z}) r.push_back(x);
        return give(std::move(r), {(size_t)m.n, 2, 3});
      }, "centroid and area vector of each panel, (n, 2, 3)")
      .def("shapes_reverse", [](const PyMesh& m, const In<double>& w) {
        need(w.ndim() == 4 && w.shape(1) == (size_t)m.n && w.shape(2) == 2 && w.shape(3) == 3, "weights must have the shape (m, n, 2, 3)");
        std::vector<double> out(w.shape(0) * m.n * 12);
        for (size_t i = 0; i < w.shape(0); ++i) {
          Bars b(m.n);
          for (int p = 0; p < m.n; ++p) for (int j = 0; j < 6; ++j) b.c(p)[j] = w.data()[(i * m.n + p) * 6 + j];
          b.vertices(m, &out[i * m.n * 12]);
        }
        return give(std::move(out), {w.shape(0), (size_t)m.n, 4, 3});
      }, "derivatives with respect to the vertices of sum(weights * shapes)")
      .def("rankine", [](const PyMesh& m, const std::vector<double>& levels, int threads) {
        size_t n = m.n, P = levels.size() + 1, C = m.images;
        std::vector<double> S(P * C * n * n), D(P * C * n * n);
        { nb::gil_scoped_release r; rankine(m, levels, S.data(), D.data(), threads); }
        return nb::make_tuple(give(std::move(S), {P, C, n, n}), give(std::move(D), {P, C, n, n}));
      }, "levels"_a, "threads"_a)
      .def("rankine_reverse", [](const PyMesh& m, const std::vector<double>& levels, const In<double>& wS, const In<double>& wD, int threads) {
        size_t n = m.n, M = wS.shape(0);
        need(wS.ndim() == 5 && wS.size() == wD.size() && wS.size() == M * (levels.size() + 1) * m.images * n * n, "wrong shape of the weights");
        std::vector<double> out(M * n * 12);
        { nb::gil_scoped_release r; rankine_reverse(m, levels, wS.data(), wD.data(), (int)M, out.data(), threads); }
        return give(std::move(out), {M, n, 4, 3});
      }, "levels"_a, "wS"_a, "wD"_a, "threads"_a)
      .def("deep", [](const PyMesh& m, double K, const In<double>& a, const In<double>& b, const In<double>& c, const std::vector<double>& size, int threads) {
        size_t n = m.n, C = m.images;
        DeepKernel k{tables(a, b, c, size), K};
        reach(m, k.w, K);
        std::vector<Cx> S(C * n * n), D(C * n * n);
        { nb::gil_scoped_release r; wave(m, k, S.data(), D.data(), threads); }
        return nb::make_tuple(give(std::move(S), {C, n, n}), give(std::move(D), {C, n, n}));
      }, "K"_a, "polar"_a, "cartesian"_a, "bessel"_a, "size"_a, "threads"_a)
      .def("finite", [](const PyMesh& m, double K, const In<double>& a, const In<double>& b, const In<double>& c, const std::vector<double>& size,
                        const In<Cx>& A, const In<Cx>& near, const In<Cx>& far, const std::vector<double>& numbers, int threads) {
        size_t n = m.n, C = m.images;
        FiniteKernel k = finite(m, K, a, b, c, size, A, near, far, numbers, 5);
        std::vector<Cx> S(C * n * n), D(C * n * n);
        { nb::gil_scoped_release r; wave(m, k, S.data(), D.data(), threads); }
        return nb::make_tuple(give(std::move(S), {C, n, n}), give(std::move(D), {C, n, n}));
      }, "K"_a, "polar"_a, "cartesian"_a, "bessel"_a, "size"_a, "A"_a, "near"_a, "far"_a, "numbers"_a, "threads"_a)
      .def("finite_reverse", [](const PyMesh& m, double K, const In<double>& a, const In<double>& b, const In<double>& c, const std::vector<double>& size,
                                const In<Cx>& A, const In<Cx>& near, const In<Cx>& far, const std::vector<double>& numbers,
                                const In<Cx>& wS, const In<Cx>& wD, int threads) {
        size_t n = m.n, M = wS.shape(0);
        need(wS.ndim() == 4 && wS.size() == wD.size() && wS.size() == M * m.images * n * n, "wrong shape of the weights");
        FiniteKernel k = finite(m, K, a, b, c, size, A, near, far, numbers, 8);
        std::vector<double> out(M * n * 12), kb(M);
        { nb::gil_scoped_release r; wave_reverse(m, k, wS.data(), wD.data(), (int)M, out.data(), kb.data(), threads); }
        return nb::make_tuple(give(std::move(out), {M, n, 4, 3}), give(std::move(kb), {M}));
      }, "K"_a, "polar"_a, "cartesian"_a, "bessel"_a, "size"_a, "A"_a, "near"_a, "far"_a, "numbers"_a, "wS"_a, "wD"_a, "threads"_a)
      .def("deep_reverse", [](const PyMesh& m, double K, const In<double>& a, const In<double>& b, const In<double>& c, const std::vector<double>& size,
                              const In<Cx>& wS, const In<Cx>& wD, int threads) {
        size_t n = m.n, M = wS.shape(0);
        need(wS.ndim() == 4 && wS.size() == wD.size() && wS.size() == M * m.images * n * n, "wrong shape of the weights");
        DeepKernel k{tables(a, b, c, size), K};
        reach(m, k.w, K);
        std::vector<double> out(M * n * 12), kb(M);
        { nb::gil_scoped_release r; wave_reverse(m, k, wS.data(), wD.data(), (int)M, out.data(), kb.data(), threads); }
        return nb::make_tuple(give(std::move(out), {M, n, 4, 3}), give(std::move(kb), {M}));
      }, "K"_a, "polar"_a, "cartesian"_a, "bessel"_a, "size"_a, "wS"_a, "wD"_a, "threads"_a);
  m.def("deep_wave", [](double H, double V, const In<double>& a, const In<double>& b, const In<double>& c, const std::vector<double>& size) {
    Wave w = tables(a, b, c, size)(H, V);
    return std::vector<Cx>{w.f, w.fH, w.fV, -w.fHH_ - w.fVV, w.fHV, w.fVV};
  }, "wave part 2 L + 2 pi i exp(V) J0(H) and its derivatives H, V, HH, HV, VV");
}
