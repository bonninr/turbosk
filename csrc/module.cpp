#define _CRT_SECURE_NO_WARNINGS  // getenv
// What Python calls. Each function shares its rows out over threads of its own,
// without the GIL; src/turbosk/_kernels.py says how many.
#include "common.h"

#include <numpy/ndarraytypes.h>
#include <numpy/ufuncobject.h>

#include <cstdlib>
#include <string>

#if defined(_MSC_VER) && defined(TURBOSK_AVX2)
#include <intrin.h>
#endif

namespace turbosk {
namespace {

#ifdef TURBOSK_AVX2
bool has_avx2() {
#ifdef _MSC_VER
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) return false;
  __cpuidex(r, 1, 0);
  if (!(r[2] & 1 << 27) || (_xgetbv(0) & 6) != 6) return false;
  __cpuidex(r, 7, 0);
  return (r[1] & 1 << 5) != 0 && (r[1] & 1 << 8) != 0;  // with BMI2
#else
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2");
#endif
}
#endif

#ifdef TURBOSK_SSE4
bool has_sse4() {
#ifdef _MSC_VER
  int r[4];
  __cpuid(r, 1);
  return (r[2] & 1 << 20) != 0 && (r[2] & 1 << 23) != 0 && (r[2] & 1 << 9) != 0;
#else
  __builtin_cpu_init();
  return __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("popcnt") && __builtin_cpu_supports("ssse3");
#endif
}
#endif

struct Choice {
  const Loops* loops;
  const char* name;
};

// TURBOSK_SIMD asks for a set of instructions. The one that is not tested yet,
// NEON, has to be asked for.
Choice choose() {
  const char* const wish = std::getenv("TURBOSK_SIMD");
  const char* const plain = std::getenv("TURBOSK_BASELINE");  // for tests
  const std::string set = plain && *plain == '1' ? "baseline" : wish ? wish : "";
#ifdef TURBOSK_SSE4
  if (set == "sse4" && has_sse4()) return {&kSse4, "sse4"};
#endif
#ifdef TURBOSK_NEON_LOOPS
  if (set == "neon") return {&kNeon, "neon"};
#endif
#ifdef TURBOSK_AVX2
  if (set != "baseline" && has_avx2()) return {&kAvx2, "avx2"};
#endif
#ifdef TURBOSK_SSE4
  if (set != "baseline" && has_sse4()) return {&kSse4, "sse4"};
#endif
  return {&kBaseline, "baseline"};
}

const Choice& choice() {
  static const Choice made = choose();
  return made;
}

}  // namespace

const Loops& loops() { return *choice().loops; }

Function::Function(const py::object& ufunc, int arguments) {
  require(std::strcmp(Py_TYPE(ufunc.ptr())->tp_name, "numpy.ufunc") == 0);
  const auto* u = reinterpret_cast<const PyUFuncObject*>(ufunc.ptr());
  require(u->nin == arguments && u->nout == 1);
  for (int k = 0; k < u->ntypes && !loop_; ++k) {
    bool fits = true;
    for (int a = 0; a <= arguments; ++a) fits &= u->types[(arguments + 1) * k + a] == NPY_DOUBLE;
    if (!fits) continue;
    loop_ = u->functions[k];
    data_ = const_cast<void*>(u->data ? u->data[k] : nullptr);
  }
  require(loop_ != nullptr);
}

void Function::operator()(const double* x, double* out, i64 n) const {
  char* args[2] = {const_cast<char*>(reinterpret_cast<const char*>(x)), reinterpret_cast<char*>(out)};
  const Py_ssize_t count = n, steps[2] = {sizeof(double), sizeof(double)};
  loop_(args, &count, steps, data_);
}

void Function::operator()(double x, const double* y, double* out, i64 n) const {
  char* args[3] = {reinterpret_cast<char*>(&x), const_cast<char*>(reinterpret_cast<const char*>(y)), reinterpret_cast<char*>(out)};
  const Py_ssize_t count = n, steps[3] = {0, sizeof(double), sizeof(double)};
  loop_(args, &count, steps, data_);
}

}  // namespace turbosk

PYBIND11_MODULE(_core, m) {
  using namespace turbosk;
  m.def("simd", [] { return choice().name; });
  m.def("cores", &cores);
  add_transforms(m);
  add_categories(m);
  add_models(m);
  add_order(m);
  add_tables(m);
}
