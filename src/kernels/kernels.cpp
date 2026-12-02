// nk/ops/kernels.cpp
//
// The public kernel facade (nk/ops/kernels.hpp) — thin forwarders to the
// backend-split detail loops and keel::vmath.
#include <keel/core.h>
#include <keel/complex.h>
#include <keel/vmath.h>
#include <numkit/ops/kernels.hpp>

#include <numkit/ops/blas3.hpp>              // ops::gemm (Highway complex GEMM)
#include <numkit/ops/binary_ops.hpp>        // detail::matmulDoubleLoop / *Loop

namespace numkit::ops {

void matmulDouble(const keel::f64 *a, const keel::f64 *b, keel::f64 *c,
                  keel::usize M, keel::usize N, keel::usize K)
{
    detail::matmulDoubleLoop(a, b, c, M, N, K);
}

void matmulComplex(const keel::c64 *a, const keel::c64 *b,
                   keel::c64 *c, keel::usize M, keel::usize N, keel::usize K)
{
    if (M == 0 || N == 0)
        return;
    gemm(MatrixTranspose::NoTrans, MatrixTranspose::NoTrans,
         M, N, K,
         keel::c64(1.0, 0.0), a, M,
         b, K,
         keel::c64(0.0, 0.0), c, M);
}

void plusDouble(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    detail::plusLoop(a, b, out, n);
}
void minusDouble(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    detail::minusLoop(a, b, out, n);
}
void timesDouble(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    detail::timesLoop(a, b, out, n);
}
void rdivideDouble(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    detail::rdivideLoop(a, b, out, n);
}

void sinDouble  (const keel::f64 *x, keel::f64 *out, keel::usize n) { keel::vmath::sin(x, out, n); }
void cosDouble  (const keel::f64 *x, keel::f64 *out, keel::usize n) { keel::vmath::cos(x, out, n); }
void tanDouble  (const keel::f64 *x, keel::f64 *out, keel::usize n) { keel::vmath::tan(x, out, n); }
void atanDouble (const keel::f64 *x, keel::f64 *out, keel::usize n) { keel::vmath::atan(x, out, n); }
void sinhDouble (const keel::f64 *x, keel::f64 *out, keel::usize n) { keel::vmath::sinh(x, out, n); }
void coshDouble (const keel::f64 *x, keel::f64 *out, keel::usize n) { keel::vmath::cosh(x, out, n); }
void tanhDouble (const keel::f64 *x, keel::f64 *out, keel::usize n) { keel::vmath::tanh(x, out, n); }
void expDouble  (const keel::f64 *x, keel::f64 *out, keel::usize n) { keel::vmath::exp(x, out, n); }
void asinhDouble(const keel::f64 *x, keel::f64 *out, keel::usize n) { keel::vmath::asinh(x, out, n); }
void expm1Double(const keel::f64 *x, keel::f64 *out, keel::usize n) { keel::vmath::expm1(x, out, n); }

void sinSingle  (const keel::f32 *x, keel::f32 *out, keel::usize n) { keel::vmath::sin(x, out, n); }
void cosSingle  (const keel::f32 *x, keel::f32 *out, keel::usize n) { keel::vmath::cos(x, out, n); }
void tanSingle  (const keel::f32 *x, keel::f32 *out, keel::usize n) { keel::vmath::tan(x, out, n); }
void atanSingle (const keel::f32 *x, keel::f32 *out, keel::usize n) { keel::vmath::atan(x, out, n); }
void sinhSingle (const keel::f32 *x, keel::f32 *out, keel::usize n) { keel::vmath::sinh(x, out, n); }
void coshSingle (const keel::f32 *x, keel::f32 *out, keel::usize n) { keel::vmath::cosh(x, out, n); }
void tanhSingle (const keel::f32 *x, keel::f32 *out, keel::usize n) { keel::vmath::tanh(x, out, n); }
void expSingle  (const keel::f32 *x, keel::f32 *out, keel::usize n) { keel::vmath::exp(x, out, n); }
void asinhSingle(const keel::f32 *x, keel::f32 *out, keel::usize n) { keel::vmath::asinh(x, out, n); }
void expm1Single(const keel::f32 *x, keel::f32 *out, keel::usize n) { keel::vmath::expm1(x, out, n); }

} // namespace numkit::ops
