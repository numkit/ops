// ops/src/fused/fused_complex_dot_highway.cpp
//
// Highway SIMD kernels for complex squared-magnitude and conjugate inner-product
// reductions:
//   fusedAbsSqCx:           out[i] = |z[i]|^2 = re^2 + im^2
//   fusedAbsSqReal:         out[i] = x[i]^2
//   fusedRealDotConjDim1:   out[j] = sum_{i=0..R-1} real(conj(a[i,j]) * b[i,j])
//   fusedRealDotConjDim2:   out[i] = sum_{j=0..C-1} real(conj(a[i,j]) * b[i,j])
//   fusedRealDotDim1:       out[j] = sum_{i=0..R-1} a[i,j] * b[i,j]

#include <keel/core.h>
#include <keel/math.h>
#include <numkit/ops/fused/fused_kernels.hpp>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "fused/fused_complex_dot_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace numkit::ops {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void FusedAbsSqCxKernel(const keel::c64 *HWY_RESTRICT z, keel::f64 *HWY_RESTRICT out, keel::usize n)
{
    static_assert(sizeof(keel::c64) == 2 * sizeof(keel::f64));
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);
    const auto vInf = hn::Inf(d);
    const keel::f64 *zf = reinterpret_cast<const keel::f64 *>(z);

    keel::usize i = 0;
    const keel::usize step2 = 2 * N;
    for (; i + step2 <= n; i += step2) {
        hn::Vec<decltype(d)> r0, i0, r1, i1;
        hn::LoadInterleaved2(d, zf + 2 * i, r0, i0);
        hn::LoadInterleaved2(d, zf + 2 * (i + N), r1, i1);
        auto s0 = hn::MulAdd(i0, i0, hn::Mul(r0, r0));
        auto s1 = hn::MulAdd(i1, i1, hn::Mul(r1, r1));
        s0 = hn::IfThenElse(hn::Or(hn::IsInf(r0), hn::IsInf(i0)), vInf, s0);
        s1 = hn::IfThenElse(hn::Or(hn::IsInf(r1), hn::IsInf(i1)), vInf, s1);
        hn::StoreU(s0, d, out + i);
        hn::StoreU(s1, d, out + i + N);
    }
    for (; i + N <= n; i += N) {
        hn::Vec<decltype(d)> r0, i0;
        hn::LoadInterleaved2(d, zf + 2 * i, r0, i0);
        auto s0 = hn::MulAdd(i0, i0, hn::Mul(r0, r0));
        s0 = hn::IfThenElse(hn::Or(hn::IsInf(r0), hn::IsInf(i0)), vInf, s0);
        hn::StoreU(s0, d, out + i);
    }
    for (; i < n; ++i) {
        const keel::f64 re = z[i].real();
        const keel::f64 im = z[i].imag();
        if (keel::is_inf(re) || keel::is_inf(im)) {
            out[i] = keel::Limits<keel::f64>::infinity();
        } else {
            out[i] = re * re + im * im;
        }
    }
}

void FusedAbsSqRealKernel(const keel::f64 *HWY_RESTRICT x, keel::f64 *HWY_RESTRICT out, keel::usize n)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize step4 = 4 * N;
    keel::usize i = 0;
    for (; i + step4 <= n; i += step4) {
        const auto v0 = hn::LoadU(d, x + i + 0 * N);
        const auto v1 = hn::LoadU(d, x + i + 1 * N);
        const auto v2 = hn::LoadU(d, x + i + 2 * N);
        const auto v3 = hn::LoadU(d, x + i + 3 * N);
        hn::StoreU(hn::Mul(v0, v0), d, out + i + 0 * N);
        hn::StoreU(hn::Mul(v1, v1), d, out + i + 1 * N);
        hn::StoreU(hn::Mul(v2, v2), d, out + i + 2 * N);
        hn::StoreU(hn::Mul(v3, v3), d, out + i + 3 * N);
    }
    for (; i + N <= n; i += N) {
        const auto v = hn::LoadU(d, x + i);
        hn::StoreU(hn::Mul(v, v), d, out + i);
    }
    for (; i < n; ++i) out[i] = x[i] * x[i];
}

void FusedRealDotConjDim1Kernel(const keel::c64 *a, const keel::c64 *b,
                                keel::f64 *HWY_RESTRICT out, keel::usize R, keel::usize C)
{
    static_assert(sizeof(keel::c64) == 2 * sizeof(keel::f64));
    // real(conj(a) * b) = a.re*b.re + a.im*b.im, so each R-element complex column
    // is a flat 2*R real dot product with zero deinterleaving required.
    const keel::f64 *af = reinterpret_cast<const keel::f64 *>(a);
    const keel::f64 *bf = reinterpret_cast<const keel::f64 *>(b);
    const keel::usize len = 2 * R;

#if HWY_TARGET != HWY_SCALAR
    const hn::FixedTag<keel::f64, 2> d2;
    if (R == 3) {
        keel::usize j = 0;
        for (; j + 4 <= C; j += 4) {
            const keel::f64 *a0 = af + (j + 0) * 6;
            const keel::f64 *b0 = bf + (j + 0) * 6;
            auto s0 = hn::Mul(hn::LoadU(d2, a0 + 0), hn::LoadU(d2, b0 + 0));
            s0 = hn::MulAdd(hn::LoadU(d2, a0 + 2), hn::LoadU(d2, b0 + 2), s0);
            s0 = hn::MulAdd(hn::LoadU(d2, a0 + 4), hn::LoadU(d2, b0 + 4), s0);

            const keel::f64 *a1 = af + (j + 1) * 6;
            const keel::f64 *b1 = bf + (j + 1) * 6;
            auto s1 = hn::Mul(hn::LoadU(d2, a1 + 0), hn::LoadU(d2, b1 + 0));
            s1 = hn::MulAdd(hn::LoadU(d2, a1 + 2), hn::LoadU(d2, b1 + 2), s1);
            s1 = hn::MulAdd(hn::LoadU(d2, a1 + 4), hn::LoadU(d2, b1 + 4), s1);

            const keel::f64 *a2 = af + (j + 2) * 6;
            const keel::f64 *b2 = bf + (j + 2) * 6;
            auto s2 = hn::Mul(hn::LoadU(d2, a2 + 0), hn::LoadU(d2, b2 + 0));
            s2 = hn::MulAdd(hn::LoadU(d2, a2 + 2), hn::LoadU(d2, b2 + 2), s2);
            s2 = hn::MulAdd(hn::LoadU(d2, a2 + 4), hn::LoadU(d2, b2 + 4), s2);

            const keel::f64 *a3 = af + (j + 3) * 6;
            const keel::f64 *b3 = bf + (j + 3) * 6;
            auto s3 = hn::Mul(hn::LoadU(d2, a3 + 0), hn::LoadU(d2, b3 + 0));
            s3 = hn::MulAdd(hn::LoadU(d2, a3 + 2), hn::LoadU(d2, b3 + 2), s3);
            s3 = hn::MulAdd(hn::LoadU(d2, a3 + 4), hn::LoadU(d2, b3 + 4), s3);

            const auto o01 = hn::Add(hn::InterleaveLower(d2, s0, s1), hn::InterleaveUpper(d2, s0, s1));
            const auto o23 = hn::Add(hn::InterleaveLower(d2, s2, s3), hn::InterleaveUpper(d2, s2, s3));
            hn::StoreU(o01, d2, out + j + 0);
            hn::StoreU(o23, d2, out + j + 2);
        }
        for (; j < C; ++j) {
            const keel::f64 *aj = af + j * 6;
            const keel::f64 *bj = bf + j * 6;
            out[j] = (aj[0] * bj[0] + aj[1] * bj[1]) +
                     (aj[2] * bj[2] + aj[3] * bj[3]) +
                     (aj[4] * bj[4] + aj[5] * bj[5]);
        }
        return;
    }
    if (R == 2) {
        keel::usize j = 0;
        for (; j + 2 <= C; j += 2) {
            const keel::f64 *a0 = af + (j + 0) * 4;
            const keel::f64 *b0 = bf + (j + 0) * 4;
            auto s0 = hn::MulAdd(hn::LoadU(d2, a0 + 2), hn::LoadU(d2, b0 + 2),
                                 hn::Mul(hn::LoadU(d2, a0 + 0), hn::LoadU(d2, b0 + 0)));
            const keel::f64 *a1 = af + (j + 1) * 4;
            const keel::f64 *b1 = bf + (j + 1) * 4;
            auto s1 = hn::MulAdd(hn::LoadU(d2, a1 + 2), hn::LoadU(d2, b1 + 2),
                                 hn::Mul(hn::LoadU(d2, a1 + 0), hn::LoadU(d2, b1 + 0)));
            const auto o01 = hn::Add(hn::InterleaveLower(d2, s0, s1), hn::InterleaveUpper(d2, s0, s1));
            hn::StoreU(o01, d2, out + j);
        }
        for (; j < C; ++j) {
            const keel::f64 *aj = af + j * 4;
            const keel::f64 *bj = bf + j * 4;
            out[j] = (aj[0] * bj[0] + aj[1] * bj[1]) + (aj[2] * bj[2] + aj[3] * bj[3]);
        }
        return;
    }
    if (R == 4) {
        keel::usize j = 0;
        for (; j + 2 <= C; j += 2) {
            const keel::f64 *a0 = af + (j + 0) * 8;
            const keel::f64 *b0 = bf + (j + 0) * 8;
            auto s0 = hn::Mul(hn::LoadU(d2, a0 + 0), hn::LoadU(d2, b0 + 0));
            s0 = hn::MulAdd(hn::LoadU(d2, a0 + 2), hn::LoadU(d2, b0 + 2), s0);
            s0 = hn::MulAdd(hn::LoadU(d2, a0 + 4), hn::LoadU(d2, b0 + 4), s0);
            s0 = hn::MulAdd(hn::LoadU(d2, a0 + 6), hn::LoadU(d2, b0 + 6), s0);
            const keel::f64 *a1 = af + (j + 1) * 8;
            const keel::f64 *b1 = bf + (j + 1) * 8;
            auto s1 = hn::Mul(hn::LoadU(d2, a1 + 0), hn::LoadU(d2, b1 + 0));
            s1 = hn::MulAdd(hn::LoadU(d2, a1 + 2), hn::LoadU(d2, b1 + 2), s1);
            s1 = hn::MulAdd(hn::LoadU(d2, a1 + 4), hn::LoadU(d2, b1 + 4), s1);
            s1 = hn::MulAdd(hn::LoadU(d2, a1 + 6), hn::LoadU(d2, b1 + 6), s1);
            const auto o01 = hn::Add(hn::InterleaveLower(d2, s0, s1), hn::InterleaveUpper(d2, s0, s1));
            hn::StoreU(o01, d2, out + j);
        }
        for (; j < C; ++j) {
            const keel::f64 *aj = af + j * 8;
            const keel::f64 *bj = bf + j * 8;
            keel::f64 s = 0.0;
            for (keel::usize k = 0; k < 8; ++k) s += aj[k] * bj[k];
            out[j] = s;
        }
        return;
    }
    if (R == 1) {
        keel::usize j = 0;
        for (; j + 2 <= C; j += 2) {
            const auto s0 = hn::Mul(hn::LoadU(d2, af + (j + 0) * 2), hn::LoadU(d2, bf + (j + 0) * 2));
            const auto s1 = hn::Mul(hn::LoadU(d2, af + (j + 1) * 2), hn::LoadU(d2, bf + (j + 1) * 2));
            const auto o01 = hn::Add(hn::InterleaveLower(d2, s0, s1), hn::InterleaveUpper(d2, s0, s1));
            hn::StoreU(o01, d2, out + j);
        }
        for (; j < C; ++j) {
            out[j] = af[j * 2] * bf[j * 2] + af[j * 2 + 1] * bf[j * 2 + 1];
        }
        return;
    }
#endif

    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize step4 = 4 * N;
    for (keel::usize j = 0; j < C; ++j) {
        const keel::f64 *aj = af + j * len;
        const keel::f64 *bj = bf + j * len;
        auto acc0 = hn::Zero(d);
        auto acc1 = hn::Zero(d);
        auto acc2 = hn::Zero(d);
        auto acc3 = hn::Zero(d);
        keel::usize i = 0;
        for (; i + step4 <= len; i += step4) {
            acc0 = hn::MulAdd(hn::LoadU(d, aj + i + 0 * N), hn::LoadU(d, bj + i + 0 * N), acc0);
            acc1 = hn::MulAdd(hn::LoadU(d, aj + i + 1 * N), hn::LoadU(d, bj + i + 1 * N), acc1);
            acc2 = hn::MulAdd(hn::LoadU(d, aj + i + 2 * N), hn::LoadU(d, bj + i + 2 * N), acc2);
            acc3 = hn::MulAdd(hn::LoadU(d, aj + i + 3 * N), hn::LoadU(d, bj + i + 3 * N), acc3);
        }
        auto acc = hn::Add(hn::Add(acc0, acc1), hn::Add(acc2, acc3));
        for (; i + N <= len; i += N) {
            acc = hn::MulAdd(hn::LoadU(d, aj + i), hn::LoadU(d, bj + i), acc);
        }
        keel::f64 s = hn::ReduceSum(d, acc);
        for (; i < len; ++i) s += aj[i] * bj[i];
        out[j] = s;
    }
}

void FusedRealDotConjDim2Kernel(const keel::c64 *a, const keel::c64 *b,
                                keel::f64 *HWY_RESTRICT out, keel::usize R, keel::usize C)
{
    static_assert(sizeof(keel::c64) == 2 * sizeof(keel::f64));
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);
    const keel::f64 *af = reinterpret_cast<const keel::f64 *>(a);
    const keel::f64 *bf = reinterpret_cast<const keel::f64 *>(b);

    for (keel::usize r = 0; r < R; ++r) out[r] = 0.0;
    for (keel::usize c = 0; c < C; ++c) {
        const keel::f64 *ac = af + 2 * c * R;
        const keel::f64 *bc = bf + 2 * c * R;
        keel::usize r = 0;
        for (; r + N <= R; r += N) {
            hn::Vec<decltype(d)> ar, ai, br, bi;
            hn::LoadInterleaved2(d, ac + 2 * r, ar, ai);
            hn::LoadInterleaved2(d, bc + 2 * r, br, bi);
            auto v = hn::LoadU(d, out + r);
            v = hn::MulAdd(ai, bi, hn::MulAdd(ar, br, v));
            hn::StoreU(v, d, out + r);
        }
        for (; r < R; ++r) {
            const keel::usize idx = r + c * R;
            out[r] += a[idx].real() * b[idx].real() + a[idx].imag() * b[idx].imag();
        }
    }
}

void FusedRealDotDim1Kernel(const keel::f64 *a, const keel::f64 *b,
                            keel::f64 *HWY_RESTRICT out, keel::usize R, keel::usize C)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);
    if (R == 2) {
        for (keel::usize j = 0; j < C; ++j) {
            const keel::f64 *aj = a + j * 2;
            const keel::f64 *bj = b + j * 2;
            out[j] = aj[0] * bj[0] + aj[1] * bj[1];
        }
        return;
    }
    if (R == 3) {
        for (keel::usize j = 0; j < C; ++j) {
            const keel::f64 *aj = a + j * 3;
            const keel::f64 *bj = b + j * 3;
            out[j] = (aj[0] * bj[0] + aj[1] * bj[1]) + aj[2] * bj[2];
        }
        return;
    }
    for (keel::usize j = 0; j < C; ++j) {
        const keel::f64 *aj = a + j * R;
        const keel::f64 *bj = b + j * R;
        auto acc = hn::Zero(d);
        keel::usize i = 0;
        for (; i + N <= R; i += N) {
            acc = hn::MulAdd(hn::LoadU(d, aj + i), hn::LoadU(d, bj + i), acc);
        }
        keel::f64 s = hn::ReduceSum(d, acc);
        for (; i < R; ++i) s += aj[i] * bj[i];
        out[j] = s;
    }
}

} // namespace HWY_NAMESPACE
} // namespace numkit::ops
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace numkit::ops {

HWY_EXPORT(FusedAbsSqCxKernel);
HWY_EXPORT(FusedAbsSqRealKernel);
HWY_EXPORT(FusedRealDotConjDim1Kernel);
HWY_EXPORT(FusedRealDotConjDim2Kernel);
HWY_EXPORT(FusedRealDotDim1Kernel);

void fusedAbsSqCx(const keel::c64 *z, keel::f64 *out, keel::usize n)
{
    HWY_DYNAMIC_DISPATCH(FusedAbsSqCxKernel)(z, out, n);
}

void fusedAbsSqReal(const keel::f64 *x, keel::f64 *out, keel::usize n)
{
    HWY_DYNAMIC_DISPATCH(FusedAbsSqRealKernel)(x, out, n);
}

void fusedRealDotConjDim1(const keel::c64 *a, const keel::c64 *b, keel::f64 *out,
                          keel::usize R, keel::usize C)
{
    HWY_DYNAMIC_DISPATCH(FusedRealDotConjDim1Kernel)(a, b, out, R, C);
}

void fusedRealDotConjDim2(const keel::c64 *a, const keel::c64 *b, keel::f64 *out,
                          keel::usize R, keel::usize C)
{
    HWY_DYNAMIC_DISPATCH(FusedRealDotConjDim2Kernel)(a, b, out, R, C);
}

void fusedRealDotDim1(const keel::f64 *a, const keel::f64 *b, keel::f64 *out,
                      keel::usize R, keel::usize C)
{
    HWY_DYNAMIC_DISPATCH(FusedRealDotDim1Kernel)(a, b, out, R, C);
}

} // namespace numkit::ops
#endif // HWY_ONCE
