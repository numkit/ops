// ops/src/fused/fused_kernels_portable.cpp
//
// Scalar fallbacks for the fused element-wise kernels (non-SIMD builds). One
// file for all kernels — scalar loops are tiny and carry no Highway
// multi-target / inliner-budget cost, so there is no reason to split them.
// Semantics match the SIMD versions bit-for-bit (std::fmin/fmax NaN rules).

#include <keel/core.h>
#include <keel/math.h>
#include <numkit/ops/fused/fused_kernels.hpp>


namespace numkit::ops {

void fusedAffineClamp(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                      keel::f64 lo, keel::f64 hi, keel::f64 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = scale * x[i] + offset;
        out[i] = keel::fmax(lo, keel::fmin(hi, v));
    }
}

void fusedAffineClampMinOuter(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                              keel::f64 lo, keel::f64 hi, keel::f64 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = scale * x[i] + offset;
        out[i] = keel::fmin(hi, keel::fmax(lo, v));
    }
}

void fusedAffineClampShiftDiv(const keel::f64 *x, keel::f64 sub, keel::f64 div,
                              keel::f64 lo, keel::f64 hi, keel::f64 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = (x[i] - sub) / div;
        out[i] = keel::fmax(lo, keel::fmin(hi, v));
    }
}

void fusedAffineClampMinOuterShiftDiv(const keel::f64 *x, keel::f64 sub, keel::f64 div,
                                      keel::f64 lo, keel::f64 hi, keel::f64 *out,
                                      keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = (x[i] - sub) / div;
        out[i] = keel::fmin(hi, keel::fmax(lo, v));
    }
}

// The kernels that carry a small-N inline gate in their Highway TU (fusedAffine,
// fusedAbs*, fusedSq*) forward to the shared scalar bodies in fused_scalar.cpp
// so the gate and this fallback are one definition (can't drift) — see that
// file + bugs/ops/cheap-elementwise-simd-small-n. The rest keep their body
// inline (no gate shares them).
void fusedAffine(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                 keel::f64 *out, keel::usize n) {
    fusedAffineScalar(x, scale, offset, out, n);
}

void fusedAxpby(const keel::f64 *x, keel::f64 a, const keel::f64 *y, keel::f64 b,
                keel::f64 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) out[i] = a * x[i] + b * y[i];
}

void fusedShiftScaleMul(const keel::f64 *x, keel::f64 sub, keel::f64 mul,
                        keel::f64 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) out[i] = (x[i] - sub) * mul;
}

void fusedShiftScaleDiv(const keel::f64 *x, keel::f64 sub, keel::f64 div,
                        keel::f64 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) out[i] = (x[i] - sub) / div;
}

void fusedAbsAffine(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                    keel::f64 *out, keel::usize n) {
    fusedAbsAffineScalar(x, scale, offset, out, n);
}

void fusedAbsDiff(const keel::f64 *x, const keel::f64 *y, keel::f64 *out, keel::usize n) {
    fusedAbsDiffScalar(x, y, out, n);
}

void fusedAbsShiftDiv(const keel::f64 *x, keel::f64 sub, keel::f64 div,
                      keel::f64 *out, keel::usize n) {
    fusedAbsShiftDivScalar(x, sub, div, out, n);
}

void fusedSqAffine(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                   keel::f64 *out, keel::usize n) {
    fusedSqAffineScalar(x, scale, offset, out, n);
}

void fusedSqDiff(const keel::f64 *x, const keel::f64 *y, keel::f64 *out, keel::usize n) {
    fusedSqDiffScalar(x, y, out, n);
}

void fusedSqShiftDiv(const keel::f64 *x, keel::f64 sub, keel::f64 div,
                     keel::f64 *out, keel::usize n) {
    fusedSqShiftDivScalar(x, sub, div, out, n);
}

void fusedSqrtSumSq(const keel::f64 *x, const keel::f64 *y, keel::f64 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) out[i] = keel::sqrt(x[i] * x[i] + y[i] * y[i]);
}

void fusedSoftThreshold(const keel::f64 *x, keel::f64 t, keel::f64 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = x[i];
        const keel::f64 s = keel::is_nan(v) ? v : (v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0));
        out[i] = s * keel::fmax(0.0, keel::abs(v) - t);
    }
}

void fusedAbsSqCx(const keel::c64 *z, keel::f64 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 re = z[i].real();
        const keel::f64 im = z[i].imag();
        if (keel::is_inf(re) || keel::is_inf(im)) {
            out[i] = keel::Limits<keel::f64>::infinity();
        } else {
            out[i] = re * re + im * im;
        }
    }
}

void fusedAbsSqReal(const keel::f64 *x, keel::f64 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) out[i] = x[i] * x[i];
}

void fusedRealDotConjDim1(const keel::c64 *a, const keel::c64 *b, keel::f64 *out,
                          keel::usize R, keel::usize C) {
    for (keel::usize j = 0; j < C; ++j) {
        const keel::c64 *aj = a + j * R;
        const keel::c64 *bj = b + j * R;
        keel::f64 s = 0.0;
        for (keel::usize i = 0; i < R; ++i)
            s += aj[i].real() * bj[i].real() + aj[i].imag() * bj[i].imag();
        out[j] = s;
    }
}

void fusedRealDotConjDim2(const keel::c64 *a, const keel::c64 *b, keel::f64 *out,
                          keel::usize R, keel::usize C) {
    for (keel::usize r = 0; r < R; ++r) out[r] = 0.0;
    for (keel::usize j = 0; j < C; ++j) {
        const keel::c64 *aj = a + j * R;
        const keel::c64 *bj = b + j * R;
        for (keel::usize r = 0; r < R; ++r)
            out[r] += aj[r].real() * bj[r].real() + aj[r].imag() * bj[r].imag();
    }
}

void fusedRealDotDim1(const keel::f64 *a, const keel::f64 *b, keel::f64 *out,
                      keel::usize R, keel::usize C) {
    for (keel::usize j = 0; j < C; ++j) {
        const keel::f64 *aj = a + j * R;
        const keel::f64 *bj = b + j * R;
        keel::f64 s = 0.0;
        for (keel::usize i = 0; i < R; ++i) s += aj[i] * bj[i];
        out[j] = s;
    }
}

namespace {
template <typename T>
inline T saturateCastPortable(keel::f64 v) noexcept {
    if (keel::is_nan(v)) return 0;
    v = keel::round(v);
    constexpr keel::f64 lo = keel::as<keel::f64>(keel::Limits<T>::kMin);
    constexpr keel::f64 hi = keel::as<keel::f64>(keel::Limits<T>::kMax);
    if (v <= lo) return keel::Limits<T>::kMin;
    if (v >= hi) return keel::Limits<T>::kMax;
    return static_cast<T>(v);
}
} // namespace

void fusedMulSumDim1(const keel::f64 *a, const keel::f64 *b, keel::f64 *out,
                     keel::usize R, keel::usize C) {
    fusedRealDotDim1(a, b, out, R, C);
}

void fusedSqMulSumDim1(const keel::f64 *a, const keel::f64 *b, keel::f64 *out,
                       keel::usize R, keel::usize C) {
    for (keel::usize j = 0; j < C; ++j) {
        const keel::f64 *aj = a + j * R;
        const keel::f64 *bj = b + j * R;
        keel::f64 s = 0.0;
        for (keel::usize i = 0; i < R; ++i) s += (aj[i] * aj[i]) * bj[i];
        out[j] = s;
    }
}

void fusedMulSumDim2(const keel::f64 *a, const keel::f64 *b, keel::f64 *out,
                     keel::usize R, keel::usize C) {
    for (keel::usize r = 0; r < R; ++r) out[r] = 0.0;
    for (keel::usize c = 0; c < C; ++c) {
        const keel::f64 *ac = a + c * R;
        const keel::f64 *bc = b + c * R;
        for (keel::usize r = 0; r < R; ++r) out[r] += ac[r] * bc[r];
    }
}

void fusedSqMulSumDim2(const keel::f64 *a, const keel::f64 *b, keel::f64 *out,
                       keel::usize R, keel::usize C) {
    for (keel::usize r = 0; r < R; ++r) out[r] = 0.0;
    for (keel::usize c = 0; c < C; ++c) {
        const keel::f64 *ac = a + c * R;
        const keel::f64 *bc = b + c * R;
        for (keel::usize r = 0; r < R; ++r) out[r] += (ac[r] * ac[r]) * bc[r];
    }
}

void fusedRatioShiftClampScale(const keel::f64 *x, const keel::f64 *y,
                               keel::f64 shift, keel::f64 lo, keel::f64 hi,
                               keel::f64 scale, bool minOuter,
                               keel::f64 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) {
        keel::f64 v = x[i] / y[i];
        if (shift != 0.0) v += shift;
        v = minOuter ? keel::fmin(hi, keel::fmax(lo, v)) : keel::fmax(lo, keel::fmin(hi, v));
        if (scale != 1.0) v *= scale;
        out[i] = v;
    }
}

void fusedRevShiftScaleMul(const keel::f64 *x, keel::f64 c, keel::f64 mul,
                           keel::f64 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) out[i] = (c - x[i]) * mul;
}

void fusedBlend2D(const keel::f64 *x,   keel::usize xr,  keel::usize xc,
                  const keel::f64 *w1,  keel::usize w1r, keel::usize w1c,
                  const keel::f64 *y,   keel::usize yr,  keel::usize yc,
                  const keel::f64 *w2,  keel::usize w2r, keel::usize w2c,
                  const keel::f64 *den, keel::usize dr,  keel::usize dc,
                  keel::f64 sign2, keel::f64 *out, keel::usize outR, keel::usize outC) {
    const bool isSub = (sign2 < 0.0);
    for (keel::usize c = 0; c < outC; ++c) {
        const keel::f64 *xCol   = x   + ((xc  == 1u) ? 0u : c * xr);
        const keel::f64 *w1Col  = w1  + ((w1c == 1u) ? 0u : c * w1r);
        const keel::f64 *yCol   = y   + ((yc  == 1u) ? 0u : c * yr);
        const keel::f64 *w2Col  = w2  + ((w2c == 1u) ? 0u : c * w2r);
        const keel::f64 *denCol = den ? (den + ((dc == 1u) ? 0u : c * dr)) : nullptr;
        keel::f64 *oCol = out + c * outR;
        for (keel::usize i = 0; i < outR; ++i) {
            const keel::f64 sx  = (xr  == outR) ? xCol[i]  : xCol[0];
            const keel::f64 sw1 = (w1r == outR) ? w1Col[i] : w1Col[0];
            const keel::f64 sy  = (yr  == outR) ? yCol[i]  : yCol[0];
            const keel::f64 sw2 = (w2r == outR) ? w2Col[i] : w2Col[0];
            keel::f64 v = isSub ? (sx * sw1 - sy * sw2) : (sx * sw1 + sy * sw2);
            if (denCol) v /= ((dr == outR) ? denCol[i] : denCol[0]);
            oCol[i] = v;
        }
    }
}

void fusedAffineToUInt8(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                        keel::u8 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i)
        out[i] = saturateCastPortable<keel::u8>(x[i] * scale + offset);
}

void fusedRevShiftScaleToUInt8(const keel::f64 *x, keel::f64 c, keel::f64 mul,
                               keel::u8 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i)
        out[i] = saturateCastPortable<keel::u8>((c - x[i]) * mul);
}

void fusedAffineFloorToUInt16(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                              keel::u16 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i)
        out[i] = saturateCastPortable<keel::u16>(
            keel::floor((scale == 1.0) ? (x[i] + offset) : (x[i] * scale + offset)));
}

void fusedClampFloorToUInt16(const keel::f64 *x, keel::f64 lo, keel::f64 hi,
                             bool minOuter, keel::u16 *out, keel::usize n) {
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = minOuter ? keel::fmin(hi, keel::fmax(lo, x[i]))
                                     : keel::fmax(lo, keel::fmin(hi, x[i]));
        out[i] = saturateCastPortable<keel::u16>(keel::floor(v));
    }
}

} // namespace numkit::ops
