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

} // namespace numkit::ops
