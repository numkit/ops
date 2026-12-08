// ops/src/fused/fused_stage3_highway.cpp
//
// Highway dynamic-dispatch + multi-threaded kernels for Stage 3 general-purpose
// 2D reductions, broadcast linear blends, ratio-clamp-scale, and narrowing casts.
// Every arithmetic chain uses plain Mul/Add/Sub/Div (no FMA) and exact reference engine
// min/max/round semantics so results are bit-for-bit identical to unfused execution.

#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <numkit/ops/fused/fused_kernels.hpp>
#include <numkit/ops/parallel_for.hpp>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "fused/fused_stage3_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace numkit::ops {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <class V>
HWY_INLINE V FMinVec(V a, V b)
{
    return hn::IfThenElse(hn::IsNaN(a), b, hn::IfThenElse(hn::IsNaN(b), a, hn::Min(a, b)));
}

template <class V>
HWY_INLINE V FMaxVec(V a, V b)
{
    return hn::IfThenElse(hn::IsNaN(a), b, hn::IfThenElse(hn::IsNaN(b), a, hn::Max(a, b)));
}

template <typename T>
inline T saturateCastScalar(keel::f64 v) noexcept
{
    if (keel::is_nan(v)) return 0;
    v = keel::round(v);
    constexpr keel::f64 lo = keel::as<keel::f64>(keel::Limits<T>::kMin);
    constexpr keel::f64 hi = keel::as<keel::f64>(keel::Limits<T>::kMax);
    if (v <= lo) return keel::Limits<T>::kMin;
    if (v >= hi) return keel::Limits<T>::kMax;
    return static_cast<T>(v);
}

#if HWY_TARGET != HWY_SCALAR
template <class D, class V>
HWY_INLINE V roundHalfAwayNonneg(D d, V v)
{
    const auto half = hn::Set(d, 0.5);
    const auto one  = hn::Set(d, 1.0);
    const auto t    = hn::Floor(v);
    return hn::IfThenElse(hn::Ge(hn::Sub(v, t), half), hn::Add(t, one), t);
}
#endif

// ---- 1. sum(A .* B, dim) & sum((A.^2) .* B, dim) ---------------------------

keel::f64 MulSumColImpl(const keel::f64 *a, const keel::f64 *b, keel::usize R, bool squareA)
{
    if (R < 64u) {
        keel::f64 acc = 0.0;
        if (squareA) {
            for (keel::usize i = 0; i < R; ++i) acc += (a[i] * a[i]) * b[i];
        } else {
            for (keel::usize i = 0; i < R; ++i) acc += a[i] * b[i];
        }
        return acc;
    }

    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);
    auto a0 = hn::Zero(d), a1 = hn::Zero(d), a2 = hn::Zero(d), a3 = hn::Zero(d);
    keel::usize i = 0;
    if (squareA) {
        for (; i + 4 * N <= R; i += 4 * N) {
            const auto x0 = hn::LoadU(d, a + i + 0 * N);
            const auto x1 = hn::LoadU(d, a + i + 1 * N);
            const auto x2 = hn::LoadU(d, a + i + 2 * N);
            const auto x3 = hn::LoadU(d, a + i + 3 * N);
            a0 = hn::Add(a0, hn::Mul(hn::Mul(x0, x0), hn::LoadU(d, b + i + 0 * N)));
            a1 = hn::Add(a1, hn::Mul(hn::Mul(x1, x1), hn::LoadU(d, b + i + 1 * N)));
            a2 = hn::Add(a2, hn::Mul(hn::Mul(x2, x2), hn::LoadU(d, b + i + 2 * N)));
            a3 = hn::Add(a3, hn::Mul(hn::Mul(x3, x3), hn::LoadU(d, b + i + 3 * N)));
        }
        for (; i + N <= R; i += N) {
            const auto xv = hn::LoadU(d, a + i);
            a0 = hn::Add(a0, hn::Mul(hn::Mul(xv, xv), hn::LoadU(d, b + i)));
        }
        keel::f64 s = hn::ReduceSum(d, hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
        for (; i < R; ++i) s += (a[i] * a[i]) * b[i];
        return s;
    }

    for (; i + 4 * N <= R; i += 4 * N) {
        a0 = hn::Add(a0, hn::Mul(hn::LoadU(d, a + i + 0 * N), hn::LoadU(d, b + i + 0 * N)));
        a1 = hn::Add(a1, hn::Mul(hn::LoadU(d, a + i + 1 * N), hn::LoadU(d, b + i + 1 * N)));
        a2 = hn::Add(a2, hn::Mul(hn::LoadU(d, a + i + 2 * N), hn::LoadU(d, b + i + 2 * N)));
        a3 = hn::Add(a3, hn::Mul(hn::LoadU(d, a + i + 3 * N), hn::LoadU(d, b + i + 3 * N)));
    }
    for (; i + N <= R; i += N)
        a0 = hn::Add(a0, hn::Mul(hn::LoadU(d, a + i), hn::LoadU(d, b + i)));
    keel::f64 s = hn::ReduceSum(d, hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
    for (; i < R; ++i) s += a[i] * b[i];
    return s;
}

void MulAddIntoRowStripImpl(keel::f64 *HWY_RESTRICT dst,
                            const keel::f64 *a, const keel::f64 *b,
                            keel::usize R, keel::usize C,
                            keel::usize r0, keel::usize len, bool squareA)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);

    for (keel::usize k = 0; k < len; ++k)
        dst[k] = 0.0;

    for (keel::usize c = 0; c < C; ++c) {
        const keel::f64 *ac = a + c * R + r0;
        const keel::f64 *bc = b + c * R + r0;
        keel::usize i = 0;
        if (squareA) {
            for (; i + 4 * N <= len; i += 4 * N) {
                const auto x0 = hn::LoadU(d, ac + i + 0 * N);
                const auto x1 = hn::LoadU(d, ac + i + 1 * N);
                const auto x2 = hn::LoadU(d, ac + i + 2 * N);
                const auto x3 = hn::LoadU(d, ac + i + 3 * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 0 * N), hn::Mul(hn::Mul(x0, x0), hn::LoadU(d, bc + i + 0 * N))), d, dst + i + 0 * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 1 * N), hn::Mul(hn::Mul(x1, x1), hn::LoadU(d, bc + i + 1 * N))), d, dst + i + 1 * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 2 * N), hn::Mul(hn::Mul(x2, x2), hn::LoadU(d, bc + i + 2 * N))), d, dst + i + 2 * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 3 * N), hn::Mul(hn::Mul(x3, x3), hn::LoadU(d, bc + i + 3 * N))), d, dst + i + 3 * N);
            }
            for (; i + N <= len; i += N) {
                const auto xv = hn::LoadU(d, ac + i);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i), hn::Mul(hn::Mul(xv, xv), hn::LoadU(d, bc + i))), d, dst + i);
            }
            for (; i < len; ++i)
                dst[i] += (ac[i] * ac[i]) * bc[i];
        } else {
            for (; i + 4 * N <= len; i += 4 * N) {
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 0 * N), hn::Mul(hn::LoadU(d, ac + i + 0 * N), hn::LoadU(d, bc + i + 0 * N))), d, dst + i + 0 * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 1 * N), hn::Mul(hn::LoadU(d, ac + i + 1 * N), hn::LoadU(d, bc + i + 1 * N))), d, dst + i + 1 * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 2 * N), hn::Mul(hn::LoadU(d, ac + i + 2 * N), hn::LoadU(d, bc + i + 2 * N))), d, dst + i + 2 * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 3 * N), hn::Mul(hn::LoadU(d, ac + i + 3 * N), hn::LoadU(d, bc + i + 3 * N))), d, dst + i + 3 * N);
            }
            for (; i + N <= len; i += N)
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i), hn::Mul(hn::LoadU(d, ac + i), hn::LoadU(d, bc + i))), d, dst + i);
            for (; i < len; ++i)
                dst[i] += ac[i] * bc[i];
        }
    }
}

// ---- 2. Ratio-shift-clamp-scale & reversed shift-scale ----------------------

void RatioShiftClampScaleImpl(const keel::f64 *x, const keel::f64 *y,
                              keel::f64 shift, keel::f64 lo, keel::f64 hi,
                              keel::f64 scale, bool minOuter,
                              keel::f64 *out, keel::usize n)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize L = hn::Lanes(d);
    const auto vsh = hn::Set(d, shift);
    const auto vlo = hn::Set(d, lo);
    const auto vhi = hn::Set(d, hi);
    const auto vsc = hn::Set(d, scale);
    const bool hasShift = (shift != 0.0);
    const bool hasScale = (scale != 1.0);

    keel::usize i = 0;
    for (; i + L <= n; i += L) {
        auto v = hn::Div(hn::LoadU(d, x + i), hn::LoadU(d, y + i));
        if (hasShift) v = hn::Add(v, vsh);
        v = minOuter ? FMinVec(vhi, FMaxVec(vlo, v)) : FMaxVec(vlo, FMinVec(vhi, v));
        if (hasScale) v = hn::Mul(v, vsc);
        hn::StoreU(v, d, out + i);
    }
    for (; i < n; ++i) {
        keel::f64 v = x[i] / y[i];
        if (hasShift) v += shift;
        v = minOuter ? keel::fmin(hi, keel::fmax(lo, v)) : keel::fmax(lo, keel::fmin(hi, v));
        if (hasScale) v *= scale;
        out[i] = v;
    }
}

void RevShiftScaleMulImpl(const keel::f64 *x, keel::f64 c, keel::f64 mul,
                          keel::f64 *out, keel::usize n)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize L = hn::Lanes(d);
    const auto vc = hn::Set(d, c);
    const auto vm = hn::Set(d, mul);
    keel::usize i = 0;
    for (; i + L <= n; i += L) {
        hn::StoreU(hn::Mul(hn::Sub(vc, hn::LoadU(d, x + i)), vm), d, out + i);
    }
    for (; i < n; ++i)
        out[i] = (c - x[i]) * mul;
}

// ---- 3. 2D Broadcast Linear Blend: (x .* w1 +- y .* w2) [./ den] ------------

void Blend2DColsImpl(const keel::f64 *x,   keel::usize xr,  keel::usize xc,
                     const keel::f64 *w1,  keel::usize w1r, keel::usize w1c,
                     const keel::f64 *y,   keel::usize yr,  keel::usize yc,
                     const keel::f64 *w2,  keel::usize w2r, keel::usize w2c,
                     const keel::f64 *den, keel::usize dr,  keel::usize dc,
                     keel::f64 sign2, keel::f64 *out,
                     keel::usize outR, keel::usize c0, keel::usize c1)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize L = hn::Lanes(d);
    const bool isSub = (sign2 < 0.0);
    const bool hasDen = (den != nullptr);

    const bool xRowVec   = (xr == outR);
    const bool w1RowVec  = (w1r == outR);
    const bool yRowVec   = (yr == outR);
    const bool w2RowVec  = (w2r == outR);
    const bool denRowVec = hasDen && (dr == outR);

    for (keel::usize c = c0; c < c1; ++c) {
        const keel::f64 *xCol   = x   + ((xc  == 1u) ? 0u : c * xr);
        const keel::f64 *w1Col  = w1  + ((w1c == 1u) ? 0u : c * w1r);
        const keel::f64 *yCol   = y   + ((yc  == 1u) ? 0u : c * yr);
        const keel::f64 *w2Col  = w2  + ((w2c == 1u) ? 0u : c * w2r);
        const keel::f64 *denCol = hasDen ? (den + ((dc == 1u) ? 0u : c * dr)) : nullptr;
        keel::f64 *oCol = out + c * outR;

        const auto vxConst   = xRowVec   ? hn::Zero(d) : hn::Set(d, xCol[0]);
        const auto vw1Const  = w1RowVec  ? hn::Zero(d) : hn::Set(d, w1Col[0]);
        const auto vyConst   = yRowVec   ? hn::Zero(d) : hn::Set(d, yCol[0]);
        const auto vw2Const  = w2RowVec  ? hn::Zero(d) : hn::Set(d, w2Col[0]);
        const auto vdenConst = (!hasDen || denRowVec) ? hn::Zero(d) : hn::Set(d, denCol[0]);

        keel::usize i = 0;
        for (; i + L <= outR; i += L) {
            const auto vx  = xRowVec  ? hn::LoadU(d, xCol + i)  : vxConst;
            const auto vw1 = w1RowVec ? hn::LoadU(d, w1Col + i) : vw1Const;
            const auto vy  = yRowVec  ? hn::LoadU(d, yCol + i)  : vyConst;
            const auto vw2 = w2RowVec ? hn::LoadU(d, w2Col + i) : vw2Const;

            const auto p1 = hn::Mul(vx, vw1);
            const auto p2 = hn::Mul(vy, vw2);
            auto v = isSub ? hn::Sub(p1, p2) : hn::Add(p1, p2);
            if (hasDen) {
                const auto vd = denRowVec ? hn::LoadU(d, denCol + i) : vdenConst;
                v = hn::Div(v, vd);
            }
            hn::StoreU(v, d, oCol + i);
        }
        for (; i < outR; ++i) {
            const keel::f64 sx  = xRowVec  ? xCol[i]  : xCol[0];
            const keel::f64 sw1 = w1RowVec ? w1Col[i] : w1Col[0];
            const keel::f64 sy  = yRowVec  ? yCol[i]  : yCol[0];
            const keel::f64 sw2 = w2RowVec ? w2Col[i] : w2Col[0];
            keel::f64 v = isSub ? (sx * sw1 - sy * sw2) : (sx * sw1 + sy * sw2);
            if (hasDen) {
                const keel::f64 sd = denRowVec ? denCol[i] : denCol[0];
                v /= sd;
            }
            oCol[i] = v;
        }
    }
}

// ---- 4. Narrowing Cast Fusions (uint8 / uint16) -----------------------------

void AffineToUInt8Impl(const keel::f64 *HWY_RESTRICT x, keel::f64 p0, keel::f64 p1,
                       bool revSubMul, keel::u8 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d;
    const hn::Rebind<keel::u32, decltype(d)> du32;
    const hn::Rebind<keel::u8,  decltype(d)> du8;
    const auto vp0  = hn::Set(d, p0);
    const auto vp1  = hn::Set(d, p1);
    const auto zero = hn::Zero(d);
    const auto hi   = hn::Set(d, 255.0);
    const keel::usize L = hn::Lanes(d);
    for (; i + L <= n; i += L) {
        const auto xv = hn::LoadU(d, x + i);
        auto v = revSubMul ? hn::Mul(hn::Sub(vp0, xv), vp1)
                           : hn::Add(hn::Mul(xv, vp0), vp1);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, zero), hi);
        v = roundHalfAwayNonneg(d, v);
        hn::StoreU(hn::DemoteTo(du8, hn::DemoteTo(du32, v)), du8, out + i);
    }
#endif
    for (; i < n; ++i) {
        const keel::f64 v = revSubMul ? ((p0 - x[i]) * p1) : (x[i] * p0 + p1);
        out[i] = saturateCastScalar<keel::u8>(v);
    }
}

void AffineFloorToUInt16Impl(const keel::f64 *HWY_RESTRICT x, keel::f64 scale, keel::f64 offset,
                             keel::u16 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d;
    const hn::Rebind<keel::u32, decltype(d)> du32;
    const hn::Rebind<keel::u16, decltype(d)> du16;
    const auto vsc  = hn::Set(d, scale);
    const auto voff = hn::Set(d, offset);
    const auto zero = hn::Zero(d);
    const auto hi   = hn::Set(d, 65535.0);
    const keel::usize L = hn::Lanes(d);
    const bool unitScale = (scale == 1.0);
    for (; i + L <= n; i += L) {
        const auto xv = hn::LoadU(d, x + i);
        auto v = unitScale ? hn::Add(xv, voff) : hn::Add(hn::Mul(xv, vsc), voff);
        v = hn::Floor(v);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, zero), hi);
        hn::StoreU(hn::DemoteTo(du16, hn::DemoteTo(du32, v)), du16, out + i);
    }
#endif
    for (; i < n; ++i) {
        const keel::f64 v = keel::floor((scale == 1.0) ? (x[i] + offset) : (x[i] * scale + offset));
        out[i] = saturateCastScalar<keel::u16>(v);
    }
}

void ClampFloorToUInt16Impl(const keel::f64 *HWY_RESTRICT x, keel::f64 lo, keel::f64 hi,
                            bool minOuter, keel::u16 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d;
    const hn::Rebind<keel::u32, decltype(d)> du32;
    const hn::Rebind<keel::u16, decltype(d)> du16;
    const auto vlo  = hn::Set(d, lo);
    const auto vhi  = hn::Set(d, hi);
    const auto zero = hn::Zero(d);
    const auto umax = hn::Set(d, 65535.0);
    const keel::usize L = hn::Lanes(d);
    for (; i + L <= n; i += L) {
        auto v = hn::LoadU(d, x + i);
        v = minOuter ? FMinVec(vhi, FMaxVec(vlo, v)) : FMaxVec(vlo, FMinVec(vhi, v));
        v = hn::Floor(v);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, zero), umax);
        hn::StoreU(hn::DemoteTo(du16, hn::DemoteTo(du32, v)), du16, out + i);
    }
#endif
    for (; i < n; ++i) {
        keel::f64 v = minOuter ? keel::fmin(hi, keel::fmax(lo, x[i]))
                               : keel::fmax(lo, keel::fmin(hi, x[i]));
        v = keel::floor(v);
        out[i] = saturateCastScalar<keel::u16>(v);
    }
}

} // namespace HWY_NAMESPACE
} // namespace numkit::ops
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace numkit::ops {

HWY_EXPORT(MulSumColImpl);
HWY_EXPORT(MulAddIntoRowStripImpl);
HWY_EXPORT(RatioShiftClampScaleImpl);
HWY_EXPORT(RevShiftScaleMulImpl);
HWY_EXPORT(Blend2DColsImpl);
HWY_EXPORT(AffineToUInt8Impl);
HWY_EXPORT(AffineFloorToUInt16Impl);
HWY_EXPORT(ClampFloorToUInt16Impl);

void fusedMulSumDim1(const keel::f64 *a, const keel::f64 *b, keel::f64 *out,
                     keel::usize R, keel::usize C)
{
    if (C == 0) return;
    if (R == 0) {
        for (keel::usize c = 0; c < C; ++c) out[c] = 0.0;
        return;
    }
    const keel::usize thresh = (R * C >= 65536u && C >= 2u) ? 2u : (C + 1u);
    numkit::detail::parallel_for(C, thresh,
        [=](keel::usize c0, keel::usize c1) {
            for (keel::usize c = c0; c < c1; ++c)
                out[c] = HWY_DYNAMIC_DISPATCH(MulSumColImpl)(a + c * R, b + c * R, R, /*squareA=*/false);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedSqMulSumDim1(const keel::f64 *a, const keel::f64 *b, keel::f64 *out,
                       keel::usize R, keel::usize C)
{
    if (C == 0) return;
    if (R == 0) {
        for (keel::usize c = 0; c < C; ++c) out[c] = 0.0;
        return;
    }
    const keel::usize thresh = (R * C >= 65536u && C >= 2u) ? 2u : (C + 1u);
    numkit::detail::parallel_for(C, thresh,
        [=](keel::usize c0, keel::usize c1) {
            for (keel::usize c = c0; c < c1; ++c)
                out[c] = HWY_DYNAMIC_DISPATCH(MulSumColImpl)(a + c * R, b + c * R, R, /*squareA=*/true);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedMulSumDim2(const keel::f64 *a, const keel::f64 *b, keel::f64 *out,
                     keel::usize R, keel::usize C)
{
    if (R == 0) return;
    if (C == 0) {
        for (keel::usize r = 0; r < R; ++r) out[r] = 0.0;
        return;
    }
    constexpr keel::usize kRowStrip = 128u;
    const keel::usize nStrips = (R + kRowStrip - 1u) / kRowStrip;
    const keel::usize thresh = (R * C >= 65536u && nStrips >= 2u) ? 2u : (nStrips + 1u);
    numkit::detail::parallel_for(nStrips, thresh,
        [=](keel::usize s0, keel::usize s1) {
            const keel::usize r0 = s0 * kRowStrip;
            const keel::usize r1 = keel::min(R, s1 * kRowStrip);
            HWY_DYNAMIC_DISPATCH(MulAddIntoRowStripImpl)(out + r0, a, b, R, C, r0, r1 - r0, /*squareA=*/false);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedSqMulSumDim2(const keel::f64 *a, const keel::f64 *b, keel::f64 *out,
                       keel::usize R, keel::usize C)
{
    if (R == 0) return;
    if (C == 0) {
        for (keel::usize r = 0; r < R; ++r) out[r] = 0.0;
        return;
    }
    constexpr keel::usize kRowStrip = 128u;
    const keel::usize nStrips = (R + kRowStrip - 1u) / kRowStrip;
    const keel::usize thresh = (R * C >= 65536u && nStrips >= 2u) ? 2u : (nStrips + 1u);
    numkit::detail::parallel_for(nStrips, thresh,
        [=](keel::usize s0, keel::usize s1) {
            const keel::usize r0 = s0 * kRowStrip;
            const keel::usize r1 = keel::min(R, s1 * kRowStrip);
            HWY_DYNAMIC_DISPATCH(MulAddIntoRowStripImpl)(out + r0, a, b, R, C, r0, r1 - r0, /*squareA=*/true);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedRatioShiftClampScale(const keel::f64 *x, const keel::f64 *y,
                               keel::f64 shift, keel::f64 lo, keel::f64 hi,
                               keel::f64 scale, bool minOuter,
                               keel::f64 *out, keel::usize n)
{
    if (n == 0) return;
    numkit::detail::parallel_for(n, 65536u,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(RatioShiftClampScaleImpl)(
                x + s, y + s, shift, lo, hi, scale, minOuter, out + s, e - s);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedRevShiftScaleMul(const keel::f64 *x, keel::f64 c, keel::f64 mul,
                           keel::f64 *out, keel::usize n)
{
    if (n == 0) return;
    numkit::detail::parallel_for(n, 65536u,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(RevShiftScaleMulImpl)(x + s, c, mul, out + s, e - s);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedBlend2D(const keel::f64 *x,   keel::usize xr,  keel::usize xc,
                  const keel::f64 *w1,  keel::usize w1r, keel::usize w1c,
                  const keel::f64 *y,   keel::usize yr,  keel::usize yc,
                  const keel::f64 *w2,  keel::usize w2r, keel::usize w2c,
                  const keel::f64 *den, keel::usize dr,  keel::usize dc,
                  keel::f64 sign2, keel::f64 *out, keel::usize outR, keel::usize outC)
{
    if (outR == 0 || outC == 0) return;
    const keel::usize thresh = (outR * outC >= 65536u && outC >= 2u) ? 2u : (outC + 1u);
    numkit::detail::parallel_for(outC, thresh,
        [=](keel::usize c0, keel::usize c1) {
            HWY_DYNAMIC_DISPATCH(Blend2DColsImpl)(
                x, xr, xc, w1, w1r, w1c, y, yr, yc, w2, w2r, w2c,
                den, dr, dc, sign2, out, outR, c0, c1);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedAffineToUInt8(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                        keel::u8 *out, keel::usize n)
{
    if (n == 0) return;
    numkit::detail::parallel_for(n, 32768u,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(AffineToUInt8Impl)(x + s, scale, offset, /*revSubMul=*/false, out + s, e - s);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedRevShiftScaleToUInt8(const keel::f64 *x, keel::f64 c, keel::f64 mul,
                               keel::u8 *out, keel::usize n)
{
    if (n == 0) return;
    numkit::detail::parallel_for(n, 32768u,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(AffineToUInt8Impl)(x + s, c, mul, /*revSubMul=*/true, out + s, e - s);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedAffineFloorToUInt16(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                              keel::u16 *out, keel::usize n)
{
    if (n == 0) return;
    numkit::detail::parallel_for(n, 32768u,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(AffineFloorToUInt16Impl)(x + s, scale, offset, out + s, e - s);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedClampFloorToUInt16(const keel::f64 *x, keel::f64 lo, keel::f64 hi,
                             bool minOuter, keel::u16 *out, keel::usize n)
{
    if (n == 0) return;
    numkit::detail::parallel_for(n, 32768u,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(ClampFloorToUInt16Impl)(x + s, lo, hi, minOuter, out + s, e - s);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

} // namespace numkit::ops
#endif // HWY_ONCE
