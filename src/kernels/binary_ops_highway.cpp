// ops/src/kernels/binary_ops_highway.cpp
//
// Real elementwise binary, broadcast, real/imag extraction, and GEMM loops
// delegate directly to keel::vmath and keel::linalg::blas.
// Only reference engine-specific mixed-operand (Complex/Double/Single) + on-the-fly
// `hasImag` auto-demotion kernels live here.

#include <keel/atomic.h>
#include <keel/core.h>
#include <keel/linalg/blas3.h>
#include <keel/vmath.h>
#include <numkit/ops/binary_ops.hpp>
#include <numkit/ops/parallel_for.hpp>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "binary_ops_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace numkit::ops {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

namespace {

HWY_INLINE keel::c64 readComplexElemHwy(const void *p, detail::ComplexOperandTag t, keel::usize idx) noexcept
{
    switch (t) {
    case detail::ComplexOperandTag::Complex: return static_cast<const keel::c64 *>(p)[idx];
    case detail::ComplexOperandTag::Double:  return keel::c64(static_cast<const keel::f64 *>(p)[idx], 0.0);
    case detail::ComplexOperandTag::Single:  return keel::c64(keel::as<keel::f64>(static_cast<const keel::f32 *>(p)[idx]), 0.0);
    }
    return keel::c64(0.0, 0.0);
}

HWY_INLINE keel::c64 evalComplexScalarHwy(detail::ComplexBinOp op, keel::c64 x, keel::c64 y) noexcept
{
    switch (op) {
    case detail::ComplexBinOp::Plus:    return x + y;
    case detail::ComplexBinOp::Minus:   return x - y;
    case detail::ComplexBinOp::Times:   return x * y;
    case detail::ComplexBinOp::Rdivide: return x / y;
    }
    return keel::c64(0.0, 0.0);
}

template <class D>
HWY_INLINE void complexDivVecHwy(D d,
                                 hn::Vec<D> ar, hn::Vec<D> ai,
                                 hn::Vec<D> br, hn::Vec<D> bi,
                                 keel::usize strideA, keel::usize strideB,
                                 const void *aRaw, detail::ComplexOperandTag ta,
                                 const void *bRaw, detail::ComplexOperandTag tb,
                                 keel::usize baseIdx,
                                 hn::Vec<D> &orv, hn::Vec<D> &oiv)
{
    const auto absBr = hn::Abs(br);
    const auto absBi = hn::Abs(bi);
    const auto maxB  = hn::Max(absBr, absBi);
    const auto normalMask = hn::And(hn::Ge(maxB, hn::Set(d, 1e-150)),
                                    hn::Lt(maxB, hn::Set(d, 1e+150)));
    const auto finiteA = hn::And(hn::Lt(hn::Abs(ar), hn::Set(d, 1e+300)),
                                 hn::Lt(hn::Abs(ai), hn::Set(d, 1e+300)));
    if (HWY_LIKELY(hn::AllTrue(d, hn::And(normalMask, finiteA)))) {
        const auto mGe   = hn::Ge(absBr, absBi);
        const auto num   = hn::IfThenElse(mGe, bi, br);
        const auto den   = hn::IfThenElse(mGe, br, bi);
        const auto ratio = hn::Div(num, den);
        const auto denom = hn::Add(den, hn::Mul(num, ratio));
        const auto nr    = hn::IfThenElse(mGe,
                               hn::Add(ar, hn::Mul(ai, ratio)),
                               hn::Add(hn::Mul(ar, ratio), ai));
        const auto ni    = hn::IfThenElse(mGe,
                               hn::Sub(ai, hn::Mul(ar, ratio)),
                               hn::Sub(hn::Mul(ai, ratio), ar));
        orv = hn::Div(nr, denom);
        oiv = hn::Div(ni, denom);
        return;
    }
    const keel::usize N = hn::Lanes(d);
    HWY_ALIGN keel::f64 tmpR[HWY_MAX_LANES_D(D)];
    HWY_ALIGN keel::f64 tmpI[HWY_MAX_LANES_D(D)];
    for (keel::usize k = 0; k < N; ++k) {
        const keel::c64 va = readComplexElemHwy(aRaw, ta, strideA == 0u ? 0u : (baseIdx + k));
        const keel::c64 vb = readComplexElemHwy(bRaw, tb, strideB == 0u ? 0u : (baseIdx + k));
        const keel::c64 q  = va / vb;
        tmpR[k] = q.real();
        tmpI[k] = q.imag();
    }
    orv = hn::Load(d, tmpR);
    oiv = hn::Load(d, tmpI);
}

template <detail::ComplexOperandTag Tag, bool UnitStride, class D>
HWY_INLINE void loadOperandVecHwy(D d, const void *ptr, keel::usize i,
                                  hn::Vec<D> sRe, hn::Vec<D> sIm,
                                  hn::Vec<D> &vr, hn::Vec<D> &vi)
{
    if constexpr (!UnitStride) {
        vr = sRe;
        vi = sIm;
    } else if constexpr (Tag == detail::ComplexOperandTag::Complex) {
        hn::LoadInterleaved2(d, reinterpret_cast<const keel::f64 *>(ptr) + 2u * i, vr, vi);
    } else if constexpr (Tag == detail::ComplexOperandTag::Double) {
        vr = hn::LoadU(d, static_cast<const keel::f64 *>(ptr) + i);
        vi = hn::Zero(d);
    } else {
        const hn::Rebind<keel::f32, D> df32;
        vr = hn::PromoteTo(d, hn::LoadU(df32, static_cast<const keel::f32 *>(ptr) + i));
        vi = hn::Zero(d);
    }
}

template <detail::ComplexBinOp Op,
          detail::ComplexOperandTag TagA, bool UnitA,
          detail::ComplexOperandTag TagB, bool UnitB>
bool complexSpanTypedHwy(const void *a, const void *b, keel::c64 *out, keel::usize n)
{
    static_assert(sizeof(keel::c64) == 2 * sizeof(keel::f64));
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);
    const auto vZero = hn::Zero(d);
    auto anyIm = hn::MaskFalse(d);
    keel::f64 *of = reinterpret_cast<keel::f64 *>(out);

    hn::Vec<decltype(d)> saRe = vZero, saIm = vZero;
    hn::Vec<decltype(d)> sbRe = vZero, sbIm = vZero;
    if constexpr (!UnitA) {
        const keel::c64 sa = readComplexElemHwy(a, TagA, 0u);
        saRe = hn::Set(d, sa.real());
        saIm = hn::Set(d, sa.imag());
    }
    if constexpr (!UnitB) {
        const keel::c64 sb = readComplexElemHwy(b, TagB, 0u);
        sbRe = hn::Set(d, sb.real());
        sbIm = hn::Set(d, sb.imag());
    }

    constexpr bool kAIsReal = (TagA != detail::ComplexOperandTag::Complex);
    constexpr bool kBIsReal = (TagB != detail::ComplexOperandTag::Complex);

    keel::usize i = 0u;
    for (; i + N <= n; i += N) {
        hn::Vec<decltype(d)> ar, ai, br, bi;
        loadOperandVecHwy<TagA, UnitA>(d, a, i, saRe, saIm, ar, ai);
        loadOperandVecHwy<TagB, UnitB>(d, b, i, sbRe, sbIm, br, bi);

        hn::Vec<decltype(d)> orv, oiv;
        if constexpr (Op == detail::ComplexBinOp::Plus) {
            orv = hn::Add(ar, br);
            oiv = kAIsReal ? bi : (kBIsReal ? ai : hn::Add(ai, bi));
        } else if constexpr (Op == detail::ComplexBinOp::Minus) {
            orv = hn::Sub(ar, br);
            oiv = kAIsReal ? hn::Neg(bi) : (kBIsReal ? ai : hn::Sub(ai, bi));
        } else if constexpr (Op == detail::ComplexBinOp::Times) {
            if constexpr (kBIsReal) {
                orv = hn::Mul(ar, br);
                oiv = hn::Mul(ai, br);
            } else if constexpr (kAIsReal) {
                orv = hn::Mul(ar, br);
                oiv = hn::Mul(ar, bi);
            } else {
                // Symmetric Mul+Sub/Add (no FMA) so conj(z) .* z yields exact 0.0 imag.
                orv = hn::Sub(hn::Mul(ar, br), hn::Mul(ai, bi));
                oiv = hn::Add(hn::Mul(ar, bi), hn::Mul(ai, br));
            }
        } else {
            if constexpr (kBIsReal) {
                orv = hn::Div(ar, br);
                oiv = hn::Div(ai, br);
            } else {
                complexDivVecHwy(d, ar, ai, br, bi,
                                 UnitA ? 1u : 0u, UnitB ? 1u : 0u,
                                 a, TagA, b, TagB, i, orv, oiv);
            }
        }
        anyIm = hn::Or(anyIm, hn::Not(hn::Eq(oiv, vZero)));
        hn::StoreInterleaved2(orv, oiv, d, of + 2u * i);
    }
    bool hasImag = !hn::AllFalse(d, anyIm);
    for (; i < n; ++i) {
        const keel::c64 va = readComplexElemHwy(a, TagA, UnitA ? i : 0u);
        const keel::c64 vb = readComplexElemHwy(b, TagB, UnitB ? i : 0u);
        const keel::c64 v  = evalComplexScalarHwy(Op, va, vb);
        if (v.imag() != 0.0) hasImag = true;
        out[i] = v;
    }
    return hasImag;
}

template <detail::ComplexBinOp Op, detail::ComplexOperandTag TagA, detail::ComplexOperandTag TagB>
bool dispatchSpanStrideHwy(const void *a, keel::usize strideA,
                           const void *b, keel::usize strideB,
                           keel::c64 *out, keel::usize n)
{
    if (strideA != 0u && strideB != 0u)
        return complexSpanTypedHwy<Op, TagA, true, TagB, true>(a, b, out, n);
    if (strideA != 0u && strideB == 0u)
        return complexSpanTypedHwy<Op, TagA, true, TagB, false>(a, b, out, n);
    if (strideA == 0u && strideB != 0u)
        return complexSpanTypedHwy<Op, TagA, false, TagB, true>(a, b, out, n);
    return complexSpanTypedHwy<Op, TagA, false, TagB, false>(a, b, out, n);
}

template <detail::ComplexBinOp Op>
bool dispatchSpanTypesHwy(const void *a, detail::ComplexOperandTag ta, keel::usize strideA,
                          const void *b, detail::ComplexOperandTag tb, keel::usize strideB,
                          keel::c64 *out, keel::usize n)
{
    if (ta == detail::ComplexOperandTag::Complex && tb == detail::ComplexOperandTag::Complex)
        return dispatchSpanStrideHwy<Op, detail::ComplexOperandTag::Complex, detail::ComplexOperandTag::Complex>(a, strideA, b, strideB, out, n);
    if (ta == detail::ComplexOperandTag::Complex && tb == detail::ComplexOperandTag::Double)
        return dispatchSpanStrideHwy<Op, detail::ComplexOperandTag::Complex, detail::ComplexOperandTag::Double>(a, strideA, b, strideB, out, n);
    if (ta == detail::ComplexOperandTag::Double && tb == detail::ComplexOperandTag::Complex)
        return dispatchSpanStrideHwy<Op, detail::ComplexOperandTag::Double, detail::ComplexOperandTag::Complex>(a, strideA, b, strideB, out, n);
    if (ta == detail::ComplexOperandTag::Complex && tb == detail::ComplexOperandTag::Single)
        return dispatchSpanStrideHwy<Op, detail::ComplexOperandTag::Complex, detail::ComplexOperandTag::Single>(a, strideA, b, strideB, out, n);
    if (ta == detail::ComplexOperandTag::Single && tb == detail::ComplexOperandTag::Complex)
        return dispatchSpanStrideHwy<Op, detail::ComplexOperandTag::Single, detail::ComplexOperandTag::Complex>(a, strideA, b, strideB, out, n);
    bool hasImag = false;
    for (keel::usize i = 0; i < n; ++i) {
        const keel::c64 va = readComplexElemHwy(a, ta, strideA == 0u ? 0u : i);
        const keel::c64 vb = readComplexElemHwy(b, tb, strideB == 0u ? 0u : i);
        const keel::c64 v  = evalComplexScalarHwy(Op, va, vb);
        if (v.imag() != 0.0) hasImag = true;
        out[i] = v;
    }
    return hasImag;
}

} // namespace

bool ComplexSpanKernel(detail::ComplexBinOp op,
                       const void *a, detail::ComplexOperandTag ta, keel::usize strideA,
                       const void *b, detail::ComplexOperandTag tb, keel::usize strideB,
                       keel::c64 *out, keel::usize n)
{
    switch (op) {
    case detail::ComplexBinOp::Plus:
        return dispatchSpanTypesHwy<detail::ComplexBinOp::Plus>(a, ta, strideA, b, tb, strideB, out, n);
    case detail::ComplexBinOp::Minus:
        return dispatchSpanTypesHwy<detail::ComplexBinOp::Minus>(a, ta, strideA, b, tb, strideB, out, n);
    case detail::ComplexBinOp::Times:
        return dispatchSpanTypesHwy<detail::ComplexBinOp::Times>(a, ta, strideA, b, tb, strideB, out, n);
    case detail::ComplexBinOp::Rdivide:
        return dispatchSpanTypesHwy<detail::ComplexBinOp::Rdivide>(a, ta, strideA, b, tb, strideB, out, n);
    }
    return false;
}

bool ComplexConjKernel(const keel::c64 *HWY_RESTRICT x, keel::c64 *HWY_RESTRICT out, keel::usize n)
{
    static_assert(sizeof(keel::c64) == 2 * sizeof(keel::f64));
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);
    const auto vZero = hn::Zero(d);
    auto anyIm = hn::MaskFalse(d);
    const keel::f64 *xf = reinterpret_cast<const keel::f64 *>(x);
    keel::f64 *of = reinterpret_cast<keel::f64 *>(out);

    keel::usize i = 0;
    for (; i + N <= n; i += N) {
        hn::Vec<decltype(d)> xr, xi;
        hn::LoadInterleaved2(d, xf + 2 * i, xr, xi);
        const auto oiv = hn::Neg(xi);
        anyIm = hn::Or(anyIm, hn::Not(hn::Eq(oiv, vZero)));
        hn::StoreInterleaved2(xr, oiv, d, of + 2 * i);
    }
    bool hasImag = !hn::AllFalse(d, anyIm);
    for (; i < n; ++i) {
        const keel::c64 v = keel::conj(x[i]);
        if (v.imag() != 0.0) hasImag = true;
        out[i] = v;
    }
    return hasImag;
}

void ComplexRealToSingleKernel(const keel::c64 *HWY_RESTRICT x, keel::f32 *HWY_RESTRICT out, keel::usize n)
{
    static_assert(sizeof(keel::c64) == 2 * sizeof(keel::f64));
    const hn::ScalableTag<keel::f64> d;
    const hn::Rebind<keel::f32, decltype(d)> df32;
    const keel::usize N = hn::Lanes(d);
    const keel::f64 *xf = reinterpret_cast<const keel::f64 *>(x);
    keel::usize i = 0;
    for (; i + N <= n; i += N) {
        hn::Vec<decltype(d)> xr, xi;
        hn::LoadInterleaved2(d, xf + 2 * i, xr, xi);
        hn::StoreU(hn::DemoteTo(df32, xr), df32, out + i);
    }
    for (; i < n; ++i) out[i] = keel::as<keel::f32>(x[i].real());
}

} // namespace HWY_NAMESPACE
} // namespace numkit::ops
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace numkit::ops::detail {

HWY_EXPORT(ComplexSpanKernel);
HWY_EXPORT(ComplexConjKernel);
HWY_EXPORT(ComplexRealToSingleKernel);

void plusLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    keel::vmath::add<keel::f64>(a, b, out, n);
}

void minusLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    keel::vmath::sub<keel::f64>(a, b, out, n);
}

void timesLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    keel::vmath::mul<keel::f64>(a, b, out, n);
}

void rdivideLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    keel::vmath::div<keel::f64>(a, b, out, n);
}

void broadcastDoubleLoop(DoubleBinOp op,
                         const keel::f64 *a, keel::usize ar, keel::usize ac,
                         const keel::f64 *b, keel::usize br, keel::usize bc,
                         keel::f64 *out, keel::usize outR, keel::usize outC)
{
    keel::vmath::BinaryOp vop = keel::vmath::BinaryOp::Add;
    switch (op) {
    case DoubleBinOp::Plus:    vop = keel::vmath::BinaryOp::Add; break;
    case DoubleBinOp::Minus:   vop = keel::vmath::BinaryOp::Sub; break;
    case DoubleBinOp::Times:   vop = keel::vmath::BinaryOp::Mul; break;
    case DoubleBinOp::Rdivide: vop = keel::vmath::BinaryOp::Div; break;
    }
    keel::vmath::broadcast_2d_colmajor<keel::f64>(vop, a, ar, ac, b, br, bc, out, outR, outC);
}

namespace {

inline const void *advanceComplexPtrOnce(const void *p, ComplexOperandTag t, keel::usize off) noexcept
{
    switch (t) {
    case ComplexOperandTag::Complex: return static_cast<const keel::c64 *>(p) + off;
    case ComplexOperandTag::Double:  return static_cast<const keel::f64 *>(p) + off;
    case ComplexOperandTag::Single:  return static_cast<const keel::f32 *>(p) + off;
    }
    return p;
}

inline constexpr keel::usize kCxElemParallelThreshold = numkit::detail::kCheapElementwiseThreshold / 2u;

} // namespace

bool complexSpanLoop(ComplexBinOp op,
                     const void *a, ComplexOperandTag ta, keel::usize strideA,
                     const void *b, ComplexOperandTag tb, keel::usize strideB,
                     keel::c64 *out, keel::usize n)
{
    if (n == 0u) return false;
    return HWY_DYNAMIC_DISPATCH(ComplexSpanKernel)(op, a, ta, strideA, b, tb, strideB, out, n);
}

bool broadcastComplexLoop(ComplexBinOp op,
                          const void *a, ComplexOperandTag ta, keel::usize ar, keel::usize ac,
                          const void *b, ComplexOperandTag tb, keel::usize br, keel::usize bc,
                          keel::c64 *out, keel::usize outR, keel::usize outC)
{
    const keel::usize total = outR * outC;
    if (total == 0u) return false;
    const bool aScalar = (ar == 1u && ac == 1u);
    const bool bScalar = (br == 1u && bc == 1u);
    const bool sameShape = (ar == outR && ac == outC && br == outR && bc == outC);

    if (sameShape || aScalar || bScalar) {
        if (total < kCxElemParallelThreshold) {
            return HWY_DYNAMIC_DISPATCH(ComplexSpanKernel)(
                op, a, ta, aScalar ? 0u : 1u, b, tb, bScalar ? 0u : 1u, out, total);
        }
        keel::Atomic<keel::u8> anyImag(0u);
        numkit::detail::parallel_for(total, kCxElemParallelThreshold,
            [&](keel::usize s, keel::usize e) {
                const void *aSub = aScalar ? a : advanceComplexPtrOnce(a, ta, s);
                const void *bSub = bScalar ? b : advanceComplexPtrOnce(b, tb, s);
                const bool chunkImag = HWY_DYNAMIC_DISPATCH(ComplexSpanKernel)(
                    op, aSub, ta, aScalar ? 0u : 1u, bSub, tb, bScalar ? 0u : 1u, out + s, e - s);
                if (chunkImag && anyImag.load(keel::MemoryOrder::Relaxed) == 0u)
                    anyImag.store(1u, keel::MemoryOrder::Relaxed);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return anyImag.load(keel::MemoryOrder::Relaxed) != 0u;
    }

    auto runColRange = [&](keel::usize c0, keel::usize c1) -> bool {
        bool localImag = false;
        for (keel::usize c = c0; c < c1; ++c) {
            const keel::usize aColOff = (ac == 1u) ? 0u : (c * ar);
            const keel::usize bColOff = (bc == 1u) ? 0u : (c * br);
            const void *aCol = advanceComplexPtrOnce(a, ta, aColOff);
            const void *bCol = advanceComplexPtrOnce(b, tb, bColOff);
            const keel::usize stA = (ar == 1u && outR > 1u) ? 0u : 1u;
            const keel::usize stB = (br == 1u && outR > 1u) ? 0u : 1u;
            if (HWY_DYNAMIC_DISPATCH(ComplexSpanKernel)(op, aCol, ta, stA, bCol, tb, stB, out + c * outR, outR))
                localImag = true;
        }
        return localImag;
    };

    if (total >= kCxElemParallelThreshold && outC >= 4u) {
        keel::Atomic<keel::u8> anyImag(0u);
        numkit::detail::parallel_for(outC, 2u,
            [&](keel::usize c0, keel::usize c1) {
                if (runColRange(c0, c1) && anyImag.load(keel::MemoryOrder::Relaxed) == 0u)
                    anyImag.store(1u, keel::MemoryOrder::Relaxed);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return anyImag.load(keel::MemoryOrder::Relaxed) != 0u;
    }
    return runColRange(0u, outC);
}

bool complexPlusLoop(const keel::c64 *a, const keel::c64 *b, keel::c64 *out, keel::usize n)
{
    return broadcastComplexLoop(ComplexBinOp::Plus, a, ComplexOperandTag::Complex, n, 1u,
                                b, ComplexOperandTag::Complex, n, 1u, out, n, 1u);
}

bool complexMinusLoop(const keel::c64 *a, const keel::c64 *b, keel::c64 *out, keel::usize n)
{
    return broadcastComplexLoop(ComplexBinOp::Minus, a, ComplexOperandTag::Complex, n, 1u,
                                b, ComplexOperandTag::Complex, n, 1u, out, n, 1u);
}

bool complexTimesLoop(const keel::c64 *a, const keel::c64 *b, keel::c64 *out, keel::usize n)
{
    return broadcastComplexLoop(ComplexBinOp::Times, a, ComplexOperandTag::Complex, n, 1u,
                                b, ComplexOperandTag::Complex, n, 1u, out, n, 1u);
}

bool complexRdivideLoop(const keel::c64 *a, const keel::c64 *b, keel::c64 *out, keel::usize n)
{
    return broadcastComplexLoop(ComplexBinOp::Rdivide, a, ComplexOperandTag::Complex, n, 1u,
                                b, ComplexOperandTag::Complex, n, 1u, out, n, 1u);
}

bool complexConjLoop(const keel::c64 *x, keel::c64 *out, keel::usize n)
{
    if (n < kCxElemParallelThreshold)
        return HWY_DYNAMIC_DISPATCH(ComplexConjKernel)(x, out, n);
    keel::Atomic<keel::u8> anyImag(0u);
    numkit::detail::parallel_for(n, kCxElemParallelThreshold,
        [&](keel::usize s, keel::usize e) {
            if (HWY_DYNAMIC_DISPATCH(ComplexConjKernel)(x + s, out + s, e - s)
                && anyImag.load(keel::MemoryOrder::Relaxed) == 0u)
                anyImag.store(1u, keel::MemoryOrder::Relaxed);
        },
        numkit::detail::kElementwiseMaxWorkers);
    return anyImag.load(keel::MemoryOrder::Relaxed) != 0u;
}

void complexRealLoop(const keel::c64 *x, keel::f64 *out, keel::usize n)
{
    keel::vmath::real<keel::c64>(x, out, n);
}

void complexImagLoop(const keel::c64 *x, keel::f64 *out, keel::usize n)
{
    keel::vmath::imag<keel::c64>(x, out, n);
}

void complexRealToSingleLoop(const keel::c64 *x, keel::f32 *out, keel::usize n)
{
    if (n < kCxElemParallelThreshold) {
        HWY_DYNAMIC_DISPATCH(ComplexRealToSingleKernel)(x, out, n);
        return;
    }
    numkit::detail::parallel_for(n, kCxElemParallelThreshold,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(ComplexRealToSingleKernel)(x + s, out + s, e - s);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void matmulDoubleLoopSerial(const keel::f64 *a, const keel::f64 *b, keel::f64 *c,
                            keel::usize M, keel::usize N, keel::usize K)
{
    if (M == 0u || N == 0u) return;
    keel::linalg::blas::gemm<keel::f64>(
        keel::linalg::MatrixTranspose::NoTrans,
        keel::linalg::MatrixTranspose::NoTrans,
        M, N, K,
        1.0, a, keel::max<keel::usize>(M, 1u),
        b, keel::max<keel::usize>(K, 1u),
        0.0, c, keel::max<keel::usize>(M, 1u));
}

void matmulDoubleLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *c,
                      keel::usize M, keel::usize N, keel::usize K)
{
    matmulDoubleLoopSerial(a, b, c, M, N, K);
}

} // namespace numkit::ops::detail

#endif // HWY_ONCE
