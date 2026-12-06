// ops/src/binary_ops_highway.cpp
//
// Highway dynamic-dispatch inner loops for plus / minus / times /
// rdivide on real double arrays. One HWY_EXPORT / HWY_DYNAMIC_DISPATCH
// pair per op — the public entry points in the same detail namespace
// forward to the dispatcher. The surrounding public plus() / minus()
// / times() / rdivide() in binary_ops.cpp are unchanged; they
// call these loops only for the 2D same-shape DOUBLE fast path.

#include <keel/atomic.h>
#include <keel/core.h>
#include <numkit/ops/binary_ops.hpp>

#include <numkit/ops/parallel_for.hpp>


#include <hwy/cache_control.h>  // hwy::FlushStream() — sfence on x86

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "binary_ops_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace numkit::ops {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// ── Element-wise binary kernels with non-temporal stores ────────────
//
// Big-N elementwise ops (`z = x + y` and friends) are pure write-once
// memory streaming: 16 MB read + 8 MB write at N=1M, kernel runs
// once, output is consumed by something else and never read back
// in this loop. NT-stores (`vmovntpd` on x86, equivalent on other
// ISAs via Highway) write straight to memory bypassing the cache:
//   * saves the 8 MB write-allocate that a normal store would do,
//     dropping effective transfer from 24 MB to 16 MB (≈1.5×);
//   * doesn't pollute L1/L2/L3 with the output, keeping room for
//     x and y if the caller reuses them on the next iteration.
//
// Caveat: `hn::Stream` requires the destination pointer to be
// aligned to N*sizeof(double). The default memory_resource (HeapAlloc on Win)
// only guarantees max_align_t (16 B on MSVC), and parallel_for
// hands each worker an arbitrary [start, end) slice — so
// `out + start` may not be SIMD-aligned. The kernels below
// process an unaligned head with StoreU until aligned, then
// the body with Stream, then a scalar tail. After Stream we
// issue hwy::FlushStream() (sfence on x86) so subsequent loads
// observe the writes — NT stores are weakly ordered. On
// architectures without NT-stores (WASM SIMD128) Highway falls
// back to plain store and FlushStream is a no-op.
namespace {

// Returns the number of leading scalar elements needed to bring
// `out + i` to N*sizeof(double) alignment.
HWY_INLINE keel::usize alignmentLead(const keel::f64 *out,
                                     keel::usize i, keel::usize align_bytes)
{
    const auto addr = reinterpret_cast<keel::usize>(out + i);
    const auto rem  = addr % align_bytes;
    if (rem == 0) return 0;
    return (align_bytes - rem) / sizeof(keel::f64);
}

} // namespace

// 4× unrolled body — issues four independent Stream stores per
// iteration so the CPU keeps four loads + four ops + four stores
// in flight, hiding load latency. The remainder (less than 4
// vectors) goes through a tight 1-vector loop. Same NT-store +
// alignment rules as the head; FlushStream is dispatcher-level.
#define NUMKIT_BINOP_LOOP(NAME, VEC_OP, SCALAR_OP)                                            \
    void NAME(const keel::f64 *HWY_RESTRICT a, const keel::f64 *HWY_RESTRICT b,                 \
              keel::f64 *HWY_RESTRICT out, keel::usize n)                                    \
    {                                                                                     \
        const hn::ScalableTag<keel::f64> d;                                                  \
        const keel::usize N           = hn::Lanes(d);                                     \
        const keel::usize align_bytes = N * sizeof(keel::f64);                               \
                                                                                          \
        keel::usize i = 0;                                                                \
        const keel::usize head = keel::min(alignmentLead(out, i, align_bytes), n);         \
        for (keel::usize k = 0; k < head; ++k, ++i) out[i] = a[i] SCALAR_OP b[i];         \
                                                                                          \
        const keel::usize step4 = 4 * N;                                                  \
        for (; i + step4 <= n; i += step4) {                                              \
            hn::Stream(hn::VEC_OP(hn::LoadU(d, a + i + 0 * N),                            \
                                  hn::LoadU(d, b + i + 0 * N)), d, out + i + 0 * N);     \
            hn::Stream(hn::VEC_OP(hn::LoadU(d, a + i + 1 * N),                            \
                                  hn::LoadU(d, b + i + 1 * N)), d, out + i + 1 * N);     \
            hn::Stream(hn::VEC_OP(hn::LoadU(d, a + i + 2 * N),                            \
                                  hn::LoadU(d, b + i + 2 * N)), d, out + i + 2 * N);     \
            hn::Stream(hn::VEC_OP(hn::LoadU(d, a + i + 3 * N),                            \
                                  hn::LoadU(d, b + i + 3 * N)), d, out + i + 3 * N);     \
        }                                                                                 \
        for (; i + N <= n; i += N)                                                        \
            hn::Stream(hn::VEC_OP(hn::LoadU(d, a + i), hn::LoadU(d, b + i)),              \
                       d, out + i);                                                       \
        for (; i < n; ++i) out[i] = a[i] SCALAR_OP b[i];                                  \
    }

NUMKIT_BINOP_LOOP(PlusLoop,    Add, +)
NUMKIT_BINOP_LOOP(MinusLoop,   Sub, -)
NUMKIT_BINOP_LOOP(TimesLoop,   Mul, *)
NUMKIT_BINOP_LOOP(RdivideLoop, Div, /)

#undef NUMKIT_BINOP_LOOP

namespace {

struct OpPlus {
    template <class V> static HWY_INLINE V vec(V a, V b) { return hn::Add(a, b); }
    static HWY_INLINE keel::f64 scalar(keel::f64 a, keel::f64 b) { return a + b; }
};
struct OpMinus {
    template <class V> static HWY_INLINE V vec(V a, V b) { return hn::Sub(a, b); }
    static HWY_INLINE keel::f64 scalar(keel::f64 a, keel::f64 b) { return a - b; }
};
struct OpTimes {
    template <class V> static HWY_INLINE V vec(V a, V b) { return hn::Mul(a, b); }
    static HWY_INLINE keel::f64 scalar(keel::f64 a, keel::f64 b) { return a * b; }
};
struct OpRdivide {
    template <class V> static HWY_INLINE V vec(V a, V b) { return hn::Div(a, b); }
    static HWY_INLINE keel::f64 scalar(keel::f64 a, keel::f64 b) { return a / b; }
};

template <class Op>
void BroadcastDoubleImpl(const keel::f64 *HWY_RESTRICT a, keel::usize ar, keel::usize ac,
                         const keel::f64 *HWY_RESTRICT b, keel::usize br, keel::usize bc,
                         keel::f64 *HWY_RESTRICT out, keel::usize outR, keel::usize outC)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);
    const keel::usize step4 = 4 * N;

    if (ar == outR && br == outR) {
        if (outR == 2 && (N % 2 == 0) && N <= 32 && ac == outC && bc == 1) {
            alignas(64) keel::f64 bRep[32];
            for (keel::usize k = 0; k < N; ++k) bRep[k] = b[k & 1];
            const auto vb = hn::LoadU(d, bRep);
            const keel::usize total = 2 * outC;
            keel::usize i = 0;
            for (; i + step4 <= total; i += step4) {
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 0 * N), vb), d, out + i + 0 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 1 * N), vb), d, out + i + 1 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 2 * N), vb), d, out + i + 2 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 3 * N), vb), d, out + i + 3 * N);
            }
            for (; i + N <= total; i += N)
                hn::StoreU(Op::vec(hn::LoadU(d, a + i), vb), d, out + i);
            for (; i < total; ++i) out[i] = Op::scalar(a[i], b[i & 1]);
            return;
        }
        if (outR == 2 && (N % 2 == 0) && N <= 32 && ac == 1 && bc == outC) {
            alignas(64) keel::f64 aRep[32];
            for (keel::usize k = 0; k < N; ++k) aRep[k] = a[k & 1];
            const auto va = hn::LoadU(d, aRep);
            const keel::usize total = 2 * outC;
            keel::usize i = 0;
            for (; i + step4 <= total; i += step4) {
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 0 * N)), d, out + i + 0 * N);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 1 * N)), d, out + i + 1 * N);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 2 * N)), d, out + i + 2 * N);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 3 * N)), d, out + i + 3 * N);
            }
            for (; i + N <= total; i += N)
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i)), d, out + i);
            for (; i < total; ++i) out[i] = Op::scalar(a[i & 1], b[i]);
            return;
        }
        for (keel::usize c = 0; c < outC; ++c) {
            const keel::f64 *aCol = a + ((ac == 1) ? 0 : c * outR);
            const keel::f64 *bCol = b + ((bc == 1) ? 0 : c * outR);
            keel::f64 *dCol = out + c * outR;
            keel::usize i = 0;
            for (; i + step4 <= outR; i += step4) {
                hn::StoreU(Op::vec(hn::LoadU(d, aCol + i + 0 * N), hn::LoadU(d, bCol + i + 0 * N)), d, dCol + i + 0 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, aCol + i + 1 * N), hn::LoadU(d, bCol + i + 1 * N)), d, dCol + i + 1 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, aCol + i + 2 * N), hn::LoadU(d, bCol + i + 2 * N)), d, dCol + i + 2 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, aCol + i + 3 * N), hn::LoadU(d, bCol + i + 3 * N)), d, dCol + i + 3 * N);
            }
            for (; i + N <= outR; i += N)
                hn::StoreU(Op::vec(hn::LoadU(d, aCol + i), hn::LoadU(d, bCol + i)), d, dCol + i);
            for (; i < outR; ++i) dCol[i] = Op::scalar(aCol[i], bCol[i]);
        }
    } else if (ar == outR && br == 1) {
        if (ac == outC && bc == 1) {
            const keel::f64 sb = b[0];
            const auto vb = hn::Set(d, sb);
            const keel::usize total = outR * outC;
            keel::usize i = 0;
            for (; i + step4 <= total; i += step4) {
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 0 * N), vb), d, out + i + 0 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 1 * N), vb), d, out + i + 1 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 2 * N), vb), d, out + i + 2 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 3 * N), vb), d, out + i + 3 * N);
            }
            for (; i + N <= total; i += N)
                hn::StoreU(Op::vec(hn::LoadU(d, a + i), vb), d, out + i);
            for (; i < total; ++i) out[i] = Op::scalar(a[i], sb);
            return;
        }
        for (keel::usize c = 0; c < outC; ++c) {
            const keel::f64 *aCol = a + ((ac == 1) ? 0 : c * outR);
            const keel::f64 sb = b[(bc == 1) ? 0 : c];
            const auto vb = hn::Set(d, sb);
            keel::f64 *dCol = out + c * outR;
            keel::usize i = 0;
            for (; i + step4 <= outR; i += step4) {
                hn::StoreU(Op::vec(hn::LoadU(d, aCol + i + 0 * N), vb), d, dCol + i + 0 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, aCol + i + 1 * N), vb), d, dCol + i + 1 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, aCol + i + 2 * N), vb), d, dCol + i + 2 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, aCol + i + 3 * N), vb), d, dCol + i + 3 * N);
            }
            for (; i + N <= outR; i += N)
                hn::StoreU(Op::vec(hn::LoadU(d, aCol + i), vb), d, dCol + i);
            for (; i < outR; ++i) dCol[i] = Op::scalar(aCol[i], sb);
        }
    } else if (ar == 1 && br == outR) {
        if (ac == 1 && bc == outC) {
            const keel::f64 sa = a[0];
            const auto va = hn::Set(d, sa);
            const keel::usize total = outR * outC;
            keel::usize i = 0;
            for (; i + step4 <= total; i += step4) {
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 0 * N)), d, out + i + 0 * N);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 1 * N)), d, out + i + 1 * N);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 2 * N)), d, out + i + 2 * N);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 3 * N)), d, out + i + 3 * N);
            }
            for (; i + N <= total; i += N)
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i)), d, out + i);
            for (; i < total; ++i) out[i] = Op::scalar(sa, b[i]);
            return;
        }
        for (keel::usize c = 0; c < outC; ++c) {
            const keel::f64 sa = a[(ac == 1) ? 0 : c];
            const auto va = hn::Set(d, sa);
            const keel::f64 *bCol = b + ((bc == 1) ? 0 : c * outR);
            keel::f64 *dCol = out + c * outR;
            keel::usize i = 0;
            for (; i + step4 <= outR; i += step4) {
                hn::StoreU(Op::vec(va, hn::LoadU(d, bCol + i + 0 * N)), d, dCol + i + 0 * N);
                hn::StoreU(Op::vec(va, hn::LoadU(d, bCol + i + 1 * N)), d, dCol + i + 1 * N);
                hn::StoreU(Op::vec(va, hn::LoadU(d, bCol + i + 2 * N)), d, dCol + i + 2 * N);
                hn::StoreU(Op::vec(va, hn::LoadU(d, bCol + i + 3 * N)), d, dCol + i + 3 * N);
            }
            for (; i + N <= outR; i += N)
                hn::StoreU(Op::vec(va, hn::LoadU(d, bCol + i)), d, dCol + i);
            for (; i < outR; ++i) dCol[i] = Op::scalar(sa, bCol[i]);
        }
    } else {
        if (ac == outC && bc == 1) {
            const keel::f64 sb = b[0];
            const auto vb = hn::Set(d, sb);
            keel::usize i = 0;
            for (; i + step4 <= outC; i += step4) {
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 0 * N), vb), d, out + i + 0 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 1 * N), vb), d, out + i + 1 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 2 * N), vb), d, out + i + 2 * N);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 3 * N), vb), d, out + i + 3 * N);
            }
            for (; i + N <= outC; i += N)
                hn::StoreU(Op::vec(hn::LoadU(d, a + i), vb), d, out + i);
            for (; i < outC; ++i) out[i] = Op::scalar(a[i], sb);
        } else if (ac == 1 && bc == outC) {
            const keel::f64 sa = a[0];
            const auto va = hn::Set(d, sa);
            keel::usize i = 0;
            for (; i + step4 <= outC; i += step4) {
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 0 * N)), d, out + i + 0 * N);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 1 * N)), d, out + i + 1 * N);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 2 * N)), d, out + i + 2 * N);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 3 * N)), d, out + i + 3 * N);
            }
            for (; i + N <= outC; i += N)
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i)), d, out + i);
            for (; i < outC; ++i) out[i] = Op::scalar(sa, b[i]);
        } else {
            for (keel::usize c = 0; c < outC; ++c)
                out[c] = Op::scalar(a[(ac == 1) ? 0 : c], b[(bc == 1) ? 0 : c]);
        }
    }
}

} // namespace

void BroadcastDoubleKernel(detail::DoubleBinOp op,
                           const keel::f64 *HWY_RESTRICT a, keel::usize ar, keel::usize ac,
                           const keel::f64 *HWY_RESTRICT b, keel::usize br, keel::usize bc,
                           keel::f64 *HWY_RESTRICT out, keel::usize outR, keel::usize outC)
{
    switch (op) {
    case detail::DoubleBinOp::Plus:
        BroadcastDoubleImpl<OpPlus>(a, ar, ac, b, br, bc, out, outR, outC);
        break;
    case detail::DoubleBinOp::Minus:
        BroadcastDoubleImpl<OpMinus>(a, ar, ac, b, br, bc, out, outR, outC);
        break;
    case detail::DoubleBinOp::Times:
        BroadcastDoubleImpl<OpTimes>(a, ar, ac, b, br, bc, out, outR, outC);
        break;
    case detail::DoubleBinOp::Rdivide:
        BroadcastDoubleImpl<OpRdivide>(a, ar, ac, b, br, bc, out, outR, outC);
        break;
    }
}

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
                                 const keel::c64 *aScalarBase, keel::usize strideA,
                                 const keel::c64 *bScalarBase, keel::usize strideB,
                                 const void *aRaw, detail::ComplexOperandTag ta,
                                 const void *bRaw, detail::ComplexOperandTag tb,
                                 keel::usize baseIdx,
                                 hn::Vec<D> &orv, hn::Vec<D> &oiv)
{
    (void)aScalarBase;
    (void)bScalarBase;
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
bool complexSpanTypedHwy(const void *a, const void *b, keel::c64 *HWY_RESTRICT out, keel::usize n)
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
                                 nullptr, UnitA ? 1u : 0u,
                                 nullptr, UnitB ? 1u : 0u,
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
                           keel::c64 *HWY_RESTRICT out, keel::usize n)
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
                          keel::c64 *HWY_RESTRICT out, keel::usize n)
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
    // Fallback if both real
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
                       keel::c64 *HWY_RESTRICT out, keel::usize n)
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

void ComplexRealKernel(const keel::c64 *HWY_RESTRICT x, keel::f64 *HWY_RESTRICT out, keel::usize n)
{
    static_assert(sizeof(keel::c64) == 2 * sizeof(keel::f64));
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);
    const keel::f64 *xf = reinterpret_cast<const keel::f64 *>(x);
    keel::usize i = 0;
    for (; i + N <= n; i += N) {
        hn::Vec<decltype(d)> xr, xi;
        hn::LoadInterleaved2(d, xf + 2 * i, xr, xi);
        hn::StoreU(xr, d, out + i);
    }
    for (; i < n; ++i) out[i] = x[i].real();
}

void ComplexImagKernel(const keel::c64 *HWY_RESTRICT x, keel::f64 *HWY_RESTRICT out, keel::usize n)
{
    static_assert(sizeof(keel::c64) == 2 * sizeof(keel::f64));
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N = hn::Lanes(d);
    const keel::f64 *xf = reinterpret_cast<const keel::f64 *>(x);
    keel::usize i = 0;
    for (; i + N <= n; i += N) {
        hn::Vec<decltype(d)> xr, xi;
        hn::LoadInterleaved2(d, xf + 2 * i, xr, xi);
        hn::StoreU(xi, d, out + i);
    }
    for (; i < n; ++i) out[i] = x[i].imag();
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

// Matrix multiply (column-major). Three paths:
//
// * Single-pass register-tiling kernel for K ≤ 2*KC (small/medium K).
//   8×4 MR×NR tile of C kept in 8 YMM accumulators; the inner k loop
//   sweeps the whole [0, K) range, accumulating without touching C
//   memory until the final store. With K ≤ 512, the (i0, j0) tile's
//   working set still fits L1 well enough that L1-residency-of-B
//   doesn't pay for the extra C-tile Load+Store overhead of K-blocking.
//
// * K-blocked register-tiling kernel for K > 2*KC (large K).
//   Splits the inner k loop into KC-sized chunks. First chunk
//   zero-inits accumulators in registers; subsequent chunks Load
//   existing partial sums from C, accumulate, Store back.
//
//   Why K-blocking helps at large K: the inner k loop now touches an
//   A panel of MR×KC and a B panel of KC×NR. Sized KC=256, those
//   are 16 KB + 8 KB = 24 KB — fit in L1d (48 KB). For fixed
//   (j0, kb), sweeping i0 reuses the same B panel out of L1 across
//   M/MR iterations; without K-blocking, A panel for one (i0, j0)
//   alone is K×MR×8 = 64 KB at K=1024, already exceeding L1, so B
//   gets evicted between i0 iterations and re-fetched from L2/L3.
//   At 1024² this halves DRAM/L3 bandwidth on B, which is what was
//   capping throughput at 158 GF (vs 270 GF on the 512² case that
//   stays L2-resident even without K-blocking).
//
// * Original SAXPY-down-the-column path for the tail (rows below
//   M_body and cols past N_body) and for problems too small to tile.
//
// The two register-tile paths live in HWY_NOINLINE helpers to keep
// MSVC's inliner from sharing budget across them — when both bodies
// were inlined into one function, the K=512 single-pass case
// regressed 15% from MSVC running out of optimisation budget on the
// then-larger function (same cliff documented in
// feedback_fft_msvc_limits memory). Splitting into separate
// functions eliminated the regression.
//
// All numeric semantics match the original kernel: identical (j, k, i)
// reduction order so FMA rounding stays bit-identical between the
// two paths. On a square 512×512 mtimes the body covers the whole
// matrix (512 % 8 == 0, 512 % 4 == 0) so the tail path stays cold.

namespace {

constexpr keel::usize kMR = 8;   // rows per tile (fits 2 vec of 4 lanes)
constexpr keel::usize kNR = 4;   // cols per tile (4 outer-product accumulators)
constexpr keel::usize kKC = 256; // K-block — A panel + B panel fit L1

// Single-pass body: zero-init in registers, sweep all of K, store.
// Used for K ≤ 2*KC. Operates on the body region [0, M_body) × [0, N_body)
// — caller handles tail rows/cols via saxpyRange. Left inline (no
// HWY_NOINLINE) so MSVC matches the pre-K-blocking codegen exactly
// for small/medium K; only matmulKBlocked is forced NOINLINE to keep
// the inliner from regressing this path with the heavier K-blocked one.
void matmulSinglePass(const keel::f64 *HWY_RESTRICT a,
                                   const keel::f64 *HWY_RESTRICT b,
                                   keel::f64 *HWY_RESTRICT c,
                                   keel::usize M, keel::usize K,
                                   keel::usize M_body, keel::usize N_body)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize MR_HALF = hn::Lanes(d);

    for (keel::usize j0 = 0; j0 < N_body; j0 += kNR) {
        for (keel::usize i0 = 0; i0 < M_body; i0 += kMR) {
            keel::f64 *c_tile = c + i0;
            auto c00 = hn::Zero(d), c10 = hn::Zero(d);
            auto c01 = hn::Zero(d), c11 = hn::Zero(d);
            auto c02 = hn::Zero(d), c12 = hn::Zero(d);
            auto c03 = hn::Zero(d), c13 = hn::Zero(d);

            for (keel::usize k = 0; k < K; ++k) {
                const keel::f64 *a_col = a + k * M;
                const auto    a0 = hn::LoadU(d, a_col + i0);
                const auto    a1 = hn::LoadU(d, a_col + i0 + MR_HALF);
                const auto    b0 = hn::Set(d, b[(j0 + 0) * K + k]);
                const auto    b1 = hn::Set(d, b[(j0 + 1) * K + k]);
                const auto    b2 = hn::Set(d, b[(j0 + 2) * K + k]);
                const auto    b3 = hn::Set(d, b[(j0 + 3) * K + k]);

                c00 = hn::MulAdd(a0, b0, c00);
                c10 = hn::MulAdd(a1, b0, c10);
                c01 = hn::MulAdd(a0, b1, c01);
                c11 = hn::MulAdd(a1, b1, c11);
                c02 = hn::MulAdd(a0, b2, c02);
                c12 = hn::MulAdd(a1, b2, c12);
                c03 = hn::MulAdd(a0, b3, c03);
                c13 = hn::MulAdd(a1, b3, c13);
            }

            hn::StoreU(c00, d, c_tile + (j0 + 0) * M);
            hn::StoreU(c10, d, c_tile + (j0 + 0) * M + MR_HALF);
            hn::StoreU(c01, d, c_tile + (j0 + 1) * M);
            hn::StoreU(c11, d, c_tile + (j0 + 1) * M + MR_HALF);
            hn::StoreU(c02, d, c_tile + (j0 + 2) * M);
            hn::StoreU(c12, d, c_tile + (j0 + 2) * M + MR_HALF);
            hn::StoreU(c03, d, c_tile + (j0 + 3) * M);
            hn::StoreU(c13, d, c_tile + (j0 + 3) * M + MR_HALF);
        }
    }
}

// K-blocked body. First k-block zero-inits + accumulates KC; subsequent
// k-blocks Load existing partial sums + accumulate + Store back.
// Used for K > 2*KC. Same body region contract as matmulSinglePass.
HWY_NOINLINE void matmulKBlocked(const keel::f64 *HWY_RESTRICT a,
                                 const keel::f64 *HWY_RESTRICT b,
                                 keel::f64 *HWY_RESTRICT c,
                                 keel::usize M, keel::usize K,
                                 keel::usize M_body, keel::usize N_body)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize MR_HALF = hn::Lanes(d);

    // First k-block: k in [0, KC). Zero-init accumulators, store at end.
    for (keel::usize j0 = 0; j0 < N_body; j0 += kNR) {
        for (keel::usize i0 = 0; i0 < M_body; i0 += kMR) {
            keel::f64 *c_tile = c + i0;
            auto c00 = hn::Zero(d), c10 = hn::Zero(d);
            auto c01 = hn::Zero(d), c11 = hn::Zero(d);
            auto c02 = hn::Zero(d), c12 = hn::Zero(d);
            auto c03 = hn::Zero(d), c13 = hn::Zero(d);

            for (keel::usize k = 0; k < kKC; ++k) {
                const keel::f64 *a_col = a + k * M;
                const auto    a0 = hn::LoadU(d, a_col + i0);
                const auto    a1 = hn::LoadU(d, a_col + i0 + MR_HALF);
                const auto    b0 = hn::Set(d, b[(j0 + 0) * K + k]);
                const auto    b1 = hn::Set(d, b[(j0 + 1) * K + k]);
                const auto    b2 = hn::Set(d, b[(j0 + 2) * K + k]);
                const auto    b3 = hn::Set(d, b[(j0 + 3) * K + k]);

                c00 = hn::MulAdd(a0, b0, c00);
                c10 = hn::MulAdd(a1, b0, c10);
                c01 = hn::MulAdd(a0, b1, c01);
                c11 = hn::MulAdd(a1, b1, c11);
                c02 = hn::MulAdd(a0, b2, c02);
                c12 = hn::MulAdd(a1, b2, c12);
                c03 = hn::MulAdd(a0, b3, c03);
                c13 = hn::MulAdd(a1, b3, c13);
            }

            hn::StoreU(c00, d, c_tile + (j0 + 0) * M);
            hn::StoreU(c10, d, c_tile + (j0 + 0) * M + MR_HALF);
            hn::StoreU(c01, d, c_tile + (j0 + 1) * M);
            hn::StoreU(c11, d, c_tile + (j0 + 1) * M + MR_HALF);
            hn::StoreU(c02, d, c_tile + (j0 + 2) * M);
            hn::StoreU(c12, d, c_tile + (j0 + 2) * M + MR_HALF);
            hn::StoreU(c03, d, c_tile + (j0 + 3) * M);
            hn::StoreU(c13, d, c_tile + (j0 + 3) * M + MR_HALF);
        }
    }

    // Subsequent k-blocks: k in [k0, k_hi). Load existing C tile,
    // accumulate, store back. B[kb..kb+KC, j0..j0+3] stays L1-resident
    // across the M/MR i0 sweep — the access pattern that makes
    // K-blocking pay off.
    for (keel::usize k0 = kKC; k0 < K; k0 += kKC) {
        const keel::usize k_hi = (k0 + kKC < K) ? k0 + kKC : K;

        for (keel::usize j0 = 0; j0 < N_body; j0 += kNR) {
            for (keel::usize i0 = 0; i0 < M_body; i0 += kMR) {
                keel::f64 *c_tile = c + i0;
                auto c00 = hn::LoadU(d, c_tile + (j0 + 0) * M);
                auto c10 = hn::LoadU(d, c_tile + (j0 + 0) * M + MR_HALF);
                auto c01 = hn::LoadU(d, c_tile + (j0 + 1) * M);
                auto c11 = hn::LoadU(d, c_tile + (j0 + 1) * M + MR_HALF);
                auto c02 = hn::LoadU(d, c_tile + (j0 + 2) * M);
                auto c12 = hn::LoadU(d, c_tile + (j0 + 2) * M + MR_HALF);
                auto c03 = hn::LoadU(d, c_tile + (j0 + 3) * M);
                auto c13 = hn::LoadU(d, c_tile + (j0 + 3) * M + MR_HALF);

                for (keel::usize k = k0; k < k_hi; ++k) {
                    const keel::f64 *a_col = a + k * M;
                    const auto    a0 = hn::LoadU(d, a_col + i0);
                    const auto    a1 = hn::LoadU(d, a_col + i0 + MR_HALF);
                    const auto    b0 = hn::Set(d, b[(j0 + 0) * K + k]);
                    const auto    b1 = hn::Set(d, b[(j0 + 1) * K + k]);
                    const auto    b2 = hn::Set(d, b[(j0 + 2) * K + k]);
                    const auto    b3 = hn::Set(d, b[(j0 + 3) * K + k]);

                    c00 = hn::MulAdd(a0, b0, c00);
                    c10 = hn::MulAdd(a1, b0, c10);
                    c01 = hn::MulAdd(a0, b1, c01);
                    c11 = hn::MulAdd(a1, b1, c11);
                    c02 = hn::MulAdd(a0, b2, c02);
                    c12 = hn::MulAdd(a1, b2, c12);
                    c03 = hn::MulAdd(a0, b3, c03);
                    c13 = hn::MulAdd(a1, b3, c13);
                }

                hn::StoreU(c00, d, c_tile + (j0 + 0) * M);
                hn::StoreU(c10, d, c_tile + (j0 + 0) * M + MR_HALF);
                hn::StoreU(c01, d, c_tile + (j0 + 1) * M);
                hn::StoreU(c11, d, c_tile + (j0 + 1) * M + MR_HALF);
                hn::StoreU(c02, d, c_tile + (j0 + 2) * M);
                hn::StoreU(c12, d, c_tile + (j0 + 2) * M + MR_HALF);
                hn::StoreU(c03, d, c_tile + (j0 + 3) * M);
                hn::StoreU(c13, d, c_tile + (j0 + 3) * M + MR_HALF);
            }
        }
    }
}

} // namespace

void MatmulLoop(const keel::f64 *HWY_RESTRICT a, const keel::f64 *HWY_RESTRICT b,
                keel::f64 *HWY_RESTRICT c, keel::usize M, keel::usize N, keel::usize K)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize lanes = hn::Lanes(d);

    // Helper: SAXPY-down-column path for an arbitrary [j_lo, j_hi) col
    // range and an arbitrary [i_lo, i_hi) row range. Used for the tail
    // and for problems too small (or wrong vector width) for the
    // 8×4 register tile.
    auto saxpyRange = [&](keel::usize i_lo, keel::usize i_hi,
                          keel::usize j_lo, keel::usize j_hi) {
        for (keel::usize j = j_lo; j < j_hi; ++j) {
            keel::f64 *c_col = c + j * M;
            {
                const auto zero = hn::Zero(d);
                keel::usize i = i_lo;
                for (; i + lanes <= i_hi; i += lanes) hn::StoreU(zero, d, c_col + i);
                for (; i < i_hi; ++i) c_col[i] = 0.0;
            }
            for (keel::usize k = 0; k < K; ++k) {
                const keel::f64 bkj = b[j * K + k];
                const auto vb = hn::Set(d, bkj);
                const keel::f64 *a_col = a + k * M;
                keel::usize i = i_lo;
                for (; i + lanes <= i_hi; i += lanes) {
                    const auto va = hn::LoadU(d, a_col + i);
                    const auto vc = hn::LoadU(d, c_col + i);
                    hn::StoreU(hn::MulAdd(va, vb, vc), d, c_col + i);
                }
                for (; i < i_hi; ++i) c_col[i] += bkj * a_col[i];
            }
        }
    };

    // Lanes other than 4 (e.g. SSE2 = 2 doubles, AVX-512 = 8) need a
    // different MR. For those targets just use the SAXPY path — the
    // 8×4 tile sized for AVX2 wouldn't keep the registers busy on
    // narrower SIMD or would overflow them on wider.
    if (lanes != 4 || M < kMR || N < kNR) {
        saxpyRange(0, M, 0, N);
        return;
    }

    const keel::usize M_body = (M / kMR) * kMR;
    const keel::usize N_body = (N / kNR) * kNR;

    // Pick the body specialisation. Empirical break-even on Arrow Lake
    // (AVX2 + MSVC + Highway): K=512 ties, K=1024 K-blocked is 1.7×
    // faster, K=2048 is 2.5× faster.
    if (K <= 2 * kKC)
        matmulSinglePass(a, b, c, M, K, M_body, N_body);
    else
        matmulKBlocked(a, b, c, M, K, M_body, N_body);

    // Tail rows (i in [M_body, M)) for the body cols. saxpyRange
    // does its own zero-and-accumulate over full K, independent of
    // the body's K-block sweep — its writes go to disjoint C rows.
    if (M_body < M)
        saxpyRange(M_body, M, 0, N_body);
    // Tail cols (j in [N_body, N)) for all rows.
    if (N_body < N)
        saxpyRange(0, M, N_body, N);
}

} // namespace HWY_NAMESPACE
} // namespace numkit::ops
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace numkit::ops::detail {

HWY_EXPORT(PlusLoop);
HWY_EXPORT(MinusLoop);
HWY_EXPORT(TimesLoop);
HWY_EXPORT(RdivideLoop);
HWY_EXPORT(BroadcastDoubleKernel);
HWY_EXPORT(ComplexSpanKernel);
HWY_EXPORT(ComplexConjKernel);
HWY_EXPORT(ComplexRealKernel);
HWY_EXPORT(ComplexImagKernel);
HWY_EXPORT(ComplexRealToSingleKernel);
HWY_EXPORT(MatmulLoop);

// Each dispatcher wraps the per-target SIMD body in a parallel_for so
// big arrays split across worker threads. Each thread calls the same
// per-target loop on its disjoint [start, end) slice — output buffers
// don't overlap, so per-element semantics are bit-identical to the
// single-threaded path. Below kCheapElementwiseThreshold (and on builds
// without NUMKIT_WITH_THREADS) parallel_for runs `fn(0, n)` directly,
// preserving the prior fast path.

// One global sfence per dispatcher call (rather than per parallel
// chunk) keeps the cost amortised across the whole kernel. NT
// stores are weakly ordered; without the fence, a subsequent
// load might see stale data. On non-x86 (and on architectures
// where Highway's Stream falls back to a normal store) FlushStream
// is a no-op.

void plusLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    // Small native arrays delegate to the shared scalar kernel (binary_scalar.cpp)
    // rather than an inline loop: one body shared with the portable fallback
    // (can't drift), and living in a lambda-free TU it auto-vectorizes regardless
    // of the worker capture below — beating the HWY_DYNAMIC_DISPATCH indirect call
    // at cache-resident N (see bugs/ops/cheap-elementwise-simd-small-n).
    if (n < numkit::detail::kSimdInlineThreshold) {
        plusScalar(a, b, out, n);
        return;
    }
    numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(PlusLoop)(a + s, b + s, out + s, e - s);
        }, numkit::detail::kElementwiseMaxWorkers);
    hwy::FlushStream();
}

void minusLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    if (n < numkit::detail::kSimdInlineThreshold) {   // delegate (see plusLoop)
        minusScalar(a, b, out, n);
        return;
    }
    numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(MinusLoop)(a + s, b + s, out + s, e - s);
        }, numkit::detail::kElementwiseMaxWorkers);
    hwy::FlushStream();
}

void timesLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    if (n < numkit::detail::kSimdInlineThreshold) {   // delegate (see plusLoop)
        timesScalar(a, b, out, n);
        return;
    }
    numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(TimesLoop)(a + s, b + s, out + s, e - s);
        }, numkit::detail::kElementwiseMaxWorkers);
    hwy::FlushStream();
}

void rdivideLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    if (n < numkit::detail::kSimdInlineThreshold) {   // delegate (see plusLoop)
        rdivideScalar(a, b, out, n);
        return;
    }
    numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(RdivideLoop)(a + s, b + s, out + s, e - s);
        }, numkit::detail::kElementwiseMaxWorkers);
    hwy::FlushStream();
}

void broadcastDoubleLoop(DoubleBinOp op,
                         const keel::f64 *a, keel::usize ar, keel::usize ac,
                         const keel::f64 *b, keel::usize br, keel::usize bc,
                         keel::f64 *out, keel::usize outR, keel::usize outC)
{
    const keel::usize total = outR * outC;
    if (total == 0) return;
    const bool aScalar = (ar == 1u && ac == 1u);
    const bool bScalar = (br == 1u && bc == 1u);
    if (total >= numkit::detail::kCheapElementwiseThreshold && (aScalar || bScalar)) {
        numkit::detail::parallel_for(total, numkit::detail::kCheapElementwiseThreshold,
            [=](keel::usize s, keel::usize e) {
                const keel::usize len = e - s;
                const keel::f64 *aSub = aScalar ? a : (a + s);
                const keel::usize arSub = aScalar ? 1u : len;
                const keel::f64 *bSub = bScalar ? b : (b + s);
                const keel::usize brSub = bScalar ? 1u : len;
                HWY_DYNAMIC_DISPATCH(BroadcastDoubleKernel)(
                    op, aSub, arSub, 1u, bSub, brSub, 1u, out + s, len, 1u);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return;
    }
    if (total >= numkit::detail::kCheapElementwiseThreshold && outC >= 6u) {
        numkit::detail::parallel_for(outC, 2u,
            [=](keel::usize c0, keel::usize c1) {
                const keel::usize lenC = c1 - c0;
                const keel::f64 *aSub = (ac == 1u) ? a : (a + c0 * ar);
                const keel::usize acSub = (ac == 1u) ? 1u : lenC;
                const keel::f64 *bSub = (bc == 1u) ? b : (b + c0 * br);
                const keel::usize bcSub = (bc == 1u) ? 1u : lenC;
                HWY_DYNAMIC_DISPATCH(BroadcastDoubleKernel)(
                    op, aSub, ar, acSub, bSub, br, bcSub, out + c0 * outR, outR, lenC);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return;
    }
    HWY_DYNAMIC_DISPATCH(BroadcastDoubleKernel)(op, a, ar, ac, b, br, bc, out, outR, outC);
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
    if (n < kCxElemParallelThreshold) {
        HWY_DYNAMIC_DISPATCH(ComplexRealKernel)(x, out, n);
        return;
    }
    numkit::detail::parallel_for(n, kCxElemParallelThreshold,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(ComplexRealKernel)(x + s, out + s, e - s);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void complexImagLoop(const keel::c64 *x, keel::f64 *out, keel::usize n)
{
    if (n < kCxElemParallelThreshold) {
        HWY_DYNAMIC_DISPATCH(ComplexImagKernel)(x, out, n);
        return;
    }
    numkit::detail::parallel_for(n, kCxElemParallelThreshold,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(ComplexImagKernel)(x + s, out + s, e - s);
        },
        numkit::detail::kElementwiseMaxWorkers);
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

// Thresholds for parallel matmul. Below either the column count or the total
// multiply-add work (M * N * K), thread-pool wake/join overhead dwarfs the
// compute (e.g. 2x2 * 2x64 has N = 64 but only 256 FLOPs).
inline constexpr keel::usize kMatmulParallelThreshold = 32;
inline constexpr keel::usize kMatmulParallelWorkThreshold = 131072;

void matmulDoubleLoopSerial(const keel::f64 *a, const keel::f64 *b, keel::f64 *c,
                            keel::usize M, keel::usize N, keel::usize K)
{
    HWY_DYNAMIC_DISPATCH(MatmulLoop)(a, b, c, M, N, K);
}

void matmulDoubleLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *c,
                      keel::usize M, keel::usize N, keel::usize K)
{
    // Outer loop is over columns of C. Each output column is computed
    // from A (read-only) and one column of B; columns are independent,
    // so partitioning [0, N) across workers parallelises the kernel
    // with zero synchronisation. B and C pointers are advanced to the
    // worker's column range (column-major: stride K for B, M for C).
    //
    // The per-target SIMD loop below handles the inner SAXPY; here we
    // just slice the work. Below the column or total-work threshold we
    // skip the pool entirely.
    const bool smallWork = (M == 0 || K == 0)
        || (M <= kMatmulParallelWorkThreshold && K <= kMatmulParallelWorkThreshold
            && N < (kMatmulParallelWorkThreshold + (M * K) - 1) / (M * K));
    if (N < kMatmulParallelThreshold || smallWork) {
        HWY_DYNAMIC_DISPATCH(MatmulLoop)(a, b, c, M, N, K);
        return;
    }
    numkit::detail::parallel_for(N, kMatmulParallelThreshold,
        [=](keel::usize j_start, keel::usize j_end) {
            HWY_DYNAMIC_DISPATCH(MatmulLoop)(
                a,
                b + j_start * K,
                c + j_start * M,
                M, j_end - j_start, K);
        });
}

} // namespace numkit::ops::detail

#endif // HWY_ONCE
