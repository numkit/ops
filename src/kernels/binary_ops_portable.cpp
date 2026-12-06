// toolboxes/builtin/src/lang/operators/backends/binary_ops_portable.cpp
//
// Scalar reference inner loops for plus / minus / times / rdivide on
// real double arrays. Compiled when NUMKIT_WITH_SIMD=OFF. The
// Highway-dispatched variant lives in binary_ops_highway.cpp.

#include <keel/atomic.h>
#include <keel/core.h>
#include <numkit/ops/binary_ops.hpp>
#include <numkit/ops/parallel_for.hpp>


namespace numkit::ops::detail {

// plus/minus/times/rdivide forward to the shared scalar bodies in
// binary_scalar.cpp so this fallback and the Highway small-N gate are one
// definition (can't drift) — see bugs/ops/cheap-elementwise-simd-small-n.
void plusLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    plusScalar(a, b, out, n);
}

void minusLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    minusScalar(a, b, out, n);
}

void timesLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    timesScalar(a, b, out, n);
}

void rdivideLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n)
{
    rdivideScalar(a, b, out, n);
}

namespace {

template <class Op>
void broadcastDoublePortable(Op op,
                             const keel::f64 *a, keel::usize ar, keel::usize ac,
                             const keel::f64 *b, keel::usize br, keel::usize bc,
                             keel::f64 *out, keel::usize outR, keel::usize outC)
{
    if (ar == outR && br == outR) {
        for (keel::usize c = 0; c < outC; ++c) {
            const keel::f64 *aCol = a + ((ac == 1) ? 0 : c * outR);
            const keel::f64 *bCol = b + ((bc == 1) ? 0 : c * outR);
            keel::f64 *dCol = out + c * outR;
            for (keel::usize i = 0; i < outR; ++i) dCol[i] = op(aCol[i], bCol[i]);
        }
    } else if (ar == outR && br == 1) {
        for (keel::usize c = 0; c < outC; ++c) {
            const keel::f64 *aCol = a + ((ac == 1) ? 0 : c * outR);
            const keel::f64 sb = b[(bc == 1) ? 0 : c];
            keel::f64 *dCol = out + c * outR;
            for (keel::usize i = 0; i < outR; ++i) dCol[i] = op(aCol[i], sb);
        }
    } else if (ar == 1 && br == outR) {
        for (keel::usize c = 0; c < outC; ++c) {
            const keel::f64 sa = a[(ac == 1) ? 0 : c];
            const keel::f64 *bCol = b + ((bc == 1) ? 0 : c * outR);
            keel::f64 *dCol = out + c * outR;
            for (keel::usize i = 0; i < outR; ++i) dCol[i] = op(sa, bCol[i]);
        }
    } else {
        for (keel::usize c = 0; c < outC; ++c)
            out[c] = op(a[(ac == 1) ? 0 : c], b[(bc == 1) ? 0 : c]);
    }
}

} // namespace

void broadcastDoubleLoop(DoubleBinOp op,
                         const keel::f64 *a, keel::usize ar, keel::usize ac,
                         const keel::f64 *b, keel::usize br, keel::usize bc,
                         keel::f64 *out, keel::usize outR, keel::usize outC)
{
    const keel::usize total = outR * outC;
    if (total == 0) return;
    auto runChunk = [=](keel::usize c0, keel::usize c1) {
        const keel::usize lenC = c1 - c0;
        const keel::f64 *aSub = (ac == 1u) ? a : (a + c0 * ar);
        const keel::usize acSub = (ac == 1u) ? 1u : lenC;
        const keel::f64 *bSub = (bc == 1u) ? b : (b + c0 * br);
        const keel::usize bcSub = (bc == 1u) ? 1u : lenC;
        keel::f64 *oSub = out + c0 * outR;
        switch (op) {
        case DoubleBinOp::Plus:
            broadcastDoublePortable([](keel::f64 x, keel::f64 y) { return x + y; }, aSub, ar, acSub, bSub, br, bcSub, oSub, outR, lenC);
            break;
        case DoubleBinOp::Minus:
            broadcastDoublePortable([](keel::f64 x, keel::f64 y) { return x - y; }, aSub, ar, acSub, bSub, br, bcSub, oSub, outR, lenC);
            break;
        case DoubleBinOp::Times:
            broadcastDoublePortable([](keel::f64 x, keel::f64 y) { return x * y; }, aSub, ar, acSub, bSub, br, bcSub, oSub, outR, lenC);
            break;
        case DoubleBinOp::Rdivide:
            broadcastDoublePortable([](keel::f64 x, keel::f64 y) { return x / y; }, aSub, ar, acSub, bSub, br, bcSub, oSub, outR, lenC);
            break;
        }
    };
    const keel::usize thresh = (total >= numkit::detail::kCheapElementwiseThreshold && outC >= 6u) ? 2u : (outC + 1u);
    numkit::detail::parallel_for(outC, thresh, runChunk, numkit::detail::kElementwiseMaxWorkers);
}

namespace {

inline keel::c64 readComplexElemPortable(const void *p, ComplexOperandTag t, keel::usize idx) noexcept
{
    switch (t) {
    case ComplexOperandTag::Complex: return static_cast<const keel::c64 *>(p)[idx];
    case ComplexOperandTag::Double:  return keel::c64(static_cast<const keel::f64 *>(p)[idx], 0.0);
    case ComplexOperandTag::Single:  return keel::c64(keel::as<keel::f64>(static_cast<const keel::f32 *>(p)[idx]), 0.0);
    }
    return keel::c64(0.0, 0.0);
}

inline const void *advanceComplexOperandPtr(const void *p, ComplexOperandTag t, keel::usize off) noexcept
{
    switch (t) {
    case ComplexOperandTag::Complex: return static_cast<const keel::c64 *>(p) + off;
    case ComplexOperandTag::Double:  return static_cast<const keel::f64 *>(p) + off;
    case ComplexOperandTag::Single:  return static_cast<const keel::f32 *>(p) + off;
    }
    return p;
}

inline keel::c64 evalComplexBinOpPortable(ComplexBinOp op, keel::c64 x, keel::c64 y) noexcept
{
    switch (op) {
    case ComplexBinOp::Plus:    return x + y;
    case ComplexBinOp::Minus:   return x - y;
    case ComplexBinOp::Times:   return x * y;
    case ComplexBinOp::Rdivide: return x / y;
    }
    return keel::c64(0.0, 0.0);
}

} // namespace

bool complexSpanLoop(ComplexBinOp op,
                     const void *a, ComplexOperandTag ta, keel::usize strideA,
                     const void *b, ComplexOperandTag tb, keel::usize strideB,
                     keel::c64 *out, keel::usize n)
{
    bool hasImag = false;
    for (keel::usize i = 0; i < n; ++i) {
        const keel::c64 va = readComplexElemPortable(a, ta, strideA == 0u ? 0u : i);
        const keel::c64 vb = readComplexElemPortable(b, tb, strideB == 0u ? 0u : i);
        const keel::c64 v  = evalComplexBinOpPortable(op, va, vb);
        if (v.imag() != 0.0) hasImag = true;
        out[i] = v;
    }
    return hasImag;
}

bool broadcastComplexLoop(ComplexBinOp op,
                          const void *a, ComplexOperandTag ta, keel::usize ar, keel::usize ac,
                          const void *b, ComplexOperandTag tb, keel::usize br, keel::usize bc,
                          keel::c64 *out, keel::usize outR, keel::usize outC)
{
    const keel::usize total = outR * outC;
    if (total == 0) return false;
    const bool aScalar = (ar == 1u && ac == 1u);
    const bool bScalar = (br == 1u && bc == 1u);
    if ((ar == outR && ac == outC && br == outR && bc == outC) || aScalar || bScalar) {
        keel::Atomic<keel::u8> anyImag(0u);
        numkit::detail::parallel_for(total, numkit::detail::kCheapElementwiseThreshold / 2u,
            [&](keel::usize s, keel::usize e) {
                const void *aSub = aScalar ? a : advanceComplexOperandPtr(a, ta, s);
                const void *bSub = bScalar ? b : advanceComplexOperandPtr(b, tb, s);
                const bool chunkImag = complexSpanLoop(
                    op, aSub, ta, aScalar ? 0u : 1u, bSub, tb, bScalar ? 0u : 1u, out + s, e - s);
                if (chunkImag && anyImag.load(keel::MemoryOrder::Relaxed) == 0u)
                    anyImag.store(1u, keel::MemoryOrder::Relaxed);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return anyImag.load(keel::MemoryOrder::Relaxed) != 0u;
    }
    keel::Atomic<keel::u8> anyImag(0u);
    const keel::usize thresh = (total >= numkit::detail::kCheapElementwiseThreshold / 2u && outC >= 4u) ? 2u : (outC + 1u);
    numkit::detail::parallel_for(outC, thresh,
        [&](keel::usize c0, keel::usize c1) {
            bool localImag = false;
            for (keel::usize c = c0; c < c1; ++c) {
                const keel::usize aColOff = (ac == 1u) ? 0u : (c * ar);
                const keel::usize bColOff = (bc == 1u) ? 0u : (c * br);
                const void *aCol = advanceComplexOperandPtr(a, ta, aColOff);
                const void *bCol = advanceComplexOperandPtr(b, tb, bColOff);
                if (complexSpanLoop(op, aCol, ta, (ar == 1u && outR > 1u) ? 0u : 1u,
                                    bCol, tb, (br == 1u && outR > 1u) ? 0u : 1u,
                                    out + c * outR, outR))
                    localImag = true;
            }
            if (localImag && anyImag.load(keel::MemoryOrder::Relaxed) == 0u)
                anyImag.store(1u, keel::MemoryOrder::Relaxed);
        },
        numkit::detail::kElementwiseMaxWorkers);
    return anyImag.load(keel::MemoryOrder::Relaxed) != 0u;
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
    keel::Atomic<keel::u8> anyImag(0u);
    numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold / 2u,
        [&](keel::usize s, keel::usize e) {
            bool localImag = false;
            for (keel::usize i = s; i < e; ++i) {
                const keel::c64 v = keel::conj(x[i]);
                if (v.imag() != 0.0) localImag = true;
                out[i] = v;
            }
            if (localImag && anyImag.load(keel::MemoryOrder::Relaxed) == 0u)
                anyImag.store(1u, keel::MemoryOrder::Relaxed);
        },
        numkit::detail::kElementwiseMaxWorkers);
    return anyImag.load(keel::MemoryOrder::Relaxed) != 0u;
}

void complexRealLoop(const keel::c64 *x, keel::f64 *out, keel::usize n)
{
    numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold / 2u,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) out[i] = x[i].real();
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void complexImagLoop(const keel::c64 *x, keel::f64 *out, keel::usize n)
{
    numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold / 2u,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) out[i] = x[i].imag();
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void complexRealToSingleLoop(const keel::c64 *x, keel::f32 *out, keel::usize n)
{
    numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold / 2u,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) out[i] = keel::as<keel::f32>(x[i].real());
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void matmulDoubleLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *c,
                      keel::usize M, keel::usize N, keel::usize K)
{
    // SAXPY over columns of A — the scalar reference implementation
    // shares the loop order (j, k, i) with the SIMD backend so any
    // difference in output comes purely from FMA vs mul+add, not from
    // reduction-order changes.
    for (keel::usize j = 0; j < N; ++j) {
        keel::f64 *c_col = c + j * M;
        for (keel::usize i = 0; i < M; ++i) c_col[i] = 0.0;
        for (keel::usize k = 0; k < K; ++k) {
            const keel::f64 bkj = b[j * K + k];
            const keel::f64 *a_col = a + k * M;
            for (keel::usize i = 0; i < M; ++i)
                c_col[i] += bkj * a_col[i];
        }
    }
}

void matmulDoubleLoopSerial(const keel::f64 *a, const keel::f64 *b, keel::f64 *c,
                            keel::usize M, keel::usize N, keel::usize K)
{
    matmulDoubleLoop(a, b, c, M, N, K);
}

} // namespace numkit::ops::detail
