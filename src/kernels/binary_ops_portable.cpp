// ops/src/kernels/binary_ops_portable.cpp
//
// Portable fallback when NUMKIT_WITH_SIMD=OFF. Real elementwise, broadcast,
// real/imag extraction, and GEMM loops delegate to keel::vmath and keel::linalg::blas.

#include <keel/atomic.h>
#include <keel/core.h>
#include <keel/linalg/blas3.h>
#include <keel/vmath.h>
#include <numkit/ops/binary_ops.hpp>
#include <numkit/ops/parallel_for.hpp>

namespace numkit::ops::detail {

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
    keel::vmath::real<keel::c64>(x, out, n);
}

void complexImagLoop(const keel::c64 *x, keel::f64 *out, keel::usize n)
{
    keel::vmath::imag<keel::c64>(x, out, n);
}

void complexRealToSingleLoop(const keel::c64 *x, keel::f32 *out, keel::usize n)
{
    numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold / 2u,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) out[i] = keel::as<keel::f32>(x[i].real());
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
