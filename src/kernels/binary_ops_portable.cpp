// toolboxes/builtin/src/lang/operators/backends/binary_ops_portable.cpp
//
// Scalar reference inner loops for plus / minus / times / rdivide on
// real double arrays. Compiled when NUMKIT_WITH_SIMD=OFF. The
// Highway-dispatched variant lives in binary_ops_highway.cpp.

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

bool complexPlusLoop(const keel::c64 *a, const keel::c64 *b, keel::c64 *out, keel::usize n)
{
    bool hasImag = false;
    for (keel::usize i = 0; i < n; ++i) {
        const keel::c64 v = a[i] + b[i];
        if (v.imag() != 0.0) hasImag = true;
        out[i] = v;
    }
    return hasImag;
}

bool complexMinusLoop(const keel::c64 *a, const keel::c64 *b, keel::c64 *out, keel::usize n)
{
    bool hasImag = false;
    for (keel::usize i = 0; i < n; ++i) {
        const keel::c64 v = a[i] - b[i];
        if (v.imag() != 0.0) hasImag = true;
        out[i] = v;
    }
    return hasImag;
}

bool complexTimesLoop(const keel::c64 *a, const keel::c64 *b, keel::c64 *out, keel::usize n)
{
    bool hasImag = false;
    for (keel::usize i = 0; i < n; ++i) {
        const keel::c64 v = a[i] * b[i];
        if (v.imag() != 0.0) hasImag = true;
        out[i] = v;
    }
    return hasImag;
}

bool complexConjLoop(const keel::c64 *x, keel::c64 *out, keel::usize n)
{
    bool hasImag = false;
    for (keel::usize i = 0; i < n; ++i) {
        const keel::c64 v = keel::conj(x[i]);
        if (v.imag() != 0.0) hasImag = true;
        out[i] = v;
    }
    return hasImag;
}

void complexRealLoop(const keel::c64 *x, keel::f64 *out, keel::usize n)
{
    for (keel::usize i = 0; i < n; ++i) out[i] = x[i].real();
}

void complexImagLoop(const keel::c64 *x, keel::f64 *out, keel::usize n)
{
    for (keel::usize i = 0; i < n; ++i) out[i] = x[i].imag();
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
