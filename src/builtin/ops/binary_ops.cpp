// src/builtin/src/ops/binary_ops.cpp

#include <keel/atomic.h>
#include <keel/core.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/math.h>
#include <keel/vmath.h>
#include <numkit/builtin/ops.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <numkit/ops/helpers.hpp>
#include <numkit/ops/blas3.hpp>
#include <numkit/ops/la_solve.hpp>
#include <numkit/ops/binary_ops.hpp>
#include <numkit/ops/compare.hpp>
#include <numkit/linalg/eig.hpp>


#include "binary_ops_detail.hpp"

namespace numkit::builtin {

namespace {

template <class ScalarOp>
Value binaryDoubleFast(const Value &a, const Value &b, ops::detail::DoubleBinOp op,
                       ScalarOp scalarOp, keel::Allocator *p)
{
    if (a.isScalar() && b.isScalar())
        return Value::scalar(scalarOp(a.toScalar(), b.toScalar()), p);
    if (sameShapeDoubleFastPath(a, b)) {
        auto r = createLikeUninit(a, ValueType::DOUBLE, p);
        const keel::f64 *da = a.doubleData();
        const keel::f64 *db = b.doubleData();
        keel::f64 *dst = r.doubleDataMut();
        const keel::usize n = a.numel();
        switch (op) {
        case ops::detail::DoubleBinOp::Plus:    ops::detail::plusLoop(da, db, dst, n);    break;
        case ops::detail::DoubleBinOp::Minus:   ops::detail::minusLoop(da, db, dst, n);   break;
        case ops::detail::DoubleBinOp::Times:   ops::detail::timesLoop(da, db, dst, n);   break;
        case ops::detail::DoubleBinOp::Rdivide: ops::detail::rdivideLoop(da, db, dst, n); break;
        }
        return r;
    }
    Dims outD;
    validateBroadcastDimsOrThrow(a, b, outD, "line 332");
    if (outD.numel() == 0u)
        return createForDims(outD, ValueType::DOUBLE, p);
    const CoalescedBroadcastND cb = coalesceBroadcastND(a.dims(), b.dims(), outD);
    if (cb.ndim <= 2) {
        keel::usize outR = 1u, outC = 1u;
        keel::usize effAR = 1u, effAC = 1u;
        keel::usize effBR = 1u, effBC = 1u;
        if (cb.ndim == 1) {
            outR  = cb.dim[0];
            effAR = (cb.strideA[0] == 1u) ? outR : 1u;
            effBR = (cb.strideB[0] == 1u) ? outR : 1u;
        } else if (cb.ndim == 2) {
            outR  = cb.dim[0];
            outC  = cb.dim[1];
            effAR = (cb.strideA[0] == 1u) ? outR : 1u;
            effAC = (cb.strideA[1] == 0u) ? 1u : outC;
            effBR = (cb.strideB[0] == 1u) ? outR : 1u;
            effBC = (cb.strideB[1] == 0u) ? 1u : outC;
        }
        auto r = createForDimsUninit(outD, ValueType::DOUBLE, p);
        ops::detail::broadcastDoubleLoop(op, a.doubleData(), effAR, effAC,
                                         b.doubleData(), effBR, effBC,
                                         r.doubleDataMut(), outR, outC);
        return r;
    }
    auto r = createForDimsUninit(outD, ValueType::DOUBLE, p);
    runCoalescedBroadcast(a.doubleData(), a.dims(),
                          b.doubleData(), b.dims(),
                          r.doubleDataMut(), outD, scalarOp);
    return r;
}

inline bool tryGetComplexOperandRaw(const Value &v, const void *&ptr,
                                    ops::detail::ComplexOperandTag &tag) noexcept
{
    if (v.isComplex()) {
        ptr = v.complexData();
        tag = ops::detail::ComplexOperandTag::Complex;
        return true;
    }
    if (v.type() == ValueType::DOUBLE) {
        ptr = v.doubleData();
        tag = ops::detail::ComplexOperandTag::Double;
        return true;
    }
    if (v.type() == ValueType::SINGLE) {
        ptr = v.singleData();
        tag = ops::detail::ComplexOperandTag::Single;
        return true;
    }
    return false;
}

inline const void *advanceComplexRaw(const void *p, ops::detail::ComplexOperandTag t, keel::usize off) noexcept
{
    switch (t) {
    case ops::detail::ComplexOperandTag::Complex: return static_cast<const keel::c64 *>(p) + off;
    case ops::detail::ComplexOperandTag::Double:  return static_cast<const keel::f64 *>(p) + off;
    case ops::detail::ComplexOperandTag::Single:  return static_cast<const keel::f32 *>(p) + off;
    }
    return p;
}

template <class ScalarOp>
Value binaryComplexFast(const Value &a, const Value &b, ops::detail::ComplexBinOp op,
                        ScalarOp scalarOp, keel::Allocator *p)
{
    const bool outSingle = a.isSingleComplex() || a.type() == ValueType::SINGLE ||
                           b.isSingleComplex() || b.type() == ValueType::SINGLE;

    const void *pa = nullptr;
    const void *pb = nullptr;
    ops::detail::ComplexOperandTag ta = ops::detail::ComplexOperandTag::Complex;
    ops::detail::ComplexOperandTag tb = ops::detail::ComplexOperandTag::Complex;
    if (!tryGetComplexOperandRaw(a, pa, ta) || !tryGetComplexOperandRaw(b, pb, tb))
        return elementwiseComplex(a, b, scalarOp, p);

    if (a.isScalar() && b.isScalar()) {
        const keel::c64 ca = a.isComplex() ? a.toComplex() : keel::c64(a.toScalar(), 0.0);
        const keel::c64 cb = b.isComplex() ? b.toComplex() : keel::c64(b.toScalar(), 0.0);
        const keel::c64 res = scalarOp(ca, cb);
        if (res.imag() == 0.0) {
            if (outSingle) {
                Value sr = Value::matrixUninit(1u, 1u, ValueType::SINGLE, p);
                sr.singleDataMut()[0] = keel::as<keel::f32>(res.real());
                return sr;
            }
            return Value::scalar(res.real(), p);
        }
        Value cr = Value::complexScalar(res, p);
        if (outSingle) cr.setSingleComplex(true);
        return cr;
    }

    auto narrowToRealFromCx = [&](const Value &cxVal, const Dims &d) -> Value {
        const keel::usize n = cxVal.numel();
        if (outSingle) {
            auto realOut = createForDimsUninit(d, ValueType::SINGLE, p);
            ops::detail::complexRealToSingleLoop(cxVal.complexData(), realOut.singleDataMut(), n);
            return realOut;
        }
        auto realOut = createForDimsUninit(d, ValueType::DOUBLE, p);
        ops::detail::complexRealLoop(cxVal.complexData(), realOut.doubleDataMut(), n);
        return realOut;
    };

    if (!a.isScalar() && !b.isScalar() && a.dims() == b.dims()) {
        auto r = createLikeUninit(a, ValueType::COMPLEX, p);
        if (outSingle) r.setSingleComplex(true);
        const keel::usize n = a.numel();
        const bool anyImag = ops::detail::broadcastComplexLoop(
            op, pa, ta, n, 1u, pb, tb, n, 1u, r.complexDataMut(), n, 1u);
        if (anyImag)
            return r;
        return narrowToRealFromCx(r, a.dims());
    }

    Dims outD;
    validateBroadcastDimsOrThrow(a, b, outD, "line 454");
    if (outD.numel() == 0u)
        return createForDims(outD, outSingle ? ValueType::SINGLE : ValueType::DOUBLE, p);
    const CoalescedBroadcastND cb = coalesceBroadcastND(a.dims(), b.dims(), outD);
    auto r = createForDimsUninit(outD, ValueType::COMPLEX, p);
    if (outSingle) r.setSingleComplex(true);

    if (cb.ndim <= 2) {
        keel::usize outR = 1u, outC = 1u;
        keel::usize effAR = 1u, effAC = 1u;
        keel::usize effBR = 1u, effBC = 1u;
        if (cb.ndim == 1) {
            outR  = cb.dim[0];
            effAR = (cb.strideA[0] == 1u) ? outR : 1u;
            effBR = (cb.strideB[0] == 1u) ? outR : 1u;
        } else if (cb.ndim == 2) {
            outR  = cb.dim[0];
            outC  = cb.dim[1];
            effAR = (cb.strideA[0] == 1u) ? outR : 1u;
            effAC = (cb.strideA[1] == 0u) ? 1u : outC;
            effBR = (cb.strideB[0] == 1u) ? outR : 1u;
            effBC = (cb.strideB[1] == 0u) ? 1u : outC;
        }
        const bool anyImag = ops::detail::broadcastComplexLoop(
            op, pa, ta, effAR, effAC, pb, tb, effBR, effBC, r.complexDataMut(), outR, outC);
        if (anyImag)
            return r;
        return narrowToRealFromCx(r, outD);
    }

    // Rank >= 3 non-coalescing N-D broadcast: parallel outer slices + SIMD inner span!
    const keel::usize D0   = cb.dim[0];
    const keel::usize stA0 = cb.strideA[0];
    const keel::usize stB0 = cb.strideB[0];
    keel::usize outerSlices = 1u;
    for (keel::i32 k = 1; k < cb.ndim; ++k) outerSlices *= cb.dim[k];
    keel::c64 *dst = r.complexDataMut();
    keel::Atomic<keel::u8> anyImag(0u);
    const keel::usize total = outerSlices * D0;
    const keel::usize thresh = (total >= (numkit::detail::kCheapElementwiseThreshold / 2u) && outerSlices >= 2u)
        ? 2u : (outerSlices + 1u);
    numkit::detail::parallel_for(outerSlices, thresh,
        [&](keel::usize s0, keel::usize s1) {
            bool localImag = false;
            keel::usize coord[Dims::kMaxRank];
            keel::usize rem = s0;
            for (keel::i32 k = 1; k < cb.ndim; ++k) {
                coord[k] = rem % cb.dim[k];
                rem /= cb.dim[k];
            }
            keel::usize aBase = 0u, bBase = 0u;
            for (keel::i32 k = 1; k < cb.ndim; ++k) {
                aBase += coord[k] * cb.strideA[k];
                bBase += coord[k] * cb.strideB[k];
            }
            for (keel::usize s = s0; s < s1; ++s) {
                if (ops::detail::complexSpanLoop(op,
                                                 advanceComplexRaw(pa, ta, aBase), ta, stA0,
                                                 advanceComplexRaw(pb, tb, bBase), tb, stB0,
                                                 dst + s * D0, D0)) {
                    localImag = true;
                }
                for (keel::i32 k = 1; k < cb.ndim; ++k) {
                    if (++coord[k] < cb.dim[k]) {
                        aBase += cb.strideA[k];
                        bBase += cb.strideB[k];
                        break;
                    }
                    coord[k] = 0u;
                    aBase -= (cb.dim[k] - 1u) * cb.strideA[k];
                    bBase -= (cb.dim[k] - 1u) * cb.strideB[k];
                }
            }
            if (localImag && anyImag.load(keel::MemoryOrder::Relaxed) == 0u)
                anyImag.store(1u, keel::MemoryOrder::Relaxed);
        },
        numkit::detail::kElementwiseMaxWorkers);

    if (anyImag.load(keel::MemoryOrder::Relaxed) != 0u)
        return r;
    return narrowToRealFromCx(r, outD);
}

} // namespace

// ════════════════════════════════════════════════════════════════════════
// Public API — binary operators
// ════════════════════════════════════════════════════════════════════════

// ── Arithmetic ──────────────────────────────────────────────────────────

Value plus(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    // MATLAB auto-coerces logical to double for arithmetic. See BUGS.md #24.
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return plus(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.isComplex() || b.isComplex())
        return binaryComplexFast(a, b, ops::detail::ComplexBinOp::Plus,
                                 [](keel::c64 x, keel::c64 y) { return x + y; }, p);
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        return binaryDoubleFast(a, b, ops::detail::DoubleBinOp::Plus,
                                [](keel::f64 x, keel::f64 y) { return x + y; }, p);
    }
    if (a.isChar() && b.isChar())
        return Value::fromString(keel::format("{}{}", a.toString(), b.toString()), p);
    if (a.isChar() && b.type() == ValueType::DOUBLE) {
        auto ca = createLike(a, ValueType::DOUBLE, p);
        const char *cd = a.charData();
        keel::f64 *dd = ca.doubleDataMut();
        for (keel::usize i = 0; i < a.numel(); ++i)
            dd[i] = keel::as<keel::f64>(keel::as<keel::u8>(cd[i]));
        return elementwiseDouble(ca, b, [](keel::f64 x, keel::f64 y) { return x + y; }, p);
    }
    if (a.type() == ValueType::DOUBLE && b.isChar()) {
        auto cb = createLike(b, ValueType::DOUBLE, p);
        const char *cd = b.charData();
        keel::f64 *dd = cb.doubleDataMut();
        for (keel::usize i = 0; i < b.numel(); ++i)
            dd[i] = keel::as<keel::f64>(keel::as<keel::u8>(cd[i]));
        return elementwiseDouble(a, cb, [](keel::f64 x, keel::f64 y) { return x + y; }, p);
    }
    if (a.isString() && b.isString())
        return Value::stringScalar(keel::format("{}{}", a.toString(), b.toString()), p);
    if (a.isString() && b.isChar())
        return Value::stringScalar(keel::format("{}{}", a.toString(), b.toString()), p);
    if (a.isChar() && b.isString())
        return Value::stringScalar(keel::format("{}{}", a.toString(), b.toString()), p);
    if (a.isString() && b.isNumeric())
        return Value::stringScalar(keel::format("{}{}", a.toString(), b.toScalar()), p);
    if (a.isNumeric() && b.isString())
        return Value::stringScalar(keel::format("{}{}", a.toScalar(), b.toString()), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return plus(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return saturateAdd(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for +", 0, 0, "plus", "", "numkit:plus:unsupportedTypes");
}

Value minus(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return minus(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return minus(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    if (a.isComplex() || b.isComplex())
        return binaryComplexFast(a, b, ops::detail::ComplexBinOp::Minus,
                                 [](keel::c64 x, keel::c64 y) { return x - y; }, p);
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        return binaryDoubleFast(a, b, ops::detail::DoubleBinOp::Minus,
                                [](keel::f64 x, keel::f64 y) { return x - y; }, p);
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return saturateSub(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for -", 0, 0, "minus", "", "numkit:minus:unsupportedTypes");
}

Value times(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return times(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return times(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    if (a.isComplex() || b.isComplex())
        return binaryComplexFast(a, b, ops::detail::ComplexBinOp::Times,
                                 [](keel::c64 x, keel::c64 y) { return x * y; }, p);
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        return binaryDoubleFast(a, b, ops::detail::DoubleBinOp::Times,
                                [](keel::f64 x, keel::f64 y) { return x * y; }, p);
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return saturateMul(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for .*", 0, 0, "times", "", "numkit:times:unsupportedTypes");
}

namespace {

inline ops::MatrixTranspose toBlasTransReal(keel::u8 tr) noexcept
{
    return (tr == 0u) ? ops::MatrixTranspose::NoTrans : ops::MatrixTranspose::Trans;
}

inline ops::MatrixTranspose toBlasTransCx(keel::u8 tr) noexcept
{
    if (tr == 1u) return ops::MatrixTranspose::Trans;
    if (tr == 2u) return ops::MatrixTranspose::ConjTrans;
    return ops::MatrixTranspose::NoTrans;
}

inline Value applyExplicitTransposeIfNeeded(const Value &v, keel::u8 tr, keel::Allocator *p)
{
    if (tr == 1u) return transpose(v, p);
    if (tr == 2u) return ctranspose(v, p);
    return v;
}

template <typename T> inline T zeroGemmScalar() noexcept { return T(0); }
template <> inline keel::c64 zeroGemmScalar<keel::c64>() noexcept { return keel::c64(0.0, 0.0); }
template <typename T> inline bool isZeroGemmScalar(T v) noexcept { return v == T(0); }
template <> inline bool isZeroGemmScalar<keel::c64>(keel::c64 v) noexcept
{
    return v.real() == 0.0 && v.imag() == 0.0;
}
template <typename T> inline bool isOneGemmScalar(T v) noexcept { return v == T(1); }
template <> inline bool isOneGemmScalar<keel::c64>(keel::c64 v) noexcept
{
    return v.real() == 1.0 && v.imag() == 0.0;
}

// keel::linalg::blas::gemm runs single-threaded whenever M <= 64 && N <= 64.
// For tall-skinny inner-product / Gramian / beamforming products (small M, N and large K),
// split K across worker threads: each worker computes an L1-resident [M x N] partial tile
// via serial ops::gemm, followed by a deterministic sum into C.
template <typename T>
inline void gemmWithKSplit(ops::MatrixTranspose trA, ops::MatrixTranspose trB,
                           keel::usize M, keel::usize N, keel::usize K,
                           T alpha, const T *A, keel::usize lda,
                           const T *B, keel::usize ldb,
                           T beta, T *C, keel::usize ldc,
                           keel::Allocator *conflictAlloc)
{
    if (M <= 64u && N <= 64u && K >= 1024u && M * N * K >= 1048576u) {
        const keel::usize targetChunks = keel::min<keel::usize>(16u, (K + 511u) / 512u);
        if (targetChunks >= 2u) {
            const keel::usize mn    = M * N;
            const keel::usize kStep = (K + targetChunks - 1u) / targetChunks;
            const keel::usize nChk  = (K + kStep - 1u) / kStep;
            keel::ArenaTemp kScratch = keel::get_scratch(conflictAlloc);
            keel::Array<T> partials(nChk * mn, zeroGemmScalar<T>(), kScratch.allocator());
            T *partPtr = partials.data();

            numkit::detail::parallel_for(
                nChk, 1u,
                [=](keel::usize c0, keel::usize c1) {
                    for (keel::usize c = c0; c < c1; ++c) {
                        const keel::usize kBeg = c * kStep;
                        const keel::usize kLen = keel::min(kStep, K - kBeg);
                        const T *subA = (trA == ops::MatrixTranspose::NoTrans)
                                            ? (A + kBeg * lda)
                                            : (A + kBeg);
                        const T *subB = (trB == ops::MatrixTranspose::NoTrans)
                                            ? (B + kBeg)
                                            : (B + kBeg * ldb);
                        ops::gemm<T>(trA, trB, M, N, kLen,
                                     alpha, subA, lda,
                                     subB, ldb,
                                     zeroGemmScalar<T>(), partPtr + c * mn, M);
                    }
                });

            const bool betaZero = isZeroGemmScalar(beta);
            const bool betaOne  = isOneGemmScalar(beta);
            for (keel::usize j = 0u; j < N; ++j) {
                T *cCol        = C + j * ldc;
                const T *p0Col = partPtr + j * M;
                if (betaZero) {
                    for (keel::usize i = 0u; i < M; ++i) cCol[i] = p0Col[i];
                } else if (betaOne) {
                    for (keel::usize i = 0u; i < M; ++i) cCol[i] += p0Col[i];
                } else {
                    for (keel::usize i = 0u; i < M; ++i) cCol[i] = beta * cCol[i] + p0Col[i];
                }
            }
            for (keel::usize c = 1u; c < nChk; ++c) {
                const T *pcBase = partPtr + c * mn;
                for (keel::usize j = 0u; j < N; ++j) {
                    T *cCol        = C + j * ldc;
                    const T *pcCol = pcBase + j * M;
                    for (keel::usize i = 0u; i < M; ++i) cCol[i] += pcCol[i];
                }
            }
            return;
        }
    }
    ops::gemm<T>(trA, trB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

} // namespace

Value mtimesTransposed(const Value &a, keel::u8 transA, const Value &b, keel::u8 transB,
                       keel::Allocator *mr)
{
    keel::Allocator *p = mr;

    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mtimesTransposed(coerceLogicalToDouble(a, p), transA, coerceLogicalToDouble(b, p), transB, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mtimesTransposed(coerceCharToDouble(a, p), transA, coerceCharToDouble(b, p), transB, p);

    if ((a.dims().is3D() || b.dims().is3D() || a.dims().ndim() > 2 || b.dims().ndim() > 2)
        && !a.isScalar() && !b.isScalar()) {
        if (transA != 0u || transB != 0u) {
            // MATLAB: transpose/ctranspose throws its own ND error before mtimes
            Value ta = applyExplicitTransposeIfNeeded(a, transA, p);
            Value tb = applyExplicitTransposeIfNeeded(b, transB, p);
            return mtimesTransposed(ta, 0u, tb, 0u, p);
        }
        throw Error("MTIMES is not supported for N-D arrays",
                     0, 0, "mtimes", "", "numkit:mtimes:notSupportedND");
    }

    if (a.isScalar() || b.isScalar()) {
        if (transA != 0u || transB != 0u) {
            Value ta = applyExplicitTransposeIfNeeded(a, transA, p);
            Value tb = applyExplicitTransposeIfNeeded(b, transB, p);
            return mtimesTransposed(ta, 0u, tb, 0u, p);
        }
        if (a.isEmpty() || b.isEmpty())
            return emptyArithResult(a, b, p);
        if (a.isComplex() || b.isComplex())
            return binaryComplexFast(a, b, ops::detail::ComplexBinOp::Times,
                                     [](keel::c64 x, keel::c64 y) { return x * y; }, p);
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return saturateMul(x, y); }, p);
        if (!r.isUnset()) return r;
        if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE)
            return binaryDoubleFast(a, b, ops::detail::DoubleBinOp::Times,
                                    [](keel::f64 x, keel::f64 y) { return x * y; }, p);
        return elementwiseDouble(a, b, [](keel::f64 x, keel::f64 y) { return x * y; }, p);
    }

    const keel::usize aR = a.dims().rows(), aC = a.dims().cols();
    const keel::usize bR = b.dims().rows(), bC = b.dims().cols();
    const keel::usize M  = (transA == 0u) ? aR : aC;
    const keel::usize Ka = (transA == 0u) ? aC : aR;
    const keel::usize Kb = (transB == 0u) ? bR : bC;
    const keel::usize N  = (transB == 0u) ? bC : bR;
    if (Ka != Kb)
        throw Error("Inner matrix dimensions must agree", 0, 0, "mtimes", "", "numkit:innerdim");
    const keel::usize K = Ka;

    if (a.isComplex() || b.isComplex()) {
        const bool outSingle = a.isSingleComplex() || a.type() == ValueType::SINGLE ||
                               b.isSingleComplex() || b.type() == ValueType::SINGLE;
        if (M == 0u || N == 0u || K == 0u) {
            auto z = Value::matrix(M, N, outSingle ? ValueType::SINGLE : ValueType::DOUBLE, p);
            return z;
        }
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Array<keel::c64> scratchA(scratch.allocator()), scratchB(scratch.allocator());
        auto getCxPtr = [](const Value &v, keel::Array<keel::c64> &buf) -> const keel::c64 * {
            if (v.isComplex()) return v.complexData();
            const keel::usize n = v.numel();
            buf.resize(n);
            keel::c64 *dst = buf.data();
            if (v.type() == ValueType::DOUBLE) {
                const keel::f64 *src = v.doubleData();
                numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold / 2u,
                    [=](keel::usize s, keel::usize e) {
                        for (keel::usize i = s; i < e; ++i) dst[i] = keel::c64(src[i], 0.0);
                    }, numkit::detail::kElementwiseMaxWorkers);
            } else if (v.type() == ValueType::SINGLE) {
                const keel::f32 *src = v.singleData();
                numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold / 2u,
                    [=](keel::usize s, keel::usize e) {
                        for (keel::usize i = s; i < e; ++i) dst[i] = keel::c64(keel::as<keel::f64>(src[i]), 0.0);
                    }, numkit::detail::kElementwiseMaxWorkers);
            } else {
                for (keel::usize i = 0; i < n; ++i) dst[i] = keel::c64(v.elemAsDouble(i), 0.0);
            }
            return dst;
        };
        const keel::c64 *ap = getCxPtr(a, scratchA);
        const keel::c64 *bp = getCxPtr(b, scratchB);
        auto r = Value::complexMatrixUninit(M, N, p);
        if (outSingle) r.setSingleComplex(true);
        gemmWithKSplit<keel::c64>(toBlasTransCx(transA), toBlasTransCx(transB),
                                  M, N, K,
                                  keel::c64(1.0, 0.0), ap, aR,
                                  bp, bR,
                                  keel::c64(0.0, 0.0), r.complexDataMut(), M,
                                  scratch.allocator());
        if (keel::vmath::all_imag_zero(r.complexData(), M * N))
            return narrowComplex(keel::move(r), p);
        return r;
    }

    if ((a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE) &&
        (a.type() == ValueType::SINGLE || a.type() == ValueType::DOUBLE) &&
        (b.type() == ValueType::SINGLE || b.type() == ValueType::DOUBLE)) {
        if (M == 0u || N == 0u || K == 0u)
            return Value::matrix(M, N, ValueType::SINGLE, p);
        auto r = Value::matrixUninit(M, N, ValueType::SINGLE, p);
        keel::f32 *rd = r.singleDataMut();
        if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
            gemmWithKSplit<keel::f32>(toBlasTransReal(transA), toBlasTransReal(transB),
                                      M, N, K,
                                      1.0f, a.singleData(), aR,
                                      b.singleData(), bR,
                                      0.0f, rd, M, p);
            return r;
        }
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Array<keel::f32> afScratch(scratch.allocator()), bfScratch(scratch.allocator());
        const keel::f32 *afPtr = nullptr;
        if (a.type() == ValueType::SINGLE) {
            afPtr = a.singleData();
        } else {
            const keel::usize na = aR * aC;
            afScratch.resize(na);
            const keel::f64 *ad = a.doubleData();
            for (keel::usize i = 0; i < na; ++i) afScratch[i] = keel::as<keel::f32>(ad[i]);
            afPtr = afScratch.data();
        }
        const keel::f32 *bfPtr = nullptr;
        if (b.type() == ValueType::SINGLE) {
            bfPtr = b.singleData();
        } else {
            const keel::usize nb = bR * bC;
            bfScratch.resize(nb);
            const keel::f64 *bd = b.doubleData();
            for (keel::usize i = 0; i < nb; ++i) bfScratch[i] = keel::as<keel::f32>(bd[i]);
            bfPtr = bfScratch.data();
        }
        gemmWithKSplit<keel::f32>(toBlasTransReal(transA), toBlasTransReal(transB),
                                  M, N, K,
                                  1.0f, afPtr, aR,
                                  bfPtr, bR,
                                  0.0f, rd, M, scratch.allocator());
        return r;
    }

    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        if (M == 0u || N == 0u || K == 0u)
            return Value::matrix(M, N, ValueType::DOUBLE, p);
        auto r = Value::matrixUninit(M, N, ValueType::DOUBLE, p);
        if (transA == 0u && transB == 0u
            && !(M <= 64u && N <= 64u && K >= 1024u && M * N * K >= 1048576u)) {
            ops::detail::matmulDoubleLoop(a.doubleData(), b.doubleData(), r.doubleDataMut(), M, N, K);
        } else {
            gemmWithKSplit<keel::f64>(toBlasTransReal(transA), toBlasTransReal(transB),
                                      M, N, K,
                                      1.0, a.doubleData(), aR,
                                      b.doubleData(), bR,
                                      0.0, r.doubleDataMut(), M, p);
        }
        return r;
    }
    throw Error("Unsupported types for *", 0, 0, "mtimes", "", "numkit:mtimes:unsupportedTypes");
}

Value mtimesAccumulate(Value &acc, bool isAdd,
                       const Value &a, keel::u8 transA, const Value &b, keel::u8 transB,
                       keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    // Fast in-place GEMM `acc = acc +/- op(A) * op(B)` when `acc` is a uniquely-owned
    // 2D matrix of matching shape and type (DOUBLE, SINGLE, or COMPLEX) and aliases neither a nor b.
    if (!a.isScalar() && !b.isScalar() && !acc.isScalar()
        && a.dims().ndim() == 2 && b.dims().ndim() == 2 && acc.dims().ndim() == 2
        && acc.hasHeap() && acc.heapRefCount() == 1) {
        const keel::usize aR = a.dims().rows(), aC = a.dims().cols();
        const keel::usize bR = b.dims().rows(), bC = b.dims().cols();
        const keel::usize M  = (transA == 0u) ? aR : aC;
        const keel::usize Ka = (transA == 0u) ? aC : aR;
        const keel::usize Kb = (transB == 0u) ? bR : bC;
        const keel::usize N  = (transB == 0u) ? bC : bR;
        if (Ka == Kb && M > 0u && N > 0u && Ka > 0u
            && acc.dims().rows() == M && acc.dims().cols() == N
            && (!a.hasHeap() || acc.rawData() != a.rawData())
            && (!b.hasHeap() || acc.rawData() != b.rawData())) {
            const keel::usize K = Ka;
            if (acc.type() == ValueType::DOUBLE
                && a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
                gemmWithKSplit<keel::f64>(toBlasTransReal(transA), toBlasTransReal(transB),
                                          M, N, K,
                                          isAdd ? 1.0 : -1.0, a.doubleData(), aR,
                                          b.doubleData(), bR,
                                          1.0, acc.doubleDataMut(), M, p);
                return keel::move(acc);
            }
            if (acc.type() == ValueType::SINGLE
                && a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
                gemmWithKSplit<keel::f32>(toBlasTransReal(transA), toBlasTransReal(transB),
                                          M, N, K,
                                          isAdd ? 1.0f : -1.0f, a.singleData(), aR,
                                          b.singleData(), bR,
                                          1.0f, acc.singleDataMut(), M, p);
                return keel::move(acc);
            }
            if (acc.isComplex() && a.isComplex() && b.isComplex()) {
                gemmWithKSplit<keel::c64>(toBlasTransCx(transA), toBlasTransCx(transB),
                                          M, N, K,
                                          keel::c64(isAdd ? 1.0 : -1.0, 0.0), a.complexData(), aR,
                                          b.complexData(), bR,
                                          keel::c64(1.0, 0.0), acc.complexDataMut(), M, p);
                if (keel::vmath::all_imag_zero(acc.complexData(), M * N))
                    return narrowComplex(keel::move(acc), p);
                return keel::move(acc);
            }
        }
    }
    Value prod = mtimesTransposed(a, transA, b, transB, p);
    return isAdd ? plus(acc, prod, p) : minus(acc, prod, p);
}

Value mtimes(const Value &a, const Value &b, keel::Allocator *mr)
{
    return mtimesTransposed(a, 0u, b, 0u, mr);
}

Value rdivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return rdivide(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return rdivide(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    if (a.isComplex() || b.isComplex())
        return binaryComplexFast(a, b, ops::detail::ComplexBinOp::Rdivide,
                                 [](keel::c64 x, keel::c64 y) { return x / y; }, p);
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        return binaryDoubleFast(a, b, ops::detail::DoubleBinOp::Rdivide,
                                [](keel::f64 x, keel::f64 y) { return x / y; }, p);
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return saturateDiv(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for ./", 0, 0, "rdivide", "",
                 "numkit:rdivide:unsupportedTypes");
}

Value ldivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    return rdivide(b, a, mr);
}

Value mrdivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    // Non-numeric operands (string/cell/struct scalars included) are
    // rejected before any fast path — the reference's mustBeNumeric-
    // CharOrLogical class (probed R2025b).
    checkSolveOperandClass(a, "mrdivide");
    checkSolveOperandClass(b, "mrdivide");
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mrdivide(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mrdivide(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    // Integer operands divide elementwise only with scalar expansion;
    // matrix/matrix integer division is matrix solve, which the reference
    // rejects as a separate integer-linear-algebra class — fall through
    // to matrixSolve's gate instead of silently dividing elementwise.
    if (a.isScalar() || b.isScalar()) {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return saturateDiv(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    if (b.isScalar()) {
        if (a.isComplex() || b.isComplex())
            return binaryComplexFast(a, b, ops::detail::ComplexBinOp::Rdivide,
                                     [](keel::c64 x, keel::c64 y) { return x / y; }, p);
        if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE)
            return binaryDoubleFast(a, b, ops::detail::DoubleBinOp::Rdivide,
                                    [](keel::f64 x, keel::f64 y) { return x / y; }, p);
        return elementwiseDouble(a, b, [](keel::f64 x, keel::f64 y) { return x / y; }, p);
    }
    if (a.isScalar() && !b.isScalar()) {
        if (b.dims().ndim() > 2)
            return rdivide(a, b, p);
        if (b.dims().cols() != 1) {
            throw Error("mrdivide: matrix dimensions must agree",
                        0, 0, "mrdivide", "", "numkit:mrdivide:dim");
        }
    }
    Value Bt = ctranspose(b, p);
    Value At = ctranspose(a, p);
    // Solve X = (B'\A')' directly with mrdivide's own voice (operands
    // are non-scalar matrices here, so this is exactly mldivide's tail).
    Value Y  = matrixSolve(Bt, At, "mrdivide", p);
    return ctranspose(Y, p);
}

Value mldivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    // Non-numeric operands (string/cell/struct scalars included) are
    // rejected before any fast path — the reference's mustBeNumeric-
    // CharOrLogical class (probed R2025b).
    checkSolveOperandClass(a, "mldivide");
    checkSolveOperandClass(b, "mldivide");
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mldivide(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mldivide(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    if (a.isScalar() && b.isScalar()) {
        if (a.isComplex() || b.isComplex()) {
            keel::c64 ca = a.isComplex() ? a.complexData()[0] : keel::c64(a.doubleData()[0], 0.0);
            keel::c64 cb = b.isComplex() ? b.complexData()[0] : keel::c64(b.doubleData()[0], 0.0);
            keel::c64 res = cb / ca;
            return narrowIfReal(Value::complexScalar(res.real(), res.imag(), p), p);
        }
        return Value::scalar(b.toScalar() / a.toScalar(), p);
    }
    if (a.isScalar() && !b.isScalar()) {
        if (a.isComplex() || b.isComplex())
            return binaryComplexFast(b, a, ops::detail::ComplexBinOp::Rdivide,
                                     [](keel::c64 x, keel::c64 y) { return x / y; }, p);
        return elementwiseDouble(b, a, [](keel::f64 x, keel::f64 y) { return x / y; }, p);
    }
    return matrixSolve(a, b, "mldivide", p);
}

static bool powNeedsComplex(const Value &a, const Value &b)
{
    if (a.type() != ValueType::DOUBLE || b.type() != ValueType::DOUBLE)
        return false;
    auto negBase = [](keel::f64 x) { return x < 0.0; };
    auto fracExp = [](keel::f64 y) { return y != keel::floor(y); };
    if (a.isScalar() && b.isScalar())
        return negBase(a.toScalar()) && fracExp(b.toScalar());
    if (b.isScalar()) {
        if (!fracExp(b.toScalar())) return false;
        const keel::f64 *da = a.doubleData();
        for (keel::usize i = 0; i < a.numel(); ++i)
            if (negBase(da[i])) return true;
        return false;
    }
    if (a.isScalar()) {
        if (!negBase(a.toScalar())) return false;
        const keel::f64 *db = b.doubleData();
        for (keel::usize i = 0; i < b.numel(); ++i)
            if (fracExp(db[i])) return true;
        return false;
    }
    if (a.dims() == b.dims()) {
        const keel::f64 *da = a.doubleData(), *db = b.doubleData();
        for (keel::usize i = 0; i < a.numel(); ++i)
            if (negBase(da[i]) && fracExp(db[i])) return true;
    }
    return false;
}

Value power(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return power(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return power(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    if (a.isScalar() && b.isScalar()) {
        if (a.isComplex() || b.isComplex()) {
            auto [ca, cb] = promoteToComplex(a, b, p);
            return Value::complexScalar(keel::pow(ca.toComplex(), cb.toComplex()), p);
        }
        const keel::f64 base = a.toScalar(), e = b.toScalar();
        if (base < 0.0 && e != keel::floor(e))
            return Value::complexScalar(keel::pow(keel::c64(base, 0.0), e), p);
        return Value::scalar(keel::pow(base, e), p);
    }
    if (b.isScalar() && !a.isScalar()
        && a.dims().rows() == a.dims().cols()
        && a.dims().ndim() == 2) {
        const keel::usize R = a.dims().rows();
        const bool bCplx = b.isComplex();
        const keel::f64 bs = bCplx ? b.toComplex().real() : b.toScalar();
        const bool bRealInt = (!bCplx || b.toComplex().imag() == 0.0)
                              && keel::is_finite(bs) && keel::floor(bs) == bs
                              && keel::abs(bs) <= 1e9;
        if (bRealInt) {
            const keel::i64 n = keel::as<keel::i64>(bs);
            auto makeEye = [&]() {
                if (a.type() == ValueType::SINGLE && !a.isComplex()) {
                    auto I = Value::matrix(R, R, ValueType::SINGLE, p);
                    keel::f32 *id = static_cast<keel::f32 *>(I.rawDataMut());
                    keel::fill(id, id + R * R, 0.0f);
                    for (keel::usize i = 0; i < R; ++i) id[i * R + i] = 1.0f;
                    return I;
                }
                auto I = Value::matrix(R, R, ValueType::DOUBLE, p);
                keel::f64 *id = I.doubleDataMut();
                keel::mem_zero(id, sizeof(keel::f64) * R * R);
                for (keel::usize i = 0; i < R; ++i) id[i * R + i] = 1.0;
                return I;
            };
            if (n == 0) return makeEye();
            keel::u64 expAbs = keel::as<keel::u64>(n > 0 ? n : -n);
            Value base = a;
            Value acc;
            bool haveAcc = false;
            while (expAbs > 0) {
                if ((expAbs & 1u) != 0u) {
                    acc = haveAcc ? mtimes(acc, base, p) : base;
                    haveAcc = true;
                }
                expAbs >>= 1u;
                if (expAbs > 0)
                    base = mtimes(base, base, p);
            }
            if (n < 0) return mldivide(acc, makeEye(), p);
            return acc;
        }
        // Fractional or complex scalar exponent on square matrix A (R x R)
        const keel::c64 expC = bCplx ? b.toComplex() : keel::c64(bs, 0.0);
        const bool aCplx = a.isComplex();
        // Fast path for diagonal matrices (e.g. D^(-0.5))
        bool isDiag = true;
        for (keel::usize j = 0; j < R && isDiag; ++j) {
            for (keel::usize i = 0; i < R; ++i) {
                if (i == j) continue;
                keel::c64 v = aCplx ? a.complexElem(i + j * R) : keel::c64(a.elemAsDouble(i + j * R), 0.0);
                if (v.real() != 0.0 || v.imag() != 0.0) {
                    isDiag = false;
                    break;
                }
            }
        }
        if (isDiag) {
            Value outC = Value::matrix(R, R, ValueType::COMPLEX, p);
            keel::c64 *od = outC.complexDataMut();
            keel::fill(od, od + R * R, keel::c64(0.0, 0.0));
            bool anyImag = false;
            for (keel::usize i = 0; i < R; ++i) {
                keel::c64 d = aCplx ? a.complexElem(i + i * R) : keel::c64(a.elemAsDouble(i + i * R), 0.0);
                keel::c64 dp = (!aCplx && !bCplx && d.real() >= 0.0)
                                 ? keel::c64(keel::pow(d.real(), bs), 0.0)
                                 : keel::pow(d, expC);
                od[i + i * R] = dp;
                if (dp.imag() != 0.0) anyImag = true;
            }
            if (!anyImag && !aCplx && !bCplx) {
                Value outR = Value::matrix(R, R, ValueType::DOUBLE, p);
                keel::f64 *rd = outR.doubleDataMut();
                keel::mem_zero(rd, sizeof(keel::f64) * R * R);
                for (keel::usize i = 0; i < R; ++i) rd[i + i * R] = od[i + i * R].real();
                return outR;
            }
            return outC;
        }
        // General square matrix: eigendecomposition A = V * D * V^-1 => A^b = (V * D^b) / V
        auto [V, D] = ::numkit::linalg::eig_general_VD(a, p);
        Value Vc = Value::matrix(R, R, ValueType::COMPLEX, p);
        keel::c64 *vcd = Vc.complexDataMut();
        const bool vIsCplx = V.isComplex();
        const bool dIsCplx = D.isComplex();
        for (keel::usize j = 0; j < R; ++j) {
            keel::c64 dj = dIsCplx ? D.complexElem(j + j * R) : keel::c64(D.elemAsDouble(j + j * R), 0.0);
            keel::c64 dp = (!dIsCplx && !bCplx && dj.real() >= 0.0)
                             ? keel::c64(keel::pow(dj.real(), bs), 0.0)
                             : keel::pow(dj, expC);
            for (keel::usize i = 0; i < R; ++i) {
                keel::c64 vij = vIsCplx ? V.complexElem(i + j * R) : keel::c64(V.elemAsDouble(i + j * R), 0.0);
                vcd[i + j * R] = vij * dp;
            }
        }
        Value res = mrdivide(Vc, V, p);
        if (!aCplx && !bCplx && res.isComplex()) {
            const keel::c64 *rc = res.complexData();
            keel::f64 maxRe = 0.0, maxIm = 0.0;
            for (keel::usize k = 0; k < R * R; ++k) {
                maxRe = keel::max(maxRe, keel::abs(rc[k].real()));
                maxIm = keel::max(maxIm, keel::abs(rc[k].imag()));
            }
            if (maxIm <= 1e-12 * keel::max(1.0, maxRe)) {
                Value outR = Value::matrix(R, R, ValueType::DOUBLE, p);
                keel::f64 *rd = outR.doubleDataMut();
                for (keel::usize k = 0; k < R * R; ++k) rd[k] = rc[k].real();
                return outR;
            }
        }
        return res;
    }
    throw Error("Matrix power not implemented", 0, 0, "power", "",
                 "numkit:power:notImplemented");
}

Value elementPower(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return elementPower(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return elementPower(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    if (a.isComplex() || b.isComplex()) {
        if (!(a.isScalar() && b.isScalar())) {
            const bool outSingle = a.isSingleComplex() || a.type() == ValueType::SINGLE ||
                                   b.isSingleComplex() || b.type() == ValueType::SINGLE;
            auto finishCx = [&](Value &&r) -> Value {
                if (outSingle && r.isComplex())
                    r.setSingleComplex(true);
                if (keel::vmath::all_imag_zero(r.complexData(), r.numel()))
                    return narrowComplex(keel::move(r), p);
                return keel::move(r);
            };
            if (a.isComplex() && b.isScalar()) {
                const keel::c64 sb = b.isComplex() ? b.toComplex()
                                                   : keel::c64{b.elemAsDouble(0), 0.0};
                if (sb.imag() == 0.0) {
                    const keel::f64 er = sb.real();
                    if (er == 2.0)  return times(a, a, p);
                    if (er == 3.0)  return times(times(a, a, p), a, p);
                    if (er == -1.0) return rdivide(Value::scalar(1.0, p), a, p);
                    if (er == 0.5) {
                        auto r = createLikeUninit(a, ValueType::COMPLEX, p);
                        keel::vmath::sqrt(a.complexData(), r.complexDataMut(), a.numel());
                        return finishCx(keel::move(r));
                    }
                }
                auto r = createLikeUninit(a, ValueType::COMPLEX, p);
                keel::vmath::pow_scalar(a.complexData(), sb, r.complexDataMut(), a.numel());
                return finishCx(keel::move(r));
            }
            if (a.isScalar() && b.isComplex()) {
                auto r = createLikeUninit(b, ValueType::COMPLEX, p);
                const keel::c64 sa = a.isComplex() ? a.toComplex()
                                                   : keel::c64{a.elemAsDouble(0), 0.0};
                keel::vmath::scalar_pow(sa, b.complexData(), r.complexDataMut(), b.numel());
                return finishCx(keel::move(r));
            }
            if (a.isComplex() && b.isComplex() && a.dims() == b.dims()) {
                auto r = createLikeUninit(a, ValueType::COMPLEX, p);
                keel::vmath::pow(a.complexData(), b.complexData(), r.complexDataMut(), a.numel());
                return finishCx(keel::move(r));
            }
        }
        return elementwiseComplex(
            a, b, [](const keel::c64 &x, const keel::c64 &y) { return keel::pow(x, y); }, p);
    }
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        if (b.isScalar()) {
            const keel::f64 e = b.toScalar();
            if (e == 1.0)  return a;
            if (e == 2.0)  return times(a, a, p);
            if (e == 3.0)  return times(times(a, a, p), a, p);
            if (e == 4.0)  { Value sq = times(a, a, p); return times(sq, sq, p); }
            if (e == -1.0) return rdivide(Value::scalar(1.0, p), a, p);
            if (e == -2.0) { Value sq = times(a, a, p); return rdivide(Value::scalar(1.0, p), sq, p); }
        }
        if (powNeedsComplex(a, b)) {
            Value ca = a, cb = b;
            ca.promoteToComplex(p);
            cb.promoteToComplex(p);
            return elementPower(ca, cb, p);
        }
        if (!(a.isScalar() && b.isScalar())) {
            if (b.isScalar()) {
                const keel::f64 e = b.toScalar();
                if (e == 0.5) {
                    auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                    keel::vmath::sqrt(a.doubleData(), r.doubleDataMut(), a.numel());
                    return r;
                }
                if (e == -0.5) {
                    auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                    keel::vmath::sqrt(a.doubleData(), r.doubleDataMut(), a.numel());
                    return rdivide(Value::scalar(1.0, p), r, p);
                }
                if (e == (1.0 / 3.0)) {
                    auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                    keel::vmath::cbrt(a.doubleData(), r.doubleDataMut(), a.numel());
                    return r;
                }
                auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                keel::vmath::pow_scalar(a.doubleData(), e, r.doubleDataMut(), a.numel());
                return r;
            }
            if (a.isScalar()) {
                auto r = createLikeUninit(b, ValueType::DOUBLE, p);
                keel::vmath::scalar_pow(a.toScalar(), b.doubleData(), r.doubleDataMut(), b.numel());
                return r;
            }
            if (a.dims() == b.dims()) {
                auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                keel::vmath::pow(a.doubleData(), b.doubleData(), r.doubleDataMut(), a.numel());
                return r;
            }
        }
        return elementwiseDouble(a, b, [](keel::f64 x, keel::f64 y) { return keel::pow(x, y); }, p);
    }
    if (a.type() == ValueType::SINGLE
        && (b.type() == ValueType::DOUBLE || b.type() == ValueType::SINGLE)
        && b.isScalar()) {
        const keel::f64 e = b.toScalar();
        if (e == 1.0)  return a;
        if (e == 2.0)  return times(a, a, p);
        if (e == 3.0)  return times(times(a, a, p), a, p);
        if (e == 4.0)  { Value sq = times(a, a, p); return times(sq, sq, p); }
        if (!a.isScalar()) {
            const keel::f32 ef = keel::as<keel::f32>(e);
            if (e == keel::floor(e)) {
                auto r = createLikeUninit(a, ValueType::SINGLE, p);
                keel::vmath::pow_scalar(a.singleData(), ef, r.singleDataMut(), a.numel());
                return r;
            }
            if (e == 0.5) {
                auto r = createLikeUninit(a, ValueType::SINGLE, p);
                if (keel::vmath::try_sqrt(a.singleData(), r.singleDataMut(), a.numel()))
                    return r;
            }
        }
    }
    if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE
        && !a.isScalar() && !b.isScalar() && a.dims() == b.dims()) {
        // Fast SIMD f32 pow when all bases >= 0
        const keel::f32 *af = a.singleData();
        bool allNonNeg = true;
        const keel::usize n = a.numel();
        for (keel::usize i = 0; i < n; ++i) {
            if (af[i] < 0.0f) { allNonNeg = false; break; }
        }
        if (allNonNeg) {
            auto r = createLikeUninit(a, ValueType::SINGLE, p);
            keel::vmath::pow(af, b.singleData(), r.singleDataMut(), n);
            return r;
        }
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) -> decltype(x) {
            keel::f64 r = keel::pow(keel::as<keel::f64>(x), keel::as<keel::f64>(y));
            if constexpr (keel::IsIntegral<decltype(x)>) {
                r = keel::round(r);
                if (r > keel::as<keel::f64>(keel::Limits<decltype(x)>::kMax))
                    return keel::Limits<decltype(x)>::kMax;
                if (r < keel::as<keel::f64>(keel::Limits<decltype(x)>::kMin))
                    return keel::Limits<decltype(x)>::kMin;
                return static_cast<decltype(x)>(r);
            } else {
                return static_cast<decltype(x)>(r);
            }
        }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for .^", 0, 0, "elementPower", "",
                 "numkit:elementPower:unsupportedTypes");
}

Value mpower(const Value &a, const Value &b, keel::Allocator *mr)
{
    return power(a, b, mr);
}

// ── Comparisons ──────────────────────────────────────────────────────────

Value eq(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::EQ, a, b, mr); }
Value ne(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::NE, a, b, mr); }
Value lt(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::LT, a, b, mr); }
Value gt(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::GT, a, b, mr); }
Value le(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::LE, a, b, mr); }
Value ge(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::GE, a, b, mr); }

// ── Logical ──────────────────────────────────────────────────────────────

Value logical_and(const Value &a, const Value &b, keel::Allocator *mr)
{
    return logicalBinary("&", [](bool x, bool y) { return x && y; }, mr, a, b);
}

Value logical_or(const Value &a, const Value &b, keel::Allocator *mr)
{
    return logicalBinary("|", [](bool x, bool y) { return x || y; }, mr, a, b);
}

Value logical_xor(const Value &a, const Value &b, keel::Allocator *mr)
{
    return logicalBinary("xor", [](bool x, bool y) { return (x || y) && !(x && y); }, mr, a, b);
}

} // namespace numkit::builtin
