#pragma once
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


} // namespace numkit::builtin
