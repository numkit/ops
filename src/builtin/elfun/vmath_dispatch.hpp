// src/builtin/elfun/vmath_dispatch.hpp
//
// Shared Value <-> keel::vmath / stem::specfun dispatch helpers for numkit/ops:
//   - Zero-memset uninitialized output allocation (`createLikeUninit`) + buffer
//     stealing from `hint` across DOUBLE, SINGLE, and COMPLEX.
//   - Native f32, f64, and c64 SIMD + parallel execution via keel::vmath.
//   - Single-pass optimistic domain checking (`try_*`) with exact MATLAB branch
//     cuts on out-of-domain real -> complex promotion.

#pragma once

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::vmath_detail {

inline constexpr keel::usize kCxParallelThreshold = 4096;

inline bool canStealHint(const Value &x, ValueType outType, const Value *hint) noexcept
{
    if (!hint || hint == &x)
        return false;
    if (!hint->isHeapType(outType) || hint->heapRefCount() != 1 || hint->dims() != x.dims())
        return false;
    if (x.hasHeap() && hint->rawData() == x.rawData())
        return false;
    return true;
}

inline Value allocOrSteal(const Value &x, ValueType outType, Value *hint,
                          keel::Allocator *mr, bool singleCx = false)
{
    if (x.numel() == 0) {
        Value r = createLike(x, outType, mr);
        if (outType == ValueType::COMPLEX && singleCx)
            r.setSingleComplex(true);
        return r;
    }
    if (canStealHint(x, outType, hint)) {
        Value r = keel::move(*hint);
        if (outType == ValueType::COMPLEX)
            r.setSingleComplex(singleCx);
        return r;
    }
    Value r = createLikeUninit(x, outType, mr);
    if (outType == ValueType::COMPLEX && singleCx)
        r.setSingleComplex(true);
    return r;
}

inline Value finishComplexResult(Value &&r, keel::Allocator *mr)
{
    const keel::usize n = r.numel();
    if (n == 0)
        return keel::move(r);
    if (!keel::vmath::all_imag_zero(r.complexData(), n))
        return keel::move(r);
    return narrowComplex(keel::move(r), mr);
}

template <typename ComplexScalarFn>
inline Value dispatchComplexScalarLoop(const Value &x, Value *hint,
                                       ComplexScalarFn cxScalarFn, keel::Allocator *mr)
{
    const bool singleCx = x.isSingleComplex();
    if (x.isScalar() && !singleCx)
        return narrowComplex(Value::complexScalar(cxScalarFn(x.toComplex()), mr), mr);

    Value r = allocOrSteal(x, ValueType::COMPLEX, hint, mr, singleCx);
    const keel::usize n = r.numel();
    if (n == 0)
        return r;
    const keel::c64 *src = x.complexData();
    keel::c64 *dst = r.complexDataMut();
    numkit::detail::parallel_for(n, kCxParallelThreshold, [=](keel::usize s, keel::usize e) {
        for (keel::usize i = s; i < e; ++i)
            dst[i] = cxScalarFn(src[i]);
    });
    return finishComplexResult(keel::move(r), mr);
}

template <typename ComplexBatchFn, typename ComplexScalarFn>
inline Value dispatchComplexBatch(const Value &x, Value *hint,
                                  ComplexBatchFn cxBatchFn, ComplexScalarFn cxScalarFn,
                                  keel::Allocator *mr)
{
    const bool singleCx = x.isSingleComplex();
    if (x.isScalar() && !singleCx)
        return narrowComplex(Value::complexScalar(cxScalarFn(x.toComplex()), mr), mr);

    Value r = allocOrSteal(x, ValueType::COMPLEX, hint, mr, singleCx);
    const keel::usize n = r.numel();
    if (n == 0)
        return r;
    cxBatchFn(x.complexData(), r.complexDataMut(), n);
    return finishComplexResult(keel::move(r), mr);
}

template <typename F32BatchFn, typename F64BatchFn, typename ScalarF64Fn>
inline Value dispatchRealOnlyUnary(const Value &x, Value *hint,
                                   F32BatchFn f32Fn, F64BatchFn f64Fn,
                                   ScalarF64Fn s64Fn, keel::Allocator *mr)
{
    if (x.type() == ValueType::SINGLE) {
        Value r = allocOrSteal(x, ValueType::SINGLE, hint, mr);
        if (r.numel() > 0)
            f32Fn(x.singleData(), r.singleDataMut(), r.numel());
        return r;
    }
    if (x.type() == ValueType::DOUBLE) {
        if (x.isScalar())
            return Value::scalar(s64Fn(x.toScalar()), mr);
        Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        if (r.numel() > 0)
            f64Fn(x.doubleData(), r.doubleDataMut(), r.numel());
        return r;
    }
    if (x.isScalar())
        return Value::scalar(s64Fn(x.elemAsDouble(0)), mr);
    Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    const keel::usize n = r.numel();
    if (n == 0)
        return r;
    keel::f64 *dst = r.doubleDataMut();
    for (keel::usize i = 0; i < n; ++i)
        dst[i] = x.elemAsDouble(i);
    f64Fn(dst, dst, n);
    return r;
}

template <typename F32BatchFn, typename F64BatchFn, typename ScalarF64Fn, typename ComplexScalarFn>
inline Value dispatchTotalUnary(const Value &x, Value *hint,
                                F32BatchFn f32Fn, F64BatchFn f64Fn,
                                ScalarF64Fn s64Fn, ComplexScalarFn cxScalarFn,
                                keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexScalarLoop(x, hint, cxScalarFn, mr);
    return dispatchRealOnlyUnary(x, hint, f32Fn, f64Fn, s64Fn, mr);
}

template <typename F32BatchFn, typename F64BatchFn, typename ComplexBatchFn,
          typename ScalarF64Fn, typename ComplexScalarFn>
inline Value dispatchTotalSimdCxUnary(const Value &x, Value *hint,
                                      F32BatchFn f32Fn, F64BatchFn f64Fn,
                                      ComplexBatchFn cxBatchFn,
                                      ScalarF64Fn s64Fn, ComplexScalarFn cxScalarFn,
                                      keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexBatch(x, hint, cxBatchFn, cxScalarFn, mr);
    return dispatchRealOnlyUnary(x, hint, f32Fn, f64Fn, s64Fn, mr);
}

template <typename RealToCxFn>
inline Value promoteRealArrayToComplex(const Value &x, RealToCxFn realToCxFn, keel::Allocator *mr)
{
    const bool singleCx = (x.type() == ValueType::SINGLE);
    if (x.isScalar() && !singleCx)
        return Value::complexScalar(realToCxFn(x.elemAsDouble(0)), mr);

    Value cx = createLikeUninit(x, ValueType::COMPLEX, mr);
    if (singleCx)
        cx.setSingleComplex(true);
    const keel::usize n = cx.numel();
    if (n == 0)
        return cx;

    keel::c64 *dst = cx.complexDataMut();
    if (x.type() == ValueType::DOUBLE) {
        const keel::f64 *src = x.doubleData();
        numkit::detail::parallel_for(n, kCxParallelThreshold, [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i)
                dst[i] = realToCxFn(src[i]);
        });
    } else if (x.type() == ValueType::SINGLE) {
        const keel::f32 *src = x.singleData();
        numkit::detail::parallel_for(n, kCxParallelThreshold, [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i)
                dst[i] = realToCxFn(keel::as<keel::f64>(src[i]));
        });
    } else {
        for (keel::usize i = 0; i < n; ++i)
            dst[i] = realToCxFn(x.elemAsDouble(i));
    }
    return cx;
}

template <typename TryF32Fn, typename TryF64Fn, typename InDomFn,
          typename ScalarF64Fn, typename RealToCxFn, typename ComplexScalarFn>
inline Value dispatchTryDomainUnary(const Value &x, Value *hint,
                                    TryF32Fn tryF32, TryF64Fn tryF64,
                                    InDomFn inDomScalar, ScalarF64Fn s64Fn,
                                    RealToCxFn realToCxFn, ComplexScalarFn cxScalarFn,
                                    keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexScalarLoop(x, hint, cxScalarFn, mr);

    if (x.type() == ValueType::SINGLE) {
        if (x.numel() == 0)
            return createLike(x, ValueType::SINGLE, mr);
        Value r = allocOrSteal(x, ValueType::SINGLE, hint, mr);
        if (tryF32(x.singleData(), r.singleDataMut(), r.numel()))
            return r;
        return promoteRealArrayToComplex(x, realToCxFn, mr);
    }

    if (x.type() == ValueType::DOUBLE) {
        if (x.isScalar()) {
            const keel::f64 v = x.toScalar();
            if (!inDomScalar(v))
                return Value::complexScalar(realToCxFn(v), mr);
            return Value::scalar(s64Fn(v), mr);
        }
        if (x.numel() == 0)
            return createLike(x, ValueType::DOUBLE, mr);
        Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        if (tryF64(x.doubleData(), r.doubleDataMut(), r.numel()))
            return r;
        return promoteRealArrayToComplex(x, realToCxFn, mr);
    }

    // Integer / logical / char inputs
    if (x.isScalar()) {
        const keel::f64 v = x.elemAsDouble(0);
        if (!inDomScalar(v))
            return Value::complexScalar(realToCxFn(v), mr);
        return Value::scalar(s64Fn(v), mr);
    }
    const keel::usize n = x.numel();
    if (n == 0)
        return createLike(x, ValueType::DOUBLE, mr);
    Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    keel::f64 *dst = r.doubleDataMut();
    for (keel::usize i = 0; i < n; ++i)
        dst[i] = x.elemAsDouble(i);
    if (tryF64(dst, dst, n))
        return r;
    return promoteRealArrayToComplex(x, realToCxFn, mr);
}

template <typename TryF32Fn, typename TryF64Fn, typename ComplexBatchFn, typename InDomFn,
          typename ScalarF64Fn, typename RealToCxFn, typename ComplexScalarFn>
inline Value dispatchTryDomainSimdCxUnary(const Value &x, Value *hint,
                                          TryF32Fn tryF32, TryF64Fn tryF64,
                                          ComplexBatchFn cxBatchFn,
                                          InDomFn inDomScalar, ScalarF64Fn s64Fn,
                                          RealToCxFn realToCxFn, ComplexScalarFn cxScalarFn,
                                          keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexBatch(x, hint, cxBatchFn, cxScalarFn, mr);
    return dispatchTryDomainUnary(x, hint, tryF32, tryF64, inDomScalar, s64Fn, realToCxFn, cxScalarFn, mr);
}

template <typename F32BinFn, typename F64BinFn, typename ScalarBinFn>
inline Value dispatchRealBinarySameOrBroadcast(const Value &a, const Value &b,
                                               F32BinFn f32Bin, F64BinFn f64Bin,
                                               ScalarBinFn scalarBin, keel::Allocator *mr)
{
    if (!a.isComplex() && !b.isComplex()) {
        if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
            if (a.isScalar() && b.isScalar())
                return Value::scalar(scalarBin(a.toScalar(), b.toScalar()), mr);
            if (!a.isScalar() && !b.isScalar() && a.dims() == b.dims()) {
                if (a.numel() == 0)
                    return createLike(a, ValueType::DOUBLE, mr);
                Value r = createLikeUninit(a, ValueType::DOUBLE, mr);
                f64Bin(a.doubleData(), b.doubleData(), r.doubleDataMut(), a.numel());
                return r;
            }
        } else if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
            if (a.dims() == b.dims()) {
                if (a.numel() == 0)
                    return createLike(a, ValueType::SINGLE, mr);
                Value r = createLikeUninit(a, ValueType::SINGLE, mr);
                f32Bin(a.singleData(), b.singleData(), r.singleDataMut(), a.numel());
                return r;
            }
        }
    }
    return elementwiseDouble(a, b, scalarBin, mr);
}

// ── MATLAB principal branch-cut helpers for out-of-domain real -> complex ──

inline keel::c64 asinRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= -1.0 && v <= 1.0)   return keel::c64(keel::asin(v), 0.0);
    if (v > 1.0)                 return keel::c64(keel::kHalfPi, -keel::acosh(v));
    return keel::c64(-keel::kHalfPi, keel::acosh(-v));
}

inline keel::c64 acosRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= -1.0 && v <= 1.0)   return keel::c64(keel::acos(v), 0.0);
    if (v > 1.0)                 return keel::c64(0.0, keel::acosh(v));
    return keel::c64(keel::kPi, -keel::acosh(-v));
}

inline keel::c64 atanhRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= -1.0 && v <= 1.0)   return keel::c64(keel::atanh(v), 0.0);
    return keel::c64(keel::atanh(1.0 / v), v > 0.0 ? keel::kHalfPi : -keel::kHalfPi);
}

inline keel::c64 acoshRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= 1.0)                return keel::c64(keel::acosh(v), 0.0);
    return keel::acosh(keel::c64(v, 0.0));
}

inline keel::c64 sqrtRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= 0.0)                return keel::c64(keel::sqrt(v), 0.0);
    return keel::c64(0.0, keel::sqrt(-v));
}

inline keel::c64 logRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= 0.0)                return keel::c64(keel::log(v), 0.0);
    return keel::c64(keel::log(-v), keel::kPi);
}

inline keel::c64 log2RealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= 0.0)                return keel::c64(keel::log2(v), 0.0);
    return keel::log(keel::c64(v, 0.0)) / keel::log(2.0);
}

inline keel::c64 log10RealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= 0.0)                return keel::c64(keel::log10(v), 0.0);
    return keel::log10(keel::c64(v, 0.0));
}

inline keel::c64 log1pRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v))         return keel::c64(v, 0.0);
    if (v >= -1.0)               return keel::c64(keel::log1p(v), 0.0);
    return keel::c64(keel::log(-(1.0 + v)), keel::kPi);
}

} // namespace numkit::builtin::vmath_detail
