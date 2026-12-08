#pragma once

// NOTE: helpers.hpp is engine-free — it uses only the Value substrate + ops
// factories, never Engine/CallContext. Keeping it off <nk/core/engine.hpp>
// is what lets toolbox compute files include it without dragging in the engine.
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/dims_args.hpp>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/ops/value_factory.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>

namespace numkit {

// Promote pair to complex if either operand is complex.
inline keel::Pair<Value, Value> promoteToComplex(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    Value ca = a, cb = b;
    if (a.isComplex() && !b.isComplex())
        cb.promoteToComplex(mr);
    else if (!a.isComplex() && b.isComplex())
        ca.promoteToComplex(mr);
    return {ca, cb};
}

// 2D implicit expansion check: returns true if dims match or one is 1.
inline bool broadcastDims(keel::usize ar, keel::usize ac, keel::usize br, keel::usize bc,
                          keel::usize &outR, keel::usize &outC)
{
    if (ar != br && ar != 1 && br != 1) return false;
    if (ac != bc && ac != 1 && bc != 1) return false;
    outR = keel::max(ar, br);
    outC = keel::max(ac, bc);
    return true;
}

using ops::DimsArg;
using ops::createMatrix;
using ops::createMatrixUninit;
using ops::createForDims;
using ops::createForDimsUninit;
using ops::createLike;
using ops::createLikeUninit;

// abs() for an integer-typed Value: preserves class and saturates (abs(intmin) -> intmax).
inline Value absIntegerSaturate(const Value &x, keel::Allocator *mr = nullptr)
{
    auto satSigned = [&](auto tag) {
        using T = decltype(tag);
        Value r = createLikeUninit(x, x.type(), mr);
        keel::vmath::sat_abs<T>(x.data<T>(), r.dataMut<T>(), x.numel());
        return r;
    };
    switch (x.type()) {
    case ValueType::INT8:   return satSigned(keel::i8{});
    case ValueType::INT16:  return satSigned(keel::i16{});
    case ValueType::INT32:  return satSigned(keel::i32{});
    case ValueType::INT64:  return satSigned(keel::i64{});
    case ValueType::UINT8:
    case ValueType::UINT16:
    case ValueType::UINT32:
    case ValueType::UINT64: return x;
    default:                return x;
    }
}

// Exact same-class copy preserving full 64-bit integer precision.
inline Value copyIntegerSameClass(const Value &x, keel::Allocator *mr = nullptr)
{
    if (x.isEmpty())
        return createLike(x, x.type(), mr);
    Value r = createLikeUninit(x, x.type(), mr);
    keel::mem_copy(r.rawDataMut(), x.rawData(), x.rawBytes());
    return r;
}

// Shape-preserving empty result for a binary op where at least one operand is empty.
inline Value emptyResultForBinary(const Value &a, const Value &b,
                                   ValueType outType, keel::Allocator *mr = nullptr)
{
    const bool aShaper = !a.isScalar();
    const bool bShaper = !b.isScalar();
    if (aShaper && bShaper && a.dims() != b.dims()) {
        auto msg = keel::format("Matrix dimensions must agree. a=[{}x{}], b=[{}x{}] (line 211)",
                                a.dims().rows(), a.dims().cols(), b.dims().rows(), b.dims().cols());
        throw numkit::Error(msg.c_str());
    }
    const Value &shape = aShaper ? a : (bShaper ? b : a);
    return createLike(shape, outType, mr);
}

// Arithmetic output type promotion: complex > single > integer > double.
inline ValueType arithOutType(const Value &a, const Value &b)
{
    if (a.isComplex() || b.isComplex()) return ValueType::COMPLEX;
    if (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE) return ValueType::SINGLE;
    if (isIntegerType(a.type())) return a.type();
    if (isIntegerType(b.type())) return b.type();
    return ValueType::DOUBLE;
}

inline Value emptyArithResult(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    Value r = emptyResultForBinary(a, b, arithOutType(a, b), mr);
    if (r.isComplex() && (a.isSingleComplex() || a.type() == ValueType::SINGLE ||
                          b.isSingleComplex() || b.type() == ValueType::SINGLE))
        r.setSingleComplex(true);
    return r;
}

inline void validateBroadcastDimsOrThrow(const Value &a, const Value &b, Dims &outD,
                                         const char *lineTag = "line 332")
{
    if (broadcastDimsND(a.dims(), b.dims(), outD))
        return;
    if (a.dims().ndim() >= 4 || b.dims().ndim() >= 4) {
        throw numkit::Error("ND dimensions must broadcast: each axis must match or be 1");
    }
    if (a.dims().is3D() || b.dims().is3D()) {
        throw numkit::Error("3D dimensions must broadcast: each axis must match or be 1");
    }
    auto msg = keel::format("Matrix dimensions must agree. a=[{}x{}], b=[{}x{}] ({})",
                            a.dims().rows(), a.dims().cols(),
                            b.dims().rows(), b.dims().cols(), lineTag);
    throw numkit::Error(msg.c_str());
}

inline keel::vmath::CoalescedBroadcast coalesceValueBroadcast(const Dims &da, const Dims &db, const Dims &outD)
{
    keel::usize bufA[Dims::kMaxRank];
    keel::usize bufB[Dims::kMaxRank];
    keel::usize bufOut[Dims::kMaxRank];
    const keel::usize nA = keel::as<keel::usize>(da.ndim());
    const keel::usize nB = keel::as<keel::usize>(db.ndim());
    const keel::usize nO = keel::as<keel::usize>(outD.ndim());
    da.toPaddedArray(keel::MutArrayRef<keel::usize>(bufA, nA), 1u);
    db.toPaddedArray(keel::MutArrayRef<keel::usize>(bufB, nB), 1u);
    outD.toPaddedArray(keel::MutArrayRef<keel::usize>(bufOut, nO), 1u);
    return keel::vmath::coalesce_broadcast_nd(
        keel::ArrayRef<keel::usize>(bufA, nA),
        keel::ArrayRef<keel::usize>(bufB, nB),
        keel::ArrayRef<keel::usize>(bufOut, nO));
}

template <typename Ta, typename Tb, typename Tout, typename Op>
inline void runValueBroadcast(const Ta *pa, const Dims &da,
                              const Tb *pb, const Dims &db,
                              Tout *dst, const Dims &outD, Op op,
                              keel::usize parThresh = numkit::detail::kCheapElementwiseThreshold)
{
    keel::usize bufA[Dims::kMaxRank];
    keel::usize bufB[Dims::kMaxRank];
    keel::usize bufOut[Dims::kMaxRank];
    const keel::usize nA = keel::as<keel::usize>(da.ndim());
    const keel::usize nB = keel::as<keel::usize>(db.ndim());
    const keel::usize nO = keel::as<keel::usize>(outD.ndim());
    da.toPaddedArray(keel::MutArrayRef<keel::usize>(bufA, nA), 1u);
    db.toPaddedArray(keel::MutArrayRef<keel::usize>(bufB, nB), 1u);
    outD.toPaddedArray(keel::MutArrayRef<keel::usize>(bufOut, nO), 1u);
#if !defined(NUMKIT_WITH_THREADS)
    parThresh = keel::Limits<keel::usize>::kMax;
#endif
    keel::vmath::broadcast_nd(
        pa, keel::ArrayRef<keel::usize>(bufA, nA),
        pb, keel::ArrayRef<keel::usize>(bufB, nB),
        dst, keel::ArrayRef<keel::usize>(bufOut, nO),
        keel::move(op), parThresh, numkit::detail::kElementwiseMaxWorkers);
}

template <typename Tin, typename Tout, typename Op>
inline void runValueUnaryMap(const Tin *src, Tout *dst, keel::usize n, Op op,
                             keel::usize parThresh = numkit::detail::kCheapElementwiseThreshold)
{
#if !defined(NUMKIT_WITH_THREADS)
    parThresh = keel::Limits<keel::usize>::kMax;
#endif
    keel::vmath::unary_map(src, dst, n, keel::move(op),
                           parThresh, numkit::detail::kElementwiseMaxWorkers);
}

template <typename T, typename Op>
Value elementwiseTyped(const Value &a, const Value &b, ValueType targetType, Op op, keel::Allocator *mr = nullptr)
{
    if (a.isEmpty() || b.isEmpty())
        return emptyResultForBinary(a, b, targetType, mr);

    auto readScalarTyped = [](const Value &v, ValueType tgt) -> T {
        if (v.type() == tgt) return v.data<T>()[0];
        if constexpr (keel::IsIntegral<T>)
            return keel::round_sat<T>(v.toScalar());
        else
            return static_cast<T>(v.toScalar());
    };

    if (a.isScalar() && b.isScalar()) {
        const T res = op(readScalarTyped(a, targetType), readScalarTyped(b, targetType));
        if (targetType == ValueType::DOUBLE)
            return Value::scalar(keel::as<keel::f64>(res), mr);
        auto r = Value::matrixUninit(1u, 1u, targetType, mr);
        r.dataMut<T>()[0] = res;
        return r;
    }

    Dims outD;
    if (a.isScalar()) outD = b.dims();
    else if (b.isScalar() || a.dims() == b.dims()) outD = a.dims();
    else validateBroadcastDimsOrThrow(a, b, outD, "line 913");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto getTypedPtr = [&](const Value &v, Value &hold) -> const T * {
        if (v.type() == targetType) return v.data<T>();
        if constexpr (keel::IsSame<T, keel::f64>) {
            (void)hold;
            return v.viewDouble(scratch).data();
        } else if constexpr (keel::IsSame<T, keel::f32>) {
            (void)hold;
            return v.viewSingle(scratch).data();
        } else {
            hold = Value::convertSaturateRound(v, targetType, scratch.allocator());
            return hold.data<T>();
        }
    };
    Value holdA, holdB;
    const T *pa = getTypedPtr(a, holdA);
    const T *pb = getTypedPtr(b, holdB);

    auto r = createForDimsUninit(outD, targetType, mr);
    runValueBroadcast(pa, a.dims(), pb, b.dims(), r.dataMut<T>(), outD, keel::move(op));
    return r;
}

template <typename Op>
Value elementwiseDouble(const Value &a, const Value &b, Op op, keel::Allocator *mr = nullptr)
{
    if (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE) {
        return elementwiseTyped<keel::f32>(a, b, ValueType::SINGLE,
            [op](keel::f32 x, keel::f32 y) -> keel::f32 {
                return keel::as<keel::f32>(op(keel::as<keel::f64>(x), keel::as<keel::f64>(y)));
            }, mr);
    }
    if (a.isEmpty() || b.isEmpty())
        return emptyResultForBinary(a, b, ValueType::DOUBLE, mr);
    if (a.isScalar() && b.isScalar())
        return Value::scalar(op(a.toScalar(), b.toScalar()), mr);
    if (a.type() != ValueType::DOUBLE || b.type() != ValueType::DOUBLE)
        return elementwiseTyped<keel::f64>(a, b, ValueType::DOUBLE, keel::move(op), mr);

    Dims outD;
    if (a.isScalar()) outD = b.dims();
    else if (b.isScalar() || a.dims() == b.dims()) outD = a.dims();
    else validateBroadcastDimsOrThrow(a, b, outD, "line 332");

    auto r = createForDimsUninit(outD, ValueType::DOUBLE, mr);
    runValueBroadcast(a.doubleData(), a.dims(), b.doubleData(), b.dims(),
                      r.doubleDataMut(), outD, keel::move(op));
    return r;
}

// Elementwise binary op on complex arrays, narrowing all-real results back to real.
template <typename Op>
Value elementwiseComplex(const Value &a, const Value &b, Op op, keel::Allocator *mr = nullptr)
{
    const bool outSingle = a.isSingleComplex() || a.type() == ValueType::SINGLE ||
                           b.isSingleComplex() || b.type() == ValueType::SINGLE;
    if (a.isEmpty() || b.isEmpty()) {
        Value r = emptyResultForBinary(a, b, ValueType::COMPLEX, mr);
        if (outSingle && r.isComplex()) r.setSingleComplex(true);
        return r;
    }
    if (a.isScalar() && b.isScalar()) {
        const keel::c64 res = op(a.toComplex(), b.toComplex());
        if (res.imag() == 0.0) {
            if (outSingle) {
                Value s = Value::matrixUninit(1u, 1u, ValueType::SINGLE, mr);
                s.singleDataMut()[0] = keel::as<keel::f32>(res.real());
                return s;
            }
            return Value::scalar(res.real(), mr);
        }
        Value r = Value::complexScalar(res, mr);
        if (outSingle) r.setSingleComplex(true);
        return r;
    }

    Dims outD;
    if (a.isScalar()) outD = b.dims();
    else if (b.isScalar() || a.dims() == b.dims()) outD = a.dims();
    else validateBroadcastDimsOrThrow(a, b, outD, "line 454");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> av = a.viewComplex(scratch);
    const keel::ArrayRef<keel::c64> bv = b.viewComplex(scratch);
    auto r = createForDimsUninit(outD, ValueType::COMPLEX, mr);
    if (outSingle) r.setSingleComplex(true);
    runValueBroadcast(av.data(), a.dims(), bv.data(), b.dims(), r.complexDataMut(), outD,
                      keel::move(op), numkit::detail::kCheapElementwiseThreshold / 2u);
    return ops::narrowComplexIfReal(r, mr);
}

template <typename Op>
Value unaryDouble(const Value &a, Op op, keel::Allocator *mr = nullptr)
{
    if (a.type() == ValueType::SINGLE) {
        if (a.numel() == 0u) return createLike(a, ValueType::SINGLE, mr);
        auto r = createLikeUninit(a, ValueType::SINGLE, mr);
        runValueUnaryMap(a.singleData(), r.singleDataMut(), a.numel(),
            [op](keel::f32 v) -> keel::f32 {
                return keel::as<keel::f32>(op(keel::as<keel::f64>(v)));
            });
        return r;
    }
    if (a.isScalar()) return Value::scalar(op(a.toScalar()), mr);
    if (a.numel() == 0u) return createLike(a, ValueType::DOUBLE, mr);
    auto r = createLikeUninit(a, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *src = a.viewDouble(scratch).data();
    runValueUnaryMap(src, r.doubleDataMut(), a.numel(), keel::move(op));
    return r;
}

template <typename Op>
Value unaryComplex(const Value &a, Op op, keel::Allocator *mr = nullptr)
{
    const bool singleCx = a.isSingleComplex();
    if (a.isScalar()) {
        const keel::c64 v = op(a.toComplex());
        if (v.imag() == 0.0) {
            if (singleCx) {
                Value s = Value::matrixUninit(1u, 1u, ValueType::SINGLE, mr);
                s.singleDataMut()[0] = keel::as<keel::f32>(v.real());
                return s;
            }
            return Value::scalar(v.real(), mr);
        }
        auto r = Value::complexScalar(v, mr);
        if (singleCx) r.setSingleComplex(true);
        return r;
    }
    if (a.numel() == 0u) {
        auto r = createLike(a, ValueType::COMPLEX, mr);
        if (singleCx) r.setSingleComplex(true);
        return r;
    }
    auto r = createLikeUninit(a, ValueType::COMPLEX, mr);
    if (singleCx) r.setSingleComplex(true);
    runValueUnaryMap(a.complexData(), r.complexDataMut(), a.numel(), keel::move(op),
                     numkit::detail::kCheapElementwiseThreshold / 2u);
    return ops::narrowComplexIfReal(r, mr);
}

// Resolve target integer/single type from a pair (throws on mismatched int classes).
inline ValueType resolveIntegerPairType(const Value &a, const Value &b)
{
    const ValueType ta = a.type(), tb = b.type();
    const bool ai = isIntegerType(ta), bi = isIntegerType(tb);
    const bool af = isFloatType(ta),   bf = isFloatType(tb);
    const bool aS = (ta == ValueType::SINGLE), bS = (tb == ValueType::SINGLE);

    if (ai && bi) {
        if (ta != tb)
            throw numkit::Error("Integers can only be combined with integers of the same class");
        return ta;
    }
    if (ai && (bf || tb == ValueType::LOGICAL)) return ta;
    if (bi && (af || ta == ValueType::LOGICAL)) return tb;
    if (aS || bS) return ValueType::SINGLE;
    return ValueType::EMPTY;
}

template <typename Op>
Value dispatchIntegerBinaryOp(const Value &a, const Value &b, Op op, keel::Allocator *mr = nullptr)
{
    const ValueType target = resolveIntegerPairType(a, b);
    if (target == ValueType::EMPTY) return Value();

    switch (target) {
    case ValueType::INT8:   return elementwiseTyped<keel::i8>(a, b, target, [&](keel::i8 x, keel::i8 y) { return op(x, y); }, mr);
    case ValueType::INT16:  return elementwiseTyped<keel::i16>(a, b, target, [&](keel::i16 x, keel::i16 y) { return op(x, y); }, mr);
    case ValueType::INT32:  return elementwiseTyped<keel::i32>(a, b, target, [&](keel::i32 x, keel::i32 y) { return op(x, y); }, mr);
    case ValueType::INT64:  return elementwiseTyped<keel::i64>(a, b, target, [&](keel::i64 x, keel::i64 y) { return op(x, y); }, mr);
    case ValueType::UINT8:  return elementwiseTyped<keel::u8>(a, b, target, [&](keel::u8 x, keel::u8 y) { return op(x, y); }, mr);
    case ValueType::UINT16: return elementwiseTyped<keel::u16>(a, b, target, [&](keel::u16 x, keel::u16 y) { return op(x, y); }, mr);
    case ValueType::UINT32: return elementwiseTyped<keel::u32>(a, b, target, [&](keel::u32 x, keel::u32 y) { return op(x, y); }, mr);
    case ValueType::UINT64: return elementwiseTyped<keel::u64>(a, b, target, [&](keel::u64 x, keel::u64 y) { return op(x, y); }, mr);
    case ValueType::SINGLE: return elementwiseTyped<keel::f32>(a, b, target, [&](keel::f32 x, keel::f32 y) { return op(x, y); }, mr);
    default: return Value();
    }
}

template <typename T, typename Op>
Value unaryTyped(const Value &a, ValueType targetType, Op op, keel::Allocator *mr = nullptr)
{
    if (a.isEmpty())
        return createLike(a, targetType, mr);
    auto r = createLikeUninit(a, targetType, mr);
    runValueUnaryMap(a.data<T>(), r.dataMut<T>(), a.numel(), keel::move(op));
    return r;
}

} // namespace numkit
