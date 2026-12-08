#pragma once
// ops/include/numkit/ops/transform.hpp
//
// Universal N-D (1D..32D) unary and implicit-expansion (broadcast) elementwise
// combinators over `numkit::Value`, supporting zero-copy typed views,
// uninitialized output allocation, multi-threaded execution, and optional
// reference engine `single` precision preservation.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>

namespace numkit::ops {

inline constexpr keel::usize kTransformParallelThreshold = 8192u;

/// Apply scalar `f64 -> f64` function `fn` elementwise across any numeric/logical/char N-D Value `x`.
template <typename Fn>
[[nodiscard]] inline Value mapUnaryDouble(const Value &x, Fn fn,
                                          keel::Allocator *mr = nullptr,
                                          bool preserveSingle = false)
{
    const bool wantSingle = preserveSingle && (x.type() == ValueType::SINGLE);
    if (x.isScalar() && !wantSingle)
        return Value::scalar(fn(x.toScalar()), mr);

    const keel::usize n = x.numel();
    if (n == 0u)
        return Value::forDims(x.dims(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::f64 *xp = xv.data();

    Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    numkit::detail::parallel_for(n, kTransformParallelThreshold, [=](keel::usize s, keel::usize e) {
        for (keel::usize i = s; i < e; ++i)
            od[i] = fn(xp[i]);
    });
    return wantSingle ? narrowDoubleToSingle(out, mr) : out;
}

namespace detail_transform {

template <keel::usize... Is> struct IdxSeq {};
template <keel::usize N, keel::usize... Is> struct MakeIdxSeqImpl : MakeIdxSeqImpl<N - 1u, N - 1u, Is...> {};
template <keel::usize... Is> struct MakeIdxSeqImpl<0u, Is...> { using Type = IdxSeq<Is...>; };
template <keel::usize N> using MakeIdxSeq = typename MakeIdxSeqImpl<N>::Type;

template <keel::usize K, typename Fn, keel::usize... Is>
[[nodiscard]] inline Value evalSameNumelTuple(const keel::f64 *const (&ptrs)[K],
                                              const keel::usize (&numels)[K],
                                              keel::usize nMax,
                                              const Dims &refDims,
                                              Fn fn,
                                              keel::Allocator *mr,
                                              IdxSeq<Is...>)
{
    Value out = Value::forDimsUninit(refDims, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    numkit::detail::parallel_for(nMax, kTransformParallelThreshold, [&](keel::usize s, keel::usize e) {
        for (keel::usize i = s; i < e; ++i)
            od[i] = fn(ptrs[Is][numels[Is] == 1u ? 0u : i]...);
    });
    return out;
}

template <keel::usize K, typename Fn, keel::usize... Is>
[[nodiscard]] inline keel::Tuple<Value, Value> evalStatSameNumelTuple(const keel::f64 *const (&ptrs)[K],
                                                                      const keel::usize (&numels)[K],
                                                                      keel::usize nMax,
                                                                      const Dims &refDims,
                                                                      Fn fn,
                                                                      keel::Allocator *mr,
                                                                      IdxSeq<Is...>)
{
    Value outM = Value::forDimsUninit(refDims, ValueType::DOUBLE, mr);
    Value outV = Value::forDimsUninit(refDims, ValueType::DOUBLE, mr);
    keel::f64 *pm = outM.doubleDataMut();
    keel::f64 *pv = outV.doubleDataMut();
    for (keel::usize i = 0u; i < nMax; ++i) {
        auto [m, v] = fn(ptrs[Is][numels[Is] == 1u ? 0u : i]...);
        pm[i] = m;
        pv[i] = v;
    }
    return {keel::move(outM), keel::move(outV)};
}

} // namespace detail_transform

/// Apply `fn(f64...) -> f64` across any mix of scalars and equal-numel arrays (scalar-or-exact-numel broadcast).
template <typename Fn, typename... Args>
    requires (sizeof...(Args) >= 1u)
[[nodiscard]] inline Value mapSameNumelDouble(Fn fn, keel::Allocator *mr,
                                              keel::StringRef fnName, const Args &... args)
{
    const Value *inputs[sizeof...(Args)] = {&args...};
    const keel::usize numels[sizeof...(Args)] = {args.numel()...};
    keel::usize nMax = 0u;
    const Value *ref = inputs[0];
    for (keel::usize k = 0u; k < sizeof...(Args); ++k) {
        if (numels[k] == 0u)
            return Value::forDims(inputs[k]->dims(), ValueType::DOUBLE, mr);
        if (numels[k] > nMax) {
            nMax = numels[k];
            ref = inputs[k];
        }
    }
    if (nMax == 1u)
        return Value::scalar(fn(args.toScalar()...), mr);
    for (keel::usize k = 0u; k < sizeof...(Args); ++k) {
        if (numels[k] != 1u && numels[k] != nMax) {
            throw Error(keel::format("{}: Non-scalar arguments must match in size.", fnName),
                        0, 0, fnName, "", "numkit:dist:size");
        }
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *ptrs[sizeof...(Args)] = {args.viewDouble(scratch).data()...};
    return detail_transform::evalSameNumelTuple<sizeof...(Args)>(
        ptrs, numels, nMax, ref->dims(), fn, mr, detail_transform::MakeIdxSeq<sizeof...(Args)>{});
}

/// Apply `fn(f64...) -> Tuple<f64, f64>` (mean, var) across scalars and equal-numel parameter arrays.
template <typename Fn, typename... Args>
    requires (sizeof...(Args) >= 1u)
[[nodiscard]] inline keel::Tuple<Value, Value> mapStatPairSameNumel(Fn fn, keel::Allocator *mr,
                                                                    keel::StringRef fnName, const Args &... args)
{
    const Value *inputs[sizeof...(Args)] = {&args...};
    const keel::usize numels[sizeof...(Args)] = {args.numel()...};
    keel::usize nMax = 0u;
    const Value *ref = inputs[0];
    for (keel::usize k = 0u; k < sizeof...(Args); ++k) {
        if (numels[k] == 0u)
            return {Value::forDims(inputs[k]->dims(), ValueType::DOUBLE, mr),
                    Value::forDims(inputs[k]->dims(), ValueType::DOUBLE, mr)};
        if (numels[k] > nMax) {
            nMax = numels[k];
            ref = inputs[k];
        }
    }
    if (nMax == 1u) {
        auto [m, v] = fn(args.toScalar()...);
        return {Value::scalar(m, mr), Value::scalar(v, mr)};
    }
    for (keel::usize k = 0u; k < sizeof...(Args); ++k) {
        if (numels[k] != 1u && numels[k] != nMax) {
            throw Error(keel::format("{}: args must be same size or scalar", fnName),
                        0, 0, fnName, "", "numkit:dim");
        }
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *ptrs[sizeof...(Args)] = {args.viewDouble(scratch).data()...};
    return detail_transform::evalStatSameNumelTuple<sizeof...(Args)>(
        ptrs, numels, nMax, ref->dims(), fn, mr, detail_transform::MakeIdxSeq<sizeof...(Args)>{});
}

/// Replace non-NaN elements of a DOUBLE Value with their upper-tail complement `1.0 - p`.
inline void applyUpperComplementInPlace(Value &y) noexcept
{
    if (y.type() != ValueType::DOUBLE) return;
    keel::f64 *d = y.doubleDataMut();
    const keel::usize n = y.numel();
    for (keel::usize i = 0u; i < n; ++i) {
        if (!keel::is_nan(d[i])) d[i] = 1.0 - d[i];
    }
}

} // namespace numkit::ops
