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
        return Value::scalar(fn(x.elemAsDouble(0u)), mr);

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

/// Apply `(f64, f64) -> f64` with full N-D (1D..32D) reference engine implicit expansion.
template <typename Fn>
[[nodiscard]] inline Value mapBinaryBroadcastDouble(const Value &a, const Value &b, Fn fn,
                                                    keel::Allocator *mr = nullptr,
                                                    bool preserveSingle = false)
{
    const bool wantSingle = preserveSingle &&
                            (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE);
    if (a.isScalar() && b.isScalar() && !wantSingle)
        return Value::scalar(fn(a.elemAsDouble(0u), b.elemAsDouble(0u)), mr);

    Dims outD;
    validateBroadcastDimsOrThrow(a, b, outD);
    const keel::usize nOut = outD.numel();
    if (nOut == 0u)
        return Value::forDims(outD, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *ap = a.viewDouble(scratch).data();
    const keel::f64 *bp = b.viewDouble(scratch).data();

    Value out = Value::forDimsUninit(outD, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();

    if (a.isScalar()) {
        const keel::f64 av = ap[0];
        numkit::detail::parallel_for(nOut, kTransformParallelThreshold, [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) od[i] = fn(av, bp[i]);
        });
        return wantSingle ? narrowDoubleToSingle(out, mr) : out;
    }
    if (b.isScalar()) {
        const keel::f64 bv = bp[0];
        numkit::detail::parallel_for(nOut, kTransformParallelThreshold, [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) od[i] = fn(ap[i], bv);
        });
        return wantSingle ? narrowDoubleToSingle(out, mr) : out;
    }
    if (a.dims() == b.dims()) {
        numkit::detail::parallel_for(nOut, kTransformParallelThreshold, [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) od[i] = fn(ap[i], bp[i]);
        });
        return wantSingle ? narrowDoubleToSingle(out, mr) : out;
    }

    const CoalescedBroadcastND cb = coalesceBroadcastND(a.dims(), b.dims(), outD);
    keel::usize outStrides[Dims::kMaxRank];
    outStrides[0] = 1u;
    for (keel::i32 d = 1; d < cb.ndim; ++d)
        outStrides[d] = outStrides[d - 1] * cb.dim[d - 1];

    const keel::usize d0 = (cb.ndim > 0) ? cb.dim[0] : 1u;
    const keel::usize sA0 = (cb.ndim > 0) ? cb.strideA[0] : 0u;
    const keel::usize sB0 = (cb.ndim > 0) ? cb.strideB[0] : 0u;
    const keel::usize outerCount = nOut / d0;

    numkit::detail::parallel_for(outerCount, kTransformParallelThreshold / keel::max<keel::usize>(d0, 1u) + 1u,
        [&](keel::usize os, keel::usize oe) {
            for (keel::usize o = os; o < oe; ++o) {
                keel::usize rem = o;
                keel::usize offA = 0u;
                keel::usize offB = 0u;
                for (keel::i32 ax = 1; ax < cb.ndim; ++ax) {
                    const keel::usize coord = rem % cb.dim[ax];
                    rem /= cb.dim[ax];
                    offA += coord * cb.strideA[ax];
                    offB += coord * cb.strideB[ax];
                }
                runBroadcastInner1D(ap + offA, sA0, bp + offB, sB0, od + o * d0, d0, fn);
            }
        });
    return wantSingle ? narrowDoubleToSingle(out, mr) : out;
}

namespace detail_transform {

inline void computeBroadcastStrides(const Dims &inD, const Dims &outD, keel::usize (&strides)[Dims::kMaxRank]) noexcept
{
    const keel::i32 nIn = inD.ndim();
    const keel::i32 nOut = outD.ndim();
    keel::usize raw = 1u;
    for (keel::i32 d = 0; d < nOut; ++d) {
        const keel::usize len = (d < nIn) ? inD.dim(d) : 1u;
        strides[d] = (len == 1u) ? 0u : raw;
        raw *= len;
    }
}

} // namespace detail_transform

/// Apply `(f64, f64, f64) -> f64` with full N-D (1D..32D) 3-way reference engine implicit expansion.
template <typename Fn>
[[nodiscard]] inline Value mapTernaryBroadcastDouble(const Value &a, const Value &b, const Value &c, Fn fn,
                                                     keel::Allocator *mr = nullptr,
                                                     bool preserveSingle = false)
{
    const bool wantSingle = preserveSingle &&
                            (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE ||
                             c.type() == ValueType::SINGLE);
    if (a.isScalar() && b.isScalar() && c.isScalar() && !wantSingle)
        return Value::scalar(fn(a.elemAsDouble(0u), b.elemAsDouble(0u), c.elemAsDouble(0u)), mr);

    if (b.isScalar() && c.isScalar()) {
        const keel::f64 bv = b.elemAsDouble(0u);
        const keel::f64 cv = c.elemAsDouble(0u);
        return mapUnaryDouble(a, [=](keel::f64 av) { return fn(av, bv, cv); }, mr, wantSingle);
    }

    Dims abD;
    Dims outD;
    if (!broadcastDimsND(a.dims(), b.dims(), abD) || !broadcastDimsND(abD, c.dims(), outD))
        throw numkit::Error("Array dimensions must match or broadcast for ternary operation.");

    const keel::usize nOut = outD.numel();
    if (nOut == 0u)
        return Value::forDims(outD, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *ap = a.viewDouble(scratch).data();
    const keel::f64 *bp = b.viewDouble(scratch).data();
    const keel::f64 *cp = c.viewDouble(scratch).data();

    Value out = Value::forDimsUninit(outD, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();

    if (a.dims() == outD && b.dims() == outD && c.dims() == outD) {
        numkit::detail::parallel_for(nOut, kTransformParallelThreshold, [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) od[i] = fn(ap[i], bp[i], cp[i]);
        });
        return wantSingle ? narrowDoubleToSingle(out, mr) : out;
    }

    keel::usize stA[Dims::kMaxRank]{}, stB[Dims::kMaxRank]{}, stC[Dims::kMaxRank]{};
    detail_transform::computeBroadcastStrides(a.dims(), outD, stA);
    detail_transform::computeBroadcastStrides(b.dims(), outD, stB);
    detail_transform::computeBroadcastStrides(c.dims(), outD, stC);

    const keel::i32 nd = outD.ndim();
    const keel::usize d0 = outD.dim(0);
    const keel::usize outer = nOut / keel::max<keel::usize>(d0, 1u);

    numkit::detail::parallel_for(outer, kTransformParallelThreshold / keel::max<keel::usize>(d0, 1u) + 1u,
        [&](keel::usize os, keel::usize oe) {
            for (keel::usize o = os; o < oe; ++o) {
                keel::usize rem = o;
                keel::usize offA = 0u, offB = 0u, offC = 0u;
                for (keel::i32 ax = 1; ax < nd; ++ax) {
                    const keel::usize dimLen = outD.dim(ax);
                    const keel::usize coord = rem % dimLen;
                    rem /= dimLen;
                    offA += coord * stA[ax];
                    offB += coord * stB[ax];
                    offC += coord * stC[ax];
                }
                keel::f64 *dst = od + o * d0;
                const keel::usize sA0 = stA[0], sB0 = stB[0], sC0 = stC[0];
                for (keel::usize i = 0u; i < d0; ++i)
                    dst[i] = fn(ap[offA + i * sA0], bp[offB + i * sB0], cp[offC + i * sC0]);
            }
        });
    return wantSingle ? narrowDoubleToSingle(out, mr) : out;
}

/// Apply `(f64, f64, f64, f64) -> f64` with full N-D (1D..32D) 4-way reference engine implicit expansion.
template <typename Fn>
[[nodiscard]] inline Value mapQuaternaryBroadcastDouble(const Value &a, const Value &b,
                                                        const Value &c, const Value &d, Fn fn,
                                                        keel::Allocator *mr = nullptr,
                                                        bool preserveSingle = false)
{
    const bool wantSingle = preserveSingle &&
                            (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE ||
                             c.type() == ValueType::SINGLE || d.type() == ValueType::SINGLE);
    if (a.isScalar() && b.isScalar() && c.isScalar() && d.isScalar() && !wantSingle)
        return Value::scalar(fn(a.elemAsDouble(0u), b.elemAsDouble(0u), c.elemAsDouble(0u), d.elemAsDouble(0u)), mr);

    if (b.isScalar() && c.isScalar() && d.isScalar()) {
        const keel::f64 bv = b.elemAsDouble(0u);
        const keel::f64 cv = c.elemAsDouble(0u);
        const keel::f64 dv = d.elemAsDouble(0u);
        return mapUnaryDouble(a, [=](keel::f64 av) { return fn(av, bv, cv, dv); }, mr, wantSingle);
    }

    Dims abD, abcD, outD;
    if (!broadcastDimsND(a.dims(), b.dims(), abD) ||
        !broadcastDimsND(abD, c.dims(), abcD) ||
        !broadcastDimsND(abcD, d.dims(), outD))
        throw numkit::Error("Array dimensions must match or broadcast for quaternary operation.");

    const keel::usize nOut = outD.numel();
    if (nOut == 0u)
        return Value::forDims(outD, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *ap = a.viewDouble(scratch).data();
    const keel::f64 *bp = b.viewDouble(scratch).data();
    const keel::f64 *cp = c.viewDouble(scratch).data();
    const keel::f64 *dp = d.viewDouble(scratch).data();

    Value out = Value::forDimsUninit(outD, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();

    keel::usize stA[Dims::kMaxRank]{}, stB[Dims::kMaxRank]{}, stC[Dims::kMaxRank]{}, stD[Dims::kMaxRank]{};
    detail_transform::computeBroadcastStrides(a.dims(), outD, stA);
    detail_transform::computeBroadcastStrides(b.dims(), outD, stB);
    detail_transform::computeBroadcastStrides(c.dims(), outD, stC);
    detail_transform::computeBroadcastStrides(d.dims(), outD, stD);

    const keel::i32 nd = outD.ndim();
    const keel::usize d0 = outD.dim(0);
    const keel::usize outer = nOut / keel::max<keel::usize>(d0, 1u);

    numkit::detail::parallel_for(outer, kTransformParallelThreshold / keel::max<keel::usize>(d0, 1u) + 1u,
        [&](keel::usize os, keel::usize oe) {
            for (keel::usize o = os; o < oe; ++o) {
                keel::usize rem = o;
                keel::usize offA = 0u, offB = 0u, offC = 0u, offD = 0u;
                for (keel::i32 ax = 1; ax < nd; ++ax) {
                    const keel::usize dimLen = outD.dim(ax);
                    const keel::usize coord = rem % dimLen;
                    rem /= dimLen;
                    offA += coord * stA[ax];
                    offB += coord * stB[ax];
                    offC += coord * stC[ax];
                    offD += coord * stD[ax];
                }
                keel::f64 *dst = od + o * d0;
                const keel::usize sA0 = stA[0], sB0 = stB[0], sC0 = stC[0], sD0 = stD[0];
                for (keel::usize i = 0u; i < d0; ++i)
                    dst[i] = fn(ap[offA + i * sA0], bp[offB + i * sB0], cp[offC + i * sC0], dp[offD + i * sD0]);
            }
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
