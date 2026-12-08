// toolboxes/builtin/src/math/elementary/reductions.cpp
//
// Reductions (sum / prod / mean / max / min — single-return forms,
// NaN-aware variants, complex variants) plus the typed-output dispatcher
// used by their adapters. Also hosts linspace / logspace.
//
// trigonometry / exponents / rounding / misc / special live in sibling
// files under math/elementary/. Random generators (rand/randn) live in
// math/random/rng.cpp.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/small_array.h>
#include <keel/thread_pool.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <numkit/builtin/elmat.hpp>       // reshape (for 'all')
#include <numkit/builtin/datafun.hpp>
#include <numkit/builtin/elfun.hpp>       // abs / exp / log / sin / cos adapters

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <numkit/ops/coercions.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/ops/reductions.hpp>
#include "var_reduction.hpp"  // for sumScan + addInto
#include "../elfun/_unary_hint.hpp"  // 3-arg sin/cos/exp/log/abs hint overloads

namespace numkit::builtin {

// ════════════════════════════════════════════════════════════════════════
// Reductions (single-return) — sum / prod / mean
// ════════════════════════════════════════════════════════════════════════

namespace {

// Generic column-/dim-wise reducer: applies op(acc, x) and initializes
// acc with init. For 2D: reduces across rows -> row vector of cols. For 3D:
// reduces along first non-singleton dimension. For vectors/scalars: scalar.
template<typename Op>
Value reduce(const Value &x, Op op, keel::f64 init, keel::Allocator *mr, bool meanMode = false)
{
    // reference engine: a default reduction of the 0x0 empty [] returns the scalar
    // identity, NOT a 1x0 empty: sum([])=0, prod([])=1, mean([])=NaN.
    // (Partial empties like zeros(0,3) keep their per-column shape and are
    // handled by the matrix path below.)
    if (x.dims().ndim() == 2 && x.dims().rows() == 0 && x.dims().cols() == 0)
        return Value::scalar(meanMode ? keel::kNaN : init, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);

    if (x.dims().isVector() || x.isScalar()) {
        keel::f64 acc = init;
        for (keel::usize i = 0; i < xv.size(); ++i)
            acc = op(acc, xv[i]);
        if (meanMode)
            acc /= keel::as<keel::f64>(xv.size());
        return Value::scalar(acc, mr);
    }

    const keel::usize R = x.dims().rows(), C = x.dims().cols();

    if (x.dims().is3D()) {
        const keel::usize P = x.dims().pages();
        const keel::i32 redDim = (R > 1) ? 0 : (C > 1) ? 1 : 2;
        const keel::usize outR = (redDim == 0) ? 1 : R;
        const keel::usize outC = (redDim == 1) ? 1 : C;
        const keel::usize outP = (redDim == 2) ? 1 : P;
        const keel::usize N = (redDim == 0) ? R : (redDim == 1) ? C : P;
        auto r = Value::matrix3d(outR, outC, outP, ValueType::DOUBLE, mr);
        for (keel::usize pp = 0; pp < outP; ++pp)
            for (keel::usize c = 0; c < outC; ++c)
                for (keel::usize rr = 0; rr < outR; ++rr) {
                    keel::f64 acc = init;
                    for (keel::usize k = 0; k < N; ++k) {
                        const keel::usize rIdx = (redDim == 0) ? k : rr;
                        const keel::usize cIdx = (redDim == 1) ? k : c;
                        const keel::usize pIdx = (redDim == 2) ? k : pp;
                        acc = op(acc, xv[pIdx * R * C + cIdx * R + rIdx]);
                    }
                    if (meanMode)
                        acc /= keel::as<keel::f64>(N);
                    r.doubleDataMut()[pp * outR * outC + c * outR + rr] = acc;
                }
        return r;
    }

    auto r = Value::matrix(1, C, ValueType::DOUBLE, mr);
    for (keel::usize c = 0; c < C; ++c) {
        keel::f64 acc = init;
        for (keel::usize rr = 0; rr < R; ++rr)
            acc = op(acc, xv[c * R + rr]);
        if (meanMode)
            acc /= keel::as<keel::f64>(R);
        r.doubleDataMut()[c] = acc;
    }
    return r;
}

template <bool IsMax>
inline bool complexBetter(keel::c64 v, keel::c64 best, bool allReal) noexcept
{
    if (allReal)
        return IsMax ? (v.real() > best.real()) : (v.real() < best.real());
    return IsMax ? ops::complexMagAngleLess(best, v)
                 : ops::complexMagAngleLess(v, best);
}

template <bool IsMax>
inline keel::c64 complexMinMaxPick(keel::c64 a, keel::c64 b, bool omitNan)
{
    const bool aNan = keel::is_nan(a.real()) || keel::is_nan(a.imag());
    const bool bNan = keel::is_nan(b.real()) || keel::is_nan(b.imag());
    if (omitNan) {
        if (aNan && bNan) return a;
        if (aNan)         return b;
        if (bNan)         return a;
    } else {
        if (aNan) return a;
        if (bNan) return b;
    }
    return complexBetter<IsMax>(a, b, /*allReal=*/false) ? a : b;
}


inline Value allocReducedDoubleUninit(const Value &x, keel::i32 d, keel::Allocator *mr)
{
    const auto &xd = x.dims();
    const keel::i32 nd = xd.ndim();
    if (nd >= 4) {
        keel::usize shape[Dims::kMaxRank];
        for (keel::i32 i = 0; i < nd; ++i)
            shape[i] = (i + 1 == d) ? 1u : xd.dim(i);
        return Value::matrixNDUninit(shape, nd, ValueType::DOUBLE, mr);
    }
    return numkit::ops::createMatrixUninit(numkit::ops::outShapeForDim(x, d),
                                           ValueType::DOUBLE, mr);
}

inline keel::f64 sumScanSingleAsDouble(const keel::f32 *p, keel::usize n) noexcept
{
    keel::f64 a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    keel::usize i = 0u;
    for (; i + 4u <= n; i += 4u) {
        a0 += keel::as<keel::f64>(p[i + 0u]);
        a1 += keel::as<keel::f64>(p[i + 1u]);
        a2 += keel::as<keel::f64>(p[i + 2u]);
        a3 += keel::as<keel::f64>(p[i + 3u]);
    }
    keel::f64 acc = (a0 + a1) + (a2 + a3);
    for (; i < n; ++i)
        acc += keel::as<keel::f64>(p[i]);
    return acc;
}

inline keel::f64 sumVectorDoubleFast(const keel::f64 *src, keel::usize n)
{
    if (n >= 262144u) {
        constexpr keel::usize kChunk = 65536u;
        const keel::usize nChunks = (n + kChunk - 1u) / kChunk;
        keel::SmallArray<keel::f64, 64> partials;
        partials.resize(nChunks);
        keel::f64 *pOut = partials.data();
        numkit::detail::parallel_for(nChunks, keel::usize{2},
            [=](keel::usize c0, keel::usize c1) {
                for (keel::usize c = c0; c < c1; ++c) {
                    const keel::usize s = c * kChunk;
                    const keel::usize len = keel::min(kChunk, n - s);
                    pOut[c] = sumScan(src + s, len);
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        keel::f64 total = 0.0;
        for (keel::usize c = 0u; c < nChunks; ++c)
            total += pOut[c];
        return total;
    }
    return sumScan(src, n);
}

Value tryFastSumMeanAlongDimND(const Value &x, keel::i32 d, bool isMean, keel::Allocator *mr)
{
    if (x.isEmpty() || x.isScalar() || x.dims().isVector())
        return Value();
    const keel::i32 nd = x.dims().ndim();
    if (d < 1 || d > nd)
        return Value();
    const ValueType vt = x.type();
    if (vt != ValueType::DOUBLE && vt != ValueType::SINGLE && vt != ValueType::LOGICAL)
        return Value();

    const keel::i32 redAxis = d - 1;
    const keel::usize N = x.dims().dim(redAxis);
    keel::usize B = 1u;
    for (keel::i32 i = 0; i < redAxis; ++i) B *= x.dims().dim(i);
    keel::usize O = 1u;
    for (keel::i32 i = redAxis + 1; i < nd; ++i) O *= x.dims().dim(i);
    const keel::usize total = B * N * O;
    const keel::f64 denom = isMean ? keel::as<keel::f64>(N) : 1.0;

    Value r = allocReducedDoubleUninit(x, d, mr);
    keel::f64 *dst = r.doubleDataMut();

    if (vt == ValueType::DOUBLE) {
        const keel::f64 *src = x.doubleData();
        if (B == 1u) {
            const keel::usize thresh = (total >= 65536u && O >= 2u) ? 2u : (O + 1u);
            numkit::detail::parallel_for(O, thresh,
                [=](keel::usize o0, keel::usize o1) {
                    if (!isMean && N == 2u) {
                        for (keel::usize o = o0; o < o1; ++o) {
                            const keel::f64 *col = src + o * 2u;
                            dst[o] = col[0] + col[1];
                        }
                    } else if (!isMean && N == 3u) {
                        for (keel::usize o = o0; o < o1; ++o) {
                            const keel::f64 *col = src + o * 3u;
                            dst[o] = (col[0] + col[1]) + col[2];
                        }
                    } else if (N >= 64u) {
                        if (isMean) {
                            for (keel::usize o = o0; o < o1; ++o)
                                dst[o] = sumScan(src + o * N, N) / denom;
                        } else {
                            for (keel::usize o = o0; o < o1; ++o)
                                dst[o] = sumScan(src + o * N, N);
                        }
                    } else {
                        for (keel::usize o = o0; o < o1; ++o) {
                            const keel::f64 *col = src + o * N;
                            keel::f64 acc = 0.0;
                            for (keel::usize i = 0u; i < N; ++i) acc += col[i];
                            dst[o] = isMean ? (acc / denom) : acc;
                        }
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
            return r;
        }

        constexpr keel::usize kStrip = 128u;
        const keel::usize nStrips = (B + kStrip - 1u) / kStrip;
        const keel::usize nTasks  = O * nStrips;
        const keel::usize thresh  = (total >= 65536u && nTasks >= 2u) ? 2u : (nTasks + 1u);
        numkit::detail::parallel_for(nTasks, thresh,
            [=](keel::usize t0, keel::usize t1) {
                keel::f64 accBuf[kStrip];
                for (keel::usize t = t0; t < t1; ++t) {
                    const keel::usize o   = t / nStrips;
                    const keel::usize s   = t % nStrips;
                    const keel::usize b0  = s * kStrip;
                    const keel::usize len = keel::min(kStrip, B - b0);
                    keel::mem_zero(accBuf, len * sizeof(keel::f64));
                    const keel::f64 *oBase = src + o * N * B + b0;
                    for (keel::usize k = 0u; k < N; ++k)
                        addInto(accBuf, oBase + k * B, len);
                    keel::f64 *outPtr = dst + o * B + b0;
                    if (isMean) {
                        for (keel::usize i = 0u; i < len; ++i)
                            outPtr[i] = accBuf[i] / denom;
                    } else {
                        keel::copy(accBuf, accBuf + len, outPtr);
                    }
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return r;
    }

    if (vt == ValueType::SINGLE) {
        const keel::f32 *src = x.singleData();
        if (B == 1u) {
            const keel::usize thresh = (total >= 65536u && O >= 2u) ? 2u : (O + 1u);
            numkit::detail::parallel_for(O, thresh,
                [=](keel::usize o0, keel::usize o1) {
                    for (keel::usize o = o0; o < o1; ++o) {
                        const keel::f64 s = sumScanSingleAsDouble(src + o * N, N);
                        dst[o] = isMean ? (s / denom) : s;
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
            return r;
        }

        constexpr keel::usize kStrip = 128u;
        const keel::usize nStrips = (B + kStrip - 1u) / kStrip;
        const keel::usize nTasks  = O * nStrips;
        const keel::usize thresh  = (total >= 65536u && nTasks >= 2u) ? 2u : (nTasks + 1u);
        numkit::detail::parallel_for(nTasks, thresh,
            [=](keel::usize t0, keel::usize t1) {
                keel::f64 accBuf[kStrip];
                for (keel::usize t = t0; t < t1; ++t) {
                    const keel::usize o   = t / nStrips;
                    const keel::usize s   = t % nStrips;
                    const keel::usize b0  = s * kStrip;
                    const keel::usize len = keel::min(kStrip, B - b0);
                    keel::mem_zero(accBuf, len * sizeof(keel::f64));
                    const keel::f32 *oBase = src + o * N * B + b0;
                    for (keel::usize k = 0u; k < N; ++k) {
                        const keel::f32 *row = oBase + k * B;
                        for (keel::usize i = 0u; i < len; ++i)
                            accBuf[i] += keel::as<keel::f64>(row[i]);
                    }
                    keel::f64 *outPtr = dst + o * B + b0;
                    if (isMean) {
                        for (keel::usize i = 0u; i < len; ++i)
                            outPtr[i] = accBuf[i] / denom;
                    } else {
                        keel::copy(accBuf, accBuf + len, outPtr);
                    }
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return r;
    }

    // ValueType::LOGICAL
    const keel::u8 *src = x.logicalData();
    if (B == 1u) {
        const keel::usize thresh = (total >= 65536u && O >= 2u) ? 2u : (O + 1u);
        numkit::detail::parallel_for(O, thresh,
            [=](keel::usize o0, keel::usize o1) {
                for (keel::usize o = o0; o < o1; ++o) {
                    const keel::u8 *col = src + o * N;
                    keel::usize cnt = 0u;
                    for (keel::usize i = 0u; i < N; ++i)
                        cnt += keel::as<keel::usize>(col[i] != 0u);
                    const keel::f64 val = keel::as<keel::f64>(cnt);
                    dst[o] = isMean ? (val / denom) : val;
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return r;
    }

    constexpr keel::usize kStrip = 256u;
    const keel::usize nStrips = (B + kStrip - 1u) / kStrip;
    const keel::usize nTasks  = O * nStrips;
    const keel::usize thresh  = (total >= 65536u && nTasks >= 2u) ? 2u : (nTasks + 1u);
    numkit::detail::parallel_for(nTasks, thresh,
        [=](keel::usize t0, keel::usize t1) {
            keel::usize counts[kStrip];
            for (keel::usize t = t0; t < t1; ++t) {
                const keel::usize o   = t / nStrips;
                const keel::usize s   = t % nStrips;
                const keel::usize b0  = s * kStrip;
                const keel::usize len = keel::min(kStrip, B - b0);
                keel::mem_zero(counts, len * sizeof(keel::usize));
                const keel::u8 *oBase = src + o * N * B + b0;
                for (keel::usize k = 0u; k < N; ++k) {
                    const keel::u8 *row = oBase + k * B;
                    for (keel::usize i = 0u; i < len; ++i)
                        counts[i] += keel::as<keel::usize>(row[i] != 0u);
                }
                keel::f64 *outPtr = dst + o * B + b0;
                if (isMean) {
                    for (keel::usize i = 0u; i < len; ++i)
                        outPtr[i] = keel::as<keel::f64>(counts[i]) / denom;
                } else {
                    for (keel::usize i = 0u; i < len; ++i)
                        outPtr[i] = keel::as<keel::f64>(counts[i]);
                }
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
    return r;
}

} // namespace

Value sum(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty())
        return reduce(x, [](keel::f64 a, keel::f64 b) { return a + b; }, 0.0, mr);
    if (x.isScalar() || x.dims().isVector()) {
        if (x.type() == ValueType::DOUBLE && x.numel() >= 64u)
            return Value::scalar(sumVectorDoubleFast(x.doubleData(), x.numel()), mr);
        if (x.type() == ValueType::SINGLE && x.numel() >= 64u)
            return Value::scalar(sumScanSingleAsDouble(x.singleData(), x.numel()), mr);
        return reduce(x, [](keel::f64 a, keel::f64 b) { return a + b; }, 0.0, mr);
    }
    return sum(x, numkit::ops::firstNonSingletonDim(x), mr);
}

Value sum(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0) return sum(x, mr);
    const keel::i32 d = numkit::ops::resolveDim(x, dim, "sum");
    {
        Value fast = tryFastSumMeanAlongDimND(x, d, /*isMean=*/false, mr);
        if (!fast.isUnset()) return fast;
    }

    return numkit::ops::applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            keel::f64 acc = 0.0;
            for (keel::usize i = 0; i < n; ++i) acc += slice[i];
            return acc;
        }, mr);
}

Value prod(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty() || x.isScalar() || x.dims().isVector())
        return reduce(x, [](keel::f64 a, keel::f64 b) { return a * b; }, 1.0, mr);
    return prod(x, numkit::ops::firstNonSingletonDim(x), mr);
}

Value prod(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0) return prod(x, mr);
    const keel::i32 d = numkit::ops::resolveDim(x, dim, "prod");
    return numkit::ops::applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            keel::f64 acc = 1.0;
            for (keel::usize i = 0; i < n; ++i) acc *= slice[i];
            return acc;
        }, mr);
}

Value mean(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty())
        return reduce(x, [](keel::f64 a, keel::f64 b) { return a + b; }, 0.0, mr, /*meanMode=*/true);
    if (x.isScalar() || x.dims().isVector()) {
        if (x.type() == ValueType::DOUBLE && x.numel() >= 64u) {
            const keel::f64 s = sumVectorDoubleFast(x.doubleData(), x.numel());
            return Value::scalar(s / keel::as<keel::f64>(x.numel()), mr);
        }
        if (x.type() == ValueType::SINGLE && x.numel() >= 64u) {
            const keel::f64 s = sumScanSingleAsDouble(x.singleData(), x.numel());
            return Value::scalar(s / keel::as<keel::f64>(x.numel()), mr);
        }
        return reduce(x, [](keel::f64 a, keel::f64 b) { return a + b; }, 0.0, mr, /*meanMode=*/true);
    }
    return mean(x, numkit::ops::firstNonSingletonDim(x), mr);
}

Value mean(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0) return mean(x, mr);
    const keel::i32 d = numkit::ops::resolveDim(x, dim, "mean");
    {
        Value fast = tryFastSumMeanAlongDimND(x, d, /*isMean=*/true, mr);
        if (!fast.isUnset()) return fast;
    }
    return numkit::ops::applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            keel::f64 acc = 0.0;
            for (keel::usize i = 0; i < n; ++i) acc += slice[i];
            return acc / keel::as<keel::f64>(n);
        }, mr);
}

// Elementwise complex binary min/max, shared by max/min and their omitnan
// variants: compare by |z|, ties by angle(z); a NaN-component operand is omitted
// (omitNan) or propagates (see complexMinMaxPick). Diverted FIRST in each binary
// fn — a complex operand must be intercepted before elementwiseDouble (which
// reads doubleData() and throws on complex). bugs/math/maxmin-complex.md.
template <bool IsMax>
static Value complexBinaryMinMax(const Value &a, const Value &b, bool omitNan,
                                 keel::Allocator *p)
{
    return elementwiseComplex(a, b,
        [omitNan](keel::c64 x, keel::c64 y) { return complexMinMaxPick<IsMax>(x, y, omitNan); }, p);
}

template <typename ScalarFn>
static Value tryFastBinaryDoubleMinMax(const Value &a, const Value &b, ScalarFn fn, keel::Allocator *p)
{
    const bool aDblArr = (a.type() == ValueType::DOUBLE && !a.isScalar() && a.numel() > 1);
    const bool bDblArr = (b.type() == ValueType::DOUBLE && !b.isScalar() && b.numel() > 1);
    const bool aScal   = ((a.type() == ValueType::DOUBLE || a.type() == ValueType::LOGICAL) && a.isScalar());
    const bool bScal   = ((b.type() == ValueType::DOUBLE || b.type() == ValueType::LOGICAL) && b.isScalar());

    if (aDblArr && bDblArr && a.dims() == b.dims()) {
        auto out = numkit::ops::createLikeUninit(a, ValueType::DOUBLE, p);
        const keel::f64 *pa = a.doubleData();
        const keel::f64 *pb = b.doubleData();
        keel::f64 *po = out.doubleDataMut();
        const keel::usize n = a.numel();
        numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
            [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i)
                    po[i] = fn(pa[i], pb[i]);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return out;
    }
    if (aDblArr && bScal) {
        auto out = numkit::ops::createLikeUninit(a, ValueType::DOUBLE, p);
        const keel::f64 *pa = a.doubleData();
        const keel::f64 sb = b.toScalar();
        keel::f64 *po = out.doubleDataMut();
        const keel::usize n = a.numel();
        numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
            [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i)
                    po[i] = fn(pa[i], sb);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return out;
    }
    if (aScal && bDblArr) {
        auto out = numkit::ops::createLikeUninit(b, ValueType::DOUBLE, p);
        const keel::f64 sa = a.toScalar();
        const keel::f64 *pb = b.doubleData();
        keel::f64 *po = out.doubleDataMut();
        const keel::usize n = b.numel();
        numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold,
            [=](keel::usize s, keel::usize e) {
                for (keel::usize i = s; i < e; ++i)
                    po[i] = fn(sa, pb[i]);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return out;
    }
    return Value();
}

Value max(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<true>(a, b, /*omitNan=*/false, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept { return keel::fmax(aa, bb); };
    {
        Value fast = tryFastBinaryDoubleMinMax(a, b, fn, p);
        if (!fast.isUnset()) return fast;
    }
    // Integer / single binary form: result follows reference engine type promotion
    // (integer wins over double; single wins over double; same-class
    // integers stay; mixed-class integers throw).
    {
        auto r = dispatchIntegerBinaryOp(a, b,
            [](auto x, auto y) {
                using T = decltype(x);
                if constexpr (keel::IsFloatingPoint<T>) return keel::fmax(x, y);
                else return x > y ? x : y;
            }, p);
        if (!r.isUnset()) return r;
    }
    // fmax (not std::max) ignores NaN like reference engine: max([NaN 6],[5 7]) = [5 7]
    // not [NaN 7]. std::max is order-dependent for NaN and returned NaN here.
    return elementwiseDouble(a, b, fn, p);
}

Value min(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<false>(a, b, /*omitNan=*/false, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept { return keel::fmin(aa, bb); };
    {
        Value fast = tryFastBinaryDoubleMinMax(a, b, fn, p);
        if (!fast.isUnset()) return fast;
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b,
            [](auto x, auto y) {
                using T = decltype(x);
                if constexpr (keel::IsFloatingPoint<T>) return keel::fmin(x, y);
                else return x < y ? x : y;
            }, p);
        if (!r.isUnset()) return r;
    }
    return elementwiseDouble(a, b, fn, p);
}

// Binary nan-aware variants. For floating types, NaN propagates as
// "missing": when one arg is NaN, take the other; both NaN → NaN.
// For integer types, NaN can't occur so omitnan is a no-op (same as
// the regular max/min).
Value maxOmitNanBinary(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<true>(a, b, /*omitNan=*/true, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept {
        if (keel::is_nan(aa)) return bb;
        if (keel::is_nan(bb)) return aa;
        return keel::max(aa, bb);
    };
    {
        Value fast = tryFastBinaryDoubleMinMax(a, b, fn, p);
        if (!fast.isUnset()) return fast;
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b,
            [](auto x, auto y) {
                using T = decltype(x);
                if constexpr (keel::IsFloatingPoint<T>) {
                    if (keel::is_nan(x)) return y;
                    if (keel::is_nan(y)) return x;
                }
                return x > y ? x : y;
            }, p);
        if (!r.isUnset()) return r;
    }
    return elementwiseDouble(a, b, fn, p);
}

Value minOmitNanBinary(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<false>(a, b, /*omitNan=*/true, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept {
        if (keel::is_nan(aa)) return bb;
        if (keel::is_nan(bb)) return aa;
        return keel::min(aa, bb);
    };
    {
        Value fast = tryFastBinaryDoubleMinMax(a, b, fn, p);
        if (!fast.isUnset()) return fast;
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b,
            [](auto x, auto y) {
                using T = decltype(x);
                if constexpr (keel::IsFloatingPoint<T>) {
                    if (keel::is_nan(x)) return y;
                    if (keel::is_nan(y)) return x;
                }
                return x < y ? x : y;
            }, p);
        if (!r.isUnset()) return r;
    }
    return elementwiseDouble(a, b, fn, p);
}

// ── Generators ───────────────────────────────────────────────────────
Value linspace(keel::f64 a, keel::f64 b, keel::usize n, keel::Allocator *mr)
{
    auto r = Value::matrix(1, n, ValueType::DOUBLE, mr);
    if (n == 0)
        return r;
    keel::f64 *out = r.doubleDataMut();
    if (n == 1) {
        out[0] = b;
        return r;
    }
    const keel::f64 n1 = keel::as<keel::f64>(n - 1);
    if (a == -b) {
        const keel::f64 step = b / n1;
        for (keel::usize i = 0; i < n; ++i)
            out[i] = (2.0 * keel::as<keel::f64>(i) - n1) * step;
        out[0] = a;
        out[n - 1] = b;
        if (n % 2 == 1) out[n / 2] = 0.0;
        return r;
    }
    for (keel::usize i = 0; i < n; ++i)
        out[i] = a + (b - a) * keel::as<keel::f64>(i) / n1;
    out[0] = a;
    out[n - 1] = b;
    return r;
}

Value logspace(keel::f64 a, keel::f64 b, keel::usize n, keel::Allocator *mr)
{
    auto r = Value::matrix(1, n, ValueType::DOUBLE, mr);
    if (n == 0)
        return r;
    if (n == 1) {
        r.doubleDataMut()[0] = keel::pow(10.0, b);
        return r;
    }
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 exponent = a + (b - a) * keel::as<keel::f64>(i) / keel::as<keel::f64>(n - 1);
        r.doubleDataMut()[i] = keel::pow(10.0, exponent);
    }
    return r;
}

} // namespace numkit::builtin
