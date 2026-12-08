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

template <typename T>
inline Value makeScalarT(T v, ValueType outType, keel::Allocator *mr)
{
    if (outType == ValueType::DOUBLE)
        return Value::scalar(keel::as<keel::f64>(v), mr);
    if (outType == ValueType::LOGICAL)
        return Value::logicalScalar(v != 0, mr);
    auto r = Value::matrix(1, 1, outType, mr);
    static_cast<T *>(r.rawDataMut())[0] = v;
    return r;
}

template <typename T>
inline constexpr T quietNanFor() noexcept
{
    if constexpr (keel::IsSame<T, keel::f32>) return keel::kNaNF;
    else if constexpr (keel::IsSame<T, keel::f64>) return keel::kNaN;
    else return T{};
}

// Walk every output cell along dim `redDim` (1-based). Writes best to
// dst[outIdx] and (1-based) source position to dstI[outIdx]. Handles
// 2D / 3D / ND uniformly via stride arithmetic.
template <typename T, typename Cmp>
void minMaxAlongDim(const Value &x, keel::i32 redDim, T *dst, keel::f64 *dstI, Cmp cmp)
{
    const auto &d = x.dims();
    const keel::i32 redAxis = redDim - 1;
    const keel::usize sliceLen = d.dim(redAxis);
    keel::usize B = 1u;
    for (keel::i32 i = 0; i < redAxis; ++i) B *= d.dim(i);
    keel::usize O = 1u;
    for (keel::i32 i = redAxis + 1; i < d.ndim(); ++i) O *= d.dim(i);

    if (sliceLen == 0u || B == 0u || O == 0u) return;
    const keel::usize total = B * sliceLen * O;
    const T *rawSrc = static_cast<const T *>(x.rawData());

    if (B == 1u) {
        const keel::usize thresh = (total >= 65536u && O >= 2u) ? 2u : (O + 1u);
        numkit::detail::parallel_for(O, thresh,
            [&](keel::usize o0, keel::usize o1) {
                for (keel::usize o = o0; o < o1; ++o) {
                    const keel::usize baseOff = o * sliceLen;
                    const T *col = rawSrc + baseOff;
                    T best = col[0];
                    keel::usize bi = 0u;
                    for (keel::usize k = 1u; k < sliceLen; ++k) {
                        const T v = col[k];
                        if (cmp(v, best)) { best = v; bi = k; }
                    }
                    dst[o] = best;
                    dstI[o] = keel::as<keel::f64>(bi + 1u);
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return;
    }

    constexpr keel::usize kStrip = 64u;
    const keel::usize nStrips = (B + kStrip - 1u) / kStrip;
    const keel::usize nTasks  = O * nStrips;
    const keel::usize thresh  = (total >= 65536u && nTasks >= 2u) ? 2u : (nTasks + 1u);
    numkit::detail::parallel_for(nTasks, thresh,
        [&](keel::usize t0, keel::usize t1) {
            T bestBuf[kStrip];
            keel::usize idxBuf[kStrip];
            for (keel::usize t = t0; t < t1; ++t) {
                const keel::usize o   = t / nStrips;
                const keel::usize s   = t % nStrips;
                const keel::usize b0  = s * kStrip;
                const keel::usize len = keel::min(kStrip, B - b0);
                const keel::usize oBase = o * sliceLen * B + b0;
                const T *r0 = rawSrc + oBase;
                for (keel::usize i = 0u; i < len; ++i) {
                    bestBuf[i] = r0[i];
                    idxBuf[i]  = 0u;
                }
                for (keel::usize k = 1u; k < sliceLen; ++k) {
                    const T *rk = rawSrc + oBase + k * B;
                    for (keel::usize i = 0u; i < len; ++i) {
                        const T v = rk[i];
                        if (cmp(v, bestBuf[i])) {
                            bestBuf[i] = v;
                            idxBuf[i]  = k;
                        }
                    }
                }
                const keel::usize outBase = o * B + b0;
                for (keel::usize i = 0u; i < len; ++i) {
                    dst[outBase + i]  = bestBuf[i];
                    dstI[outBase + i] = keel::as<keel::f64>(idxBuf[i] + 1u);
                }
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

// Construct the right-shaped (value, idx) output pair for reduction
// along `redDim` of x: value array has `outType`, idx array has DOUBLE.
inline keel::Pair<Value, Value>
allocMinMaxOutputs(const Value &x, keel::i32 redDim, ValueType outType, keel::Allocator *mr)
{
    const bool nonEmptySlice = (x.dims().dim(redDim - 1) > 0u);
    if (x.dims().ndim() >= 4 && redDim >= 1) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto shape = numkit::ops::outShapeForDimND(x, redDim, scratch.allocator());
        const keel::i32 nd = keel::as<keel::i32>(shape.size());
        if (nonEmptySlice) {
            return {Value::matrixNDUninit(shape.data(), nd, outType, mr),
                    Value::matrixNDUninit(shape.data(), nd, ValueType::DOUBLE, mr)};
        }
        return {Value::matrixND(shape.data(), nd, outType, mr),
                Value::matrixND(shape.data(), nd, ValueType::DOUBLE, mr)};
    }
    auto outShape = numkit::ops::outShapeForDim(x, redDim);
    if (nonEmptySlice) {
        return {createMatrixUninit(outShape, outType, mr),
                createMatrixUninit(outShape, ValueType::DOUBLE, mr)};
    }
    return {createMatrix(outShape, outType, mr),
            createMatrix(outShape, ValueType::DOUBLE, mr)};
}

inline keel::Tuple<Value, Value>
emptyMinMaxResult(const Value &x, keel::i32 dimArg, ValueType outType, keel::Allocator *mr)
{
    if (outType == ValueType::EMPTY)
        outType = ValueType::DOUBLE;
    const auto &d = x.dims();
    keel::i32 opDim = dimArg;
    if (opDim < 1) {
        opDim = 1;
        const keel::i32 nd = d.ndim();
        for (keel::i32 i = 0; i < nd; ++i)
            if (d.dim(i) != 1) { opDim = i + 1; break; }
    }
    auto clamp1 = [](keel::usize s) -> keel::usize { return s < 1 ? s : 1; };
    DimsArg o{d.rows(), d.cols(), d.is3D() ? d.pages() : 0};
    switch (opDim) {
        case 1: o.rows  = clamp1(o.rows); break;
        case 2: o.cols  = clamp1(o.cols); break;
        case 3: o.pages = (o.pages == 0) ? 0 : 1; break;
        default: break;
    }
    return {createMatrix(o, outType, mr),
            createMatrix(o, ValueType::DOUBLE, mr)};
}

template <typename T, typename Cmp>
keel::Tuple<Value, Value>
reduceMinMaxAllT(const Value &x, Cmp cmp, ValueType outType, keel::Allocator *mr)
{
    if (x.numel() == 0)
        throw numkit::Error("min/max of empty array is not supported");
    if (x.isScalar() || x.dims().isVector()) {
        const keel::usize n = x.numel();
        const T *ptr = static_cast<const T *>(x.rawData());
        if (!x.isScalar() && n >= 65536u) {
            constexpr keel::usize kChunk = 65536u;
            const keel::usize nChunks = (n + kChunk - 1u) / kChunk;
            keel::SmallArray<T, 64> chunkBest;
            keel::SmallArray<keel::usize, 64> chunkIdx;
            chunkBest.resize(nChunks);
            chunkIdx.resize(nChunks);
            T *cbPtr = chunkBest.data();
            keel::usize *ciPtr = chunkIdx.data();
            keel::parallel_for(nChunks, keel::usize{1},
                [=](keel::usize c0, keel::usize c1) noexcept {
                    for (keel::usize c = c0; c < c1; ++c) {
                        const keel::usize s = c * kChunk;
                        const keel::usize e = keel::min(n, s + kChunk);
                        T bVal = ptr[s];
                        keel::usize bIdx = s;
                        for (keel::usize i = s + 1u; i < e; ++i) {
                            const T v = ptr[i];
                            if (cmp(v, bVal)) { bVal = v; bIdx = i; }
                        }
                        cbPtr[c] = bVal;
                        ciPtr[c] = bIdx;
                    }
                });
            T best = cbPtr[0];
            keel::usize bi = ciPtr[0];
            for (keel::usize c = 1u; c < nChunks; ++c) {
                if (cmp(cbPtr[c], best)) { best = cbPtr[c]; bi = ciPtr[c]; }
            }
            return keel::make_tuple(makeScalarT<T>(best, outType, mr),
                                   Value::scalar(keel::as<keel::f64>(bi + 1), mr));
        }
        T best = ptr[0];
        keel::usize bi = 0;
        for (keel::usize i = 1; i < n; ++i) {
            const T v = ptr[i];
            if (cmp(v, best)) { best = v; bi = i; }
        }
        return keel::make_tuple(makeScalarT<T>(best, outType, mr),
                               Value::scalar(keel::as<keel::f64>(bi + 1), mr));
    }
    const keel::i32 redDim = numkit::ops::firstNonSingletonDim(x);
    auto [out, outIdx] = allocMinMaxOutputs(x, redDim, outType, mr);
    minMaxAlongDim<T>(x, redDim, static_cast<T *>(out.rawDataMut()), outIdx.doubleDataMut(), cmp);
    return keel::make_tuple(keel::move(out), keel::move(outIdx));
}

template <typename T, typename Cmp>
keel::Tuple<Value, Value>
reduceMinMaxAlongDimT(const Value &x, keel::i32 dim, Cmp cmp, ValueType outType, keel::Allocator *mr)
{
    if (x.isScalar() || x.dims().isVector()) {
        if (dim != numkit::ops::firstNonSingletonDim(x)) {
            const keel::usize n = x.numel();
            const T *src = static_cast<const T *>(x.rawData());
            if (!x.dims().isVector()) {
                return keel::make_tuple(makeScalarT<T>(src[0], outType, mr),
                                        Value::scalar(1.0, mr));
            }
            Value out    = createMatrix({x.dims().rows(), x.dims().cols(), 0}, outType, mr);
            Value outIdx = createMatrix({x.dims().rows(), x.dims().cols(), 0}, ValueType::DOUBLE, mr);
            T *dst = static_cast<T *>(out.rawDataMut());
            keel::f64 *dstI = outIdx.doubleDataMut();
            for (keel::usize i = 0; i < n; ++i) {
                dst[i]  = src[i];
                dstI[i] = 1.0;
            }
            return keel::make_tuple(keel::move(out), keel::move(outIdx));
        }
        return reduceMinMaxAllT<T>(x, cmp, outType, mr);
    }
    auto [out, outIdx] = allocMinMaxOutputs(x, dim, outType, mr);
    minMaxAlongDim<T>(x, dim, static_cast<T *>(out.rawDataMut()), outIdx.doubleDataMut(), cmp);
    return keel::make_tuple(keel::move(out), keel::move(outIdx));
}

template <bool IsMax>
inline bool complexBetter(keel::c64 v, keel::c64 best, bool allReal) noexcept
{
    if (allReal)
        return IsMax ? (v.real() > best.real()) : (v.real() < best.real());
    return IsMax ? ops::complexMagAngleLess(best, v)
                 : ops::complexMagAngleLess(v, best);
}

inline keel::Pair<Value, Value>
allocComplexMinMaxOutputs(const Value &x, keel::i32 redDim, keel::Allocator *mr)
{
    if (x.dims().ndim() >= 4 && redDim >= 1 && redDim <= x.dims().ndim()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto shape = numkit::ops::outShapeForDimND(x, redDim, scratch.allocator());
        return {Value::matrixND(shape.data(), (keel::i32) shape.size(), ValueType::COMPLEX, mr),
                Value::matrixND(shape.data(), (keel::i32) shape.size(), ValueType::DOUBLE,  mr)};
    }
    auto outShape = numkit::ops::outShapeForDim(x, redDim);
    return {createMatrix(outShape, ValueType::COMPLEX, mr),
            createMatrix(outShape, ValueType::DOUBLE,  mr)};
}


template <typename RunSliceFn>
inline void runComplexMinMaxSlices(const Dims &d, keel::i32 redDim, RunSliceFn &&runSlice)
{
    const keel::i32 redAxis = redDim - 1;
    const keel::usize sliceLen = d.dim(redAxis);
    keel::usize B = 1;
    for (keel::i32 i = 0; i < redAxis; ++i) B *= d.dim(i);
    keel::usize O = 1;
    for (keel::i32 i = redAxis + 1; i < d.ndim(); ++i) O *= d.dim(i);
    if (B == 1) {
        for (keel::usize o = 0; o < O; ++o) runSlice(o, o * sliceLen, 1, sliceLen);
    } else {
        for (keel::usize o = 0; o < O; ++o)
            for (keel::usize b = 0; b < B; ++b)
                runSlice(o * B + b, o * sliceLen * B + b, B, sliceLen);
    }
}

template <bool IsMax, bool OmitNan>
keel::Tuple<Value, Value>
reduceMinMaxComplexAll(const Value &x, keel::Allocator *mr, const char *fn)
{
    if (x.numel() == 0)
        throw Error(keel::format("{} of empty array is not supported", fn),
                     0, 0, fn, "", keel::format("numkit:{}:empty", fn));
    const keel::c64 *data = x.complexData();
    auto isNan = [](keel::c64 c) noexcept { return keel::is_nan(c.real()) || keel::is_nan(c.imag()); };
    bool allReal = true;
    if constexpr (OmitNan) {
        for (keel::usize i = 0; i < x.numel(); ++i) {
            if (isNan(data[i])) continue;
            if (data[i].imag() != 0.0) { allReal = false; break; }
        }
    } else {
        allReal = keel::vmath::all_imag_zero(data, x.numel());
    }
    auto scanSlice = [&](keel::usize baseOff, keel::usize stride, keel::usize n,
                         keel::c64 &best, keel::usize &bi) -> bool {
        if constexpr (!OmitNan) {
            best = data[baseOff];
            bi = 0;
            for (keel::usize k = 1; k < n; ++k) {
                const keel::c64 v = data[baseOff + k * stride];
                if (complexBetter<IsMax>(v, best, allReal)) { best = v; bi = k; }
            }
            return true;
        } else {
            keel::usize firstValid = keel::Limits<keel::usize>::kMax;
            for (keel::usize k = 0; k < n; ++k) {
                const keel::c64 v = data[baseOff + k * stride];
                if (isNan(v)) continue;
                if (firstValid == keel::Limits<keel::usize>::kMax || complexBetter<IsMax>(v, best, allReal)) {
                    best = v; bi = k; firstValid = k;
                }
            }
            return firstValid != keel::Limits<keel::usize>::kMax;
        }
    };
    if (x.isScalar() || x.dims().isVector()) {
        keel::c64 best{};
        keel::usize bi = 0;
        if (!scanSlice(0, 1, x.numel(), best, bi))
            return keel::make_tuple(Value::complexScalar(keel::c64(keel::kNaN, 0.0), mr), Value::scalar(1.0, mr));
        return keel::make_tuple(Value::complexScalar(best, mr), Value::scalar(keel::as<keel::f64>(bi + 1), mr));
    }
    const keel::i32 redDim = numkit::ops::firstNonSingletonDim(x);
    auto [out, outIdx] = allocComplexMinMaxOutputs(x, redDim, mr);
    keel::c64 *dst = out.complexDataMut();
    keel::f64 *dstI = outIdx.doubleDataMut();
    runComplexMinMaxSlices(x.dims(), redDim, [&](keel::usize outOff, keel::usize baseOff, keel::usize stride, keel::usize n) {
        keel::c64 best{};
        keel::usize bi = 0;
        if (!scanSlice(baseOff, stride, n, best, bi)) {
            dst[outOff] = keel::c64(keel::kNaN, 0.0);
            dstI[outOff] = 1.0;
        } else {
            dst[outOff] = best;
            dstI[outOff] = keel::as<keel::f64>(bi + 1);
        }
    });
    return keel::make_tuple(keel::move(out), keel::move(outIdx));
}

template <bool IsMax, bool OmitNan>
keel::Tuple<Value, Value>
reduceMinMaxComplexAlongDim(const Value &x, keel::i32 dim, keel::Allocator *mr, const char *fn)
{
    if (x.isScalar() || x.dims().isVector()) {
        if (dim != numkit::ops::firstNonSingletonDim(x)) {
            const keel::usize n = x.numel();
            if (!x.dims().isVector())
                return keel::make_tuple(Value::complexScalar(x.complexData()[0], mr), Value::scalar(1.0, mr));
            Value out    = createMatrix({x.dims().rows(), x.dims().cols(), 0}, ValueType::COMPLEX, mr);
            Value outIdx = createMatrix({x.dims().rows(), x.dims().cols(), 0}, ValueType::DOUBLE,  mr);
            keel::c64 *dst = out.complexDataMut();
            keel::f64 *dstI = outIdx.doubleDataMut();
            const keel::c64 *src = x.complexData();
            for (keel::usize i = 0; i < n; ++i) { dst[i] = src[i]; dstI[i] = 1.0; }
            return keel::make_tuple(keel::move(out), keel::move(outIdx));
        }
        return reduceMinMaxComplexAll<IsMax, OmitNan>(x, mr, fn);
    }
    const keel::c64 *data = x.complexData();
    auto isNan = [](keel::c64 c) noexcept { return keel::is_nan(c.real()) || keel::is_nan(c.imag()); };
    bool allReal = true;
    if constexpr (OmitNan) {
        for (keel::usize i = 0; i < x.numel(); ++i) {
            if (isNan(data[i])) continue;
            if (data[i].imag() != 0.0) { allReal = false; break; }
        }
    } else {
        allReal = keel::vmath::all_imag_zero(data, x.numel());
    }
    auto [out, outIdx] = allocComplexMinMaxOutputs(x, dim, mr);
    keel::c64 *dst = out.complexDataMut();
    keel::f64 *dstI = outIdx.doubleDataMut();
    runComplexMinMaxSlices(x.dims(), dim, [&](keel::usize outOff, keel::usize baseOff, keel::usize stride, keel::usize n) {
        if constexpr (!OmitNan) {
            keel::c64 best = data[baseOff];
            keel::usize bi = 0;
            for (keel::usize k = 1; k < n; ++k) {
                const keel::c64 v = data[baseOff + k * stride];
                if (complexBetter<IsMax>(v, best, allReal)) { best = v; bi = k; }
            }
            dst[outOff] = best;
            dstI[outOff] = keel::as<keel::f64>(bi + 1);
        } else {
            keel::usize firstValid = keel::Limits<keel::usize>::kMax;
            keel::c64 best{};
            keel::usize bi = 0;
            for (keel::usize k = 0; k < n; ++k) {
                const keel::c64 v = data[baseOff + k * stride];
                if (isNan(v)) continue;
                if (firstValid == keel::Limits<keel::usize>::kMax || complexBetter<IsMax>(v, best, allReal)) {
                    best = v; bi = k; firstValid = k;
                }
            }
            if (firstValid == keel::Limits<keel::usize>::kMax) {
                dst[outOff] = keel::c64(keel::kNaN, 0.0);
                dstI[outOff] = 1.0;
            } else {
                dst[outOff] = best;
                dstI[outOff] = keel::as<keel::f64>(bi + 1);
            }
        }
    });
    return keel::make_tuple(keel::move(out), keel::move(outIdx));
}
template <bool IsMax, typename Cmp>
keel::Tuple<Value, Value>
dispatchMinMaxAll(const Value &x, Cmp cmp, keel::Allocator *mr, const char *fn);

template <bool IsMax, typename Cmp>
keel::Tuple<Value, Value>
dispatchMinMaxAlongDim(const Value &x, keel::i32 dim, Cmp cmp, keel::Allocator *mr, const char *fn);

template <typename T>
inline bool isElemNan(T v)
{
    if constexpr (keel::IsFloatingPoint<T>) return keel::is_nan(v);
    else                                   return false;
}

template <typename T, typename Cmp>
void minMaxNanAlongDim(const Value &x, keel::i32 redDim, T *dst, keel::f64 *dstI, Cmp cmp)
{
    const auto &d = x.dims();
    const keel::i32 redAxis = redDim - 1;
    const keel::usize sliceLen = d.dim(redAxis);
    keel::usize B = 1u;
    for (keel::i32 i = 0; i < redAxis; ++i) B *= d.dim(i);
    keel::usize O = 1u;
    for (keel::i32 i = redAxis + 1; i < d.ndim(); ++i) O *= d.dim(i);

    if (sliceLen == 0u || B == 0u || O == 0u) return;
    const keel::usize total = B * sliceLen * O;
    const T *rawSrc = static_cast<const T *>(x.rawData());

    if (B == 1u) {
        const keel::usize thresh = (total >= 65536u && O >= 2u) ? 2u : (O + 1u);
        numkit::detail::parallel_for(O, thresh,
            [&](keel::usize o0, keel::usize o1) {
                for (keel::usize o = o0; o < o1; ++o) {
                    const keel::usize baseOff = o * sliceLen;
                    const T *col = rawSrc + baseOff;
                    keel::usize firstValid = keel::Limits<keel::usize>::kMax;
                    T best{};
                    for (keel::usize k = 0u; k < sliceLen; ++k) {
                        const T v = col[k];
                        if (isElemNan(v)) continue;
                        if (firstValid == keel::Limits<keel::usize>::kMax || cmp(v, best)) {
                            best = v; firstValid = k;
                        }
                    }
                    if (firstValid == keel::Limits<keel::usize>::kMax) {
                        dst[o] = quietNanFor<T>();
                        dstI[o] = 1.0;
                    } else {
                        dst[o] = best;
                        dstI[o] = keel::as<keel::f64>(firstValid + 1u);
                    }
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return;
    }

    constexpr keel::usize kStrip = 64u;
    const keel::usize nStrips = (B + kStrip - 1u) / kStrip;
    const keel::usize nTasks  = O * nStrips;
    const keel::usize thresh  = (total >= 65536u && nTasks >= 2u) ? 2u : (nTasks + 1u);
    numkit::detail::parallel_for(nTasks, thresh,
        [&](keel::usize t0, keel::usize t1) {
            T bestBuf[kStrip];
            keel::usize fvBuf[kStrip];
            for (keel::usize t = t0; t < t1; ++t) {
                const keel::usize o   = t / nStrips;
                const keel::usize s   = t % nStrips;
                const keel::usize b0  = s * kStrip;
                const keel::usize len = keel::min(kStrip, B - b0);
                const keel::usize oBase = o * sliceLen * B + b0;
                for (keel::usize i = 0u; i < len; ++i) {
                    bestBuf[i] = T{};
                    fvBuf[i]   = keel::Limits<keel::usize>::kMax;
                }
                for (keel::usize k = 0u; k < sliceLen; ++k) {
                    const T *rk = rawSrc + oBase + k * B;
                    for (keel::usize i = 0u; i < len; ++i) {
                        const T v = rk[i];
                        if (isElemNan(v)) continue;
                        if (fvBuf[i] == keel::Limits<keel::usize>::kMax || cmp(v, bestBuf[i])) {
                            bestBuf[i] = v; fvBuf[i] = k;
                        }
                    }
                }
                const keel::usize outBase = o * B + b0;
                for (keel::usize i = 0u; i < len; ++i) {
                    if (fvBuf[i] == keel::Limits<keel::usize>::kMax) {
                        dst[outBase + i]  = quietNanFor<T>();
                        dstI[outBase + i] = 1.0;
                    } else {
                        dst[outBase + i]  = bestBuf[i];
                        dstI[outBase + i] = keel::as<keel::f64>(fvBuf[i] + 1u);
                    }
                }
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

template <typename T, typename Cmp>
keel::Tuple<Value, Value>
reduceMinMaxNanAllT(const Value &x, Cmp cmp, ValueType outType, keel::Allocator *mr)
{
    if (x.numel() == 0)
        throw numkit::Error("min/max of empty array is not supported");
    if (x.isScalar() || x.dims().isVector()) {
        const keel::usize n = x.numel();
        const T *ptr = static_cast<const T *>(x.rawData());
        if (!x.isScalar() && n >= 65536u) {
            constexpr keel::usize kChunk = 65536u;
            const keel::usize nChunks = (n + kChunk - 1u) / kChunk;
            keel::SmallArray<T, 64> chunkBest;
            keel::SmallArray<keel::usize, 64> chunkIdx;
            chunkBest.resize(nChunks);
            chunkIdx.resize(nChunks);
            T *cbPtr = chunkBest.data();
            keel::usize *ciPtr = chunkIdx.data();
            keel::parallel_for(nChunks, keel::usize{1},
                [=](keel::usize c0, keel::usize c1) noexcept {
                    for (keel::usize c = c0; c < c1; ++c) {
                        const keel::usize s = c * kChunk;
                        const keel::usize e = keel::min(n, s + kChunk);
                        keel::usize fv = keel::Limits<keel::usize>::kMax;
                        T bVal{};
                        for (keel::usize i = s; i < e; ++i) {
                            const T v = ptr[i];
                            if (isElemNan(v)) continue;
                            if (fv == keel::Limits<keel::usize>::kMax || cmp(v, bVal)) {
                                bVal = v; fv = i;
                            }
                        }
                        cbPtr[c] = bVal;
                        ciPtr[c] = fv;
                    }
                });
            keel::usize firstValid = keel::Limits<keel::usize>::kMax;
            T best{};
            for (keel::usize c = 0u; c < nChunks; ++c) {
                const keel::usize ci = ciPtr[c];
                if (ci == keel::Limits<keel::usize>::kMax) continue;
                if (firstValid == keel::Limits<keel::usize>::kMax || cmp(cbPtr[c], best)) {
                    best = cbPtr[c]; firstValid = ci;
                }
            }
            if (firstValid == keel::Limits<keel::usize>::kMax) {
                return keel::make_tuple(makeScalarT<T>(quietNanFor<T>(), outType, mr),
                                       Value::scalar(1.0, mr));
            }
            return keel::make_tuple(makeScalarT<T>(best, outType, mr),
                                   Value::scalar(keel::as<keel::f64>(firstValid + 1), mr));
        }
        keel::usize firstValid = keel::Limits<keel::usize>::kMax;
        T best{};
        for (keel::usize i = 0; i < n; ++i) {
            const T v = ptr[i];
            if (isElemNan(v)) continue;
            if (firstValid == keel::Limits<keel::usize>::kMax || cmp(v, best)) {
                best = v; firstValid = i;
            }
        }
        if (firstValid == keel::Limits<keel::usize>::kMax) {
            return keel::make_tuple(makeScalarT<T>(quietNanFor<T>(), outType, mr),
                                   Value::scalar(1.0, mr));
        }
        return keel::make_tuple(makeScalarT<T>(best, outType, mr),
                               Value::scalar(keel::as<keel::f64>(firstValid + 1), mr));
    }
    const keel::i32 redDim = numkit::ops::firstNonSingletonDim(x);
    auto [out, outIdx] = allocMinMaxOutputs(x, redDim, outType, mr);
    minMaxNanAlongDim<T>(x, redDim,
                         static_cast<T *>(out.rawDataMut()),
                         outIdx.doubleDataMut(), cmp);
    return keel::make_tuple(keel::move(out), keel::move(outIdx));
}

template <typename T, typename Cmp>
keel::Tuple<Value, Value>
reduceMinMaxNanAlongDimT(const Value &x, keel::i32 dim, Cmp cmp, ValueType outType, keel::Allocator *mr)
{
    if (x.isScalar() || x.dims().isVector()) {
        if (dim != numkit::ops::firstNonSingletonDim(x))
            return reduceMinMaxAlongDimT<T>(x, dim, cmp, outType, mr);
        return reduceMinMaxNanAllT<T>(x, cmp, outType, mr);
    }
    auto [out, outIdx] = allocMinMaxOutputs(x, dim, outType, mr);
    minMaxNanAlongDim<T>(x, dim,
                         static_cast<T *>(out.rawDataMut()),
                         outIdx.doubleDataMut(), cmp);
    return keel::make_tuple(keel::move(out), keel::move(outIdx));
}


template <bool IsMax, typename Cmp>
keel::Tuple<Value, Value>
dispatchMinMaxNanAll(const Value &x, Cmp cmp, keel::Allocator *mr, const char *fn)
{
    if (x.numel() == 0) return emptyMinMaxResult(x, -1, x.type(), mr);
    switch (x.type()) {
    case ValueType::DOUBLE:  return reduceMinMaxNanAllT<keel::f64>(x, cmp, ValueType::DOUBLE, mr);
    case ValueType::SINGLE:  return reduceMinMaxNanAllT<keel::f32>(x, cmp, ValueType::SINGLE, mr);
    case ValueType::COMPLEX: return reduceMinMaxComplexAll<IsMax, true>(x, mr, fn);
    default:                 return dispatchMinMaxAll<IsMax>(x, cmp, mr, fn);
    }
}

template <bool IsMax, typename Cmp>
keel::Tuple<Value, Value>
dispatchMinMaxNanAlongDim(const Value &x, keel::i32 dim, Cmp cmp,
                          keel::Allocator *mr, const char *fn)
{
    if (x.numel() == 0) return emptyMinMaxResult(x, dim, x.type(), mr);
    switch (x.type()) {
    case ValueType::DOUBLE:  return reduceMinMaxNanAlongDimT<keel::f64>(x, dim, cmp, ValueType::DOUBLE, mr);
    case ValueType::SINGLE:  return reduceMinMaxNanAlongDimT<keel::f32>(x, dim, cmp, ValueType::SINGLE, mr);
    case ValueType::COMPLEX: return reduceMinMaxComplexAlongDim<IsMax, true>(x, dim, mr, fn);
    default:                 return dispatchMinMaxAlongDim<IsMax>(x, dim, cmp, mr, fn);
    }
}

template <bool IsMax, typename Cmp>
keel::Tuple<Value, Value>
dispatchMinMaxAll(const Value &x, Cmp cmp, keel::Allocator *mr, const char *fn)
{
    if (x.numel() == 0) return emptyMinMaxResult(x, -1, x.type(), mr);
    switch (x.type()) {
    case ValueType::DOUBLE:  return reduceMinMaxAllT<keel::f64>(x, cmp, ValueType::DOUBLE,  mr);
    case ValueType::SINGLE:  return reduceMinMaxAllT<keel::f32>(x, cmp, ValueType::SINGLE,  mr);
    case ValueType::INT8:    return reduceMinMaxAllT<keel::i8 >(x, cmp, ValueType::INT8,    mr);
    case ValueType::INT16:   return reduceMinMaxAllT<keel::i16>(x, cmp, ValueType::INT16,   mr);
    case ValueType::INT32:   return reduceMinMaxAllT<keel::i32>(x, cmp, ValueType::INT32,   mr);
    case ValueType::INT64:   return reduceMinMaxAllT<keel::i64>(x, cmp, ValueType::INT64,   mr);
    case ValueType::UINT8:   return reduceMinMaxAllT<keel::u8 >(x, cmp, ValueType::UINT8,   mr);
    case ValueType::UINT16:  return reduceMinMaxAllT<keel::u16>(x, cmp, ValueType::UINT16,  mr);
    case ValueType::UINT32:  return reduceMinMaxAllT<keel::u32>(x, cmp, ValueType::UINT32,  mr);
    case ValueType::UINT64:  return reduceMinMaxAllT<keel::u64>(x, cmp, ValueType::UINT64,  mr);
    case ValueType::LOGICAL: return reduceMinMaxAllT<keel::u8 >(x, cmp, ValueType::LOGICAL, mr);
    case ValueType::CHAR:    return reduceMinMaxAllT<char     >(x, cmp, ValueType::CHAR,    mr);
    case ValueType::COMPLEX: return reduceMinMaxComplexAll<IsMax, false>(x, mr, fn);
    default:
        throw Error(keel::format("{}: unsupported input type", fn),
                     0, 0, fn, "", keel::format("numkit:{}:type", fn));
    }
}

template <bool IsMax, typename Cmp>
keel::Tuple<Value, Value>
dispatchMinMaxAlongDim(const Value &x, keel::i32 dim, Cmp cmp, keel::Allocator *mr, const char *fn)
{
    if (x.numel() == 0) return emptyMinMaxResult(x, dim, x.type(), mr);
    switch (x.type()) {
    case ValueType::DOUBLE:  return reduceMinMaxAlongDimT<keel::f64>(x, dim, cmp, ValueType::DOUBLE,  mr);
    case ValueType::SINGLE:  return reduceMinMaxAlongDimT<keel::f32>(x, dim, cmp, ValueType::SINGLE,  mr);
    case ValueType::INT8:    return reduceMinMaxAlongDimT<keel::i8 >(x, dim, cmp, ValueType::INT8,    mr);
    case ValueType::INT16:   return reduceMinMaxAlongDimT<keel::i16>(x, dim, cmp, ValueType::INT16,   mr);
    case ValueType::INT32:   return reduceMinMaxAlongDimT<keel::i32>(x, dim, cmp, ValueType::INT32,   mr);
    case ValueType::INT64:   return reduceMinMaxAlongDimT<keel::i64>(x, dim, cmp, ValueType::INT64,   mr);
    case ValueType::UINT8:   return reduceMinMaxAlongDimT<keel::u8 >(x, dim, cmp, ValueType::UINT8,   mr);
    case ValueType::UINT16:  return reduceMinMaxAlongDimT<keel::u16>(x, dim, cmp, ValueType::UINT16,  mr);
    case ValueType::UINT32:  return reduceMinMaxAlongDimT<keel::u32>(x, dim, cmp, ValueType::UINT32,  mr);
    case ValueType::UINT64:  return reduceMinMaxAlongDimT<keel::u64>(x, dim, cmp, ValueType::UINT64,  mr);
    case ValueType::LOGICAL: return reduceMinMaxAlongDimT<keel::u8 >(x, dim, cmp, ValueType::LOGICAL, mr);
    case ValueType::CHAR:    return reduceMinMaxAlongDimT<char     >(x, dim, cmp, ValueType::CHAR,    mr);
    case ValueType::COMPLEX: return reduceMinMaxComplexAlongDim<IsMax, false>(x, dim, mr, fn);
    default:
        throw Error(keel::format("{}: unsupported input type", fn),
                     0, 0, fn, "", keel::format("numkit:{}:type", fn));
    }
}


} // namespace

// ── max/min with index ───────────────────────────────────────────────
//
// Per reference engine semantics, min/max preserve the input element type
// (default 'native' mode). The value array is T-typed; the index
// array is always DOUBLE. COMPLEX inputs are rejected (no order
// defined on complex). Dispatch over ValueType picks the right T
// instantiation for DOUBLE, SINGLE, INT8..INT64, UINT8..UINT64,
// LOGICAL (storage = uint8) and CHAR (storage = char).


keel::Tuple<Value, Value> max(const Value &x, keel::Allocator *mr)
{
    return dispatchMinMaxAll<true>(x, [](auto v, auto best) { return v > best; }, mr, "max");
}

keel::Tuple<Value, Value> min(const Value &x, keel::Allocator *mr)
{
    return dispatchMinMaxAll<false>(x, [](auto v, auto best) { return v < best; }, mr, "min");
}

keel::Tuple<Value, Value> max(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0) return max(x, mr);
    const keel::i32 d = numkit::ops::resolveDim(x, dim, "max");
    return dispatchMinMaxAlongDim<true>(x, d, [](auto v, auto best) { return v > best; }, mr, "max");
}

keel::Tuple<Value, Value> maxOmitNan(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0)
        return dispatchMinMaxNanAll<true>(x, [](auto v, auto best) { return v > best; }, mr, "max");
    const keel::i32 d = numkit::ops::resolveDim(x, dim, "max");
    return dispatchMinMaxNanAlongDim<true>(x, d, [](auto v, auto best) { return v > best; }, mr, "max");
}

keel::Tuple<Value, Value> minOmitNan(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0)
        return dispatchMinMaxNanAll<false>(x, [](auto v, auto best) { return v < best; }, mr, "min");
    const keel::i32 d = numkit::ops::resolveDim(x, dim, "min");
    return dispatchMinMaxNanAlongDim<false>(x, d, [](auto v, auto best) { return v < best; }, mr, "min");
}

keel::Tuple<Value, Value> min(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0) return min(x, mr);
    const keel::i32 d = numkit::ops::resolveDim(x, dim, "min");
    return dispatchMinMaxAlongDim<false>(x, d, [](auto v, auto best) { return v < best; }, mr, "min");
}


} // namespace numkit::builtin
