// toolboxes/builtin/src/reduction_helpers.hpp
//
// Shared infrastructure for "reduce-along-dim" style operations.
// Used by Phase-1 stats (var/std/median/quantile/prctile/mode) and
// any future reductions that want explicit `dim` support.
//
// Two layouts handled:
//   * 2D matrix (R×C, column-major): dim=1 reduces rows, dim=2 reduces cols
//   * 3D array  (R×C×P, page = R*C stride): dim=1/2/3 reduces that axis
//
// Vectors and scalars: ignore the explicit dim and reduce all elements
// (matching reference engine's "first non-singleton" behavior for vectors).
//
// API: applyAlongDim(x, dim, F) collects each slice into a contiguous
// scratch buffer and calls F(scratch.data(), n, out_index) → double.
// `out_index` is the linear index into the output buffer, useful when
// F needs to write multiple outputs per slice (e.g. mode wants both
// value and count — but we expose that via a separate API).

#pragma once

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/format.h>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/ops/value_factory.hpp>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>


namespace numkit::ops {

// Return reference engine's "first non-singleton dim" (1-based). For an all-
// singleton input (scalar) returns 1. Used when the user omits `dim`.
inline keel::i32 firstNonSingletonDim(const Value &x)
{
    const auto &d = x.dims();
    const keel::i32 nd = d.ndim();
    for (keel::i32 i = 0; i < nd; ++i)
        if (d.dim(i) > 1) return i + 1;
    return 1;
}

// Validate user-supplied dim. dim must be a positive integer; dim
// past the input's actual ndim is treated as a trailing-singleton
// (returns sentinel = ndim+1 so callers know to do an identity copy).
inline keel::i32 validateDim(const Value &x, keel::i32 dim, const char *fn)
{
    if (dim < 1)
        throw Error(keel::format("{}: dim must be a positive integer", fn),
                     0, 0, fn, "", keel::format("numkit:{}:badDim", fn));
    const keel::i32 nd = x.dims().ndim();
    if (dim > nd) {
        // Trailing-singleton semantics — caller produces an identity copy.
        return nd + 1;
    }
    return dim;
}

// Compute output shape for a reduce-along-dim operation. The reduced
// dim becomes 1; other dims preserved.
inline DimsArg outShapeForDim(const Value &x, keel::i32 dim)
{
    const auto &d = x.dims();
    DimsArg o{d.rows(), d.cols(), d.is3D() ? d.pages() : 0};
    switch (dim) {
        case 1: o.rows = 1; break;
        case 2: o.cols = 1; break;
        case 3: o.pages = (o.pages == 0) ? 0 : 1; break;
        default: break; // sentinel: no reduction (handled by caller)
    }
    return o;
}

// Shape of one slice (count of elements traversed when collapsing dim).
inline keel::usize sliceLenForDim(const Value &x, keel::i32 dim)
{
    const auto &d = x.dims();
    switch (dim) {
        case 1: return d.rows();
        case 2: return d.cols();
        case 3: return d.is3D() ? d.pages() : 1;
        default: return 1;
    }
}

// Iterate every (output_index, slice_data) pair. F receives a pointer
// to a contiguous buffer of length sliceLenForDim and writes outputs
// via `outBuf[outIdx] = ...`. Non-DOUBLE inputs are widened once via
// viewDouble (DOUBLE keeps a zero-copy view).
//
// `mr` backs the per-call scratch buffer reused across slices.
namespace detail {

// Unified rank-agnostic (B = inner stride, sliceLen, O = outer blocks)
// slice visitor with automatic multi-threading and 32x32 cache-blocked
// transpose gather when B > 1 so strided reductions (dim >= 2 on 2D/3D/ND)
// read contiguous cache lines instead of thrashing L1/TLB.
template <typename VisitFn>
void forEachSliceBNO(const Value &x, keel::usize B, keel::usize sliceLen,
                     keel::usize O, VisitFn &&visit, keel::Allocator *mr = nullptr)
{
    if (B == 0u || O == 0u) return;
    if (sliceLen == 0u) {
        const keel::usize nOut = B * O;
        for (keel::usize idx = 0u; idx < nOut; ++idx)
            visit(idx, nullptr, 0u);
        return;
    }
    keel::ArenaTemp srcScratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> srcView = x.viewDouble(srcScratch);
    const keel::f64 *src = srcView.data();
    const keel::usize total = B * sliceLen * O;

    if (B == 1u) {
        if (total >= 32768u && O >= 2u) {
            numkit::detail::parallel_for(O, keel::usize{2},
                [&](keel::usize o0, keel::usize o1) {
                    keel::ArenaTemp wArena = keel::get_scratch();
                    keel::Array<keel::f64> scratch(sliceLen, wArena.allocator());
                    keel::f64 *sPtr = scratch.data();
                    for (keel::usize o = o0; o < o1; ++o) {
                        const keel::usize base = o * sliceLen;
                        keel::copy(src + base, src + base + sliceLen, sPtr);
                        visit(o, sPtr, sliceLen);
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
            return;
        }
        keel::Array<keel::f64> scratch(sliceLen, srcScratch.allocator());
        keel::f64 *sPtr = scratch.data();
        for (keel::usize o = 0; o < O; ++o) {
            const keel::usize base = o * sliceLen;
            keel::copy(src + base, src + base + sliceLen, sPtr);
            visit(o, sPtr, sliceLen);
        }
        return;
    }

    constexpr keel::usize kTileB = 32u;
    constexpr keel::usize kTileK = 32u;
    const keel::usize nBTiles = (B + kTileB - 1u) / kTileB;
    const keel::usize nTasks  = O * nBTiles;

    auto runTileRange = [&](keel::usize t0, keel::usize t1, keel::Allocator *alloc) {
        const keel::usize bufCap = keel::min(B, kTileB) * sliceLen;
        keel::Array<keel::f64> tileBuf(bufCap, alloc);
        keel::f64 *tPtr = tileBuf.data();
        for (keel::usize t = t0; t < t1; ++t) {
            const keel::usize o     = t / nBTiles;
            const keel::usize bt    = t % nBTiles;
            const keel::usize b0    = bt * kTileB;
            const keel::usize bLen  = keel::min(kTileB, B - b0);
            const keel::usize oBase = o * sliceLen * B + b0;

            for (keel::usize k0 = 0; k0 < sliceLen; k0 += kTileK) {
                const keel::usize kLen = keel::min(kTileK, sliceLen - k0);
                for (keel::usize dk = 0; dk < kLen; ++dk) {
                    const keel::usize k = k0 + dk;
                    const keel::f64 *row = src + oBase + k * B;
                    for (keel::usize db = 0; db < bLen; ++db)
                        tPtr[db * sliceLen + k] = row[db];
                }
            }

            for (keel::usize db = 0; db < bLen; ++db) {
                const keel::usize outIdx = o * B + b0 + db;
                visit(outIdx, tPtr + db * sliceLen, sliceLen);
            }
        }
    };

    if (total >= 32768u && nTasks >= 2u) {
        numkit::detail::parallel_for(nTasks, keel::usize{2},
            [&](keel::usize t0, keel::usize t1) {
                keel::ArenaTemp wArena = keel::get_scratch();
                runTileRange(t0, t1, wArena.allocator());
            },
            numkit::detail::kElementwiseMaxWorkers);
    } else {
        runTileRange(0u, nTasks, srcScratch.allocator());
    }
}

} // namespace detail

template <typename F>
void forEachSlice(const Value &x, keel::i32 dim, F &&f,
                  keel::Allocator *mr = nullptr)
{
    const auto &d = x.dims();
    const keel::usize R = d.rows(), C = d.cols(), P = d.is3D() ? d.pages() : 1u;
    if (dim == 1) {
        detail::forEachSliceBNO(x, 1u, R, C * P, keel::forward<F>(f), mr);
    } else if (dim == 2) {
        detail::forEachSliceBNO(x, R, C, P, keel::forward<F>(f), mr);
    } else if (dim == 3) {
        detail::forEachSliceBNO(x, R * C, P, 1u, keel::forward<F>(f), mr);
    }
}

// ND output-shape helper (any rank): copies all input dims, sets the
// reduced dim to 1. dim is 1-based; dim > ndim means trailing
// singleton (identity reduction) — caller handles separately. The
// caller threads in `mr` (typically the same arena that backs the
// reduction's per-slice scratch) so the shape buffer never hits the
// global heap.
inline keel::Array<keel::usize> outShapeForDimND(const Value &x, keel::i32 dim,
                                            keel::Allocator *mr = nullptr)
{
    const auto &d = x.dims();
    keel::Array<keel::usize> shape(d.ndim(), mr);
    for (keel::i32 i = 0; i < d.ndim(); ++i)
        shape[i] = (i + 1 == dim) ? 1 : d.dim(i);
    return shape;
}

// ND apply core: walks each axis-`redAxis` slice via stride arithmetic
// and feeds it to F. Output is dense column-major matching the
// reduced-dim shape. Output is always DOUBLE; non-DOUBLE inputs are
// widened via Value::viewDouble.
template <typename F>
void forEachSliceND(const Value &x, keel::i32 dim, keel::f64 *dst, F &&f,
                    keel::Allocator *mr = nullptr)
{
    const auto &d = x.dims();
    const keel::i32 redAxis = dim - 1;
    const keel::usize sliceLen = d.dim(redAxis);
    keel::usize B = 1u;
    for (keel::i32 i = 0; i < redAxis; ++i) B *= d.dim(i);
    keel::usize O = 1u;
    for (keel::i32 i = redAxis + 1; i < d.ndim(); ++i) O *= d.dim(i);

    detail::forEachSliceBNO(x, B, sliceLen, O,
        [&](keel::usize outIdx, keel::f64 *slice, keel::usize n) {
            dst[outIdx] = f(outIdx, slice, n);
        }, mr);
}

// applyAlongDim: most common case — F maps a slice to a single double.
// Returns a Value with the dim collapsed to 1. dim==-1 means "reduce
// all elements to a single scalar" (vector/scalar case).
template <typename F>
Value applyAlongDim(const Value &x, keel::i32 dim, F &&f, keel::Allocator *mr = nullptr)
{
    if (x.isEmpty() && x.dims().ndim() < 4) {
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isScalar() || (x.dims().isVector() && (dim <= 0 || dim == firstNonSingletonDim(x)))) {
        const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
        keel::Array<keel::f64> buf(xv.size(), scratch.allocator());
        keel::mem_copy(buf.data(), xv.data(), xv.size() * sizeof(keel::f64));
        return Value::scalar(f(0, buf.data(), buf.size()), mr);
    }
    if (dim > x.dims().ndim()) {
        Value out = createForDimsUninit(x.dims(), ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
        const keel::usize n = xv.size();
        for (keel::usize i = 0; i < n; ++i) {
            keel::f64 v = xv[i];
            dst[i] = f(i, &v, 1);
        }
        return out;
    }
    if (x.dims().ndim() >= 4 && dim >= 1 && dim <= x.dims().ndim()) {
        auto shape = outShapeForDimND(x, dim, scratch.allocator());
        Value out = Value::matrixNDUninit(shape.data(),
                                          keel::as<keel::i32>(shape.size()),
                                          ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        forEachSliceND(x, dim, dst, keel::forward<F>(f), scratch.allocator());
        return out;
    }
    auto outShape = outShapeForDim(x, dim);
    Value out = createMatrixUninit(outShape, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    forEachSlice(x, dim, [&](keel::usize outIdx, keel::f64 *slice, keel::usize n) {
        dst[outIdx] = f(outIdx, slice, n);
    }, scratch.allocator());
    return out;
}

// Resolve effective dim: explicit user-supplied if provided, else the
// "first non-singleton" rule. Returns 1-based dim or 0 for "scalar".
inline keel::i32 resolveDim(const Value &x, keel::i32 explicitDim, const char *fn)
{
    if (explicitDim > 0) return validateDim(x, explicitDim, fn);
    return firstNonSingletonDim(x);
}

// Compact NaN-free elements to the front of [data, data+n). Returns the
// new count k (0 <= k <= n). Used by nan* reductions: after compacting
// they call the regular reduction kernel on [data, data+k) and decide
// what to return when k == 0 (which depends on the function — nansum
// returns 0, nanmean/nanvar/nanstd/nanmedian/nanmax/nanmin return NaN).
inline keel::usize compactNonNan(keel::f64 *data, keel::usize n)
{
    keel::usize w = 0;
    for (keel::usize i = 0; i < n; ++i) {
        if (!keel::is_nan(data[i])) {
            if (w != i) data[w] = data[i];
            ++w;
        }
    }
    return w;
}

} // namespace numkit::ops
