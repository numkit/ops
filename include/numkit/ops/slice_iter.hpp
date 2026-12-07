// include/numkit/ops/slice_iter.hpp
//
// Canonical zero-copy / scratch-backed 1-D slice iterators and transforms
// across vectors, columns, N-D dimensions, and 3-D/N-D matrix pages.
// Eliminates repetitive `if (isRowVec)` branches and manual `s * R + j` /
// `s + j * R` index arithmetic in domain toolboxes.

#pragma once

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>

namespace numkit::ops {

/// First non-singleton 1-based dimension of `d` (returns 1 for scalars / 0x0).
[[nodiscard]] inline keel::i32 defaultWorkingDim(const Dims &d) noexcept
{
    for (keel::i32 k = 0; k < d.ndim(); ++k) {
        if (d.dim(k) != 1u) return k + 1;
    }
    return 1;
}

/// Iterate contiguous `f64` slices of `x`:
/// - If `x` is a row vector (`1 x L`, `L > 1`), invokes `fn(0, slice[0..L))` once.
/// - Otherwise (`R x C`), invokes `fn(c, col_slice[0..R))` for `c = 0 .. C-1` (zero-copy when `x` is `DOUBLE`).
template <typename Fn>
inline void forEachVecOrCols(const Value &x, Fn &&fn)
{
    const Dims &d = x.dims();
    const keel::usize rows = d.rows();
    const keel::usize cols = d.cols();
    if (rows == 0u || cols == 0u) return;

    auto scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    if (rows == 1u && cols > 1u) {
        fn(keel::usize{0}, xv);
    } else {
        for (keel::usize c = 0u; c < cols; ++c) {
            fn(c, keel::ArrayRef<keel::f64>(xv.data() + c * rows, rows));
        }
    }
}

/// Transform each vector/column of `x` into an output `DOUBLE` `Value` whose slice length is `outSliceLen`:
/// - Row vector `1 x L` produces `1 x outSliceLen`.
/// - Column vector or matrix `R x C` (`R != 1`) produces `outSliceLen x C`.
/// `fn(colIdx, ArrayRef<f64> inSlice, MutArrayRef<f64> outSlice, Allocator *scratchAlloc)` writes each slice.
template <typename Fn>
[[nodiscard]] inline Value transformVecOrCols(const Value &x,
                                              keel::usize outSliceLen,
                                              keel::Allocator *mr,
                                              Fn &&fn)
{
    const Dims &d = x.dims();
    const keel::usize rows = d.rows();
    const keel::usize cols = d.cols();
    const bool isRowVec = (rows == 1u);
    const keel::usize outRows = isRowVec ? 1u : outSliceLen;
    const keel::usize outCols = isRowVec ? outSliceLen : cols;
    if (outRows == 0u || outCols == 0u || rows == 0u || cols == 0u) {
        return Value::matrix(outRows, outCols, ValueType::DOUBLE, mr);
    }

    Value out = Value::matrixUninit(outRows, outCols, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    auto scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);

    if (isRowVec) {
        fn(keel::usize{0}, xv, keel::MutArrayRef<keel::f64>(od, outSliceLen), sa);
    } else {
        for (keel::usize c = 0u; c < cols; ++c) {
            fn(c,
               keel::ArrayRef<keel::f64>(xv.data() + c * rows, rows),
               keel::MutArrayRef<keel::f64>(od + c * outSliceLen, outSliceLen),
               sa);
        }
    }
    return out;
}

/// General N-D 1-D fiber iterator along 1-based dimension `dim`:
/// Calls `fn(sliceIndex, ArrayRef<T> slice)` for every 1-D fiber along `dim`.
/// Fast zero-copy path when `innerStride == 1` (`dim == 1` or leading dims are singletons).
template <typename T, typename Fn>
inline void forEachSliceAlongDim(const Dims &d,
                                 keel::i32 dim1Based,
                                 keel::ArrayRef<T> src,
                                 Fn &&fn)
{
    const keel::i32 nd = d.ndim();
    const keel::i32 ax = dim1Based - 1;
    if (ax < 0 || ax >= nd) return;
    const keel::usize axisLen = d.dim(ax);
    if (axisLen == 0u || src.empty()) return;

    keel::usize inner = 1u;
    for (keel::i32 k = 0; k < ax; ++k) inner *= d.dim(k);
    keel::usize outer = 1u;
    for (keel::i32 k = ax + 1; k < nd; ++k) outer *= d.dim(k);

    const T *sp = src.data();
    if (inner == 1u) {
        for (keel::usize o = 0u; o < outer; ++o) {
            fn(o, keel::ArrayRef<T>(sp + o * axisLen, axisLen));
        }
        return;
    }

    auto scratch = keel::get_scratch();
    auto buf = scratch.alloc_slice<T>(axisLen);
    T *bp = buf.data();
    keel::usize idx = 0u;
    for (keel::usize o = 0u; o < outer; ++o) {
        const keel::usize outerBase = o * inner * axisLen;
        for (keel::usize i = 0u; i < inner; ++i) {
            const keel::usize base = outerBase + i;
            for (keel::usize k = 0u; k < axisLen; ++k) {
                bp[k] = sp[base + k * inner];
            }
            fn(idx++, keel::ArrayRef<T>(bp, axisLen));
        }
    }
}

/// General N-D 1-D fiber transform along 1-based dimension `dim` (`inAxisLen -> outAxisLen`).
/// Calls `fn(sliceIndex, ArrayRef<InT> inSlice, MutArrayRef<OutT> outSlice)`.
template <typename InT, typename OutT, typename Fn>
inline void transformSlicesAlongDim(const Dims &inDims,
                                    keel::i32 dim1Based,
                                    keel::usize outAxisLen,
                                    keel::ArrayRef<InT> src,
                                    keel::MutArrayRef<OutT> dst,
                                    Fn &&fn)
{
    const keel::i32 nd = inDims.ndim();
    const keel::i32 ax = dim1Based - 1;
    if (ax < 0 || ax >= nd) return;
    const keel::usize inAxisLen = inDims.dim(ax);
    if (inAxisLen == 0u || outAxisLen == 0u || src.empty() || dst.empty()) return;

    keel::usize inner = 1u;
    for (keel::i32 k = 0; k < ax; ++k) inner *= inDims.dim(k);
    keel::usize outer = 1u;
    for (keel::i32 k = ax + 1; k < nd; ++k) outer *= inDims.dim(k);

    const InT *sp = src.data();
    OutT *dp = dst.data();
    if (inner == 1u) {
        for (keel::usize o = 0u; o < outer; ++o) {
            fn(o,
               keel::ArrayRef<InT>(sp + o * inAxisLen, inAxisLen),
               keel::MutArrayRef<OutT>(dp + o * outAxisLen, outAxisLen));
        }
        return;
    }

    auto scratch = keel::get_scratch();
    auto inBuf = scratch.alloc_slice<InT>(inAxisLen);
    auto outBuf = scratch.alloc_slice<OutT>(outAxisLen);
    InT *ib = inBuf.data();
    OutT *ob = outBuf.data();
    keel::usize idx = 0u;
    for (keel::usize o = 0u; o < outer; ++o) {
        const keel::usize inOuterBase = o * inner * inAxisLen;
        const keel::usize outOuterBase = o * inner * outAxisLen;
        for (keel::usize i = 0u; i < inner; ++i) {
            for (keel::usize k = 0u; k < inAxisLen; ++k) {
                ib[k] = sp[inOuterBase + i + k * inner];
            }
            fn(idx++, keel::ArrayRef<InT>(ib, inAxisLen), keel::MutArrayRef<OutT>(ob, outAxisLen));
            for (keel::usize k = 0u; k < outAxisLen; ++k) {
                dp[outOuterBase + i + k * inner] = ob[k];
            }
        }
    }
}

} // namespace numkit::ops
