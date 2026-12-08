// toolboxes/builtin/src/lang/arrays/matrix.cpp

#include <keel/core.h>
#include <keel/tuple.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/math.h>
#include <keel/radix_sort.h>
#include <keel/string.h>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/builtin/elmat.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <numkit/ops/helpers.hpp>
#include <numkit/ops/reductions.hpp>
#include <numkit/ops/rows_helpers.hpp>
#include <numkit/ops/binary_ops.hpp>
#include <numkit/ops/la_solve.hpp>
#include "datafun/cumsum.hpp"

#include <numkit/builtin/elmat.hpp>     // flip()
#include <numkit/builtin/ops.hpp>  // transposeNC()


#include "matrix_detail.hpp"

namespace numkit::builtin {


// ── nnz / nonzeros ───────────────────────────────────────────────────

Value nnz(const Value &x, keel::Allocator *mr)
{
    if (x.numel() == 0)
        return Value::scalar(0.0, mr);
    keel::usize count = 0;
    forEachNonzero(x, [&](keel::usize) { ++count; });
    return Value::scalar(keel::as<keel::f64>(count), mr);
}

Value nonzeros(const Value &x, keel::Allocator *mr)
{
    if (x.numel() == 0) {
        // Empty input → 0×1 column of the source type (DOUBLE if unknown).
        const ValueType outT = (x.type() == ValueType::EMPTY) ? ValueType::DOUBLE : x.type();
        return Value::matrix(0, 1, outT, mr);
    }
    switch (x.type()) {
    case ValueType::LOGICAL: {
        const keel::u8 *p = x.logicalData();
        return collectTypedNonzeros<keel::u8>(x, ValueType::LOGICAL, [&](keel::usize i) -> keel::u8 { return p[i]; }, mr);
    }
    case ValueType::DOUBLE: {
        const keel::f64 *p = x.doubleData();
        return collectTypedNonzeros<keel::f64>(x, ValueType::DOUBLE, [&](keel::usize i) -> keel::f64 { return p[i]; }, mr);
    }
    case ValueType::SINGLE: {
        const keel::f32 *p = x.singleData();
        return collectTypedNonzeros<keel::f32>(x, ValueType::SINGLE, [&](keel::usize i) -> keel::f32 { return p[i]; }, mr);
    }
    case ValueType::COMPLEX: {
        const keel::c64 *p = x.complexData();
        return collectTypedNonzeros<keel::c64>(x, ValueType::COMPLEX, [&](keel::usize i) -> keel::c64 { return p[i]; }, mr);
    }
    case ValueType::INT8: {
        const keel::i8 *p = x.int8Data();
        return collectTypedNonzeros<keel::i8>(x, ValueType::INT8, [&](keel::usize i) -> keel::i8 { return p[i]; }, mr);
    }
    case ValueType::INT16: {
        const keel::i16 *p = x.int16Data();
        return collectTypedNonzeros<keel::i16>(x, ValueType::INT16, [&](keel::usize i) -> keel::i16 { return p[i]; }, mr);
    }
    case ValueType::INT32: {
        const keel::i32 *p = x.int32Data();
        return collectTypedNonzeros<keel::i32>(x, ValueType::INT32, [&](keel::usize i) -> keel::i32 { return p[i]; }, mr);
    }
    case ValueType::INT64: {
        const keel::i64 *p = x.int64Data();
        return collectTypedNonzeros<keel::i64>(x, ValueType::INT64, [&](keel::usize i) -> keel::i64 { return p[i]; }, mr);
    }
    case ValueType::UINT8: {
        const keel::u8 *p = x.uint8Data();
        return collectTypedNonzeros<keel::u8>(x, ValueType::UINT8, [&](keel::usize i) -> keel::u8 { return p[i]; }, mr);
    }
    case ValueType::UINT16: {
        const keel::u16 *p = x.uint16Data();
        return collectTypedNonzeros<keel::u16>(x, ValueType::UINT16, [&](keel::usize i) -> keel::u16 { return p[i]; }, mr);
    }
    case ValueType::UINT32: {
        const keel::u32 *p = x.uint32Data();
        return collectTypedNonzeros<keel::u32>(x, ValueType::UINT32, [&](keel::usize i) -> keel::u32 { return p[i]; }, mr);
    }
    case ValueType::UINT64: {
        const keel::u64 *p = x.uint64Data();
        return collectTypedNonzeros<keel::u64>(x, ValueType::UINT64, [&](keel::usize i) -> keel::u64 { return p[i]; }, mr);
    }
    default:
        throw Error("nonzeros: unsupported element type",
                     0, 0, "nonzeros", "", "numkit:nonzeros:badType");
    }
}

// ── Concatenation ────────────────────────────────────────────────────
Value horzcat(keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    if (values.empty())
        return Value();
    return Value::horzcat(values.data(), values.size(), mr);
}

Value vertcat(keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    if (values.empty())
        return Value();
    return Value::vertcat(values.data(), values.size(), mr);
}

// ── Grids ────────────────────────────────────────────────────────────
keel::Tuple<Value, Value> meshgrid(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel();
    auto X = Value::matrix(ny, nx, ValueType::DOUBLE, mr);
    auto Y = Value::matrix(ny, nx, ValueType::DOUBLE, mr);
    for (keel::usize r = 0; r < ny; ++r)
        for (keel::usize c = 0; c < nx; ++c) {
            X.elem(r, c) = x.doubleData()[c];
            Y.elem(r, c) = y.doubleData()[r];
        }
    return keel::make_tuple(keel::move(X), keel::move(Y));
}

// 3-arg meshgrid: returns three [ny, nx, nz] 3-D arrays. See BUGS.md #23.
keel::Tuple<Value, Value, Value>
meshgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel(), nz = z.numel();
    auto X = Value::matrix3d(ny, nx, nz, ValueType::DOUBLE, mr);
    auto Y = Value::matrix3d(ny, nx, nz, ValueType::DOUBLE, mr);
    auto Z = Value::matrix3d(ny, nx, nz, ValueType::DOUBLE, mr);
    keel::f64 *xd = X.doubleDataMut();
    keel::f64 *yd = Y.doubleDataMut();
    keel::f64 *zd = Z.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> yv = y.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> zv = z.viewDouble(scratch);
    for (keel::usize p = 0; p < nz; ++p) {
        const keel::f64 zp = zv[p];
        for (keel::usize c = 0; c < nx; ++c) {
            const keel::f64 xc = xv[c];
            for (keel::usize r = 0; r < ny; ++r) {
                const keel::usize idx = r + c * ny + p * (nx * ny);
                xd[idx] = xc;
                yd[idx] = yv[r];
                zd[idx] = zp;
            }
        }
    }
    return keel::make_tuple(keel::move(X), keel::move(Y), keel::move(Z));
}

// ── ndgrid ──────────────────────────────────────────────────────────
keel::Tuple<Value, Value>
ndgrid(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel();
    // Output shape: [nx, ny] — first arg is row dim (axes-major).
    auto X = Value::matrix(nx, ny, ValueType::DOUBLE, mr);
    auto Y = Value::matrix(nx, ny, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> yv = y.viewDouble(scratch);
    for (keel::usize r = 0; r < nx; ++r)
        for (keel::usize c = 0; c < ny; ++c) {
            X.elem(r, c) = xv[r];
            Y.elem(r, c) = yv[c];
        }
    return keel::make_tuple(keel::move(X), keel::move(Y));
}

keel::Tuple<Value, Value, Value>
ndgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel(), nz = z.numel();
    auto X = Value::matrix3d(nx, ny, nz, ValueType::DOUBLE, mr);
    auto Y = Value::matrix3d(nx, ny, nz, ValueType::DOUBLE, mr);
    auto Z = Value::matrix3d(nx, ny, nz, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> yv = y.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> zv = z.viewDouble(scratch);
    for (keel::usize p = 0; p < nz; ++p)
        for (keel::usize c = 0; c < ny; ++c)
            for (keel::usize r = 0; r < nx; ++r) {
                X.elem(r, c, p) = xv[r];
                Y.elem(r, c, p) = yv[c];
                Z.elem(r, c, p) = zv[p];
            }
    return keel::make_tuple(keel::move(X), keel::move(Y), keel::move(Z));
}

// ── kron ────────────────────────────────────────────────────────────
// NOTE: kron / cross / dot migrated to toolboxes/linalg/src/vector_ops.cpp.

// ── Reductions and products ──────────────────────────────────────────


Value cumsum(const Value &x, keel::Allocator *mr)
{
    if (isIntegerType(x.type()))
        return cumIntegerNative(x, 0, /*isProd=*/false, mr);
    if (x.type() == ValueType::COMPLEX)
        return cumComplexAlongDim(x, firstNonSingletonDim(x), /*isProd=*/false, mr);
    // reference engine promotes logical → double for cumsum (char/string error out and
    // keep doing so via the doubleData() path below — only logical is valid).
    if (x.isLogical())
        return cumsum(toDoubleValue(x, mr), mr);
    if (x.isScalar()) {
        auto r = Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        r.doubleDataMut()[0] = x.toScalar();
        return r;
    }
    if (x.dims().isVector()) {
        auto r = Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        numkit::builtin::cumsumScan(x.doubleData(), r.doubleDataMut(), x.numel());
        return r;
    }
    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    auto r = Value::matrix(R, C, ValueType::DOUBLE, mr);
    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = r.doubleDataMut();
    // Per-column inclusive scan — column data is contiguous.
    for (keel::usize c = 0; c < C; ++c)
        numkit::builtin::cumsumScan(src + c * R, dst + c * R, R);
    return r;
}

// cumsum along an explicit dim. Output shape equals input shape (this is
// not a reduction). Vector / scalar input ignores dim and walks linearly.
Value cumsum(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (isIntegerType(x.type()))
        return cumIntegerNative(x, dim, /*isProd=*/false, mr);
    if (x.type() == ValueType::COMPLEX)
        return cumComplexAlongDim(x, dim <= 0 ? firstNonSingletonDim(x) : dim,
                                  /*isProd=*/false, mr);
    if (x.isLogical())
        return cumsum(toDoubleValue(x, mr), dim, mr);
    if (dim <= 0) return cumsum(x, mr);
    if (x.dims().isVector() || x.isScalar()) return cumsum(x, mr);

    const keel::i32 d = numkit::ops::resolveDim(x, dim, "cumsum");
    const auto &dd = x.dims();

    // ND fallback for rank ≥ 4: per-slice scan along axis d-1. Inner
    // block size B = prod(dim[0..d-2]); outer count O = prod(dim[d..]).
    if (dd.ndim() >= 4) {
        constexpr keel::i32 kMaxNd = Dims::kMaxRank;
        if (dd.ndim() > kMaxNd)
            throw Error("cumsum: rank exceeds 32",
                         0, 0, "cumsum", "", "numkit:cumsum:tooManyDims");
        keel::usize outDims[kMaxNd];
        for (keel::i32 i = 0; i < dd.ndim(); ++i) outDims[i] = dd.dim(i);
        auto r = Value::matrixND(outDims, dd.ndim(), ValueType::DOUBLE, mr);
        const keel::usize sliceLen = dd.dim(d - 1);
        keel::usize B = 1;
        for (keel::i32 i = 0; i < d - 1; ++i) B *= dd.dim(i);
        keel::usize O = 1;
        for (keel::i32 i = d; i < dd.ndim(); ++i) O *= dd.dim(i);
        const keel::f64 *src = x.doubleData();
        keel::f64 *dst = r.doubleDataMut();
        if (B == 1) {
            for (keel::usize o = 0; o < O; ++o) {
                const keel::usize base = o * sliceLen;
                numkit::builtin::cumsumScan(src + base, dst + base, sliceLen);
            }
        } else {
            for (keel::usize o = 0; o < O; ++o)
                for (keel::usize b = 0; b < B; ++b) {
                    const keel::usize base = o * sliceLen * B + b;
                    if (sliceLen == 0) continue;
                    keel::f64 acc = src[base];
                    dst[base] = acc;
                    for (keel::usize k = 1; k < sliceLen; ++k) {
                        acc += src[base + k * B];
                        dst[base + k * B] = acc;
                    }
                }
        }
        return r;
    }

    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    auto r = dd.is3D() ? Value::matrix3d(R, C, P, ValueType::DOUBLE, mr)
                       : Value::matrix(R, C, ValueType::DOUBLE, mr);
    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = r.doubleDataMut();

    if (d == 1) {
        // dim=1: scan down each column. Column data is contiguous so
        // route through the SIMD prefix-sum kernel.
        for (keel::usize pp = 0; pp < P; ++pp)
            for (keel::usize c = 0; c < C; ++c) {
                const keel::usize base = pp * R * C + c * R;
                numkit::builtin::cumsumScan(src + base, dst + base, R);
            }
    } else if (d == 2) {
        // Walk across columns for each (row, page). Stride = R.
        for (keel::usize pp = 0; pp < P; ++pp)
            for (keel::usize rr = 0; rr < R; ++rr) {
                keel::f64 s = 0;
                const keel::usize pageBase = pp * R * C;
                for (keel::usize c = 0; c < C; ++c) {
                    s += src[pageBase + c * R + rr];
                    dst[pageBase + c * R + rr] = s;
                }
            }
    } else if (d == 3) {
        // Walk through pages for each (row, col). Stride = R*C.
        for (keel::usize c = 0; c < C; ++c)
            for (keel::usize rr = 0; rr < R; ++rr) {
                keel::f64 s = 0;
                for (keel::usize pp = 0; pp < P; ++pp) {
                    s += src[pp * R * C + c * R + rr];
                    dst[pp * R * C + c * R + rr] = s;
                }
            }
    }
    return r;
}

// ── Generic cumulative kernel for cumprod / cummax / cummin ─────────
//
// Op is a binary functor (double, double) -> double. Init is the value
// the running accumulator starts at; for cumulative ops we instead seed
// with the first element of the slice, but seeding behavior is still
// captured by Op (e.g. cumprod could just use init=1.0 multiplicative).
// We use the seed-with-first style so cummax / cummin work without
// needing to know +/- infinity for the initial value.

// cumprod / cummax / cummin: SIMD prefix-op kernels in
// backends/MStdCumSum_{simd,portable}.cpp handle vector input and the
// dim=1 (column) path where access is contiguous. For dim=2/3 the
// strided access pattern doesn't benefit from SIMD; cumImpl's scalar
// cumKernel still handles those (with the same Op as before).

Value cumprod(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (isIntegerType(x.type()))
        return cumIntegerNative(x, dim, /*isProd=*/true, mr);
    if (x.type() == ValueType::COMPLEX)
        return cumComplexAlongDim(x, dim <= 0 ? firstNonSingletonDim(x) : dim,
                                  /*isProd=*/true, mr);
    if (x.isLogical())
        return cumprod(toDoubleValue(x, mr), dim, mr);
    return cumScanDispatch(x, dim, numkit::builtin::cumprodScan, [](keel::f64 a, keel::f64 b) { return a * b; }, "cumprod", mr);
}


Value cummax(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isLogical())
        return logicalizeCumResult(cummax(toDoubleValue(x, mr), dim, mr), mr);
    // Integer: reference engine cummax/cummin PRESERVE the class (order statistics, so
    // the result is a subset of the input — the double round-trip is exact).
    if (isIntegerType(x.type()))
        return doubleToIntegerExact(cummax(toDoubleValue(x, mr), dim, mr), x.type(), mr);
    if (x.type() == ValueType::COMPLEX)
        return cumComplexMinMaxAlongDim(x, dim <= 0 ? firstNonSingletonDim(x) : dim,
                                        /*isMax=*/true, mr);
    // NaN propagation: reference engine cummax skips NaN if 'omitnan' is passed
    // and propagates otherwise. Default = 'omitnan' since R2018a; we
    // skip NaN here, treating them as identity.
    return cumScanDispatch(x, dim, numkit::builtin::cummaxScan, [](keel::f64 a, keel::f64 b) {
                               if (keel::is_nan(b)) return a;
                               if (keel::is_nan(a)) return b;
                               return keel::max(a, b);
                           }, "cummax", mr);
}

Value cummin(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isLogical())
        return logicalizeCumResult(cummin(toDoubleValue(x, mr), dim, mr), mr);
    if (isIntegerType(x.type()))
        return doubleToIntegerExact(cummin(toDoubleValue(x, mr), dim, mr), x.type(), mr);
    if (x.type() == ValueType::COMPLEX)
        return cumComplexMinMaxAlongDim(x, dim <= 0 ? firstNonSingletonDim(x) : dim,
                                        /*isMax=*/false, mr);
    return cumScanDispatch(x, dim, numkit::builtin::cumminScan, [](keel::f64 a, keel::f64 b) {
                               if (keel::is_nan(b)) return a;
                               if (keel::is_nan(a)) return b;
                               return keel::min(a, b);
                           }, "cummin", mr);
}

// ── diff: discrete difference ────────────────────────────────────────

Value diff(const Value &x, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    // reference engine: the difference order N must be a positive integer scalar; n == 0
    // (identity) and negative orders are errors. The reg validates the
    // user-facing path; this guards the C++ primitive too (no internal caller
    // passes 0).
    if (n < 1)
        throw Error("diff: Difference order N must be a positive integer scalar",
                     0, 0, "diff", "", "numkit:diff:badOrder");

    const bool isInt = isIntegerType(x.type());

    // Scalar: reference engine returns 1×0 empty (class preserved for integer input).
    if (x.isScalar())
        return Value::matrix(1, 0, isInt ? x.type() : ValueType::DOUBLE, mr);

    const keel::i32 d = numkit::ops::resolveDim(x, dim, "diff");
    const auto &dd = x.dims();
    const keel::usize sliceLen = (d >= 1 && d <= dd.ndim()) ? dd.dim(d - 1) : 1;

    // If n collapses or exceeds the dim, return correctly-shaped empty
    // (preserving the integer class for integer input).
    if (sliceLen <= keel::as<keel::usize>(n)) {
        if (isInt) {
            const keel::i32 nd = dd.ndim();
            keel::usize outDims[Dims::kMaxRank];
            for (keel::i32 i = 0; i < nd; ++i) outDims[i] = dd.dim(i);
            outDims[d - 1] = 0;
            return Value::matrixND(outDims, nd, x.type(), mr);
        }
        return makeDiffOutput(dd, d, sliceLen, ValueType::DOUBLE, mr);
    }

    // Integer types: keep the class and saturate at each pass (reference engine).
    if (isInt)
        return diffInteger(x, n, d, mr);

    // Complex: difference real and imaginary parts together (reference engine).
    if (x.type() == ValueType::COMPLEX) {
        Value cur = copyComplexSameShape(x, mr);
        for (keel::i32 pass = 0; pass < n; ++pass) {
            const auto &curDims = cur.dims();
            auto out = makeDiffOutput(curDims, d, 1, ValueType::COMPLEX, mr);
            diffOnceComplex(cur.complexData(), out.complexDataMut(), curDims, d);
            cur = keel::move(out);
        }
        return cur;
    }

    // Promote logical to DOUBLE first.
    Value cur = copyToDouble(x, mr);

    for (keel::i32 pass = 0; pass < n; ++pass) {
        const auto &curDims = cur.dims();
        auto out = makeDiffOutput(curDims, d, 1, ValueType::DOUBLE, mr);
        diffOnceDouble(cur.doubleData(), out.doubleDataMut(), curDims, d);
        cur = keel::move(out);
    }
    return cur;
}

// ── any / all moved to backends/MStdLogicalReductions_{simd,portable}.cpp
//
// reference engine's any(X) returns true if ANY element is non-zero (NaN counts
// as true since NaN != 0). all(X) returns true if ALL elements are
// non-zero. Empty: any → false, all → true (vacuously). The SIMD
// backend scans LOGICAL bytes and DOUBLE lanes directly with early
// exit (Phase P1 of project_perf_optimization_plan.md).


// ── xor (elementwise logical) ────────────────────────────────────────
Value xorOf(const Value &a, const Value &b, keel::Allocator *mr)
{
    auto ad = promoteToDouble(a, mr);
    auto bd = promoteToDouble(b, mr);
    auto d = elementwiseDouble(ad, bd,
        [](keel::f64 aa, keel::f64 bb) {
            return ((aa != 0.0) != (bb != 0.0)) ? 1.0 : 0.0;
        }, mr);
    if (d.isScalar()) return Value::logicalScalar(d.toScalar() != 0.0, mr);
    auto r = createLike(d, ValueType::LOGICAL, mr);
    for (keel::usize i = 0; i < d.numel(); ++i)
        r.logicalDataMut()[i] = (d.doubleData()[i] != 0.0) ? 1 : 0;
    return r;
}

} // namespace numkit::builtin
