// toolboxes/builtin/src/lang/arrays/manip.cpp
//
// Phase-5 array manipulation kernels. All input/output is column-major
// double; 3D layout stored as page-stride R*C. Most ops are pure data
// movement (memcpy where possible) — no SIMD opportunity beyond what
// the compiler auto-vectorises in the inner copy loops.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <numkit/builtin/elmat.hpp>
#include <numkit/builtin/ops.hpp>
#include <numkit/builtin/datafun.hpp>
#include <numkit/builtin/elfun.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/error.hpp>

#include <numkit/ops/helpers.hpp>
#include <numkit/ops/parallel_for.hpp>


#include "manip_detail.hpp"

namespace numkit::builtin {


// ────────────────────────────────────────────────────────────────────
// tril / triu
// ────────────────────────────────────────────────────────────────────
//
// k is the diagonal offset:
//   k =  0  → main diagonal
//   k =  1  → first super-diagonal (above main)
//   k = -1  → first sub-diagonal (below main)
// tril keeps elements where col - row <= k. triu keeps col - row >= k.


// ND tril/triu: apply the 2D byte-level mask to every outer-axis slice.
// The first two axes form the matrix; axes 2..N-1 are "outer pages".
// All numeric types supported via byte-copy + memset(0) (zero bit pattern
// is the canonical zero for DOUBLE/SINGLE/integer/LOGICAL/COMPLEX).

Value tril(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    if (dd.ndim() >= 4)
        return trilTriuND(x, k, trilPageBytes, "tril", mr);

    // Type-preserving: keep the lower triangle, zero-fill the rest. The
    // zeroed bit pattern is the canonical zero for every supported type
    // (DOUBLE / SINGLE / int / LOGICAL / CHAR / COMPLEX). CELL / STRING /
    // STRUCT rejected, matching reference engine ("must be numeric, char, or logical").
    const ValueType t = x.type();
    if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
        || t == ValueType::FUNC_HANDLE)
        throw Error("tril: inputs must be numeric, char, or logical",
                     0, 0, "tril", "", "numkit:tril:badType");

    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    auto r = dd.is3D() ? Value::matrix3d(R, C, P, t, mr)
                       : Value::matrix(R, C, t, mr);
    if (x.numel() == 0) return r;
    const keel::usize es = elementSize(t);
    const char *src = static_cast<const char *>(x.rawData());
    char *dst = static_cast<char *>(r.rawDataMut());
    for (keel::usize pp = 0; pp < P; ++pp)
        trilPageBytes(src + pp * R * C * es, dst + pp * R * C * es, R, C, k, es);
    return r;
}

Value triu(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    if (dd.ndim() >= 4)
        return trilTriuND(x, k, triuPageBytes, "triu", mr);

    // Type-preserving (see tril).
    const ValueType t = x.type();
    if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
        || t == ValueType::FUNC_HANDLE)
        throw Error("triu: inputs must be numeric, char, or logical",
                     0, 0, "triu", "", "numkit:triu:badType");

    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    auto r = dd.is3D() ? Value::matrix3d(R, C, P, t, mr)
                       : Value::matrix(R, C, t, mr);
    if (x.numel() == 0) return r;
    const keel::usize es = elementSize(t);
    const char *src = static_cast<const char *>(x.rawData());
    char *dst = static_cast<char *>(r.rawDataMut());
    for (keel::usize pp = 0; pp < P; ++pp)
        triuPageBytes(src + pp * R * C * es, dst + pp * R * C * es, R, C, k, es);
    return r;
}

// ────────────────────────────────────────────────────────────────────
// flip — generalized N-D flip
// ────────────────────────────────────────────────────────────────────

Value flip(const Value &x, keel::i32 dim1Based, keel::Allocator *mr)
{
    keel::i32 axis;
    if (dim1Based <= 0) {
        // First non-singleton dim, 0-based.
        axis = 0;
        const auto &d = x.dims();
        for (keel::i32 i = 0; i < d.ndim(); ++i) {
            if (d.dim(i) > 1) { axis = i; break; }
        }
    } else {
        axis = dim1Based - 1;
    }
    return flipNDAlongAxis(x, axis, "flip", mr);
}

// ────────────────────────────────────────────────────────────────────
// repelem — element-wise replication
// ────────────────────────────────────────────────────────────────────
//
// 1-D form: repelem(v, n) returns a vector where v(i) is repeated n
// times for each i. Output length = numel(v) * n. Result shape mirrors
// the input vector's row/column orientation (row → row, column →
// column, scalar → 1×n row).
//
// 2-D form: repelem(A, m, n) replaces each element a(i,j) with an
// m × n constant block of a(i,j) values. Output is (R*m) × (C*n).
//
// DOUBLE inputs only for now (covers ~all script use). Other types
// would need the typed-byte-copy treatment used by repmat / flip.

Value repelem(const Value &x, keel::usize n, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2 || (d.rows() != 1 && d.cols() != 1 && !x.isScalar()))
        throw Error("repelem: 1-arg form requires a vector input",
                     0, 0, "repelem", "", "numkit:repelem:notVector");
    if (x.type() != ValueType::DOUBLE)
        throw Error("repelem: only DOUBLE inputs are supported",
                     0, 0, "repelem", "", "numkit:repelem:type");

    const keel::usize inN = x.numel();
    const keel::usize outN = inN * n;
    // Preserve column-vector orientation; scalar → row vector of n.
    const bool isCol = (d.rows() > 1 && d.cols() == 1);
    auto r = isCol ? Value::matrix(outN, 1, ValueType::DOUBLE, mr)
                   : Value::matrix(1, outN, ValueType::DOUBLE, mr);
    if (outN == 0) return r;

    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = r.doubleDataMut();
    for (keel::usize i = 0; i < inN; ++i) {
        const keel::f64 v = src[i];
        for (keel::usize k = 0; k < n; ++k)
            dst[i * n + k] = v;
    }
    return r;
}

Value repelem(const Value &x, keel::usize m, keel::usize n, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("repelem: 3-arg form is 2-D only",
                     0, 0, "repelem", "", "numkit:repelem:rank");
    if (x.type() != ValueType::DOUBLE)
        throw Error("repelem: only DOUBLE inputs are supported",
                     0, 0, "repelem", "", "numkit:repelem:type");

    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize outR = R * m, outC = C * n;
    auto r = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    if (outR == 0 || outC == 0) return r;

    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = r.doubleDataMut();
    // Column-major: walk output by (outRow, outCol) and pull from
    // src(outRow / m, outCol / n).
    for (keel::usize oc = 0; oc < outC; ++oc) {
        const keel::usize srcCol = oc / n;
        for (keel::usize orow = 0; orow < outR; ++orow) {
            const keel::usize srcRow = orow / m;
            dst[oc * outR + orow] = src[srcCol * R + srcRow];
        }
    }
    return r;
}


// repelem(v, counts): per-element counts (scalar or vector the length of v).
Value repelem(const Value &x, const Value &counts, keel::Allocator *mr)
{
    if (counts.isScalar())   // fast path / preserves scalar-form semantics
        return repelem(x, keel::as<keel::usize>(counts.toScalar()), mr);

    const auto &d = x.dims();
    if (d.ndim() > 2 || (d.rows() != 1 && d.cols() != 1 && !x.isScalar()))
        throw Error("repelem: vector-count form requires a vector input",
                     0, 0, "repelem", "", "numkit:repelem:notVector");
    if (x.type() != ValueType::DOUBLE)
        throw Error("repelem: only DOUBLE inputs are supported",
                     0, 0, "repelem", "", "numkit:repelem:type");

    keel::ArenaTemp arena = keel::get_scratch(mr);
    auto map = repelemMap(counts, x.numel(), arena);
    const keel::usize outN = map.size();
    const bool isCol = (d.rows() > 1 && d.cols() == 1);
    auto r = isCol ? Value::matrix(outN, 1, ValueType::DOUBLE, mr)
                   : Value::matrix(1, outN, ValueType::DOUBLE, mr);
    if (outN == 0) return r;

    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = r.doubleDataMut();
    for (keel::usize k = 0; k < outN; ++k) dst[k] = src[map[k]];
    return r;
}

// repelem(A, r, c): per-row / per-column counts (each scalar or vector).
Value repelem(const Value &x, const Value &rCounts, const Value &cCounts,
              keel::Allocator *mr)
{
    if (rCounts.isScalar() && cCounts.isScalar())   // fast path
        return repelem(x, keel::as<keel::usize>(rCounts.toScalar()),
                          keel::as<keel::usize>(cCounts.toScalar()), mr);

    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("repelem: 3-arg form is 2-D only",
                     0, 0, "repelem", "", "numkit:repelem:rank");
    if (x.type() != ValueType::DOUBLE)
        throw Error("repelem: only DOUBLE inputs are supported",
                     0, 0, "repelem", "", "numkit:repelem:type");

    const keel::usize R = d.rows(), C = d.cols();
    keel::ArenaTemp arena = keel::get_scratch(mr);
    auto rowMap = repelemMap(rCounts, R, arena);
    auto colMap = repelemMap(cCounts, C, arena);
    const keel::usize outR = rowMap.size(), outC = colMap.size();
    auto r = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    if (outR == 0 || outC == 0) return r;

    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = r.doubleDataMut();
    for (keel::usize oc = 0; oc < outC; ++oc) {
        const keel::usize srcCol = colMap[oc];
        for (keel::usize orow = 0; orow < outR; ++orow)
            dst[oc * outR + orow] = src[srcCol * R + rowMap[orow]];
    }
    return r;
}

// ────────────────────────────────────────────────────────────────────
// Pack 32: paddata / trimdata / resize
// ────────────────────────────────────────────────────────────────────
//
// Vector-only for now; row/column orientation is preserved. Numeric
// inputs only — the pad cell is `0` (matches reference engine R2024 default).


Value paddata(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::f64 fillValue, keel::Allocator *mr)
{
    if (!v.isEmpty() && v.type() != ValueType::DOUBLE)
        throw Error("paddata: only DOUBLE inputs supported",
                     0, 0, "paddata", "", "numkit:paddata:type");
    const auto &d = v.dims();
    if (d.ndim() > 2)
        throw Error("paddata: only 1-D or 2-D inputs supported",
                     0, 0, "paddata", "", "numkit:paddata:rank");

    const bool isRight = side.equals_ignore_ascii_case("right") || side.equals_ignore_ascii_case("trailing");
    const bool isLeft = side.equals_ignore_ascii_case("left") || side.equals_ignore_ascii_case("leading");
    const bool isBoth = side.equals_ignore_ascii_case("both");
    if (!isRight && !isLeft && !isBoth)
        throw Error("paddata: side must be 'trailing', 'leading', or 'both'",
                     0, 0, "paddata", "", "numkit:paddata:badSide");

    // Determine operating dimension: 1 = rows, 2 = cols.
    keel::i32 opDim = dim;
    if (opDim <= 0) {
        if (d.rows() == 1 && d.cols() >= 1) opDim = 2;
        else if (d.rows() == 0 && d.cols() == 0) opDim = 2;
        else opDim = 1;
    }

    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize cur = (opDim == 1) ? R : C;
    if (cur >= n) return v;

    const keel::usize padTotal = n - cur;
    keel::usize padBefore = 0;
    if (isLeft)      padBefore = padTotal;
    else if (isBoth) padBefore = padTotal / 2;

    if (opDim == 1) {
        const keel::usize outC = (R == 0 && C == 0) ? 1 : C;
        auto out = Value::matrix(n, outC, ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        for (keel::usize i = 0; i < n * outC; ++i) dst[i] = fillValue;
        if (R > 0 && C > 0) {
            const keel::f64 *src = v.doubleData();
            for (keel::usize c = 0; c < C; ++c)
                keel::copy_n(src + c * R, R, dst + c * n + padBefore);
        }
        return out;
    } else {
        const keel::usize outR = (R == 0 && C == 0) ? 1 : R;
        auto out = Value::matrix(outR, n, ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        for (keel::usize i = 0; i < outR * n; ++i) dst[i] = fillValue;
        if (R > 0 && C > 0) {
            const keel::f64 *src = v.doubleData();
            keel::copy_n(src, R * C, dst + padBefore * outR);
        }
        return out;
    }
}

Value paddata(const Value &v, keel::usize n, keel::Allocator *mr)
{
    if (!isVectorLike(v))
        throw Error("paddata: vector input required",
                     0, 0, "paddata", "", "numkit:paddata:notVector");
    return paddata(v, n, 0, "trailing", 0.0, mr);
}

Value paddata(const Value &x, keel::usize len, keel::i32 dim, keel::StringRef side, keel::Allocator *mr)
{
    return paddata(x, len, dim, side, 0.0, mr);
}

Value trimdata(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::Allocator *mr)
{
    if (!v.isEmpty() && v.type() != ValueType::DOUBLE)
        throw Error("trimdata: only DOUBLE inputs supported",
                     0, 0, "trimdata", "", "numkit:trimdata:type");
    const auto &d = v.dims();
    if (d.ndim() > 2)
        throw Error("trimdata: only 1-D or 2-D inputs supported",
                     0, 0, "trimdata", "", "numkit:trimdata:rank");

    const bool isRight = side.equals_ignore_ascii_case("right") || side.equals_ignore_ascii_case("trailing");
    const bool isLeft = side.equals_ignore_ascii_case("left") || side.equals_ignore_ascii_case("leading");
    const bool isBoth = side.equals_ignore_ascii_case("both");
    if (!isRight && !isLeft && !isBoth)
        throw Error("trimdata: side must be 'trailing', 'leading', or 'both'",
                     0, 0, "trimdata", "", "numkit:trimdata:badSide");

    keel::i32 opDim = dim;
    if (opDim <= 0) {
        if (d.rows() == 1 && d.cols() >= 1) opDim = 2;
        else opDim = 1;
    }

    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize cur = (opDim == 1) ? R : C;
    if (cur <= n) return v;

    const keel::usize trimTotal = cur - n;
    keel::usize keepStart = 0;
    if (isLeft)      keepStart = trimTotal;
    else if (isBoth) keepStart = trimTotal / 2;

    if (opDim == 1) {
        auto out = Value::matrix(n, C, ValueType::DOUBLE, mr);
        if (n > 0 && C > 0) {
            const keel::f64 *src = v.doubleData();
            keel::f64 *dst = out.doubleDataMut();
            for (keel::usize c = 0; c < C; ++c)
                keel::copy_n(src + c * R + keepStart, n, dst + c * n);
        }
        return out;
    } else {
        auto out = Value::matrix(R, n, ValueType::DOUBLE, mr);
        if (R > 0 && n > 0) {
            const keel::f64 *src = v.doubleData();
            keel::f64 *dst = out.doubleDataMut();
            keel::copy_n(src + keepStart * R, R * n, dst);
        }
        return out;
    }
}

Value trimdata(const Value &v, keel::usize n, keel::Allocator *mr)
{
    if (!isVectorLike(v))
        throw Error("trimdata: vector input required",
                     0, 0, "trimdata", "", "numkit:trimdata:notVector");
    return trimdata(v, n, 0, "trailing", mr);
}

Value resize(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::f64 fillValue, keel::Allocator *mr)
{
    const auto &d = v.dims();
    keel::i32 opDim = dim;
    if (opDim <= 0) {
        if (d.rows() == 1 && d.cols() >= 1) opDim = 2;
        else if (d.rows() == 0 && d.cols() == 0) opDim = 2;
        else opDim = 1;
    }
    const keel::usize cur = (opDim == 1) ? d.rows() : d.cols();
    return (cur < n) ? paddata(v, n, dim, side, fillValue, mr)
                     : trimdata(v, n, dim, side, mr);
}

Value resize(const Value &v, keel::usize n, keel::Allocator *mr)
{
    return (v.numel() < n) ? paddata(v, n, mr) : trimdata(v, n, mr);
}

Value head(const Value &x, keel::usize k, keel::Allocator *mr)
{
    if (x.isEmpty()) return x;
    const auto &d = x.dims();
    const keel::usize R = d.rows();
    const keel::usize C = d.cols();
    const keel::usize r = keel::min(k, R);
    if (r == R) return x;
    const keel::usize totalElems = x.numel();
    const keel::usize elemSize = totalElems > 0 ? (x.rawBytes() / totalElems) : sizeof(keel::f64);
    auto out = Value::matrix(r, C, x.type(), mr);
    if (elemSize > 0 && x.rawData() != nullptr) {
        for (keel::usize c = 0; c < C; ++c) {
            const char *srcCol = static_cast<const char *>(x.rawData()) + c * R * elemSize;
            char *dstCol = static_cast<char *>(out.rawDataMut()) + c * r * elemSize;
            keel::mem_copy(dstCol, srcCol, r * elemSize);
        }
    }
    return out;
}

Value tail(const Value &x, keel::usize k, keel::Allocator *mr)
{
    if (x.isEmpty()) return x;
    const auto &d = x.dims();
    const keel::usize R = d.rows();
    const keel::usize C = d.cols();
    const keel::usize r = keel::min(k, R);
    if (r == R) return x;
    const keel::usize startRow = R - r;
    const keel::usize totalElems = x.numel();
    const keel::usize elemSize = totalElems > 0 ? (x.rawBytes() / totalElems) : sizeof(keel::f64);
    auto out = Value::matrix(r, C, x.type(), mr);
    if (elemSize > 0 && x.rawData() != nullptr) {
        for (keel::usize c = 0; c < C; ++c) {
            const char *srcCol = static_cast<const char *>(x.rawData()) + (c * R + startRow) * elemSize;
            char *dstCol = static_cast<char *>(out.rawDataMut()) + c * r * elemSize;
            keel::mem_copy(dstCol, srcCol, r * elemSize);
        }
    }
    return out;
}

Value bsxfun(keel::StringRef op, const Value &a, const Value &b, keel::Allocator *mr)
{
    if (op == "plus" || op == "@plus") return plus(a, b, mr);
    if (op == "minus" || op == "@minus") return minus(a, b, mr);
    if (op == "times" || op == "@times") return times(a, b, mr);
    if (op == "rdivide" || op == "@rdivide") return rdivide(a, b, mr);
    if (op == "ldivide" || op == "@ldivide") return ldivide(a, b, mr);
    if (op == "power" || op == "@power") return power(a, b, mr);
    if (op == "eq" || op == "@eq") return eq(a, b, mr);
    if (op == "ne" || op == "@ne") return ne(a, b, mr);
    if (op == "lt" || op == "@lt") return lt(a, b, mr);
    if (op == "le" || op == "@le") return le(a, b, mr);
    if (op == "gt" || op == "@gt") return gt(a, b, mr);
    if (op == "ge" || op == "@ge") return ge(a, b, mr);
    if (op == "and" || op == "@and") return logical_and(a, b, mr);
    if (op == "or" || op == "@or") return logical_or(a, b, mr);
    if (op == "xor" || op == "@xor") return logical_xor(a, b, mr);
    if (op == "max" || op == "@max") return max(a, b, mr);
    if (op == "min" || op == "@min") return min(a, b, mr);
    if (op == "atan2" || op == "@atan2") return atan2(a, b, mr);
    if (op == "hypot" || op == "@hypot") return hypot(a, b, mr);
    if (op == "mod" || op == "@mod") return mod(a, b, mr);
    if (op == "rem" || op == "@rem") return rem(a, b, mr);
    throw Error(keel::format("bsxfun: unsupported function '{}'", op), 0, 0, "bsxfun", "", "numkit:bsxfun:unsupported");
}

// ── sub2ind / ind2sub (see manip.hpp) ─────────────────────────────────

Value sub2ind(const Value &siz, keel::ArrayRef<Value> subs,
              keel::Allocator *mr)
{
    const keel::usize nDims = siz.numel();
    if (nDims == 0)
        throw Error("sub2ind: siz must not be empty",
                     0, 0, "sub2ind", "", "numkit:sub2ind:badSiz");
    if (subs.empty())
        throw Error("sub2ind: requires at least 1 subscript",
                     0, 0, "sub2ind", "", "numkit:sub2ind:nargin");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto dims = keel::Array<keel::usize>(nDims, scratch.allocator());
    for (keel::usize i = 0; i < nDims; ++i)
        dims[i] = keel::as<keel::usize>(siz.doubleData()[i]);

    const keel::usize nSubs = subs.size();
    if (nSubs > nDims)
        throw Error("sub2ind: too many subscript arrays for given siz",
                     0, 0, "sub2ind", "", "numkit:sub2ind:tooManySubs");

    // All sub arrays must agree on shape; result inherits that shape.
    const Value &shapeRef = subs[0];
    const keel::usize outN = shapeRef.numel();
    for (keel::usize a = 0; a < nSubs; ++a)
        if (subs[a].numel() != outN)
            throw Error("sub2ind: subscript arrays must be the same size",
                         0, 0, "sub2ind", "", "numkit:sub2ind:shape");

    auto r = (shapeRef.isScalar())
                ? Value::scalar(0.0, mr)
                : Value::matrix(shapeRef.dims().rows(), shapeRef.dims().cols(),
                                ValueType::DOUBLE, mr);
    keel::f64 *dst = r.doubleDataMut();
    // Strides for column-major: stride[0]=1, stride[1]=dim0, stride[2]=dim0*dim1.
    auto strideOfDim = [&](keel::usize d) {
        keel::usize s = 1;
        for (keel::usize i = 0; i < d && i < nDims; ++i) s *= dims[i];
        return s;
    };
    for (keel::usize k = 0; k < outN; ++k) {
        keel::usize lin = 0;
        for (keel::usize d = 0; d < nSubs; ++d) {
            const keel::f64 sd = subs[d].isScalar() ? subs[d].toScalar()
                                                 : subs[d].doubleData()[k];
            const keel::usize idx = keel::as<keel::usize>(sd) - 1;  // 1-based → 0-based
            lin += idx * strideOfDim(d);
        }
        dst[k] = keel::as<keel::f64>(lin + 1);  // back to 1-based
    }
    return r;
}

keel::Array<Value> ind2sub(const Value &siz, const Value &ind, keel::usize nout,
                           keel::Allocator *mr)
{
    const keel::usize nDims = siz.numel();
    if (nDims == 0)
        throw Error("ind2sub: siz must not be empty",
                     0, 0, "ind2sub", "", "numkit:ind2sub:badSiz");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto dims = keel::Array<keel::usize>(nDims, scratch.allocator());
    for (keel::usize i = 0; i < nDims; ++i)
        dims[i] = keel::as<keel::usize>(siz.doubleData()[i]);

    const keel::usize outDims = (nout == 0) ? nDims : nout;
    const keel::usize outN = ind.numel();

    // Build effective dim list: outDims entries. The first outDims-1
    // match siz; the last absorbs the product of remaining dims.
    auto effDim = [&](keel::usize d) -> keel::usize {
        if (d + 1 < outDims) return d < nDims ? dims[d] : 1;
        keel::usize r = 1;
        for (keel::usize i = d; i < nDims; ++i) r *= dims[i];
        return r ? r : 1;
    };
    keel::Array<keel::usize> stride(outDims, scratch.allocator());
    {
        keel::usize s = 1;
        for (keel::usize d = 0; d < outDims; ++d) {
            stride[d] = s;
            s *= effDim(d);
        }
    }

    auto makeLike = [&]() {
        return ind.isScalar()
                   ? Value::scalar(0.0, mr)
                   : Value::matrix(ind.dims().rows(), ind.dims().cols(),
                                   ValueType::DOUBLE, mr);
    };
    keel::Array<Value> rs(mr);
    rs.reserve(outDims);
    for (keel::usize i = 0; i < outDims; ++i) rs.push_back(makeLike());

    for (keel::usize k = 0; k < outN; ++k) {
        const keel::f64 iv = ind.isScalar() ? ind.toScalar() : ind.doubleData()[k];
        keel::usize lin = keel::as<keel::usize>(iv) - 1;
        for (keel::usize d = 0; d < outDims; ++d) {
            const keel::usize v = (d + 1 < outDims)
                                 ? (lin / stride[d]) % effDim(d)
                                 : (lin / stride[d]);
            rs[d].doubleDataMut()[k] = keel::as<keel::f64>(v + 1);
        }
    }
    return rs;
}

} // namespace numkit::builtin
