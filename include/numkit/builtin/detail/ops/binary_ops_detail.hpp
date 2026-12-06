// src/builtin/src/ops/binary_ops_detail.hpp
#pragma once

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/memory.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <numkit/value/value.hpp>
#include <numkit/ops/blas2.hpp>
#include <numkit/ops/blas3.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/reductions.hpp>
#include <numkit/ops/compare.hpp>

#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>



namespace numkit::builtin {

namespace {

inline bool sameShapeDoubleFastPath(const numkit::Value &a,
                                    const numkit::Value &b)
{
    return !a.isScalar() && !b.isScalar() && a.dims() == b.dims();
}

inline numkit::Value coerceLogicalToDouble(const numkit::Value &v,
                                           keel::Allocator *mr)
{
    if (v.type() != ValueType::LOGICAL) return v;
    Value out = numkit::createLike(v, ValueType::DOUBLE, mr);
    const keel::u8 *src = v.logicalData();
    keel::f64 *dst = out.doubleDataMut();
    const keel::usize n = v.numel();
    for (keel::usize i = 0; i < n; ++i)
        dst[i] = keel::as<keel::f64>(src[i]);
    return out;
}

inline numkit::Value coerceCharToDouble(const numkit::Value &v,
                                        keel::Allocator *mr)
{
    if (v.type() != ValueType::CHAR) return v;
    Value out = numkit::createLike(v, ValueType::DOUBLE, mr);
    const char *src = v.charData();
    keel::f64 *dst = out.doubleDataMut();
    const keel::usize n = v.numel();
    for (keel::usize i = 0; i < n; ++i)
        dst[i] = keel::as<keel::f64>(keel::as<keel::u8>(src[i]));
    return out;
}

void copyColumnMajorDouble(const Value &v, keel::f64 *dst)
{
    const keel::usize n = v.numel();
    if (v.type() == ValueType::DOUBLE) {
        const keel::f64 *src = v.doubleData();
        keel::copy(src, src + n, dst);
    } else {
        for (keel::usize i = 0; i < n; ++i) dst[i] = v.elemAsDouble(i);
    }
}

inline Value narrowIfReal(const Value &val, keel::Allocator *mr) {
    if (!val.isComplex()) return val;
    const keel::c64 *cd = val.complexData();
    const keel::usize num = val.numel();
    for (keel::usize i = 0; i < num; ++i) {
        if (keel::abs(cd[i].imag()) > 1e-14 * (1.0 + keel::abs(cd[i].real())))
            return val;
    }
    const keel::usize rows = val.dims().rows();
    const keel::usize cols = val.dims().cols();
    auto out = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize i = 0; i < num; ++i) od[i] = cd[i].real();
    return out;
}

// mldivide/mrdivide operand class contract (probed R2025b 2026-09-18):
// char, single and logical operands are solved by coercion (logical is
// coerced by the callers before dispatch); integer-class operands are
// rejected as a separate "integer linear algebra" class in the matrix
// path; cell, string, struct and beyond are rejected outright.
inline void checkSolveOperandClass(const Value &v, const char *opname)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX
        || t == ValueType::SINGLE || t == ValueType::LOGICAL
        || t == ValueType::CHAR || isIntegerType(t))
        return;
    throw Error(keel::format("{}: inputs must be numeric, logical"
                " or char (got a {} operand).", opname, mtypeName(t)),
                0, 0, opname, "",
                keel::format("numkit:{}:inputType", opname));
}

// Reference engine behavior for an exactly singular square solve A \ B:
// partial-pivoting LU continues past zero pivots (leaving U(j,j) == 0)
// and backward substitution divides by U(j,j) under IEEE-754 arithmetic,
// yielding an Inf/NaN-filled solution instead of throwing.
template <typename T>
void singularSquareSolve(T *A_lu, keel::usize n, T *B_work, keel::usize nrhs, T *X)
{
    for (keel::usize j = 0; j < n; ++j) {
        keel::usize piv = j;
        keel::f64 maxAbs = keel::abs(A_lu[j + j * n]);
        for (keel::usize i = j + 1; i < n; ++i) {
            keel::f64 v = keel::abs(A_lu[i + j * n]);
            if (v > maxAbs) {
                maxAbs = v;
                piv = i;
            }
        }
        if (piv != j) {
            for (keel::usize c = 0; c < n; ++c)
                keel::swap(A_lu[j + c * n], A_lu[piv + c * n]);
            for (keel::usize r = 0; r < nrhs; ++r)
                keel::swap(B_work[j + r * n], B_work[piv + r * n]);
        }
        const T ajj = A_lu[j + j * n];
        if (ajj != T(0)) {
            for (keel::usize i = j + 1; i < n; ++i) {
                A_lu[i + j * n] /= ajj;
                const T lij = A_lu[i + j * n];
                if (lij != T(0)) {
                    for (keel::usize c = j + 1; c < n; ++c)
                        A_lu[i + c * n] -= lij * A_lu[j + c * n];
                }
            }
        }
    }
    for (keel::usize r = 0; r < nrhs; ++r) {
        T *b_col = B_work + r * n;
        for (keel::usize j = 0; j < n; ++j) {
            const T bj = b_col[j];
            if (bj != T(0)) {
                for (keel::usize i = j + 1; i < n; ++i)
                    b_col[i] -= A_lu[i + j * n] * bj;
            }
        }
        T *x_col = X + r * n;
        for (keel::usize i = 0; i < n; ++i)
            x_col[i] = b_col[i];
        for (keel::usize j = n; j-- > 0;) {
            x_col[j] /= A_lu[j + j * n];
            const T xj = x_col[j];
            if (xj != T(0)) {
                for (keel::usize i = 0; i < j; ++i) {
                    const T uij = A_lu[i + j * n];
                    if (uij != T(0))
                        x_col[i] -= uij * xj;
                }
            }
        }
    }
}

[[maybe_unused]] Value matrixSolve(const Value &A, const Value &B, const char *opname, keel::Allocator *mr)
{
    // Integer-class matrices reach here only when both operands are
    // integer matrices (scalar expansion was tried first) — the
    // reference rejects that as a separate integer-linear-algebra class.
    for (const Value *op : {&A, &B}) {
        const ValueType t = op->type();
        if (!isIntegerType(t))
            continue;
        const Dims &d = op->dims();
        throw Error(keel::format("{}: integer matrices are not"
                    " solved directly — convert with double() (got a {}x{} {} array).",
                    opname, d.dim(0), d.dim(1), mtypeName(t)),
                    0, 0, opname, "",
                    keel::format("numkit:{}:integerUnsupported", opname));
    }
    const keel::usize m  = A.dims().rows();
    const keel::usize n  = A.dims().cols();
    const keel::usize bm = B.dims().rows();
    const keel::usize k  = B.dims().cols();
    if (bm != m)
        throw Error(keel::format("{}: matrix dimensions must agree", opname),
                    0, 0, opname, "", keel::format("numkit:{}:dim", opname));
    if (m < n)
        throw Error(keel::format("{}: underdetermined (wide A, m<n) not yet supported", opname),
                    0, 0, opname, "",
                    keel::format("numkit:{}:wide", opname));

    keel::ArenaTemp arena = keel::get_scratch(mr);

    if (A.isComplex() || B.isComplex()) {
        const keel::c64 *A_ptr = nullptr;
        const keel::c64 *B_ptr = nullptr;
        keel::Array<keel::c64> A_buf(0, arena.allocator());
        keel::Array<keel::c64> B_buf(0, arena.allocator());
        if (A.isComplex()) {
            A_ptr = A.complexData();
        } else {
            A_buf.resize(m * n);
            for (keel::usize i = 0; i < m * n; ++i) A_buf[i] = keel::c64(A.elemAsDouble(i), 0.0);
            A_ptr = A_buf.data();
        }
        if (B.isComplex()) {
            B_ptr = B.complexData();
        } else {
            B_buf.resize(m * k);
            for (keel::usize i = 0; i < m * k; ++i) B_buf[i] = keel::c64(B.elemAsDouble(i), 0.0);
            B_ptr = B_buf.data();
        }
        Value X = Value::complexMatrixUninit(n, k, mr);
        if (!numkit::ops::la_solve(A_ptr, m, n, B_ptr, k, X.complexDataMut(), arena.allocator())) {
            if (m == n) {
                keel::Array<keel::c64> A_work(m * n, arena.allocator());
                keel::Array<keel::c64> B_work(m * k, arena.allocator());
                keel::copy(A_ptr, A_ptr + m * n, A_work.begin());
                keel::copy(B_ptr, B_ptr + m * k, B_work.begin());
                singularSquareSolve(A_work.data(), n, B_work.data(), k, X.complexDataMut());
                return narrowIfReal(X, mr);
            }
            throw Error(keel::format("{}: matrix is singular or rank-deficient", opname),
                        0, 0, opname, "",
                        keel::format("numkit:{}:singular", opname));
        }
        return narrowIfReal(X, mr);
    }

    const keel::f64 *A_ptr = nullptr;
    const keel::f64 *B_ptr = nullptr;
    keel::Array<keel::f64> A_buf(0, arena.allocator());
    keel::Array<keel::f64> B_buf(0, arena.allocator());
    if (A.type() == ValueType::DOUBLE) {
        A_ptr = A.doubleData();
    } else {
        A_buf.resize(m * n);
        copyColumnMajorDouble(A, A_buf.data());
        A_ptr = A_buf.data();
    }
    if (B.type() == ValueType::DOUBLE) {
        B_ptr = B.doubleData();
    } else {
        B_buf.resize(m * k);
        copyColumnMajorDouble(B, B_buf.data());
        B_ptr = B_buf.data();
    }

    Value X = Value::matrixUninit(n, k, ValueType::DOUBLE, mr);
    keel::f64 *Xd = X.doubleDataMut();
    if (!numkit::ops::la_solve(A_ptr, m, n, B_ptr, k, Xd, arena.allocator())) {
        if (m == n) {
            keel::Array<keel::f64> A_work(m * n, arena.allocator());
            keel::Array<keel::f64> B_work(m * k, arena.allocator());
            keel::copy(A_ptr, A_ptr + m * n, A_work.begin());
            keel::copy(B_ptr, B_ptr + m * k, B_work.begin());
            singularSquareSolve(A_work.data(), n, B_work.data(), k, Xd);
            return X;
        }
        throw Error(keel::format("{}: matrix is singular or rank-deficient", opname),
                    0, 0, opname, "",
                    keel::format("numkit:{}:singular", opname));
    }
    return X;
}

[[maybe_unused]] Value transposeDouble(const Value &A, keel::Allocator *mr)
{
    const keel::usize m = A.dims().rows();
    const keel::usize n = A.dims().cols();
    Value T = Value::matrix(n, m, ValueType::DOUBLE, mr);
    keel::f64 *Td = T.doubleDataMut();
    if (A.type() == ValueType::DOUBLE) {
        const keel::f64 *Ad = A.doubleData();
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i)
                Td[j + i * n] = Ad[i + j * m];
    } else {
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i)
                Td[j + i * n] = A.elemAsDouble(i + j * m);
    }
    return T;
}

enum class Cmp { EQ, NE, LT, GT, LE, GE };

inline const char *cmpOpName(Cmp c)
{
    switch (c) {
    case Cmp::EQ: return "==";
    case Cmp::NE: return "~=";
    case Cmp::LT: return "<";
    case Cmp::GT: return ">";
    case Cmp::LE: return "<=";
    case Cmp::GE: return ">=";
    }
    return "";
}

inline bool applyCmp(Cmp c, keel::f64 x, keel::f64 y)
{
    switch (c) {
    case Cmp::EQ: return x == y;
    case Cmp::NE: return x != y;
    case Cmp::LT: return x <  y;
    case Cmp::GT: return x >  y;
    case Cmp::LE: return x <= y;
    case Cmp::GE: return x >= y;
    }
    return false;
}

[[maybe_unused]] Value compareImpl(Cmp c, const Value &a, const Value &b,
                                   keel::Allocator *mr = nullptr)
{
    if (a.type() == ValueType::EMPTY || b.type() == ValueType::EMPTY) {
        const Value &aa = (a.type() == ValueType::EMPTY) ? Value::Empty : a;
        const Value &bb = (b.type() == ValueType::EMPTY) ? Value::Empty : b;
        return compareImpl(c, aa, bb, mr);
    }
    if (a.isString() || b.isString()) {
        auto toStr = [mr](const Value &v) -> keel::String {
            if (v.isString() || v.isChar())
                return v.toString(mr);
            throw Error("Comparison between string and non-string is not supported",
                         0, 0, "compare", "", "numkit:compare:stringType");
        };
        keel::String sa = toStr(a), sb = toStr(b);
        const keel::usize minLen = keel::min(sa.size(), sb.size());
        keel::i32 cmpRes = (minLen > 0) ? keel::mem_cmp(sa.data(), sb.data(), minLen) : 0;
        if (cmpRes == 0)
            cmpRes = (sa.size() < sb.size()) ? -1 : (sa.size() > sb.size() ? 1 : 0);
        switch (c) {
        case Cmp::EQ: return Value::logicalScalar(cmpRes == 0, mr);
        case Cmp::NE: return Value::logicalScalar(cmpRes != 0, mr);
        case Cmp::LT: return Value::logicalScalar(cmpRes <  0, mr);
        case Cmp::GT: return Value::logicalScalar(cmpRes >  0, mr);
        case Cmp::LE: return Value::logicalScalar(cmpRes <= 0, mr);
        case Cmp::GE: return Value::logicalScalar(cmpRes >= 0, mr);
        }
    }

    if (a.isComplex() || b.isComplex()) {
        // EQ/NE use full complex equality; the orderings (< > <= >=)
        // compare REAL parts only — the imaginary part is ignored entirely.
        auto cmpC = [c](keel::c64 x, keel::c64 y) -> bool {
            switch (c) {
            case Cmp::EQ: return x.real() == y.real() && x.imag() == y.imag();
            case Cmp::NE: return !(x.real() == y.real() && x.imag() == y.imag());
            case Cmp::LT: return x.real() <  y.real();
            case Cmp::GT: return x.real() >  y.real();
            case Cmp::LE: return x.real() <= y.real();
            case Cmp::GE: return x.real() >= y.real();
            }
            return false;
        };
        auto getC = [](const Value &v, keel::usize i) -> keel::c64 {
            if (v.isComplex())
                return v.complexData()[i];
            return keel::c64(v.type() == ValueType::LOGICAL
                                ? keel::as<keel::f64>(v.logicalData()[i])
                                : v.elemAsDouble(i),
                           0.0);
        };
        if (a.isScalar() && b.isScalar()) {
            keel::c64 ca = a.isComplex() ? a.toComplex() : keel::c64(a.toScalar(), 0.0);
            keel::c64 cb = b.isComplex() ? b.toComplex() : keel::c64(b.toScalar(), 0.0);
            return Value::logicalScalar(cmpC(ca, cb), mr);
        }
        if (a.isScalar()) {
            keel::c64 ca = a.isComplex() ? a.toComplex() : keel::c64(a.toScalar(), 0.0);
            auto r = ops::createLikeUninit(b, ValueType::LOGICAL, mr);
            keel::u8 *dst = r.logicalDataMut();
            for (keel::usize i = 0; i < b.numel(); ++i)
                dst[i] = cmpC(ca, getC(b, i)) ? 1 : 0;
            return r;
        }
        if (b.isScalar()) {
            keel::c64 cb = b.isComplex() ? b.toComplex() : keel::c64(b.toScalar(), 0.0);
            auto r = ops::createLikeUninit(a, ValueType::LOGICAL, mr);
            keel::u8 *dst = r.logicalDataMut();
            for (keel::usize i = 0; i < a.numel(); ++i)
                dst[i] = cmpC(getC(a, i), cb) ? 1 : 0;
            return r;
        }
        if (a.dims() != b.dims())
            throw Error(keel::format("Matrix dimensions must agree for comparison. a=[{}x{}], b=[{}x{}]",
                                     a.dims().rows(), a.dims().cols(), b.dims().rows(), b.dims().cols()),
                        0, 0, "compareImpl", "", "numkit:compare:dimMismatch");
        auto r = ops::createLikeUninit(a, ValueType::LOGICAL, mr);
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0; i < a.numel(); ++i)
            dst[i] = cmpC(getC(a, i), getC(b, i)) ? 1 : 0;
        return r;
    }

    {
        Value r;
        switch (c) {
        case Cmp::EQ: r = ops::eqFast(a, b, mr); break;
        case Cmp::NE: r = ops::neFast(a, b, mr); break;
        case Cmp::LT: r = ops::ltFast(a, b, mr); break;
        case Cmp::GT: r = ops::gtFast(a, b, mr); break;
        case Cmp::LE: r = ops::leFast(a, b, mr); break;
        case Cmp::GE: r = ops::geFast(a, b, mr); break;
        }
        if (!r.isUnset()) return r;
    }

    auto getD = [](const Value &v, keel::usize r, keel::usize col) -> keel::f64 {
        keel::usize idx = col * v.dims().rows() + r;
        if (v.isLogical()) return keel::as<keel::f64>(v.logicalData()[idx]);
        if (v.type() == ValueType::DOUBLE) return v.doubleData()[idx];
        return v.elemAsDouble(idx);
    };
    auto getDScalar = [](const Value &v) -> keel::f64 {
        if (v.isLogical()) return v.toBool() ? 1.0 : 0.0;
        if (v.type() == ValueType::DOUBLE) return v.toScalar();
        return v.elemAsDouble(0);
    };

    if (a.isScalar() && b.isScalar())
        return Value::logicalScalar(applyCmp(c, getDScalar(a), getDScalar(b)), mr);

    auto elemD = [](const Value &v, keel::usize i) -> keel::f64 {
        if (v.isLogical()) return v.logicalData()[i];
        if (v.type() == ValueType::DOUBLE) return v.doubleData()[i];
        return v.elemAsDouble(i);
    };

    if ((a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE)
        || (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE)) {
        Dims outD;
        if (!broadcastDimsND(a.dims(), b.dims(), outD)) {
            if (a.dims().ndim() >= 4 || b.dims().ndim() >= 4)
                throw Error("ND dimensions must broadcast for comparison: each axis must match or be 1",
                             0, 0, "compare", "", "numkit:dimagree");
            if (a.dims().is3D() || b.dims().is3D())
                throw Error("3D dimensions must broadcast for comparison: each axis must match or be 1",
                             0, 0, "compare", "", "numkit:dimagree");
            throw Error(keel::format("Matrix dimensions must agree for comparison. a=[{}x{}], b=[{}x{}]",
                                     a.dims().rows(), a.dims().cols(), b.dims().rows(), b.dims().cols()),
                        0, 0, "compareString", "", "numkit:compare:dimMismatch");
        }
        auto r = ops::createForDimsUninit(outD, ValueType::LOGICAL, mr);
        keel::u8 *dst = r.logicalDataMut();
        if (a.type() == ValueType::DOUBLE) {
            runCoalescedBroadcast(a.doubleData(), a.dims(),
                                  b.doubleData(), b.dims(),
                                  dst, outD,
                                  [c](keel::f64 x, keel::f64 y) -> keel::u8 {
                                      return applyCmp(c, x, y) ? 1u : 0u;
                                  });
        } else {
            runCoalescedBroadcast(a.singleData(), a.dims(),
                                  b.singleData(), b.dims(),
                                  dst, outD,
                                  [c](keel::f32 x, keel::f32 y) -> keel::u8 {
                                      return applyCmp(c, keel::as<keel::f64>(x), keel::as<keel::f64>(y)) ? 1u : 0u;
                                  });
        }
        return r;
    }

    if (a.dims().ndim() >= 4 || b.dims().ndim() >= 4) {
        if (a.isScalar()) {
            auto r = ops::createLikeUninit(b, ValueType::LOGICAL, mr);
            keel::f64 s = getDScalar(a);
            keel::u8 *dst = r.logicalDataMut();
            for (keel::usize i = 0; i < b.numel(); ++i)
                dst[i] = applyCmp(c, s, elemD(b, i)) ? 1 : 0;
            return r;
        }
        if (b.isScalar()) {
            auto r = ops::createLikeUninit(a, ValueType::LOGICAL, mr);
            keel::f64 s = getDScalar(b);
            keel::u8 *dst = r.logicalDataMut();
            for (keel::usize i = 0; i < a.numel(); ++i)
                dst[i] = applyCmp(c, elemD(a, i), s) ? 1 : 0;
            return r;
        }
        Dims outD;
        if (!broadcastDimsND(a.dims(), b.dims(), outD))
            throw Error("ND dimensions must broadcast for comparison: each axis must match or be 1",
                         0, 0, "compare", "", "numkit:dimagree");
        auto r = ops::createForDimsUninit(outD, ValueType::LOGICAL, mr);
        keel::u8 *dst = r.logicalDataMut();
        forEachNDPair(a.dims(), b.dims(), outD,
            [&](keel::usize outIdx, keel::usize aOff, keel::usize bOff) {
                dst[outIdx] = applyCmp(c, elemD(a, aOff), elemD(b, bOff)) ? 1 : 0;
            });
        return r;
    }

    if (a.dims().is3D() || b.dims().is3D()) {
        if (a.isScalar()) {
            auto r = ops::createLikeUninit(b, ValueType::LOGICAL, mr);
            keel::f64 s = getDScalar(a);
            keel::u8 *dst = r.logicalDataMut();
            for (keel::usize i = 0; i < b.numel(); ++i)
                dst[i] = applyCmp(c, s, elemD(b, i)) ? 1 : 0;
            return r;
        }
        if (b.isScalar()) {
            auto r = ops::createLikeUninit(a, ValueType::LOGICAL, mr);
            keel::f64 s = getDScalar(b);
            keel::u8 *dst = r.logicalDataMut();
            for (keel::usize i = 0; i < a.numel(); ++i)
                dst[i] = applyCmp(c, elemD(a, i), s) ? 1 : 0;
            return r;
        }
        const keel::usize aR = a.dims().rows(), aC = a.dims().cols();
        const keel::usize aP = a.dims().is3D() ? a.dims().pages() : 1;
        const keel::usize bR = b.dims().rows(), bC = b.dims().cols();
        const keel::usize bP = b.dims().is3D() ? b.dims().pages() : 1;
        keel::usize outR, outC, outP;
        if (!broadcastDims3D(aR, aC, aP, bR, bC, bP, outR, outC, outP))
            throw Error("3D dimensions must broadcast for comparison: each axis must match or be 1",
                         0, 0, "compare", "", "numkit:dimagree");

        if (aR == bR && aC == bC && aP == bP) {
            auto r = ops::createLikeUninit(a, ValueType::LOGICAL, mr);
            keel::u8 *dst = r.logicalDataMut();
            for (keel::usize i = 0; i < a.numel(); ++i)
                dst[i] = applyCmp(c, elemD(a, i), elemD(b, i)) ? 1 : 0;
            return r;
        }
        auto r = (outP > 1) ? Value::matrix3dUninit(outR, outC, outP, ValueType::LOGICAL, mr)
                            : Value::matrixUninit(outR, outC, ValueType::LOGICAL, mr);
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize pp = 0; pp < outP; ++pp)
            for (keel::usize cc = 0; cc < outC; ++cc)
                for (keel::usize rr = 0; rr < outR; ++rr) {
                    const keel::usize aOff = broadcastOffset3D(rr, cc, pp, aR, aC, aP);
                    const keel::usize bOff = broadcastOffset3D(rr, cc, pp, bR, bC, bP);
                    dst[pp * outR * outC + cc * outR + rr] =
                        applyCmp(c, elemD(a, aOff), elemD(b, bOff)) ? 1 : 0;
                }
        return r;
    }

    keel::usize ar = a.dims().rows(), ac = a.dims().cols();
    keel::usize br = b.dims().rows(), bc = b.dims().cols();
    keel::usize outR, outC;
    if (!broadcastDims(ar, ac, br, bc, outR, outC))
        throw Error(keel::format("Matrix dimensions must agree for comparison. a=[{}x{}], b=[{}x{}]",
                                 ar, ac, br, bc),
                    0, 0, "compareString", "", "numkit:compare:dimMismatch");

    auto r = Value::matrixUninit(outR, outC, ValueType::LOGICAL, mr);
    keel::u8 *dst = r.logicalDataMut();
    for (keel::usize col = 0; col < outC; ++col) {
        keel::usize ca = (ac == 1) ? 0 : col;
        keel::usize cb = (bc == 1) ? 0 : col;
        for (keel::usize row = 0; row < outR; ++row) {
            keel::usize ra = (ar == 1) ? 0 : row;
            keel::usize rb = (br == 1) ? 0 : row;
            dst[col * outR + row] =
                applyCmp(c, getD(a, ra, ca), getD(b, rb, cb)) ? 1 : 0;
        }
    }
    return r;
}

[[maybe_unused]] keel::Array<keel::u8> toBoolArray(const Value &v, keel::Allocator *mr)
{
    auto nanErr = [] {
        throw numkit::Error("NaN values cannot be converted to logicals.");
    };
    keel::Array<keel::u8> r(v.numel(), mr);
    if (v.isLogical()) {
        const keel::u8 *d = v.logicalData();
        for (keel::usize i = 0; i < v.numel(); ++i)
            r[i] = d[i] ? 1 : 0;
    } else if (v.type() == ValueType::DOUBLE) {
        const keel::f64 *d = v.doubleData();
        for (keel::usize i = 0; i < v.numel(); ++i) {
            if (keel::is_nan(d[i]))
                nanErr();
            r[i] = (d[i] != 0.0) ? 1 : 0;
        }
    } else if (v.isComplex()) {
        const keel::c64 *d = v.complexData();
        for (keel::usize i = 0; i < v.numel(); ++i) {
            if (keel::is_nan(d[i].real()) || keel::is_nan(d[i].imag()))
                nanErr();
            r[i] = (d[i].real() != 0.0 || d[i].imag() != 0.0) ? 1 : 0;
        }
    } else {
        for (keel::usize i = 0; i < v.numel(); ++i) {
            keel::f64 x = v.elemAsDouble(i);
            if (keel::is_nan(x))
                nanErr();
            r[i] = (x != 0.0) ? 1 : 0;
        }
    }
    return r;
}

[[maybe_unused]] bool scalarTruth(const Value &v)
{
    if (v.isComplex()) {
        keel::c64 c = v.toComplex();
        if (keel::is_nan(c.real()) || keel::is_nan(c.imag()))
            throw numkit::Error("NaN values cannot be converted to logicals.");
        return c.real() != 0.0 || c.imag() != 0.0;
    }
    keel::f64 x = v.elemAsDouble(0);
    if (keel::is_nan(x))
        throw numkit::Error("NaN values cannot be converted to logicals.");
    return x != 0.0;
}

template <typename Op>
Value logicalBinary(const char *opName, Op op,
                     keel::Allocator *mr, const Value &a, const Value &b)
{
    if (a.isScalar() && b.isScalar())
        return Value::logicalScalar(op(scalarTruth(a), scalarTruth(b)), mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isScalar()) {
        bool av = scalarTruth(a);
        auto bb = toBoolArray(b, scratch.allocator());
        auto r = createLike(b, ValueType::LOGICAL, mr);
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0; i < bb.size(); ++i)
            dst[i] = op(av, static_cast<bool>(bb[i])) ? 1 : 0;
        return r;
    }
    if (b.isScalar()) {
        bool bv = scalarTruth(b);
        auto aa = toBoolArray(a, scratch.allocator());
        auto r = createLike(a, ValueType::LOGICAL, mr);
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0; i < aa.size(); ++i)
            dst[i] = op(static_cast<bool>(aa[i]), bv) ? 1 : 0;
        return r;
    }
    if (a.dims() == b.dims()) {
        auto aa = toBoolArray(a, scratch.allocator());
        auto bb = toBoolArray(b, scratch.allocator());
        auto r = createLike(a, ValueType::LOGICAL, mr);
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0; i < aa.size(); ++i)
            dst[i] = op(static_cast<bool>(aa[i]), static_cast<bool>(bb[i])) ? 1 : 0;
        return r;
    }
    Dims outD;
    if (!broadcastDimsND(a.dims(), b.dims(), outD))
        throw Error(keel::format("Matrix dimensions must agree for {}. a=[{}x{}], b=[{}x{}]",
                                 opName, a.dims().rows(), a.dims().cols(), b.dims().rows(), b.dims().cols()),
                    0, 0, opName, "", "numkit:binary_ops:dimMismatch");
    auto r = ops::createForDims(outD, ValueType::LOGICAL, mr);
    if (outD.numel() == 0u)
        return r;
    auto aa = toBoolArray(a, scratch.allocator());
    auto bb = toBoolArray(b, scratch.allocator());
    runCoalescedBroadcast(aa.data(), a.dims(),
                          bb.data(), b.dims(),
                          r.logicalDataMut(), outD,
                          [&op](keel::u8 x, keel::u8 y) -> keel::u8 {
                              return op(x != 0u, y != 0u) ? 1u : 0u;
                          });
    return r;
}

template <typename T>
inline void runPageMatmulSerial(const T * __restrict a, const T * __restrict b, T * __restrict c,
                                keel::usize M, keel::usize N, keel::usize K)
{
    keel::usize j = 0u;
    if constexpr (keel::IsSame<T, keel::f64> || keel::IsSame<T, keel::f32>) {
        for (; j + 4u <= N; j += 4u) {
            T * __restrict c0 = c + (j + 0u) * M;
            T * __restrict c1 = c + (j + 1u) * M;
            T * __restrict c2 = c + (j + 2u) * M;
            T * __restrict c3 = c + (j + 3u) * M;
            for (keel::usize i = 0u; i < M; ++i) {
                c0[i] = T{0}; c1[i] = T{0}; c2[i] = T{0}; c3[i] = T{0};
            }
            for (keel::usize k = 0u; k < K; ++k) {
                const T b0 = b[(j + 0u) * K + k];
                const T b1 = b[(j + 1u) * K + k];
                const T b2 = b[(j + 2u) * K + k];
                const T b3 = b[(j + 3u) * K + k];
                const T * __restrict ak = a + k * M;
                for (keel::usize i = 0u; i < M; ++i) {
                    const T aik = ak[i];
                    c0[i] += aik * b0;
                    c1[i] += aik * b1;
                    c2[i] += aik * b2;
                    c3[i] += aik * b3;
                }
            }
        }
    }
    for (; j < N; ++j) {
        T * __restrict cj = c + j * M;
        for (keel::usize i = 0u; i < M; ++i) cj[i] = T{0};
        for (keel::usize k = 0u; k < K; ++k) {
            const T bkj = b[j * K + k];
            const T * __restrict ak = a + k * M;
            for (keel::usize i = 0u; i < M; ++i)
                cj[i] += ak[i] * bkj;
        }
    }
}

template <typename T>
inline ops::MatrixTranspose toPageBlasTrans(TranspOp tr) noexcept
{
    if (tr == TranspOp::None) return ops::MatrixTranspose::NoTrans;
    if constexpr (keel::IsSame<T, keel::c64>) {
        return (tr == TranspOp::CTranspose) ? ops::MatrixTranspose::ConjTrans
                                            : ops::MatrixTranspose::Trans;
    } else {
        return ops::MatrixTranspose::Trans;
    }
}

template <typename T>
inline void runPageMatmulTrans(const T *xp, keel::usize lda, TranspOp tx,
                               const T *yp, keel::usize ldb, TranspOp ty,
                               T *zp, keel::usize M, keel::usize N, keel::usize K,
                               bool serialWorker = false)
{
    if (M == 1u && N == 1u) {
        if (K <= 256u) {
            T s0{}, s1{};
            if constexpr (keel::IsSame<T, keel::c64>) {
                const bool conjX = (tx == TranspOp::CTranspose);
                const bool conjY = (ty == TranspOp::CTranspose);
                keel::usize k = 0u;
                if (!conjX && !conjY) {
                    for (; k + 2u <= K; k += 2u) { s0 += xp[k] * yp[k]; s1 += xp[k + 1u] * yp[k + 1u]; }
                    for (; k < K; ++k) s0 += xp[k] * yp[k];
                } else if (conjX && !conjY) {
                    for (; k + 2u <= K; k += 2u) { s0 += keel::conj(xp[k]) * yp[k]; s1 += keel::conj(xp[k + 1u]) * yp[k + 1u]; }
                    for (; k < K; ++k) s0 += keel::conj(xp[k]) * yp[k];
                } else if (!conjX && conjY) {
                    for (; k + 2u <= K; k += 2u) { s0 += xp[k] * keel::conj(yp[k]); s1 += xp[k + 1u] * keel::conj(yp[k + 1u]); }
                    for (; k < K; ++k) s0 += xp[k] * keel::conj(yp[k]);
                } else {
                    for (; k + 2u <= K; k += 2u) { s0 += xp[k] * yp[k]; s1 += xp[k + 1u] * yp[k + 1u]; }
                    for (; k < K; ++k) s0 += xp[k] * yp[k];
                    zp[0] = keel::conj(s0 + s1);
                    return;
                }
            } else {
                keel::usize k = 0u;
                for (; k + 2u <= K; k += 2u) { s0 += xp[k] * yp[k]; s1 += xp[k + 1u] * yp[k + 1u]; }
                for (; k < K; ++k) s0 += xp[k] * yp[k];
            }
            zp[0] = s0 + s1;
            return;
        }
        if constexpr (keel::IsSame<T, keel::c64>) {
            const bool conjX = (tx == TranspOp::CTranspose);
            const bool conjY = (ty == TranspOp::CTranspose);
            // Note: keel::vmath::dot_conj(u, v) computes sum(u * conj(v)).
            if (!conjX && !conjY)      zp[0] = keel::vmath::dot<keel::c64>(xp, yp, K);
            else if (conjX && !conjY)  zp[0] = keel::vmath::dot_conj<keel::c64>(yp, xp, K);
            else if (!conjX && conjY)  zp[0] = keel::vmath::dot_conj<keel::c64>(xp, yp, K);
            else                       zp[0] = keel::conj(keel::vmath::dot<keel::c64>(xp, yp, K));
        } else {
            zp[0] = keel::vmath::dot<T>(xp, yp, K);
        }
        return;
    }
    if (M == 1u && ty == TranspOp::None) {
        auto makeS1 = [](keel::f64 v) constexpr noexcept -> T {
            if constexpr (keel::IsSame<T, keel::c64>) return keel::c64(v, 0.0);
            else return static_cast<T>(v);
        };
        if constexpr (keel::IsSame<T, keel::c64>) {
            if (tx == TranspOp::CTranspose) {
                if (K <= 512u) {
                    keel::c64 xConj[512u];
                    for (keel::usize k = 0u; k < K; ++k) xConj[k] = keel::conj(xp[k]);
                    ops::gemv<keel::c64>(ops::MatrixTranspose::Trans, K, N,
                                         makeS1(1.0), yp, ldb, xConj, 1,
                                         makeS1(0.0), zp, 1);
                } else {
                    for (keel::usize j = 0u; j < N; ++j)
                        zp[j] = keel::vmath::dot_conj<keel::c64>(yp + j * ldb, xp, K);
                }
                return;
            }
        }
        ops::gemv<T>(ops::MatrixTranspose::Trans, K, N,
                     makeS1(1.0), yp, ldb, xp, 1,
                     makeS1(0.0), zp, 1);
        return;
    }
    if (N == 1u && ty != TranspOp::CTranspose) {
        auto makeS1 = [](keel::f64 v) constexpr noexcept -> T {
            if constexpr (keel::IsSame<T, keel::c64>) return keel::c64(v, 0.0);
            else return static_cast<T>(v);
        };
        const keel::usize xRows = (tx == TranspOp::None) ? M : K;
        const keel::usize xCols = (tx == TranspOp::None) ? K : M;
        ops::gemv<T>(toPageBlasTrans<T>(tx), xRows, xCols,
                     makeS1(1.0), xp, lda, yp, 1,
                     makeS1(0.0), zp, 1);
        return;
    }
    if constexpr (keel::IsSame<T, keel::f64>) {
        if (tx == TranspOp::None && ty == TranspOp::None && lda == M && ldb == K) {
            if (serialWorker)
                ops::detail::matmulDoubleLoopSerial(xp, yp, zp, M, N, K);
            else
                ops::detail::matmulDoubleLoop(xp, yp, zp, M, N, K);
            return;
        }
    }
    auto makeS = [](keel::f64 v) constexpr noexcept -> T {
        if constexpr (keel::IsSame<T, keel::c64>) return keel::c64(v, 0.0);
        else return static_cast<T>(v);
    };
    ops::gemm<T>(toPageBlasTrans<T>(tx), toPageBlasTrans<T>(ty),
                 M, N, K,
                 makeS(1.0), xp, lda,
                 yp, ldb,
                 makeS(0.0), zp, M);
}

template <typename T> constexpr ValueType pagemtimesElemMType();
template <> constexpr ValueType pagemtimesElemMType<keel::f64 >() { return ValueType::DOUBLE;  }
template <> constexpr ValueType pagemtimesElemMType<keel::f32  >() { return ValueType::SINGLE;  }
template <> constexpr ValueType pagemtimesElemMType<keel::c64>() { return ValueType::COMPLEX; }

template <typename T>
inline T readElemAsT(const Value &src, keel::usize i, bool typeMatches)
{
    if constexpr (keel::IsSame<T, keel::c64>) {
        if (typeMatches) return src.complexData()[i];
        return keel::c64(src.elemAsDouble(i), 0.0);
    } else {
        if (typeMatches) return static_cast<const T *>(src.rawData())[i];
        return static_cast<T>(src.elemAsDouble(i));
    }
}

template <typename T>
inline T conjIfComplex(T v)
{
    if constexpr (keel::IsSame<T, keel::c64>) return keel::conj(v);
    else return v;
}

template <typename T>
void materialisePage(T *dst, const Value &src, keel::usize pageOff,
                     keel::usize rowDim, keel::usize colDim, TranspOp tr)
{
    const keel::usize pageElems = rowDim * colDim;
    const keel::usize base = pageOff * pageElems;
    const bool typeMatches = (src.type() == pagemtimesElemMType<T>());

    if (tr == TranspOp::None) {
        if (typeMatches) {
            keel::mem_copy(dst, static_cast<const T *>(src.rawData()) + base,
                        pageElems * sizeof(T));
        } else {
            for (keel::usize i = 0; i < pageElems; ++i)
                dst[i] = readElemAsT<T>(src, base + i, false);
        }
        return;
    }
    const bool needsConj = (tr == TranspOp::CTranspose);
    for (keel::usize r = 0; r < rowDim; ++r) {
        for (keel::usize c = 0; c < colDim; ++c) {
            const keel::usize srcOff = base + c * rowDim + r;
            T v = readElemAsT<T>(src, srcOff, typeMatches);
            if (needsConj) v = conjIfComplex<T>(v);
            dst[r * colDim + c] = v;
        }
    }
}

template <typename T>
Value pagemtimesImpl(const Value &x, TranspOp tx, const Value &y, TranspOp ty, keel::Allocator *mr)
{
    const auto &xd = x.dims();
    const auto &yd = y.dims();
    const keel::i32 xnd = xd.ndim();
    const keel::i32 ynd = yd.ndim();
    if (xnd < 2 || ynd < 2)
        throw Error("pagemtimes: each input must have at least 2 dimensions",
                     0, 0, "pagemtimes", "", "numkit:pagemtimes:rank");

    const keel::usize xRowDim = xd.dim(0), xColDim = xd.dim(1);
    const keel::usize yRowDim = yd.dim(0), yColDim = yd.dim(1);

    const keel::usize M  = (tx == TranspOp::None) ? xRowDim : xColDim;
    const keel::usize Kx = (tx == TranspOp::None) ? xColDim : xRowDim;
    const keel::usize Ky = (ty == TranspOp::None) ? yRowDim : yColDim;
    const keel::usize N  = (ty == TranspOp::None) ? yColDim : yRowDim;
    if (Kx != Ky)
        throw Error("pagemtimes: inner matrix dimensions must agree",
                     0, 0, "pagemtimes", "", "numkit:pagemtimes:innerdim");
    const keel::usize K = Kx;

    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    const keel::i32 xb = keel::max(0, xnd - 2);
    const keel::i32 yb = keel::max(0, ynd - 2);
    const keel::i32 outBatchNd = keel::max(xb, yb);
    keel::usize xBatch[kMaxNd], yBatch[kMaxNd], outBatch[kMaxNd];
    for (keel::i32 i = 0; i < outBatchNd; ++i) {
        xBatch[i] = (i < xb) ? xd.dim(2 + i) : 1;
        yBatch[i] = (i < yb) ? yd.dim(2 + i) : 1;
        if (xBatch[i] != yBatch[i] && xBatch[i] != 1 && yBatch[i] != 1)
            throw Error("pagemtimes: batch dimensions must broadcast "
                         "(each axis must match or be 1)",
                         0, 0, "pagemtimes", "", "numkit:pagemtimes:dimagree");
        outBatch[i] = keel::max(xBatch[i], yBatch[i]);
    }

    keel::usize batchN = 1;
    for (keel::i32 i = 0; i < outBatchNd; ++i) batchN *= outBatch[i];

    const keel::i32 outNd = 2 + outBatchNd;
    keel::usize outDimArr[kMaxNd];
    outDimArr[0] = M;
    outDimArr[1] = N;
    for (keel::i32 i = 0; i < outBatchNd; ++i) outDimArr[2 + i] = outBatch[i];
    const Dims outDimsObj(outDimArr, outNd);
    if (M == 0 || N == 0 || K == 0 || batchN == 0)
        return createForDims(outDimsObj, pagemtimesElemMType<T>(), mr);

    auto z = ops::createForDimsUninit(outDimsObj, pagemtimesElemMType<T>(), mr);

    T *zData = static_cast<T *>(z.rawDataMut());
    const keel::usize xPageStride = xRowDim * xColDim;
    const keel::usize yPageStride = yRowDim * yColDim;
    const keel::usize zPageStride = M * N;

    const bool xDirect = (x.type() == pagemtimesElemMType<T>());
    const bool yDirect = (y.type() == pagemtimesElemMType<T>());
    const keel::usize lda = keel::max<keel::usize>(xRowDim, 1u);
    const keel::usize ldb = keel::max<keel::usize>(yRowDim, 1u);

    if (outBatchNd == 0) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<T> scratchX(scratch.allocator()), scratchY(scratch.allocator());
        const T *xp = xDirect ? static_cast<const T *>(x.rawData())
                              : (scratchX.resize(xPageStride),
                                 materialisePage(scratchX.data(), x, 0u, xRowDim, xColDim, TranspOp::None),
                                 scratchX.data());
        const T *yp = yDirect ? static_cast<const T *>(y.rawData())
                              : (scratchY.resize(yPageStride),
                                 materialisePage(scratchY.data(), y, 0u, yRowDim, yColDim, TranspOp::None),
                                 scratchY.data());
        runPageMatmulTrans<T>(xp, lda, tx, yp, ldb, ty, zData, M, N, K);
        return z;
    }

    keel::usize xBatchStride[kMaxNd], yBatchStride[kMaxNd];
    {
        keel::usize sx = 1, sy = 1;
        for (keel::i32 i = 0; i < outBatchNd; ++i) {
            xBatchStride[i] = sx;
            yBatchStride[i] = sy;
            sx *= xBatch[i];
            sy *= yBatch[i];
        }
    }

    const keel::usize perPageWork = M * N * K;
    const keel::usize elemScale = keel::IsSame<T, keel::c64> ? 4u : 1u;
    const bool innerAlreadyParallel = (N >= 32u && perPageWork * elemScale >= 131072u);
    const bool useParallelPages = (batchN >= 2u)
        && (batchN * perPageWork * elemScale >= 8192u)
        && (batchN >= 8u || !innerAlreadyParallel);

    auto execPageRange = [&](keel::usize pStart, keel::usize pEnd, keel::Allocator *sAlloc) {
        keel::Array<T> scratchX(sAlloc), scratchY(sAlloc);
        if (!xDirect) scratchX.resize(xPageStride);
        if (!yDirect) scratchY.resize(yPageStride);
        const T *xBase = xDirect ? static_cast<const T *>(x.rawData()) : nullptr;
        const T *yBase = yDirect ? static_cast<const T *>(y.rawData()) : nullptr;

        for (keel::usize pageIdx = pStart; pageIdx < pEnd; ++pageIdx) {
            keel::usize tmp  = pageIdx;
            keel::usize xOff = 0u, yOff = 0u;
            for (keel::i32 i = 0; i < outBatchNd; ++i) {
                const keel::usize ob = outBatch[i];
                const keel::usize c  = tmp % ob;
                tmp /= ob;
                if (xBatch[i] != 1u) xOff += c * xBatchStride[i];
                if (yBatch[i] != 1u) yOff += c * yBatchStride[i];
            }
            const T *xp = xDirect ? (xBase + xOff * xPageStride)
                                  : (materialisePage(scratchX.data(), x, xOff, xRowDim, xColDim, TranspOp::None),
                                     scratchX.data());
            const T *yp = yDirect ? (yBase + yOff * yPageStride)
                                  : (materialisePage(scratchY.data(), y, yOff, yRowDim, yColDim, TranspOp::None),
                                     scratchY.data());
            runPageMatmulTrans<T>(xp, lda, tx, yp, ldb, ty,
                                  zData + pageIdx * zPageStride, M, N, K, useParallelPages);
        }
    };

    if (useParallelPages) {
        numkit::detail::parallel_for(batchN, 1u,
            [&](keel::usize pStart, keel::usize pEnd) {
                keel::ArenaTemp wScratch = keel::get_scratch();
                execPageRange(pStart, pEnd, wScratch.allocator());
            });
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        execPageRange(0u, batchN, scratch.allocator());
    }

    return z;
}

} // namespace

} // namespace numkit::builtin
