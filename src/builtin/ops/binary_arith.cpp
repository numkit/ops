#include "binary_ops_shared.hpp"

namespace numkit::builtin {

// ════════════════════════════════════════════════════════════════════════
// Public API — binary operators
// ════════════════════════════════════════════════════════════════════════

// ── Arithmetic ──────────────────────────────────────────────────────────

Value plus(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    // MATLAB auto-coerces logical to double for arithmetic. See BUGS.md #24.
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return plus(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.isComplex() || b.isComplex())
        return binaryComplexFast(a, b, ops::detail::ComplexBinOp::Plus,
                                 [](keel::c64 x, keel::c64 y) { return x + y; }, p);
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        return binaryDoubleFast(a, b, ops::detail::DoubleBinOp::Plus,
                                [](keel::f64 x, keel::f64 y) { return x + y; }, p);
    }
    if (a.isChar() && b.isChar())
        return Value::fromString(keel::format("{}{}", a.toString(), b.toString()), p);
    if (a.isChar() && b.type() == ValueType::DOUBLE) {
        auto ca = createLike(a, ValueType::DOUBLE, p);
        const char *cd = a.charData();
        keel::f64 *dd = ca.doubleDataMut();
        for (keel::usize i = 0; i < a.numel(); ++i)
            dd[i] = keel::as<keel::f64>(keel::as<keel::u8>(cd[i]));
        return elementwiseDouble(ca, b, [](keel::f64 x, keel::f64 y) { return x + y; }, p);
    }
    if (a.type() == ValueType::DOUBLE && b.isChar()) {
        auto cb = createLike(b, ValueType::DOUBLE, p);
        const char *cd = b.charData();
        keel::f64 *dd = cb.doubleDataMut();
        for (keel::usize i = 0; i < b.numel(); ++i)
            dd[i] = keel::as<keel::f64>(keel::as<keel::u8>(cd[i]));
        return elementwiseDouble(a, cb, [](keel::f64 x, keel::f64 y) { return x + y; }, p);
    }
    if (a.isString() && b.isString())
        return Value::stringScalar(keel::format("{}{}", a.toString(), b.toString()), p);
    if (a.isString() && b.isChar())
        return Value::stringScalar(keel::format("{}{}", a.toString(), b.toString()), p);
    if (a.isChar() && b.isString())
        return Value::stringScalar(keel::format("{}{}", a.toString(), b.toString()), p);
    if (a.isString() && b.isNumeric())
        return Value::stringScalar(keel::format("{}{}", a.toString(), b.toScalar()), p);
    if (a.isNumeric() && b.isString())
        return Value::stringScalar(keel::format("{}{}", a.toScalar(), b.toString()), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return plus(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return saturateAdd(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for +", 0, 0, "plus", "", "numkit:plus:unsupportedTypes");
}

Value minus(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return minus(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return minus(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    if (a.isComplex() || b.isComplex())
        return binaryComplexFast(a, b, ops::detail::ComplexBinOp::Minus,
                                 [](keel::c64 x, keel::c64 y) { return x - y; }, p);
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        return binaryDoubleFast(a, b, ops::detail::DoubleBinOp::Minus,
                                [](keel::f64 x, keel::f64 y) { return x - y; }, p);
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return saturateSub(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for -", 0, 0, "minus", "", "numkit:minus:unsupportedTypes");
}

Value times(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return times(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return times(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    if (a.isComplex() || b.isComplex())
        return binaryComplexFast(a, b, ops::detail::ComplexBinOp::Times,
                                 [](keel::c64 x, keel::c64 y) { return x * y; }, p);
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        return binaryDoubleFast(a, b, ops::detail::DoubleBinOp::Times,
                                [](keel::f64 x, keel::f64 y) { return x * y; }, p);
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return saturateMul(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for .*", 0, 0, "times", "", "numkit:times:unsupportedTypes");
}

namespace {

inline ops::MatrixTranspose toBlasTransReal(keel::u8 tr) noexcept
{
    return (tr == 0u) ? ops::MatrixTranspose::NoTrans : ops::MatrixTranspose::Trans;
}

inline ops::MatrixTranspose toBlasTransCx(keel::u8 tr) noexcept
{
    if (tr == 1u) return ops::MatrixTranspose::Trans;
    if (tr == 2u) return ops::MatrixTranspose::ConjTrans;
    return ops::MatrixTranspose::NoTrans;
}

inline Value applyExplicitTransposeIfNeeded(const Value &v, keel::u8 tr, keel::Allocator *p)
{
    if (tr == 1u) return transpose(v, p);
    if (tr == 2u) return ctranspose(v, p);
    return v;
}

} // namespace

Value mtimesTransposed(const Value &a, keel::u8 transA, const Value &b, keel::u8 transB,
                       keel::Allocator *mr)
{
    keel::Allocator *p = mr;

    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mtimesTransposed(coerceLogicalToDouble(a, p), transA, coerceLogicalToDouble(b, p), transB, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mtimesTransposed(coerceCharToDouble(a, p), transA, coerceCharToDouble(b, p), transB, p);

    if ((a.dims().is3D() || b.dims().is3D() || a.dims().ndim() > 2 || b.dims().ndim() > 2)
        && !a.isScalar() && !b.isScalar()) {
        if (transA != 0u || transB != 0u) {
            // MATLAB: transpose/ctranspose throws its own ND error before mtimes
            Value ta = applyExplicitTransposeIfNeeded(a, transA, p);
            Value tb = applyExplicitTransposeIfNeeded(b, transB, p);
            return mtimesTransposed(ta, 0u, tb, 0u, p);
        }
        throw Error("MTIMES is not supported for N-D arrays",
                     0, 0, "mtimes", "", "numkit:mtimes:notSupportedND");
    }

    if (a.isScalar() || b.isScalar()) {
        if (transA != 0u || transB != 0u) {
            Value ta = applyExplicitTransposeIfNeeded(a, transA, p);
            Value tb = applyExplicitTransposeIfNeeded(b, transB, p);
            return mtimesTransposed(ta, 0u, tb, 0u, p);
        }
        if (a.isEmpty() || b.isEmpty())
            return emptyArithResult(a, b, p);
        if (a.isComplex() || b.isComplex())
            return binaryComplexFast(a, b, ops::detail::ComplexBinOp::Times,
                                     [](keel::c64 x, keel::c64 y) { return x * y; }, p);
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return saturateMul(x, y); }, p);
        if (!r.isUnset()) return r;
        if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE)
            return binaryDoubleFast(a, b, ops::detail::DoubleBinOp::Times,
                                    [](keel::f64 x, keel::f64 y) { return x * y; }, p);
        return elementwiseDouble(a, b, [](keel::f64 x, keel::f64 y) { return x * y; }, p);
    }

    const keel::usize aR = a.dims().rows(), aC = a.dims().cols();
    const keel::usize bR = b.dims().rows(), bC = b.dims().cols();
    const keel::usize M  = (transA == 0u) ? aR : aC;
    const keel::usize Ka = (transA == 0u) ? aC : aR;
    const keel::usize Kb = (transB == 0u) ? bR : bC;
    const keel::usize N  = (transB == 0u) ? bC : bR;
    if (Ka != Kb)
        throw Error("Inner matrix dimensions must agree", 0, 0, "mtimes", "", "numkit:innerdim");
    const keel::usize K = Ka;

    if (a.isComplex() || b.isComplex()) {
        const bool outSingle = a.isSingleComplex() || a.type() == ValueType::SINGLE ||
                               b.isSingleComplex() || b.type() == ValueType::SINGLE;
        if (M == 0u || N == 0u || K == 0u) {
            auto z = Value::matrix(M, N, outSingle ? ValueType::SINGLE : ValueType::DOUBLE, p);
            return z;
        }
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Array<keel::c64> scratchA(scratch.allocator()), scratchB(scratch.allocator());
        auto getCxPtr = [](const Value &v, keel::Array<keel::c64> &buf) -> const keel::c64 * {
            if (v.isComplex()) return v.complexData();
            const keel::usize n = v.numel();
            buf.resize(n);
            keel::c64 *dst = buf.data();
            if (v.type() == ValueType::DOUBLE) {
                const keel::f64 *src = v.doubleData();
                numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold / 2u,
                    [=](keel::usize s, keel::usize e) {
                        for (keel::usize i = s; i < e; ++i) dst[i] = keel::c64(src[i], 0.0);
                    }, numkit::detail::kElementwiseMaxWorkers);
            } else if (v.type() == ValueType::SINGLE) {
                const keel::f32 *src = v.singleData();
                numkit::detail::parallel_for(n, numkit::detail::kCheapElementwiseThreshold / 2u,
                    [=](keel::usize s, keel::usize e) {
                        for (keel::usize i = s; i < e; ++i) dst[i] = keel::c64(keel::as<keel::f64>(src[i]), 0.0);
                    }, numkit::detail::kElementwiseMaxWorkers);
            } else {
                for (keel::usize i = 0; i < n; ++i) dst[i] = keel::c64(v.elemAsDouble(i), 0.0);
            }
            return dst;
        };
        const keel::c64 *ap = getCxPtr(a, scratchA);
        const keel::c64 *bp = getCxPtr(b, scratchB);
        auto r = Value::complexMatrixUninit(M, N, p);
        if (outSingle) r.setSingleComplex(true);
        ops::gemm<keel::c64>(toBlasTransCx(transA), toBlasTransCx(transB),
                             M, N, K,
                             keel::c64(1.0, 0.0), ap, aR,
                             bp, bR,
                             keel::c64(0.0, 0.0), r.complexDataMut(), M);
        if (keel::vmath::all_imag_zero(r.complexData(), M * N))
            return narrowComplex(keel::move(r), p);
        return r;
    }

    if ((a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE) &&
        (a.type() == ValueType::SINGLE || a.type() == ValueType::DOUBLE) &&
        (b.type() == ValueType::SINGLE || b.type() == ValueType::DOUBLE)) {
        if (M == 0u || N == 0u || K == 0u)
            return Value::matrix(M, N, ValueType::SINGLE, p);
        auto r = Value::matrixUninit(M, N, ValueType::SINGLE, p);
        keel::f32 *rd = r.singleDataMut();
        if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
            ops::gemm<keel::f32>(toBlasTransReal(transA), toBlasTransReal(transB),
                                 M, N, K,
                                 1.0f, a.singleData(), aR,
                                 b.singleData(), bR,
                                 0.0f, rd, M);
            return r;
        }
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Array<keel::f32> afScratch(scratch.allocator()), bfScratch(scratch.allocator());
        const keel::f32 *afPtr = nullptr;
        if (a.type() == ValueType::SINGLE) {
            afPtr = a.singleData();
        } else {
            const keel::usize na = aR * aC;
            afScratch.resize(na);
            const keel::f64 *ad = a.doubleData();
            for (keel::usize i = 0; i < na; ++i) afScratch[i] = keel::as<keel::f32>(ad[i]);
            afPtr = afScratch.data();
        }
        const keel::f32 *bfPtr = nullptr;
        if (b.type() == ValueType::SINGLE) {
            bfPtr = b.singleData();
        } else {
            const keel::usize nb = bR * bC;
            bfScratch.resize(nb);
            const keel::f64 *bd = b.doubleData();
            for (keel::usize i = 0; i < nb; ++i) bfScratch[i] = keel::as<keel::f32>(bd[i]);
            bfPtr = bfScratch.data();
        }
        ops::gemm<keel::f32>(toBlasTransReal(transA), toBlasTransReal(transB),
                             M, N, K,
                             1.0f, afPtr, aR,
                             bfPtr, bR,
                             0.0f, rd, M);
        return r;
    }

    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        if (M == 0u || N == 0u || K == 0u)
            return Value::matrix(M, N, ValueType::DOUBLE, p);
        auto r = Value::matrixUninit(M, N, ValueType::DOUBLE, p);
        ops::gemm<keel::f64>(toBlasTransReal(transA), toBlasTransReal(transB),
                             M, N, K,
                             1.0, a.doubleData(), aR,
                             b.doubleData(), bR,
                             0.0, r.doubleDataMut(), M);
        return r;
    }
    throw Error("Unsupported types for *", 0, 0, "mtimes", "", "numkit:mtimes:unsupportedTypes");
}

Value mtimesAccumulate(Value &acc, bool isAdd,
                       const Value &a, keel::u8 transA, const Value &b, keel::u8 transB,
                       keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    // Fast in-place GEMM `acc = acc +/- op(A) * op(B)` when `acc` is a uniquely-owned
    // 2D matrix of matching shape and type (DOUBLE, SINGLE, or COMPLEX) and aliases neither a nor b.
    if (!a.isScalar() && !b.isScalar() && !acc.isScalar()
        && a.dims().ndim() == 2 && b.dims().ndim() == 2 && acc.dims().ndim() == 2
        && acc.hasHeap() && acc.heapRefCount() == 1) {
        const keel::usize aR = a.dims().rows(), aC = a.dims().cols();
        const keel::usize bR = b.dims().rows(), bC = b.dims().cols();
        const keel::usize M  = (transA == 0u) ? aR : aC;
        const keel::usize Ka = (transA == 0u) ? aC : aR;
        const keel::usize Kb = (transB == 0u) ? bR : bC;
        const keel::usize N  = (transB == 0u) ? bC : bR;
        if (Ka == Kb && M > 0u && N > 0u && Ka > 0u
            && acc.dims().rows() == M && acc.dims().cols() == N
            && (!a.hasHeap() || acc.rawData() != a.rawData())
            && (!b.hasHeap() || acc.rawData() != b.rawData())) {
            const keel::usize K = Ka;
            if (acc.type() == ValueType::DOUBLE
                && a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
                ops::gemm<keel::f64>(toBlasTransReal(transA), toBlasTransReal(transB),
                                     M, N, K,
                                     isAdd ? 1.0 : -1.0, a.doubleData(), aR,
                                     b.doubleData(), bR,
                                     1.0, acc.doubleDataMut(), M);
                return keel::move(acc);
            }
            if (acc.type() == ValueType::SINGLE
                && a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
                ops::gemm<keel::f32>(toBlasTransReal(transA), toBlasTransReal(transB),
                                     M, N, K,
                                     isAdd ? 1.0f : -1.0f, a.singleData(), aR,
                                     b.singleData(), bR,
                                     1.0f, acc.singleDataMut(), M);
                return keel::move(acc);
            }
            if (acc.isComplex() && a.isComplex() && b.isComplex()) {
                ops::gemm<keel::c64>(toBlasTransCx(transA), toBlasTransCx(transB),
                                     M, N, K,
                                     keel::c64(isAdd ? 1.0 : -1.0, 0.0), a.complexData(), aR,
                                     b.complexData(), bR,
                                     keel::c64(1.0, 0.0), acc.complexDataMut(), M);
                if (keel::vmath::all_imag_zero(acc.complexData(), M * N))
                    return narrowComplex(keel::move(acc), p);
                return keel::move(acc);
            }
        }
    }
    Value prod = mtimesTransposed(a, transA, b, transB, p);
    return isAdd ? plus(acc, prod, p) : minus(acc, prod, p);
}

Value mtimes(const Value &a, const Value &b, keel::Allocator *mr)
{
    return mtimesTransposed(a, 0u, b, 0u, mr);
}

Value rdivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return rdivide(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return rdivide(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    if (a.isComplex() || b.isComplex())
        return binaryComplexFast(a, b, ops::detail::ComplexBinOp::Rdivide,
                                 [](keel::c64 x, keel::c64 y) { return x / y; }, p);
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        return binaryDoubleFast(a, b, ops::detail::DoubleBinOp::Rdivide,
                                [](keel::f64 x, keel::f64 y) { return x / y; }, p);
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return saturateDiv(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for ./", 0, 0, "rdivide", "",
                 "numkit:rdivide:unsupportedTypes");
}

Value ldivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    return rdivide(b, a, mr);
}

Value mrdivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    // Non-numeric operands (string/cell/struct scalars included) are
    // rejected before any fast path — the reference's mustBeNumeric-
    // CharOrLogical class (probed R2025b).
    checkSolveOperandClass(a, "mrdivide");
    checkSolveOperandClass(b, "mrdivide");
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mrdivide(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mrdivide(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    // Integer operands divide elementwise only with scalar expansion;
    // matrix/matrix integer division is matrix solve, which the reference
    // rejects as a separate integer-linear-algebra class — fall through
    // to matrixSolve's gate instead of silently dividing elementwise.
    if (a.isScalar() || b.isScalar()) {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return saturateDiv(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    if (b.isScalar()) {
        if (a.isComplex() || b.isComplex())
            return binaryComplexFast(a, b, ops::detail::ComplexBinOp::Rdivide,
                                     [](keel::c64 x, keel::c64 y) { return x / y; }, p);
        if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE)
            return binaryDoubleFast(a, b, ops::detail::DoubleBinOp::Rdivide,
                                    [](keel::f64 x, keel::f64 y) { return x / y; }, p);
        return elementwiseDouble(a, b, [](keel::f64 x, keel::f64 y) { return x / y; }, p);
    }
    if (a.isScalar() && !b.isScalar()) {
        if (b.dims().ndim() > 2)
            return rdivide(a, b, p);
        if (b.dims().cols() != 1) {
            throw Error("mrdivide: matrix dimensions must agree",
                        0, 0, "mrdivide", "", "numkit:mrdivide:dim");
        }
    }
    Value Bt = ctranspose(b, p);
    Value At = ctranspose(a, p);
    // Solve X = (B'\A')' directly with mrdivide's own voice (operands
    // are non-scalar matrices here, so this is exactly mldivide's tail).
    Value Y  = matrixSolve(Bt, At, "mrdivide", p);
    return ctranspose(Y, p);
}

Value mldivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    // Non-numeric operands (string/cell/struct scalars included) are
    // rejected before any fast path — the reference's mustBeNumeric-
    // CharOrLogical class (probed R2025b).
    checkSolveOperandClass(a, "mldivide");
    checkSolveOperandClass(b, "mldivide");
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mldivide(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mldivide(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    if (a.isScalar() && b.isScalar()) {
        if (a.isComplex() || b.isComplex()) {
            keel::c64 ca = a.isComplex() ? a.complexData()[0] : keel::c64(a.doubleData()[0], 0.0);
            keel::c64 cb = b.isComplex() ? b.complexData()[0] : keel::c64(b.doubleData()[0], 0.0);
            keel::c64 res = cb / ca;
            return narrowIfReal(Value::complexScalar(res.real(), res.imag(), p), p);
        }
        return Value::scalar(b.toScalar() / a.toScalar(), p);
    }
    if (a.isScalar() && !b.isScalar()) {
        if (a.isComplex() || b.isComplex())
            return binaryComplexFast(b, a, ops::detail::ComplexBinOp::Rdivide,
                                     [](keel::c64 x, keel::c64 y) { return x / y; }, p);
        return elementwiseDouble(b, a, [](keel::f64 x, keel::f64 y) { return x / y; }, p);
    }
    return matrixSolve(a, b, "mldivide", p);
}


} // namespace numkit::builtin
