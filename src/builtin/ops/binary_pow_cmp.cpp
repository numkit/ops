#include "binary_ops_shared.hpp"

namespace numkit::builtin {

static bool powNeedsComplex(const Value &a, const Value &b)
{
    if (a.type() != ValueType::DOUBLE || b.type() != ValueType::DOUBLE)
        return false;
    auto negBase = [](keel::f64 x) { return x < 0.0; };
    auto fracExp = [](keel::f64 y) { return y != keel::floor(y); };
    if (a.isScalar() && b.isScalar())
        return negBase(a.toScalar()) && fracExp(b.toScalar());
    if (b.isScalar()) {
        if (!fracExp(b.toScalar())) return false;
        const keel::f64 *da = a.doubleData();
        for (keel::usize i = 0; i < a.numel(); ++i)
            if (negBase(da[i])) return true;
        return false;
    }
    if (a.isScalar()) {
        if (!negBase(a.toScalar())) return false;
        const keel::f64 *db = b.doubleData();
        for (keel::usize i = 0; i < b.numel(); ++i)
            if (fracExp(db[i])) return true;
        return false;
    }
    if (a.dims() == b.dims()) {
        const keel::f64 *da = a.doubleData(), *db = b.doubleData();
        for (keel::usize i = 0; i < a.numel(); ++i)
            if (negBase(da[i]) && fracExp(db[i])) return true;
    }
    return false;
}

Value power(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return power(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return power(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    if (a.isScalar() && b.isScalar()) {
        if (a.isComplex() || b.isComplex()) {
            auto [ca, cb] = promoteToComplex(a, b, p);
            return Value::complexScalar(keel::pow(ca.toComplex(), cb.toComplex()), p);
        }
        const keel::f64 base = a.toScalar(), e = b.toScalar();
        if (base < 0.0 && e != keel::floor(e))
            return Value::complexScalar(keel::pow(keel::c64(base, 0.0), e), p);
        return Value::scalar(keel::pow(base, e), p);
    }
    if (b.isScalar() && !a.isScalar()
        && a.dims().rows() == a.dims().cols()
        && a.dims().ndim() == 2) {
        const keel::usize R = a.dims().rows();
        const bool bCplx = b.isComplex();
        const keel::f64 bs = bCplx ? b.toComplex().real() : b.toScalar();
        const bool bRealInt = (!bCplx || b.toComplex().imag() == 0.0)
                              && keel::is_finite(bs) && keel::floor(bs) == bs
                              && keel::abs(bs) <= 1e9;
        if (bRealInt) {
            const keel::i64 n = keel::as<keel::i64>(bs);
            auto makeEye = [&]() {
                if (a.type() == ValueType::SINGLE && !a.isComplex()) {
                    auto I = Value::matrix(R, R, ValueType::SINGLE, p);
                    keel::f32 *id = static_cast<keel::f32 *>(I.rawDataMut());
                    keel::fill(id, id + R * R, 0.0f);
                    for (keel::usize i = 0; i < R; ++i) id[i * R + i] = 1.0f;
                    return I;
                }
                auto I = Value::matrix(R, R, ValueType::DOUBLE, p);
                keel::f64 *id = I.doubleDataMut();
                keel::mem_zero(id, sizeof(keel::f64) * R * R);
                for (keel::usize i = 0; i < R; ++i) id[i * R + i] = 1.0;
                return I;
            };
            if (n == 0) return makeEye();
            keel::u64 expAbs = keel::as<keel::u64>(n > 0 ? n : -n);
            Value base = a;
            Value acc;
            bool haveAcc = false;
            while (expAbs > 0) {
                if ((expAbs & 1u) != 0u) {
                    acc = haveAcc ? mtimes(acc, base, p) : base;
                    haveAcc = true;
                }
                expAbs >>= 1u;
                if (expAbs > 0)
                    base = mtimes(base, base, p);
            }
            if (n < 0) return mldivide(acc, makeEye(), p);
            return acc;
        }
        // Fractional or complex scalar exponent on square matrix A (R x R)
        const keel::c64 expC = bCplx ? b.toComplex() : keel::c64(bs, 0.0);
        const bool aCplx = a.isComplex();
        // Fast path for diagonal matrices (e.g. D^(-0.5))
        bool isDiag = true;
        for (keel::usize j = 0; j < R && isDiag; ++j) {
            for (keel::usize i = 0; i < R; ++i) {
                if (i == j) continue;
                keel::c64 v = aCplx ? a.complexElem(i + j * R) : keel::c64(a.elemAsDouble(i + j * R), 0.0);
                if (v.real() != 0.0 || v.imag() != 0.0) {
                    isDiag = false;
                    break;
                }
            }
        }
        if (isDiag) {
            Value outC = Value::matrix(R, R, ValueType::COMPLEX, p);
            keel::c64 *od = outC.complexDataMut();
            keel::fill(od, od + R * R, keel::c64(0.0, 0.0));
            bool anyImag = false;
            for (keel::usize i = 0; i < R; ++i) {
                keel::c64 d = aCplx ? a.complexElem(i + i * R) : keel::c64(a.elemAsDouble(i + i * R), 0.0);
                keel::c64 dp = (!aCplx && !bCplx && d.real() >= 0.0)
                                 ? keel::c64(keel::pow(d.real(), bs), 0.0)
                                 : keel::pow(d, expC);
                od[i + i * R] = dp;
                if (dp.imag() != 0.0) anyImag = true;
            }
            if (!anyImag && !aCplx && !bCplx) {
                Value outR = Value::matrix(R, R, ValueType::DOUBLE, p);
                keel::f64 *rd = outR.doubleDataMut();
                keel::mem_zero(rd, sizeof(keel::f64) * R * R);
                for (keel::usize i = 0; i < R; ++i) rd[i + i * R] = od[i + i * R].real();
                return outR;
            }
            return outC;
        }
        // General square matrix: Schur + eigenvector solve via keel::linalg => A^b = (V * D^b) / V
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Allocator *sa = scratch.allocator();
        keel::Array<keel::c64> Ac(R * R, sa);
        if (aCplx) {
            keel::copy_n(a.complexData(), R * R, Ac.data());
        } else {
            for (keel::usize k = 0; k < R * R; ++k) Ac[k] = keel::c64(a.elemAsDouble(k), 0.0);
        }
        bool isHermitian = true;
        for (keel::usize j = 0; j < R && isHermitian; ++j) {
            if (Ac[j + j * R].imag() != 0.0) { isHermitian = false; break; }
            for (keel::usize i = j + 1; i < R; ++i) {
                const keel::c64 u = Ac[i + j * R];
                const keel::c64 v = Ac[j + i * R];
                if (u.real() != v.real() || u.imag() != -v.imag()) { isHermitian = false; break; }
            }
        }
        keel::Array<keel::c64> Uc(R * R, sa);
        keel::Array<keel::c64> Tc(R * R, sa);
        if (!keel::linalg::schur_complex(
                keel::MatRef<keel::c64>(Ac.as_ref(), R, R),
                keel::MutMatRef<keel::c64>({Uc.data(), R * R}, R, R),
                keel::MutMatRef<keel::c64>({Tc.data(), R * R}, R, R),
                p).is_ok()) {
            throw Error("mpower: Schur iteration failed to converge", 0, 0, "power", "", "numkit:power:noConverge");
        }
        Value res;
        if (isHermitian) {
            keel::Array<keel::c64> Vd(R * R, sa);
            for (keel::usize j = 0; j < R; ++j) {
                const keel::f64 lam = Tc[j + j * R].real();
                const keel::c64 dp = (!aCplx && !bCplx && lam >= 0.0)
                                       ? keel::c64(keel::pow(lam, bs), 0.0)
                                       : keel::pow(keel::c64(lam, 0.0), expC);
                for (keel::usize i = 0; i < R; ++i) Vd[i + j * R] = Uc[i + j * R] * dp;
            }
            res = Value::matrix(R, R, ValueType::COMPLEX, p);
            keel::linalg::blas::gemm(
                keel::linalg::MatrixTranspose::NoTrans,
                keel::linalg::MatrixTranspose::ConjTrans,
                R, R, R, keel::c64(1.0, 0.0),
                Vd.data(), R, Uc.data(), R,
                keel::c64(0.0, 0.0), res.complexDataMut(), R);
        } else {
            Value V = Value::matrix(R, R, ValueType::COMPLEX, p);
            Value Vc = Value::matrix(R, R, ValueType::COMPLEX, p);
            keel::Array<keel::c64> evals(R, sa);
            (void)keel::linalg::schur_eigenvectors_complex(
                keel::MatRef<keel::c64>(Uc.as_ref(), R, R),
                keel::MatRef<keel::c64>(Tc.as_ref(), R, R),
                keel::MutArrayRef<keel::c64>(evals.data(), R),
                keel::MutMatRef<keel::c64>{},
                keel::MutMatRef<keel::c64>({V.complexDataMut(), R * R}, R, R),
                p);
            const keel::c64 *vd = V.complexData();
            keel::c64 *vcd = Vc.complexDataMut();
            for (keel::usize j = 0; j < R; ++j) {
                const keel::c64 dj = evals[j];
                const keel::c64 dp = (!bCplx && dj.imag() == 0.0 && dj.real() >= 0.0)
                                       ? keel::c64(keel::pow(dj.real(), bs), 0.0)
                                       : keel::pow(dj, expC);
                for (keel::usize i = 0; i < R; ++i) vcd[i + j * R] = vd[i + j * R] * dp;
            }
            res = mrdivide(Vc, V, p);
        }
        if (!aCplx && !bCplx && res.isComplex()) {
            const keel::c64 *rc = res.complexData();
            keel::f64 maxRe = 0.0, maxIm = 0.0;
            for (keel::usize k = 0; k < R * R; ++k) {
                maxRe = keel::max(maxRe, keel::abs(rc[k].real()));
                maxIm = keel::max(maxIm, keel::abs(rc[k].imag()));
            }
            if (maxIm <= 1e-12 * keel::max(1.0, maxRe)) {
                Value outR = Value::matrix(R, R, ValueType::DOUBLE, p);
                keel::f64 *rd = outR.doubleDataMut();
                for (keel::usize k = 0; k < R * R; ++k) rd[k] = rc[k].real();
                return outR;
            }
        }
        return res;
    }
    throw Error("Matrix power not implemented", 0, 0, "power", "",
                 "numkit:power:notImplemented");
}

Value elementPower(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return elementPower(coerceLogicalToDouble(a, p), coerceLogicalToDouble(b, p), p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return elementPower(coerceCharToDouble(a, p), coerceCharToDouble(b, p), p);
    if (a.isComplex() || b.isComplex()) {
        if (!(a.isScalar() && b.isScalar())) {
            const bool outSingle = a.isSingleComplex() || a.type() == ValueType::SINGLE ||
                                   b.isSingleComplex() || b.type() == ValueType::SINGLE;
            auto finishCx = [&](Value &&r) -> Value {
                if (outSingle && r.isComplex())
                    r.setSingleComplex(true);
                if (keel::vmath::all_imag_zero(r.complexData(), r.numel()))
                    return narrowComplex(keel::move(r), p);
                return keel::move(r);
            };
            if (a.isComplex() && b.isScalar()) {
                const keel::c64 sb = b.isComplex() ? b.toComplex()
                                                   : keel::c64{b.elemAsDouble(0), 0.0};
                if (sb.imag() == 0.0) {
                    const keel::f64 er = sb.real();
                    if (er == 2.0)  return times(a, a, p);
                    if (er == 3.0)  return times(times(a, a, p), a, p);
                    if (er == -1.0) return rdivide(Value::scalar(1.0, p), a, p);
                    if (er == 0.5) {
                        auto r = createLikeUninit(a, ValueType::COMPLEX, p);
                        keel::vmath::sqrt(a.complexData(), r.complexDataMut(), a.numel());
                        return finishCx(keel::move(r));
                    }
                }
                auto r = createLikeUninit(a, ValueType::COMPLEX, p);
                keel::vmath::pow_scalar(a.complexData(), sb, r.complexDataMut(), a.numel());
                return finishCx(keel::move(r));
            }
            if (a.isScalar() && b.isComplex()) {
                auto r = createLikeUninit(b, ValueType::COMPLEX, p);
                const keel::c64 sa = a.isComplex() ? a.toComplex()
                                                   : keel::c64{a.elemAsDouble(0), 0.0};
                keel::vmath::scalar_pow(sa, b.complexData(), r.complexDataMut(), b.numel());
                return finishCx(keel::move(r));
            }
            if (a.isComplex() && b.isComplex() && a.dims() == b.dims()) {
                auto r = createLikeUninit(a, ValueType::COMPLEX, p);
                keel::vmath::pow(a.complexData(), b.complexData(), r.complexDataMut(), a.numel());
                return finishCx(keel::move(r));
            }
        }
        return elementwiseComplex(
            a, b, [](const keel::c64 &x, const keel::c64 &y) { return keel::pow(x, y); }, p);
    }
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        if (b.isScalar()) {
            const keel::f64 e = b.toScalar();
            if (e == 1.0)  return a;
            if (e == 2.0)  return times(a, a, p);
            if (e == 3.0)  return times(times(a, a, p), a, p);
            if (e == 4.0)  { Value sq = times(a, a, p); return times(sq, sq, p); }
            if (e == -1.0) return rdivide(Value::scalar(1.0, p), a, p);
            if (e == -2.0) { Value sq = times(a, a, p); return rdivide(Value::scalar(1.0, p), sq, p); }
        }
        if (powNeedsComplex(a, b)) {
            Value ca = a, cb = b;
            ca.promoteToComplex(p);
            cb.promoteToComplex(p);
            return elementPower(ca, cb, p);
        }
        if (!(a.isScalar() && b.isScalar())) {
            if (b.isScalar()) {
                const keel::f64 e = b.toScalar();
                if (e == 0.5) {
                    auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                    keel::vmath::sqrt(a.doubleData(), r.doubleDataMut(), a.numel());
                    return r;
                }
                if (e == -0.5) {
                    auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                    keel::vmath::sqrt(a.doubleData(), r.doubleDataMut(), a.numel());
                    return rdivide(Value::scalar(1.0, p), r, p);
                }
                if (e == (1.0 / 3.0)) {
                    auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                    keel::vmath::cbrt(a.doubleData(), r.doubleDataMut(), a.numel());
                    return r;
                }
                auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                keel::vmath::pow_scalar(a.doubleData(), e, r.doubleDataMut(), a.numel());
                return r;
            }
            if (a.isScalar()) {
                auto r = createLikeUninit(b, ValueType::DOUBLE, p);
                keel::vmath::scalar_pow(a.toScalar(), b.doubleData(), r.doubleDataMut(), b.numel());
                return r;
            }
            if (a.dims() == b.dims()) {
                auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                keel::vmath::pow(a.doubleData(), b.doubleData(), r.doubleDataMut(), a.numel());
                return r;
            }
        }
        return elementwiseDouble(a, b, [](keel::f64 x, keel::f64 y) { return keel::pow(x, y); }, p);
    }
    if (a.type() == ValueType::SINGLE
        && (b.type() == ValueType::DOUBLE || b.type() == ValueType::SINGLE)
        && b.isScalar()) {
        const keel::f64 e = b.toScalar();
        if (e == 1.0)  return a;
        if (e == 2.0)  return times(a, a, p);
        if (e == 3.0)  return times(times(a, a, p), a, p);
        if (e == 4.0)  { Value sq = times(a, a, p); return times(sq, sq, p); }
        if (!a.isScalar()) {
            const keel::f32 ef = keel::as<keel::f32>(e);
            if (e == keel::floor(e)) {
                auto r = createLikeUninit(a, ValueType::SINGLE, p);
                keel::vmath::pow_scalar(a.singleData(), ef, r.singleDataMut(), a.numel());
                return r;
            }
            if (e == 0.5) {
                auto r = createLikeUninit(a, ValueType::SINGLE, p);
                if (keel::vmath::try_sqrt(a.singleData(), r.singleDataMut(), a.numel()))
                    return r;
            }
        }
    }
    if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE
        && !a.isScalar() && !b.isScalar() && a.dims() == b.dims()) {
        // Fast SIMD f32 pow when all bases >= 0
        const keel::f32 *af = a.singleData();
        bool allNonNeg = true;
        const keel::usize n = a.numel();
        for (keel::usize i = 0; i < n; ++i) {
            if (af[i] < 0.0f) { allNonNeg = false; break; }
        }
        if (allNonNeg) {
            auto r = createLikeUninit(a, ValueType::SINGLE, p);
            keel::vmath::pow(af, b.singleData(), r.singleDataMut(), n);
            return r;
        }
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) -> decltype(x) {
            keel::f64 r = keel::pow(keel::as<keel::f64>(x), keel::as<keel::f64>(y));
            if constexpr (keel::IsIntegral<decltype(x)>) {
                r = keel::round(r);
                if (r > keel::as<keel::f64>(keel::Limits<decltype(x)>::kMax))
                    return keel::Limits<decltype(x)>::kMax;
                if (r < keel::as<keel::f64>(keel::Limits<decltype(x)>::kMin))
                    return keel::Limits<decltype(x)>::kMin;
                return static_cast<decltype(x)>(r);
            } else {
                return static_cast<decltype(x)>(r);
            }
        }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for .^", 0, 0, "elementPower", "",
                 "numkit:elementPower:unsupportedTypes");
}

Value mpower(const Value &a, const Value &b, keel::Allocator *mr)
{
    return power(a, b, mr);
}

// ── Comparisons ──────────────────────────────────────────────────────────

Value eq(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::EQ, a, b, mr); }
Value ne(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::NE, a, b, mr); }
Value lt(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::LT, a, b, mr); }
Value gt(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::GT, a, b, mr); }
Value le(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::LE, a, b, mr); }
Value ge(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::GE, a, b, mr); }

// ── Logical ──────────────────────────────────────────────────────────────

Value logical_and(const Value &a, const Value &b, keel::Allocator *mr)
{
    return logicalBinary("&", [](bool x, bool y) { return x && y; }, mr, a, b);
}

Value logical_or(const Value &a, const Value &b, keel::Allocator *mr)
{
    return logicalBinary("|", [](bool x, bool y) { return x || y; }, mr, a, b);
}

Value logical_xor(const Value &a, const Value &b, keel::Allocator *mr)
{
    return logicalBinary("xor", [](bool x, bool y) { return (x || y) && !(x && y); }, mr, a, b);
}

} // namespace numkit::builtin
