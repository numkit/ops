// toolboxes/linalg/src/eig.cpp
//
// Eigenvalue / Hessenberg / Schur / Sylvester / polyeig / ordeig —
// Value adapters over keel::linalg kernels.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <numkit/linalg/eig.hpp>
#include "linalg_detail.hpp"

#include <numkit/linalg/decompositions.hpp>
#include <numkit/linalg/properties.hpp>
#include <numkit/linalg/qz.hpp>
#include <numkit/builtin/polyfun.hpp>

// Compute-only TU: Value substrate + Error, no engine. The eig / hess /
// schur / sylvester / polyeig / ordeig builtins (CallContext wrappers)
// live in eig_reg.cpp.
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <keel/tuple.h>

namespace numkit::linalg {

// ────────────────────────────────────────────────────────────────────────
// Characteristic polynomial + general eig
// ────────────────────────────────────────────────────────────────────────

Value poly_of_matrix(const Value &A, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "poly");
    if (A.dims().ndim() != 2)
        throw Error("poly: input must be a 2D matrix",
                    0, 0, "poly", "", "numkit:poly:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    if (m != n)
        throw Error("poly: matrix must be square (use poly(roots) for vector input)",
                    0, 0, "poly", "", "numkit:poly:notSquare");
    const bool wantSingle = (A.type() == ValueType::SINGLE);
    if (n == 0) {
        auto out = Value::matrix(1, 1, ValueType::DOUBLE, mr);
        out.doubleDataMut()[0] = 1.0;
        return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    Value evals = eig_general_values(A, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> coeff(n + 1, keel::c64(0.0, 0.0), scratch.allocator());
    coeff[0] = keel::c64(1.0, 0.0);
    for (keel::usize k = 0; k < n; ++k) {
        const keel::c64 lam = evals.isComplex()
                                ? evals.complexData()[k]
                                : keel::c64(evals.elemAsDouble(k), 0.0);
        for (keel::usize j = k + 1; j >= 1; --j) {
            coeff[j] -= lam * coeff[j - 1];
        }
    }

    if (!A.isComplex()) {
        auto out = Value::matrix(1, n + 1, ValueType::DOUBLE, mr);
        keel::f64 *c = out.doubleDataMut();
        for (keel::usize j = 0; j <= n; ++j)
            c[j] = coeff[j].real();
        return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    auto out = Value::complexMatrix(1, n + 1, mr);
    keel::c64 *c = out.complexDataMut();
    for (keel::usize j = 0; j <= n; ++j)
        c[j] = coeff[j];
    if (wantSingle) out.setSingleComplex(true);
    return detail::narrow_if_real(out, mr);
}

static bool isHermitianComplexApprox(const Value &A, keel::f64 tol = 1e-10)
{
    if (A.dims().ndim() != 2 || !A.isComplex()) return false;
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    if (m != n) return false;
    const keel::c64 *ad = A.complexData();
    keel::f64 aMax = 1.0;
    for (keel::usize idx = 0; idx < n * n; ++idx) {
        const keel::f64 v = keel::abs(ad[idx]);
        if (v > aMax) aMax = v;
    }
    const keel::f64 thresh = tol * aMax;
    for (keel::usize i = 0; i < n; ++i) {
        if (keel::abs(ad[i + i * n].imag()) > thresh) return false;
        for (keel::usize j = i + 1; j < n; ++j) {
            if (keel::abs(ad[i + j * n] - keel::conj(ad[j + i * n])) > thresh)
                return false;
        }
    }
    return true;
}

namespace {

// Clean tiny complex phases on real eigenvectors/eigenvalues for real input matrices.
bool cleanRealSpectrum(keel::c64 *Vd, keel::c64 *Dd, keel::usize n, keel::f64 imagTol, bool allowNonFinite)
{
    bool realSpectrum = true;
    for (keel::usize k = 0; k < n; ++k) {
        const keel::c64 dkk = Dd[k + k * n];
        const bool isRealEig =
            (allowNonFinite && !keel::is_finite(dkk.real())) ||
            (keel::abs(dkk.imag()) <= imagTol * (allowNonFinite ? keel::max(1.0, keel::abs(dkk.real())) : 1.0));
        if (isRealEig) {
            Dd[k + k * n] = keel::c64(dkk.real(), 0.0);
            keel::usize iMax = 0;
            keel::f64 maxAbs = 0.0;
            for (keel::usize i = 0; i < n; ++i) {
                const keel::f64 a = keel::abs(Vd[i + k * n]);
                if (a > maxAbs) { maxAbs = a; iMax = i; }
            }
            if (maxAbs > 0.0) {
                const keel::c64 phase = keel::conj(Vd[iMax + k * n]) / maxAbs;
                keel::f64 colImax = 0.0;
                for (keel::usize i = 0; i < n; ++i) {
                    const keel::c64 rotated = Vd[i + k * n] * phase;
                    Vd[i + k * n] = rotated;
                    colImax = keel::max(colImax, keel::abs(rotated.imag()));
                }
                if (colImax <= 1e3 * imagTol) {
                    keel::f64 rNormSq = 0.0;
                    for (keel::usize i = 0; i < n; ++i) {
                        const keel::f64 re = Vd[i + k * n].real();
                        Vd[i + k * n] = keel::c64(re, 0.0);
                        rNormSq += re * re;
                    }
                    const keel::f64 rNorm = keel::sqrt(rNormSq);
                    if (rNorm > 0.0) {
                        for (keel::usize i = 0; i < n; ++i)
                            Vd[i + k * n] = keel::c64(Vd[i + k * n].real() / rNorm, 0.0);
                    }
                }
            }
        } else {
            realSpectrum = false;
        }
    }
    keel::f64 vImax = 0.0;
    for (keel::usize i = 0; i < n * n; ++i)
        vImax = keel::max(vImax, keel::abs(Vd[i].imag()));
    return realSpectrum && vImax <= 1e3 * imagTol;
}

} // anonymous namespace

Value eig_general_values(const Value &A, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "eig");
    if (A.dims().ndim() != 2)
        throw Error("eig: input must be a 2D matrix",
                    0, 0, "eig", "", "numkit:eig:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)))
        throw Error("eig: matrix must be square",
                    0, 0, "eig", "", "numkit:eig:notSquare");
    if (n == 0) return Value::matrix(0, 1, A.type(), mr);

    const bool wantSingle = (A.type() == ValueType::SINGLE);
    Value Aw = detail::widenSingleToDouble(A, mr);

    auto [U, T] = schur_general(Aw, mr);

    if (isHermitianComplexApprox(Aw)) {
        auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        if (T.isComplex()) {
            const keel::c64 *td = T.complexData();
            for (keel::usize i = 0; i < n; ++i) od[i] = td[i + i * n].real();
        } else {
            const keel::f64 *td = T.doubleData();
            for (keel::usize i = 0; i < n; ++i) od[i] = td[i + i * n];
        }
        keel::sort(od, od + n);
        return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    auto out = Value::complexMatrix(n, 1, mr);
    keel::c64 *o = out.complexDataMut();

    if (T.isComplex()) {
        const keel::c64 *td = T.complexData();
        for (keel::usize i = 0; i < n; ++i) o[i] = td[i + i * n];
    } else {
        const keel::f64 *td = T.doubleData();
        keel::usize i = 0;
        while (i < n) {
            if (i + 1 < n && td[(i + 1) + i * n] != 0.0) {
                keel::f64 a = td[i + i * n];
                keel::f64 b = td[i + (i + 1) * n];
                keel::f64 c = td[(i + 1) + i * n];
                keel::f64 d = td[(i + 1) + (i + 1) * n];
                keel::f64 tr = a + d;
                keel::f64 det = a * d - b * c;
                keel::f64 disc = tr * tr - 4.0 * det;
                keel::f64 re = 0.5 * tr;
                keel::f64 im = 0.5 * keel::sqrt(keel::max(0.0, -disc));
                o[i] = keel::c64(re, im);
                o[i + 1] = keel::c64(re, -im);
                i += 2;
            } else {
                o[i] = keel::c64(td[i + i * n], 0.0);
                i += 1;
            }
        }
    }
    return detail::narrowDoubleToSingleIf(detail::narrow_if_real(out, mr), wantSingle, mr);
}

keel::Tuple<Value, Value>
eig_general_VD(const Value &A, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "eig");
    if (A.dims().ndim() != 2)
        throw Error("eig: input must be a 2D matrix",
                    0, 0, "eig", "", "numkit:eig:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)))
        throw Error("eig: matrix must be square",
                    0, 0, "eig", "", "numkit:eig:notSquare");
    if (n == 0) {
        return keel::make_tuple(
            Value::matrix(0, 0, A.type(), mr),
            Value::matrix(0, 0, A.type(), mr));
    }

    const bool wantSingle = (A.type() == ValueType::SINGLE);
    Value Aw = detail::widenSingleToDouble(A, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> Ac(n * n, scratch.allocator());
    if (Aw.isComplex()) {
        keel::copy(Aw.complexData(), Aw.complexData() + n * n, Ac.begin());
    } else {
        const keel::f64 *ad = Aw.doubleData();
        for (keel::usize i = 0; i < n * n; ++i) Ac[i] = keel::c64(ad[i], 0.0);
    }

    keel::Array<keel::c64> Uc(n * n, scratch.allocator());
    keel::Array<keel::c64> Tc(n * n, scratch.allocator());
    if (!keel::linalg::schur_complex(
            keel::MatRef<keel::c64>(Ac.as_ref(), n, n),
            keel::MutMatRef<keel::c64>({Uc.data(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({Tc.data(), n * n}, n, n),
            mr).is_ok()) {
        throw Error("eig: QR iteration failed to converge",
                    0, 0, "eig", "", "numkit:eig:qrNoConverge");
    }

    if (isHermitianComplexApprox(Aw)) {
        keel::Array<keel::usize> order(n, scratch.allocator());
        for (keel::usize i = 0; i < n; ++i) order[i] = i;
        keel::sort(order.begin(), order.end(), [&](keel::usize a, keel::usize b) {
            return Tc[a + a * n].real() < Tc[b + b * n].real();
        });
        auto Vout = Value::complexMatrix(n, n, mr);
        auto Dout = Value::matrix(n, n, ValueType::DOUBLE, mr);
        keel::c64 *Vd = Vout.complexDataMut();
        keel::f64 *Dd = Dout.doubleDataMut();
        keel::fill(Dd, Dd + n * n, 0.0);
        for (keel::usize k = 0; k < n; ++k) {
            const keel::usize src = order[k];
            Dd[k + k * n] = Tc[src + src * n].real();
            for (keel::usize i = 0; i < n; ++i)
                Vd[i + k * n] = Uc[i + src * n];
        }
        return keel::make_tuple(
            detail::narrowDoubleToSingleIf(detail::narrow_if_real(Vout, mr), wantSingle, mr),
            detail::narrowDoubleToSingleIf(Dout, wantSingle, mr));
    }

    auto Vout = Value::complexMatrix(n, n, mr);
    auto Dout = Value::complexMatrix(n, n, mr);
    keel::c64 *Vd = Vout.complexDataMut();
    keel::c64 *Dd = Dout.complexDataMut();
    keel::fill(Dd, Dd + n * n, keel::c64(0.0, 0.0));

    keel::Array<keel::c64> evals(n, scratch.allocator());
    (void)keel::linalg::schur_eigenvectors_complex(
        keel::MatRef<keel::c64>(Uc.as_ref(), n, n),
        keel::MatRef<keel::c64>(Tc.as_ref(), n, n),
        keel::MutArrayRef<keel::c64>(evals.data(), n),
        keel::MutMatRef<keel::c64>{},
        keel::MutMatRef<keel::c64>({Vd, n * n}, n, n),
        mr);
    for (keel::usize k = 0; k < n; ++k) Dd[k + k * n] = evals[k];

    if (!Aw.isComplex()) {
        keel::f64 aMax = 0.0;
        for (keel::usize i = 0; i < n * n; ++i)
            aMax = keel::max(aMax, keel::abs(Ac[i].real()));
        const keel::f64 tol = 64.0 * keel::as<keel::f64>(n) *
                           keel::Limits<keel::f64>::kEpsilon * (1.0 + aMax);
        if (cleanRealSpectrum(Vd, Dd, n, tol, false)) {
            auto Vr = Value::matrix(n, n, ValueType::DOUBLE, mr);
            auto Dr = Value::matrix(n, n, ValueType::DOUBLE, mr);
            for (keel::usize i = 0; i < n * n; ++i) {
                Vr.doubleDataMut()[i] = Vd[i].real();
                Dr.doubleDataMut()[i] = Dd[i].real();
            }
            return keel::make_tuple(
                detail::narrowDoubleToSingleIf(Vr, wantSingle, mr),
                detail::narrowDoubleToSingleIf(Dr, wantSingle, mr));
        }
    }

    return keel::make_tuple(
        detail::narrowDoubleToSingleIf(detail::narrow_if_real(Vout, mr), wantSingle, mr),
        detail::narrowDoubleToSingleIf(detail::narrow_if_real(Dout, mr), wantSingle, mr));
}

// ────────────────────────────────────────────────────────────────────────
// Symmetric eig (via keel::linalg::eig_sym)
// ────────────────────────────────────────────────────────────────────────

bool isSymmetricApprox(const Value &A, keel::f64 tol)
{
    if (A.dims().ndim() != 2) return false;
    if (A.isComplex()) return false;
    if (!A.isNumeric() && !A.isLogical() && !A.isChar()) return false;
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    if (m != n) return false;
    keel::f64 aMax = 1.0;
    for (keel::usize idx = 0; idx < n * n; ++idx) {
        const keel::f64 v = keel::abs(A.elemAsDouble(idx));
        if (v > aMax) aMax = v;
    }
    const keel::f64 thresh = tol * aMax;
    for (keel::usize i = 0; i < n; ++i)
        for (keel::usize j = i + 1; j < n; ++j) {
            const keel::f64 aij = A.elemAsDouble(i + j * m);
            const keel::f64 aji = A.elemAsDouble(j + i * m);
            const keel::f64 d = keel::abs(aij - aji);
            if (d > thresh) return false;
        }
    return true;
}

keel::Tuple<Value, Value>
eig_symmetric(const Value &A, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "eig");
    if (A.dims().ndim() != 2)
        throw Error("eig: input must be a 2D matrix",
                    0, 0, "eig", "", "numkit:eig:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    if (m != n)
        throw Error("eig: matrix must be square",
                    0, 0, "eig", "", "numkit:eig:notSquare");
    if (!isSymmetricApprox(A, 1e-10))
        throw Error("eig: only symmetric matrices supported in this revision "
                    "(general eig via Hessenberg + Francis QR is deferred to Phase 2b)",
                    0, 0, "eig", "", "numkit:eig:notSymmetric");
    if (n == 0) {
        return keel::make_tuple(
            Value::matrix(0, 0, A.type(), mr),
            Value::matrix(0, 0, A.type(), mr));
    }

    const bool wantSingle = (A.type() == ValueType::SINGLE);
    Value Aw = detail::widenSingleToDouble(A, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> evals(n, scratch.allocator());

    auto Vout = Value::matrix(n, n, ValueType::DOUBLE, mr);
    auto Dout = Value::matrix(n, n, ValueType::DOUBLE, mr);
    (void)keel::linalg::eig_sym(
        keel::MatRef<keel::f64>({Aw.doubleData(), n * n}, n, n),
        keel::MutMatRef<keel::f64>({Vout.doubleDataMut(), n * n}, n, n),
        keel::MutArrayRef<keel::f64>(evals.data(), n),
        mr);

    keel::f64 *D = Dout.doubleDataMut();
    keel::fill(D, D + n * n, 0.0);
    for (keel::usize k = 0; k < n; ++k) D[k + k * n] = evals[k];

    return keel::make_tuple(
        detail::narrowDoubleToSingleIf(Vout, wantSingle, mr),
        detail::narrowDoubleToSingleIf(Dout, wantSingle, mr));
}

Value eig_values(const Value &A, keel::Allocator *mr)
{
    const bool wantSingle = (A.type() == ValueType::SINGLE);
    Value Aw = detail::widenSingleToDouble(A, mr);
    auto [V, D] = eig_symmetric(Aw, mr);
    const keel::usize n = keel::as<keel::usize>(D.dims().dim(0));
    auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    const keel::f64 *Ddata = D.doubleData();
    keel::f64 *o = out.doubleDataMut();
    for (keel::usize i = 0; i < n; ++i) o[i] = Ddata[i + i * n];
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

// ────────────────────────────────────────────────────────────────────────
// Generalized eig (symmetric Cholesky fast path + QZ general path)
// ────────────────────────────────────────────────────────────────────────

keel::Tuple<Value, Value>
eig_generalized_VD(const Value &A, const Value &B, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "eig");
    detail::requireDoubleInput(B, "eig", "B");
    if (A.dims().ndim() != 2 || B.dims().ndim() != 2)
        throw Error("eig: inputs must be 2D matrices", 0, 0, "eig", "", "numkit:eig:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)) ||
        n != keel::as<keel::usize>(B.dims().dim(0)) ||
        n != keel::as<keel::usize>(B.dims().dim(1)))
        throw Error("eig: A and B must be square matrices of the same size",
                    0, 0, "eig", "", "numkit:eig:notSquare");

    const bool wantSingle = (A.type() == ValueType::SINGLE || B.type() == ValueType::SINGLE);
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    if (n == 0) {
        return keel::make_tuple(Value::matrix(0, 0, rtype, mr), Value::matrix(0, 0, rtype, mr));
    }

    Value Aw = detail::widenSingleToDouble(A, mr);
    Value Bw = detail::widenSingleToDouble(B, mr);

    if (!Aw.isComplex() && !Bw.isComplex() &&
        isSymmetricApprox(Aw, 1e-8) && isSymmetricApprox(Bw, 1e-8)) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::f64> evals(n, scratch.allocator());
        auto V = Value::matrix(n, n, ValueType::DOUBLE, mr);
        if (keel::linalg::eig_sym_generalized(
                keel::MatRef<keel::f64>({Aw.doubleData(), n * n}, n, n),
                keel::MatRef<keel::f64>({Bw.doubleData(), n * n}, n, n),
                keel::MutMatRef<keel::f64>({V.doubleDataMut(), n * n}, n, n),
                keel::MutArrayRef<keel::f64>(evals.data(), n),
                mr).is_ok()) {
            auto D = Value::matrix(n, n, ValueType::DOUBLE, mr);
            keel::f64 *dd = D.doubleDataMut();
            keel::fill(dd, dd + n * n, 0.0);
            for (keel::usize k = 0; k < n; ++k) dd[k + k * n] = evals[k];
            return keel::make_tuple(
                detail::narrowDoubleToSingleIf(V, wantSingle, mr),
                detail::narrowDoubleToSingleIf(D, wantSingle, mr));
        }
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> Ac(n * n, scratch.allocator());
    keel::Array<keel::c64> Bc(n * n, scratch.allocator());
    if (Aw.isComplex()) {
        keel::copy(Aw.complexData(), Aw.complexData() + n * n, Ac.begin());
    } else {
        for (keel::usize i = 0; i < n * n; ++i) Ac[i] = keel::c64(Aw.doubleData()[i], 0.0);
    }
    if (Bw.isComplex()) {
        keel::copy(Bw.complexData(), Bw.complexData() + n * n, Bc.begin());
    } else {
        for (keel::usize i = 0; i < n * n; ++i) Bc[i] = keel::c64(Bw.doubleData()[i], 0.0);
    }

    keel::Array<keel::c64> AAc(n * n, scratch.allocator());
    keel::Array<keel::c64> BBc(n * n, scratch.allocator());
    keel::Array<keel::c64> Qc(n * n, scratch.allocator());
    keel::Array<keel::c64> Zc(n * n, scratch.allocator());
    if (!keel::linalg::qz_complex(
            keel::MatRef<keel::c64>(Ac.as_ref(), n, n),
            keel::MatRef<keel::c64>(Bc.as_ref(), n, n),
            keel::MutMatRef<keel::c64>({AAc.data(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({BBc.data(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({Qc.data(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({Zc.data(), n * n}, n, n),
            mr).is_ok()) {
        throw Error("qz: QZ iteration failed to converge", 0, 0, "qz", "", "numkit:qz:noConverge");
    }

    auto Vout = Value::complexMatrix(n, n, mr);
    auto Dout = Value::complexMatrix(n, n, mr);
    keel::c64 *Vd = Vout.complexDataMut();
    keel::c64 *Dd = Dout.complexDataMut();
    keel::fill(Dd, Dd + n * n, keel::c64(0.0, 0.0));

    keel::Array<keel::c64> evals(n, scratch.allocator());
    (void)keel::linalg::qz_complex_eigenvectors(
        keel::MatRef<keel::c64>(AAc.as_ref(), n, n),
        keel::MatRef<keel::c64>(BBc.as_ref(), n, n),
        keel::MatRef<keel::c64>(Zc.as_ref(), n, n),
        keel::MutMatRef<keel::c64>({Vd, n * n}, n, n),
        keel::MutArrayRef<keel::c64>(evals.data(), n),
        mr);
    for (keel::usize k = 0; k < n; ++k) Dd[k + k * n] = evals[k];

    if (!Aw.isComplex() && !Bw.isComplex()) {
        keel::f64 aMax = 0.0, bMax = 0.0;
        for (keel::usize i = 0; i < n * n; ++i) {
            aMax = keel::max(aMax, keel::abs(AAc[i]));
            bMax = keel::max(bMax, keel::abs(BBc[i]));
        }
        const keel::f64 abScale = keel::max(1.0, keel::max(aMax, bMax));
        const keel::f64 imagTol = 64.0 * keel::as<keel::f64>(n) *
                               keel::Limits<keel::f64>::kEpsilon * (1.0 + abScale);
        if (cleanRealSpectrum(Vd, Dd, n, imagTol, true)) {
            auto Vr = Value::matrix(n, n, ValueType::DOUBLE, mr);
            auto Dr = Value::matrix(n, n, ValueType::DOUBLE, mr);
            for (keel::usize i = 0; i < n * n; ++i) {
                Vr.doubleDataMut()[i] = Vd[i].real();
                Dr.doubleDataMut()[i] = Dd[i].real();
            }
            return keel::make_tuple(
                detail::narrowDoubleToSingleIf(Vr, wantSingle, mr),
                detail::narrowDoubleToSingleIf(Dr, wantSingle, mr));
        }
    }

    return keel::make_tuple(
        detail::narrowDoubleToSingleIf(detail::narrow_if_real(Vout, mr), wantSingle, mr),
        detail::narrowDoubleToSingleIf(detail::narrow_if_real(Dout, mr), wantSingle, mr));
}

Value eig_generalized_values(const Value &A, const Value &B, keel::Allocator *mr)
{
    auto [V, D] = eig_generalized_VD(A, B, mr);
    (void)V;
    const keel::usize n = keel::as<keel::usize>(D.dims().dim(0));
    if (D.isComplex()) {
        auto out = Value::complexMatrix(n, 1, mr);
        const keel::c64 *dd = D.complexData();
        keel::c64 *od = out.complexDataMut();
        for (keel::usize i = 0; i < n; ++i) od[i] = dd[i + i * n];
        return out;
    }
    const bool wantSingle = (D.type() == ValueType::SINGLE);
    auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < n; ++i)
        out.doubleDataMut()[i] = D.elemAsDouble(i + i * n);
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

bool try_eigs_generalized_smallestabs(const Value &A, const Value &B, keel::usize k,
                                      Value &Vout, Value &Dout,
                                      keel::Allocator *mr)
{
    if (A.isComplex() || B.isComplex() || A.dims().ndim() != 2 || B.dims().ndim() != 2)
        return false;
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n == 0 || k == 0 || k > n)
        return false;
    if (n != keel::as<keel::usize>(A.dims().dim(1)) ||
        n != keel::as<keel::usize>(B.dims().dim(0)) ||
        n != keel::as<keel::usize>(B.dims().dim(1)))
        return false;

    const bool wantSingle = (A.type() == ValueType::SINGLE || B.type() == ValueType::SINGLE);
    Value Aw = detail::widenSingleToDouble(A, mr);
    Value Bw = detail::widenSingleToDouble(B, mr);
    if (!isSymmetricApprox(Aw, 1e-8) || !isSymmetricApprox(Bw, 1e-8))
        return false;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> evals(k, scratch.allocator());
    auto V = Value::matrix(n, k, ValueType::DOUBLE, mr);
    if (!keel::linalg::eigs_sym_generalized_smallest_abs(
            keel::MatRef<keel::f64>({Aw.doubleData(), n * n}, n, n),
            keel::MatRef<keel::f64>({Bw.doubleData(), n * n}, n, n),
            k,
            keel::MutMatRef<keel::f64>({V.doubleDataMut(), n * k}, n, k),
            keel::MutArrayRef<keel::f64>(evals.data(), k),
            mr).is_ok()) {
        return false;
    }

    auto D = Value::matrix(k, k, ValueType::DOUBLE, mr);
    keel::f64 *dd = D.doubleDataMut();
    keel::fill(dd, dd + k * k, 0.0);
    for (keel::usize col = 0; col < k; ++col) dd[col + col * k] = evals[col];

    Vout = detail::narrowDoubleToSingleIf(V, wantSingle, mr);
    Dout = detail::narrowDoubleToSingleIf(D, wantSingle, mr);
    return true;
}


} // namespace numkit::linalg
