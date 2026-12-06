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
// Hessenberg reduction (via keel::linalg::hess_reduce)
// ────────────────────────────────────────────────────────────────────────

keel::Tuple<Value, Value>
hess(const Value &A, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "hess");
    if (A.dims().ndim() != 2)
        throw Error("hess: input must be a 2D matrix",
                    0, 0, "hess", "", "numkit:hess:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    if (m != n)
        throw Error("hess: matrix must be square",
                    0, 0, "hess", "", "numkit:hess:notSquare");
    if (A.isComplex()) {
        auto Hout = Value::complexMatrix(n, n, mr);
        auto Pout = Value::complexMatrix(n, n, mr);
        if (n == 0) return keel::make_tuple(keel::move(Pout), keel::move(Hout));
        keel::copy(A.complexData(), A.complexData() + n * n, Hout.complexDataMut());
        (void)keel::linalg::hess_reduce(
            keel::MutMatRef<keel::c64>({Hout.complexDataMut(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({Pout.complexDataMut(), n * n}, n, n),
            mr);
        return keel::make_tuple(detail::narrow_if_real(Pout, mr), detail::narrow_if_real(Hout, mr));
    }
    const bool wantSingle = (A.type() == ValueType::SINGLE);
    if (n == 0) {
        return keel::make_tuple(
            Value::matrix(0, 0, A.type(), mr),
            Value::matrix(0, 0, A.type(), mr));
    }
    Value Aw = detail::widenSingleToDouble(A, mr);
    auto Hout = Value::matrix(n, n, ValueType::DOUBLE, mr);
    auto Pout = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::copy(Aw.doubleData(), Aw.doubleData() + n * n, Hout.doubleDataMut());
    (void)keel::linalg::hess_reduce(
        keel::MutMatRef<keel::f64>({Hout.doubleDataMut(), n * n}, n, n),
        keel::MutMatRef<keel::f64>({Pout.doubleDataMut(), n * n}, n, n),
        mr);
    return keel::make_tuple(
        detail::narrowDoubleToSingleIf(Pout, wantSingle, mr),
        detail::narrowDoubleToSingleIf(Hout, wantSingle, mr));
}

Value hess_H_only(const Value &A, keel::Allocator *mr)
{
    auto [P, H] = hess(A, mr);
    return H;
}

// ────────────────────────────────────────────────────────────────────────
// Schur & Sylvester (symmetric A, B)
// ────────────────────────────────────────────────────────────────────────

keel::Tuple<Value, Value>
schur_sym(const Value &A, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "schur");
    if (A.dims().ndim() != 2)
        throw Error("schur: input must be a 2D matrix",
                    0, 0, "schur", "", "numkit:schur:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)))
        throw Error("schur: matrix must be square",
                    0, 0, "schur", "", "numkit:schur:notSquare");
    return eig_symmetric(A, mr);
}

keel::Tuple<Value, Value>
schur_general(const Value &A, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "schur");
    if (A.dims().ndim() != 2)
        throw Error("schur: input must be a 2D matrix",
                    0, 0, "schur", "", "numkit:schur:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)))
        throw Error("schur: matrix must be square",
                    0, 0, "schur", "", "numkit:schur:notSquare");
    if (A.isComplex()) {
        auto U = Value::complexMatrix(n, n, mr);
        auto T = Value::complexMatrix(n, n, mr);
        if (n == 0) return keel::make_tuple(keel::move(U), keel::move(T));
        if (!keel::linalg::schur_complex(
                keel::MatRef<keel::c64>({A.complexData(), n * n}, n, n),
                keel::MutMatRef<keel::c64>({U.complexDataMut(), n * n}, n, n),
                keel::MutMatRef<keel::c64>({T.complexDataMut(), n * n}, n, n),
                mr).is_ok()) {
            throw Error("eig: QR iteration failed to converge",
                        0, 0, "eig", "", "numkit:eig:qrNoConverge");
        }
        return keel::make_tuple(detail::narrow_if_real(U, mr), detail::narrow_if_real(T, mr));
    }

    const bool wantSingle = (A.type() == ValueType::SINGLE);
    if (n == 0) {
        return keel::make_tuple(
            Value::matrix(0, 0, A.type(), mr),
            Value::matrix(0, 0, A.type(), mr));
    }
    Value Aw = detail::widenSingleToDouble(A, mr);
    auto U = Value::matrix(n, n, ValueType::DOUBLE, mr);
    auto T = Value::matrix(n, n, ValueType::DOUBLE, mr);
    (void)keel::linalg::schur_real(
        keel::MatRef<keel::f64>({Aw.doubleData(), n * n}, n, n),
        keel::MutMatRef<keel::f64>({U.doubleDataMut(), n * n}, n, n),
        keel::MutMatRef<keel::f64>({T.doubleDataMut(), n * n}, n, n),
        mr);
    return keel::make_tuple(
        detail::narrowDoubleToSingleIf(U, wantSingle, mr),
        detail::narrowDoubleToSingleIf(T, wantSingle, mr));
}

Value sylvester_sym(const Value &A, const Value &B, const Value &C,
                    keel::Allocator *mr)
{
    if (A.dims().ndim() != 2 || B.dims().ndim() != 2 || C.dims().ndim() != 2)
        throw Error("sylvester: A, B, C must be 2D matrices",
                    0, 0, "sylvester", "", "numkit:sylvester:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize m = keel::as<keel::usize>(B.dims().dim(0));
    if (A.dims().dim(0) != A.dims().dim(1))
        throw Error("sylvester: A must be square",
                    0, 0, "sylvester", "", "numkit:sylvester:badA");
    if (B.dims().dim(0) != B.dims().dim(1))
        throw Error("sylvester: B must be square",
                    0, 0, "sylvester", "", "numkit:sylvester:badB");
    if (C.dims().dim(0) != n || C.dims().dim(1) != m)
        throw Error("sylvester: C must be n x m where A is n x n, B is m x m",
                    0, 0, "sylvester", "", "numkit:sylvester:badC");

    const bool wantSingle = (A.type() == ValueType::SINGLE ||
                             B.type() == ValueType::SINGLE ||
                             C.type() == ValueType::SINGLE);
    Value Aw = detail::widenSingleToDouble(A, mr);
    Value Bw = detail::widenSingleToDouble(B, mr);
    Value Cw = detail::widenSingleToDouble(C, mr);

    auto [Va, Da] = eig_symmetric(Aw, mr);
    auto [Vb, Db] = eig_symmetric(Bw, mr);

    const keel::f64 *Vad = Va.doubleData();
    const keel::f64 *Dad = Da.doubleData();
    const keel::f64 *Vbd = Vb.doubleData();
    const keel::f64 *Dbd = Db.doubleData();
    const keel::f64 *Cd  = Cw.doubleData();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> Y(n * m, 0.0, scratch.allocator());
    keel::Array<keel::f64> tmp(n * m, 0.0, scratch.allocator());
    // tmp = Va^T * C; Y = tmp * Vb
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans, keel::linalg::MatrixTranspose::NoTrans,
                             n, m, n, 1.0, Vad, n, Cd, n, 0.0, tmp.data(), n);
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                             n, m, m, 1.0, tmp.data(), n, Vbd, m, 0.0, Y.data(), n);

    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 dai = Dad[i + i * n];
        for (keel::usize j = 0; j < m; ++j) {
            const keel::f64 denom = dai + Dbd[j + j * m];
            if (keel::abs(denom) < 1e-300)
                throw Error("sylvester: A and -B share an eigenvalue (no unique solution)",
                            0, 0, "sylvester", "", "numkit:sylvester:singular");
            Y[i + j * n] /= denom;
        }
    }

    auto out = Value::matrix(n, m, ValueType::DOUBLE, mr);
    keel::f64 *X = out.doubleDataMut();
    // tmp = Va * Y; X = tmp * Vb^T
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                             n, m, n, 1.0, Vad, n, Y.data(), n, 0.0, tmp.data(), n);
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::Trans,
                             n, m, m, 1.0, tmp.data(), n, Vbd, m, 0.0, X, n);
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

// ────────────────────────────────────────────────────────────────────────
// polyeig — polynomial eigenvalue problem via companion linearisation
// ────────────────────────────────────────────────────────────────────────

namespace {

Value buildCompanion(keel::ArrayRef<Value> coeffs, keel::Allocator *mr)
{
    const keel::usize k = coeffs.size() - 1;
    const keel::usize n = keel::as<keel::usize>(coeffs[0].dims().dim(0));
    const keel::usize N = k * n;

    Value Ak_w = detail::widenSingleToDouble(coeffs[k], mr);
    Value Ak_inv = inv(Ak_w, mr);

    auto L = Value::matrix(N, N, ValueType::DOUBLE, mr);
    keel::f64 *Ld = L.doubleDataMut();
    keel::fill(Ld, Ld + N * N, 0.0);

    for (keel::usize i = 0; i + 1 < k; ++i) {
        for (keel::usize r = 0; r < n; ++r) {
            Ld[(i * n + r) + ((i + 1) * n + r) * N] = 1.0;
        }
    }

    const keel::f64 *Akid = Ak_inv.doubleData();
    for (keel::usize i = 0; i < k; ++i) {
        Value Ai_w = detail::widenSingleToDouble(coeffs[i], mr);
        const keel::f64 *Aid = Ai_w.doubleData();
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                                 n, n, n, -1.0, Akid, n, Aid, n, 0.0, Ld + (k - 1) * n + (i * n) * N, N);
    }
    return L;
}

bool anySingleCoeffs(keel::ArrayRef<Value> coeffs)
{
    for (const auto &c : coeffs)
        if (c.type() == ValueType::SINGLE) return true;
    return false;
}

void validatePolyeigCoeffs(keel::ArrayRef<Value> coeffs)
{
    if (coeffs.size() < 2)
        throw Error("polyeig: requires at least 2 coefficient matrices (A0, A1, ...)",
                    0, 0, "polyeig", "", "numkit:polyeig:nargin");
    const keel::usize n = keel::as<keel::usize>(coeffs[0].dims().dim(0));
    if (n != keel::as<keel::usize>(coeffs[0].dims().dim(1)))
        throw Error("polyeig: coefficient matrices must be square",
                    0, 0, "polyeig", "", "numkit:polyeig:notSquare");
    for (keel::usize i = 1; i < coeffs.size(); ++i) {
        if (coeffs[i].dims().ndim() != 2
            || keel::as<keel::usize>(coeffs[i].dims().dim(0)) != n
            || keel::as<keel::usize>(coeffs[i].dims().dim(1)) != n)
            throw Error("polyeig: all coefficient matrices must be n x n with matching n",
                        0, 0, "polyeig", "", "numkit:polyeig:shapeMismatch");
    }
}

} // anonymous namespace

Value polyeig_values(keel::ArrayRef<Value> coeffs, keel::Allocator *mr)
{
    validatePolyeigCoeffs(coeffs);
    Value L = buildCompanion(coeffs, mr);
    return detail::narrowDoubleToSingleIf(eig_general_values(L, mr), anySingleCoeffs(coeffs), mr);
}

keel::Tuple<Value, Value>
polyeig_VE(keel::ArrayRef<Value> coeffs, keel::Allocator *mr)
{
    validatePolyeigCoeffs(coeffs);
    const keel::usize k = coeffs.size() - 1;
    const keel::usize n = keel::as<keel::usize>(coeffs[0].dims().dim(0));
    const keel::usize N = k * n;

    Value L = buildCompanion(coeffs, mr);
    auto [V_big, D_big] = eig_general_VD(L, mr);

    auto V = Value::matrix(n, N, ValueType::DOUBLE, mr);
    auto e = Value::matrix(N, 1, ValueType::DOUBLE, mr);
    keel::f64 *Vd = V.doubleDataMut();
    keel::f64 *ed = e.doubleDataMut();
    const keel::f64 *Vbd = V_big.doubleData();
    const keel::f64 *Dbd = D_big.doubleData();

    for (keel::usize j = 0; j < N; ++j) {
        ed[j] = Dbd[j + j * N];
        for (keel::usize r = 0; r < n; ++r)
            Vd[r + j * n] = Vbd[r + j * N];
    }
    const bool wantSingle = anySingleCoeffs(coeffs);
    return keel::make_tuple(
        detail::narrowDoubleToSingleIf(V, wantSingle, mr),
        detail::narrowDoubleToSingleIf(e, wantSingle, mr));
}

// ────────────────────────────────────────────────────────────────────────
// ordeig — read eigenvalues off a (quasi-)triangular Schur factor
// ────────────────────────────────────────────────────────────────────────

Value ordeig(const Value &T, keel::Allocator *mr)
{
    detail::requireDoubleInput(T, "ordeig", "T");
    if (T.dims().ndim() != 2)
        throw Error("ordeig: T must be a 2D matrix",
                    0, 0, "ordeig", "", "numkit:ordeig:notMatrix");
    const keel::usize n = keel::as<keel::usize>(T.dims().dim(0));
    if (n != keel::as<keel::usize>(T.dims().dim(1)))
        throw Error("ordeig: T must be square",
                    0, 0, "ordeig", "", "numkit:ordeig:notSquare");
    if (n == 0)
        return Value::matrix(0, 1, T.type(), mr);

    if (T.isComplex()) {
        const keel::c64 *Tc = T.complexData();
        bool any_complex = false;
        for (keel::usize i = 0; i < n; ++i)
            if (Tc[i + i * n].imag() != 0.0) { any_complex = true; break; }
        if (any_complex) {
            auto out = Value::matrix(n, 1, ValueType::COMPLEX, mr);
            keel::c64 *od = out.complexDataMut();
            for (keel::usize i = 0; i < n; ++i) od[i] = Tc[i + i * n];
            return out;
        }
        auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        for (keel::usize i = 0; i < n; ++i) od[i] = Tc[i + i * n].real();
        return out;
    }

    const bool wantSingle = (T.type() == ValueType::SINGLE);
    Value Tw = detail::widenSingleToDouble(T, mr);
    const keel::f64 *Td = Tw.doubleData();

    bool any_complex = false;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> out_complex(scratch.allocator());
    out_complex.reserve(n);

    keel::usize i = 0;
    while (i < n) {
        const keel::f64 sub = (i + 1 < n) ? Td[(i + 1) + i * n] : 0.0;
        if (keel::abs(sub) <= 1e-14 * (1.0 + keel::abs(Td[i + i * n]))) {
            out_complex.push_back(keel::c64(Td[i + i * n], 0.0));
            ++i;
        } else {
            const keel::f64 a  = Td[i + i * n];
            const keel::f64 ap = Td[(i + 1) + (i + 1) * n];
            const keel::f64 c  = Td[i + (i + 1) * n];
            const keel::f64 d  = sub;
            const keel::f64 disc_re = (a - ap) * (a - ap) + 4.0 * c * d;
            const keel::f64 mean = 0.5 * (a + ap);
            if (disc_re >= 0.0) {
                const keel::f64 half_sqrt = 0.5 * keel::sqrt(disc_re);
                out_complex.push_back(keel::c64(mean + half_sqrt, 0.0));
                out_complex.push_back(keel::c64(mean - half_sqrt, 0.0));
            } else {
                const keel::f64 half_imag = 0.5 * keel::sqrt(-disc_re);
                out_complex.push_back(keel::c64(mean,  half_imag));
                out_complex.push_back(keel::c64(mean, -half_imag));
                any_complex = true;
            }
            i += 2;
        }
    }

    if (any_complex) {
        auto out = Value::matrix(n, 1, ValueType::COMPLEX, mr);
        keel::c64 *od = out.complexDataMut();
        for (keel::usize k = 0; k < n; ++k) od[k] = out_complex[k];
        return out;
    }
    auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize k = 0; k < n; ++k) od[k] = out_complex[k].real();
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

} // namespace numkit::linalg
