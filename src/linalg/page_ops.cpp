// toolboxes/linalg/src/page_ops.cpp
//
// Page-wise linalg ops on 3-D arrays. All wrappers iterate over
// pages and dispatch to the 2-D variant.

#include <keel/atomic.h>
#include <keel/core.h>
#include <keel/algo.h>
#include <keel/tuple.h>
#include <keel/math.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <numkit/linalg/page_ops.hpp>

#include <numkit/linalg/decompositions.hpp>   // chol/lu/qr/svd
#include <numkit/linalg/eig.hpp>              // eig_symmetric / eig_general_VD / eig_values / eig_general_values
#include <numkit/linalg/norms.hpp>            // norm_value / norm_inf / norm_fro
#include <numkit/linalg/properties.hpp>       // inv
#include <numkit/linalg/pseudo_subspace.hpp>  // pinv
#include <numkit/linalg/solvers.hpp>          // linsolve / lsqminnorm
#include "linalg_detail.hpp"             // shared argcheck cores
#include <numkit/ops/la_solve.hpp>   // numkit::ops::la_solve
#include <numkit/ops/parallel_for.hpp>

// Compute-only TU: Value substrate + Error, no engine. The page* builtins
// (CallContext wrappers) live in page_ops_reg.cpp.
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>


namespace numkit::linalg {

namespace {

void fillIdentity(keel::f64 *buf, keel::usize n)
{
    keel::fill(buf, buf + n * n, 0.0);
    for (keel::usize i = 0; i < n; ++i)
        buf[i + i * n] = 1.0;
}

// Make a stand-alone 2-D Value from page `p` of a 3-D source. We
// copy the mÃ—n block into a fresh allocation so the 2-D linalg fn
// can do whatever scratch it needs without seeing 3-D dims.
Value pageView(const Value &A, keel::usize p, keel::usize m, keel::usize n,
               keel::Allocator *mr)
{
    if (A.isComplex()) {
        auto out = Value::matrix(m, n, ValueType::COMPLEX, mr);
        const keel::c64 *src = A.complexData() + p * m * n;
        keel::copy(src, src + m * n, out.complexDataMut());
        return out;
    }
    auto out = Value::matrix(m, n, ValueType::DOUBLE, mr);
    if (A.type() == ValueType::SINGLE) {
        const keel::f32 *src = A.singleData() + p * m * n;
        keel::f64 *dst = out.doubleDataMut();
        for (keel::usize i = 0; i < m * n; ++i)
            dst[i] = keel::as<keel::f64>(src[i]);
        return out;
    }
    const keel::f64 *src = A.doubleData() + p * m * n;
    keel::copy(src, src + m * n, out.doubleDataMut());
    return out;
}

keel::Tuple<keel::usize, keel::usize, keel::usize>
pageShape(const Value &A, const char *who)
{
    const keel::i32 nd = A.dims().ndim();
    if (nd < 2 || nd > 3)
        throw Error(keel::format("{}: input must be 2-D or 3-D", who),
                    0, 0, who, "", keel::format("numkit:{}:badDim", who));
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const keel::usize p = (nd == 2) ? 1 : keel::as<keel::usize>(A.dims().dim(2));
    return {m, n, p};
}

// Make a 3-D output (or 2-D if pages == 1, matching input rank).
Value makePageOutput(keel::usize m, keel::usize n, keel::usize pages, bool input_was_3d,
                     keel::Allocator *mr)
{
    if (!input_was_3d)
        return Value::matrix(m, n, ValueType::DOUBLE, mr);
    return Value::matrix3d(m, n, pages, ValueType::DOUBLE, mr);
}

} // anonymous namespace

Value pageinv(const Value &A, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "pageinv");
    auto [m, n, pages] = pageShape(A, "pageinv");
    if (m != n)
        throw Error("pageinv: each page must be square",
                    0, 0, "pageinv", "", "numkit:pageinv:notSquare");
    const bool wantSingle = A.type() == ValueType::SINGLE;
    auto out = makePageOutput(m, n, pages, A.dims().ndim() == 3, mr);
    if (m == 0) return detail::narrowDoubleToSingleIf(out, wantSingle, mr);

    Value Aw = detail::widenSingleToDouble(A, mr);

    const keel::f64 *src = Aw.doubleData();
    keel::f64 *dst = out.doubleDataMut();
    const keel::usize stride = m * n;

    if (pages >= 2u && pages * m * n * n >= 8192u) {
        keel::Atomic<keel::u8> singularFlag(0u);
        numkit::detail::parallel_for(pages, keel::usize{1},
            [&](keel::usize p0, keel::usize p1) {
                keel::ArenaTemp wScratch = keel::get_scratch();
                keel::Array<keel::f64> A_buf(m * n, wScratch.allocator());
                keel::Array<keel::f64> I_buf(n * n, wScratch.allocator());
                for (keel::usize p = p0; p < p1; ++p) {
                    if (singularFlag.load(keel::MemoryOrder::Relaxed) != 0u) return;
                    keel::copy(src + p * stride, src + (p + 1u) * stride, A_buf.begin());
                    fillIdentity(I_buf.data(), n);
                    if (!numkit::ops::la_solve(A_buf.data(), m, n, I_buf.data(), n,
                                               dst + p * stride, wScratch.allocator())) {
                        singularFlag.store(1u, keel::MemoryOrder::Relaxed);
                        return;
                    }
                }
            });
        if (singularFlag.load(keel::MemoryOrder::Relaxed) != 0u)
            throw Error("pageinv: page is singular",
                        0, 0, "pageinv", "", "numkit:pageinv:singular");
        return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> A_buf(m * n, scratch.allocator());
    keel::Array<keel::f64> I_buf(n * n, scratch.allocator());
    for (keel::usize p = 0; p < pages; ++p) {
        keel::copy(src + p * stride, src + (p + 1) * stride, A_buf.begin());
        fillIdentity(I_buf.data(), n);
        if (!numkit::ops::la_solve(A_buf.data(), m, n,
                                                I_buf.data(), n,
                                                dst + p * stride, scratch.allocator()))
            throw Error("pageinv: page is singular",
                        0, 0, "pageinv", "", "numkit:pageinv:singular");
    }
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value pageeig_values(const Value &A, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "pageeig");
    auto [m, n, pages] = pageShape(A, "pageeig");
    if (m != n)
        throw Error("pageeig: each page must be square",
                    0, 0, "pageeig", "", "numkit:pageeig:notSquare");

    const bool wantSingle = A.type() == ValueType::SINGLE;
    if (A.dims().ndim() == 2) {
        try { return eig_values(A, mr); }
        catch (const Error &) { return eig_general_values(A, mr); }
    }

    auto out = Value::matrix3d(n, 1, pages, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize p = 0; p < pages; ++p) {
        auto pg = pageView(A, p, m, n, mr);
        Value evs;
        try { evs = eig_values(pg, mr); }
        catch (const Error &) { evs = eig_general_values(pg, mr); }
        if (evs.isComplex())
            throw Error("pageeig: page has complex eigenvalues (deferred)",
                        0, 0, "pageeig", "", "numkit:pageeig:complex");
        keel::copy(evs.doubleData(), evs.doubleData() + n, od + p * n);
    }
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

keel::Tuple<Value, Value>
pageeig_VD(const Value &A, keel::Allocator *mr)
{
    auto [m, n, pages] = pageShape(A, "pageeig");
    if (m != n)
        throw Error("pageeig: each page must be square",
                    0, 0, "pageeig", "", "numkit:pageeig:notSquare");

    const bool wantSingle = A.type() == ValueType::SINGLE;
    if (A.dims().ndim() == 2) {
        try { return eig_symmetric(A, mr); }
        catch (const Error &) { return eig_general_VD(A, mr); }
    }

    auto V = Value::matrix3d(n, n, pages, ValueType::DOUBLE, mr);
    auto D = Value::matrix3d(n, n, pages, ValueType::DOUBLE, mr);
    keel::f64 *Vd = V.doubleDataMut();
    keel::f64 *Dd = D.doubleDataMut();
    const keel::usize stride = n * n;
    for (keel::usize p = 0; p < pages; ++p) {
        auto pg = pageView(A, p, m, n, mr);
        Value Vp, Dp;
        try {
            auto [v, d] = eig_symmetric(pg, mr);
            Vp = keel::move(v); Dp = keel::move(d);
        } catch (const Error &) {
            auto [v, d] = eig_general_VD(pg, mr);
            Vp = keel::move(v); Dp = keel::move(d);
        }
        keel::copy(Vp.doubleData(), Vp.doubleData() + stride, Vd + p * stride);
        keel::copy(Dp.doubleData(), Dp.doubleData() + stride, Dd + p * stride);
    }
    return keel::make_tuple(
        detail::narrowDoubleToSingleIf(V, wantSingle, mr),
        detail::narrowDoubleToSingleIf(D, wantSingle, mr));
}

Value pagesvd_values(const Value &A, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "pagesvd");
    auto [m, n, pages] = pageShape(A, "pagesvd");
    const keel::usize k = keel::min(m, n);

    const bool wantSingle = A.type() == ValueType::SINGLE;
    if (A.dims().ndim() == 2)
        return svd_values(A, mr);

    auto out = Value::matrix3d(k, 1, pages, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize p = 0; p < pages; ++p) {
        auto pg = pageView(A, p, m, n, mr);
        auto sv = svd_values(pg, mr);
        keel::copy(sv.doubleData(), sv.doubleData() + k, od + p * k);
    }
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

keel::Tuple<Value, Value, Value>
pagesvd_decompose(const Value &A, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "pagesvd");
    auto [m, n, pages] = pageShape(A, "pagesvd");

    const bool wantSingle = A.type() == ValueType::SINGLE;
    if (A.dims().ndim() == 2)
        return svd_decompose(A, mr);

    auto U = Value::matrix3d(m, m, pages, ValueType::DOUBLE, mr);
    auto S = Value::matrix3d(m, n, pages, ValueType::DOUBLE, mr);
    auto V = Value::matrix3d(n, n, pages, ValueType::DOUBLE, mr);
    keel::f64 *Ud = U.doubleDataMut();
    keel::f64 *Sd = S.doubleDataMut();
    keel::f64 *Vd = V.doubleDataMut();
    const keel::usize uStride = m * m, sStride = m * n, vStride = n * n;
    for (keel::usize p = 0; p < pages; ++p) {
        auto pg = pageView(A, p, m, n, mr);
        auto [u, s, v] = svd_decompose(pg, mr);
        keel::copy(u.doubleData(), u.doubleData() + uStride, Ud + p * uStride);
        keel::copy(s.doubleData(), s.doubleData() + sStride, Sd + p * sStride);
        keel::copy(v.doubleData(), v.doubleData() + vStride, Vd + p * vStride);
    }
    return keel::make_tuple(
        detail::narrowDoubleToSingleIf(U, wantSingle, mr),
        detail::narrowDoubleToSingleIf(S, wantSingle, mr),
        detail::narrowDoubleToSingleIf(V, wantSingle, mr));
}

Value pagepinv(const Value &A, keel::f64 tol, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "pagepinv");
    auto [m, n, pages] = pageShape(A, "pagepinv");

    const bool wantSingle = A.type() == ValueType::SINGLE;
    if (A.dims().ndim() == 2)
        return pinv(A, tol, mr);

    auto out = Value::matrix3d(n, m, pages, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    const keel::usize outStride = n * m;
    for (keel::usize p = 0; p < pages; ++p) {
        auto pg = pageView(A, p, m, n, mr);
        if (wantSingle && tol < 0.0) {
            pg = detail::narrowDoubleToSingle(pg, mr);
        }
        auto pi = detail::widenSingleToDouble(pinv(pg, tol, mr), mr);
        keel::copy(pi.doubleData(), pi.doubleData() + outStride, od + p * outStride);
    }
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

namespace {

Value scalarNormDispatch(const Value &page, keel::f64 p, bool fro_flag, bool inf_flag,
                         keel::Allocator *mr)
{
    if (fro_flag) return norm_fro(page, mr);
    if (inf_flag || keel::is_inf(p)) return norm_inf(page, mr);
    return norm_value(page, p, mr);
}

} // anonymous namespace

Value pagenorm(const Value &A, keel::f64 p, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "pagenorm");
    auto [m, n, pages] = pageShape(A, "pagenorm");

    const bool wantSingle = A.type() == ValueType::SINGLE;
    if (A.dims().ndim() == 2)
        return scalarNormDispatch(A, p, /*fro=*/false, /*inf=*/false, mr);

    auto out = Value::matrix3d(1, 1, pages, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize pp = 0; pp < pages; ++pp) {
        auto pg = pageView(A, pp, m, n, mr);
        auto sv = scalarNormDispatch(pg, p, /*fro=*/false, /*inf=*/false, mr);
        od[pp] = sv.toScalar();
    }
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

namespace {

// Validate compatible page counts. Allow one of the operands to be
// 2-D (broadcast over pages).
void checkPagePair(const Value &A, const Value &B, const char *who,
                   keel::usize &pages)
{
    const keel::i32 nda = A.dims().ndim();
    const keel::i32 ndb = B.dims().ndim();
    if (nda < 2 || nda > 3 || ndb < 2 || ndb > 3)
        throw Error(keel::format("{}: inputs must be 2-D or 3-D", who),
                    0, 0, who, "", keel::format("numkit:{}:badDim", who));
    const keel::usize pa = (nda == 2) ? 1 : keel::as<keel::usize>(A.dims().dim(2));
    const keel::usize pb = (ndb == 2) ? 1 : keel::as<keel::usize>(B.dims().dim(2));
    if (pa == pb)            pages = pa;
    else if (pa == 1)        pages = pb;
    else if (pb == 1)        pages = pa;
    else
        throw Error(keel::format("{}: page counts of A and B must match (or broadcast)", who),
                    0, 0, who, "", keel::format("numkit:{}:pageMismatch", who));
}

Value pageOfA(const Value &A, keel::usize p, keel::usize m, keel::usize n,
              keel::Allocator *mr)
{
    if (A.dims().ndim() == 2 || A.dims().dim(2) == 1)
        return pageView(A, 0, m, n, mr);
    return pageView(A, p, m, n, mr);
}

} // anonymous namespace

Value pagemldivide(const Value &A, const Value &B, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "pagemldivide", "A", 1);
    detail::requireDoubleInput(B, "pagemldivide", "B", 2);
    keel::usize pages = 0;
    checkPagePair(A, B, "pagemldivide", pages);
    const keel::usize mA = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize nA = keel::as<keel::usize>(A.dims().dim(1));
    const keel::usize mB = keel::as<keel::usize>(B.dims().dim(0));
    const keel::usize nB = keel::as<keel::usize>(B.dims().dim(1));
    if (mA != mB)
        throw Error("pagemldivide: row counts of A and B must match",
                    0, 0, "pagemldivide", "", "numkit:pagemldivide:badRows");

    const bool wantSingle = A.type() == ValueType::SINGLE || B.type() == ValueType::SINGLE;
    const bool any3d = A.dims().ndim() == 3 || B.dims().ndim() == 3;
    const bool anyCx = A.isComplex() || B.isComplex();
    const ValueType outT = anyCx ? ValueType::COMPLEX : ValueType::DOUBLE;
    auto out = any3d
        ? Value::matrix3d(nA, nB, pages, outT, mr)
        : Value::matrix(nA, nB, outT, mr);
    const keel::usize outStride = nA * nB;

    for (keel::usize p = 0; p < pages; ++p) {
        auto ap = pageOfA(A, p, mA, nA, mr);
        auto bp = pageOfA(B, p, mB, nB, mr);
        auto xp = linsolve(ap, bp, mr);
        if (anyCx) {
            keel::c64 *dst = out.complexDataMut() + p * outStride;
            if (xp.isComplex()) {
                const keel::c64 *xs = xp.complexData();
                keel::copy(xs, xs + outStride, dst);
            } else {
                const keel::f64 *xs = xp.doubleData();
                for (keel::usize i = 0; i < outStride; ++i) dst[i] = xs[i];
            }
        } else {
            const keel::f64 *xs = xp.doubleData();
            keel::f64 *dst = out.doubleDataMut() + p * outStride;
            keel::copy(xs, xs + outStride, dst);
        }
    }
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value pagemrdivide(const Value &A, const Value &B, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "pagemrdivide", "A", 1);
    detail::requireDoubleInput(B, "pagemrdivide", "B", 2);
    keel::usize pages = 0;
    checkPagePair(A, B, "pagemrdivide", pages);
    const keel::usize mA = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize nA = keel::as<keel::usize>(A.dims().dim(1));
    const keel::usize mB = keel::as<keel::usize>(B.dims().dim(0));
    const keel::usize nB = keel::as<keel::usize>(B.dims().dim(1));
    if (nA != nB)
        throw Error("pagemrdivide: column counts of A and B must match",
                    0, 0, "pagemrdivide", "", "numkit:pagemrdivide:badCols");

    const bool wantSingle = A.type() == ValueType::SINGLE || B.type() == ValueType::SINGLE;
    const bool any3d = A.dims().ndim() == 3 || B.dims().ndim() == 3;
    const bool anyCx = A.isComplex() || B.isComplex();
    const ValueType outT = anyCx ? ValueType::COMPLEX : ValueType::DOUBLE;
    auto out = any3d
        ? Value::matrix3d(mA, mB, pages, outT, mr)
        : Value::matrix(mA, mB, outT, mr);
    const keel::usize outStride = mA * mB;

    for (keel::usize p = 0; p < pages; ++p) {
        auto ap = pageOfA(A, p, mA, nA, mr);
        auto bp = pageOfA(B, p, mB, nB, mr);
        auto ap_T = Value::matrix(nA, mA, ap.type(), mr);
        auto bp_T = Value::matrix(nB, mB, bp.type(), mr);
        if (ap.isComplex()) {
            const keel::c64 *as = ap.complexData();
            keel::c64 *at = ap_T.complexDataMut();
            for (keel::usize i = 0; i < mA; ++i)
                for (keel::usize j = 0; j < nA; ++j)
                    at[j + i * nA] = as[i + j * mA];
        } else {
            const keel::f64 *as = ap.doubleData();
            keel::f64 *at = ap_T.doubleDataMut();
            for (keel::usize i = 0; i < mA; ++i)
                for (keel::usize j = 0; j < nA; ++j)
                    at[j + i * nA] = as[i + j * mA];
        }
        if (bp.isComplex()) {
            const keel::c64 *bs = bp.complexData();
            keel::c64 *bt = bp_T.complexDataMut();
            for (keel::usize i = 0; i < mB; ++i)
                for (keel::usize j = 0; j < nB; ++j)
                    bt[j + i * nB] = bs[i + j * mB];
        } else {
            const keel::f64 *bs = bp.doubleData();
            keel::f64 *bt = bp_T.doubleDataMut();
            for (keel::usize i = 0; i < mB; ++i)
                for (keel::usize j = 0; j < nB; ++j)
                    bt[j + i * nB] = bs[i + j * mB];
        }
        auto xt = linsolve(bp_T, ap_T, mr);
        if (anyCx) {
            const keel::c64 *xc = xt.isComplex() ? xt.complexData() : nullptr;
            const keel::f64 *xd = xc ? nullptr : xt.doubleData();
            keel::c64 *dst = out.complexDataMut() + p * outStride;
            for (keel::usize i = 0; i < mA; ++i)
                for (keel::usize j = 0; j < mB; ++j)
                    dst[i + j * mA] = xc ? xc[j + i * mB]
                                          : keel::c64(xd[j + i * mB], 0.0);
        } else {
            const keel::f64 *xs = xt.doubleData();
            keel::f64 *dst = out.doubleDataMut() + p * outStride;
            for (keel::usize i = 0; i < mA; ++i)
                for (keel::usize j = 0; j < mB; ++j)
                    dst[i + j * mA] = xs[j + i * mB];
        }
    }
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value pagelsqminnorm(const Value &A, const Value &B, bool have_tol, keel::f64 tol_user,
                     keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "pagelsqminnorm", "A", 1);
    detail::requireDoubleInput(B, "pagelsqminnorm", "B", 2);
    keel::usize pages = 0;
    checkPagePair(A, B, "pagelsqminnorm", pages);
    const keel::usize mA = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize nA = keel::as<keel::usize>(A.dims().dim(1));
    const keel::usize mB = keel::as<keel::usize>(B.dims().dim(0));
    const keel::usize nB = keel::as<keel::usize>(B.dims().dim(1));
    if (mA != mB)
        throw Error("pagelsqminnorm: row counts of A and B must match",
                    0, 0, "pagelsqminnorm", "", "numkit:pagelsqminnorm:badRows");

    const bool wantSingle = A.type() == ValueType::SINGLE || B.type() == ValueType::SINGLE;
    const bool any3d = A.dims().ndim() == 3 || B.dims().ndim() == 3;
    auto out = any3d
        ? Value::matrix3d(nA, nB, pages, ValueType::DOUBLE, mr)
        : Value::matrix(nA, nB, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    const keel::usize outStride = nA * nB;

    for (keel::usize p = 0; p < pages; ++p) {
        auto ap = pageOfA(A, p, mA, nA, mr);
        auto bp = pageOfA(B, p, mB, nB, mr);
        if (wantSingle && !have_tol) {
            ap = detail::narrowDoubleToSingle(ap, mr);
        }
        auto xp = detail::widenSingleToDouble(lsqminnorm(ap, bp, have_tol, tol_user, mr), mr);
        keel::copy(xp.doubleData(), xp.doubleData() + outStride, od + p * outStride);
    }
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

// â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
// Engine adapters
// â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

} // namespace numkit::linalg
