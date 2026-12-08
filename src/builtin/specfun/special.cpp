// src/builtin/specfun/special.cpp
//
// Special functions — Value adapters delegating to stem::specfun (<stem/specfun.h>),
// including SIMD/parallel batch paths for erf, erfc, erfcx, gamma, and gammaln.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <stem/specfun.h>
#include <numkit/builtin/specfun.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include "../elfun/_unary_hint.hpp"
#include "../elfun/vmath_dispatch.hpp"

namespace numkit::builtin {

Value gammaFn(const Value &x, keel::Allocator *mr) { return gamma(x, nullptr, mr); }

Value gamma(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { stem::specfun::gamma(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { stem::specfun::gamma(in, out, n); },
        [](keel::f64 v) { return stem::specfun::gamma(v); },
        mr);
}

Value gammaln(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { stem::specfun::gammaln(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { stem::specfun::gammaln(in, out, n); },
        [](keel::f64 v) { return stem::specfun::gammaln(v); },
        mr);
}

Value erf(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { stem::specfun::erf(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { stem::specfun::erf(in, out, n); },
        [](keel::f64 v) { return stem::specfun::erf(v); },
        mr);
}

Value erfc(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { stem::specfun::erfc(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { stem::specfun::erfc(in, out, n); },
        [](keel::f64 v) { return stem::specfun::erfc(v); },
        mr);
}

Value erfcx(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { stem::specfun::erfcx(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { stem::specfun::erfcx(in, out, n); },
        [](keel::f64 v) { return stem::specfun::erfcx(v); },
        mr);
}

Value gamma  (const Value &x, keel::Allocator *mr) { return gamma  (x, nullptr, mr); }
Value gammaln(const Value &x, keel::Allocator *mr) { return gammaln(x, nullptr, mr); }
Value erf    (const Value &x, keel::Allocator *mr) { return erf    (x, nullptr, mr); }
Value erfc   (const Value &x, keel::Allocator *mr) { return erfc   (x, nullptr, mr); }
Value erfcx  (const Value &x, keel::Allocator *mr) { return erfcx  (x, nullptr, mr); }

Value erfinv(const Value &x, keel::Allocator *mr)
{
    return unaryDouble(x, [](keel::f64 v) { return stem::specfun::erfinv(v); }, mr);
}

Value erfcinv(const Value &x, keel::Allocator *mr)
{
    return unaryDouble(x, [](keel::f64 v) { return stem::specfun::erfcinv(v); }, mr);
}

Value beta(const Value &z, const Value &w, keel::Allocator *mr)
{
    return elementwiseDouble(z, w, [](keel::f64 zz, keel::f64 ww) { return stem::specfun::beta(zz, ww); }, mr);
}

Value betaln(const Value &z, const Value &w, keel::Allocator *mr)
{
    return elementwiseDouble(z, w, [](keel::f64 zz, keel::f64 ww) { return stem::specfun::betaln(zz, ww); }, mr);
}

Value expint(const Value &x, keel::Allocator *mr)
{
    return unaryDouble(x, [](keel::f64 v) { return stem::specfun::expint(v); }, mr);
}

Value psi(const Value &x, keel::Allocator *mr)
{
    return unaryDouble(x, [](keel::f64 v) { return stem::specfun::psi(v); }, mr);
}

Value gammainc(const Value &x, const Value &a, keel::Allocator *mr)
{
    return elementwiseDouble(x, a, [](keel::f64 xx, keel::f64 aa) { return stem::specfun::gammainc(xx, aa); }, mr);
}

Value betainc(const Value &x, const Value &a, const Value &b, keel::Allocator *mr)
{
    if (x.isScalar() && a.isScalar() && b.isScalar()) {
        return Value::scalar(stem::specfun::betainc(x.toScalar(), a.toScalar(), b.toScalar()), mr);
    }
    const keel::usize nx = x.numel(), na = a.numel(), nb = b.numel();
    const keel::usize n = keel::max({nx, na, nb});
    auto pickShape = [&]() -> const Value & {
        if (nx == n) return x;
        if (na == n) return a;
        return b;
    };
    auto r = createLike(pickShape(), ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 xi = (nx == 1) ? x.toScalar() : x.doubleData()[i];
        const keel::f64 ai = (na == 1) ? a.toScalar() : a.doubleData()[i];
        const keel::f64 bi = (nb == 1) ? b.toScalar() : b.doubleData()[i];
        r.doubleDataMut()[i] = stem::specfun::betainc(xi, ai, bi);
    }
    return r;
}

Value legendre(keel::i32 n, const Value &x, keel::Allocator *mr)
{
    if (n < 0) {
        throw Error("legendre: n must be >= 0", 0, 0, "legendre", "", "numkit:legendre:badN");
    }
    const keel::usize L = x.numel();
    const keel::usize rows = keel::as<keel::usize>(n + 1);
    auto r = Value::matrix(rows, L, ValueType::DOUBLE, mr);
    keel::f64 *dst = r.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    for (keel::usize k = 0; k < L; ++k) {
        (void)stem::specfun::legendre(keel::as<keel::i32>(n), xv[k],
                       keel::MutArrayRef<keel::f64>(dst + k * rows, rows));
    }
    return r;
}

Value besselj(const Value &nu, const Value &x, keel::Allocator *mr)
{
    return elementwiseDouble(nu, x, [](keel::f64 n, keel::f64 xx) { return stem::specfun::besselj(n, xx); }, mr);
}

Value bessely(const Value &nu, const Value &x, keel::Allocator *mr)
{
    return elementwiseDouble(nu, x, [](keel::f64 n, keel::f64 xx) { return stem::specfun::bessely(n, xx); }, mr);
}

Value besseli(const Value &nu, const Value &x, keel::Allocator *mr)
{
    return elementwiseDouble(nu, x, [](keel::f64 n, keel::f64 xx) { return stem::specfun::besseli(n, xx); }, mr);
}

Value besselk(const Value &nu, const Value &x, keel::Allocator *mr)
{
    return elementwiseDouble(nu, x, [](keel::f64 n, keel::f64 xx) { return stem::specfun::besselk(n, xx); }, mr);
}

Value besselh(const Value &nu, keel::i32 k, const Value &x, keel::Allocator *mr)
{
    if (k != 1 && k != 2) {
        throw Error("besselh: k must be 1 or 2", 0, 0, "besselh", "", "numkit:besselh:badK");
    }
    const stem::specfun::HankelKind hk = (k == 1)
        ? stem::specfun::HankelKind::First
        : stem::specfun::HankelKind::Second;
    if (nu.isScalar() && x.isScalar()) {
        return Value::complexScalar(
            stem::specfun::besselh(nu.toScalar(), x.toScalar(), hk), mr);
    }
    const Value &shape = !nu.isScalar() ? nu : x;
    auto r = createLike(shape, ValueType::COMPLEX, mr);
    keel::c64 *dst = r.complexDataMut();
    const keel::usize N = shape.numel();
    for (keel::usize i = 0; i < N; ++i) {
        const keel::f64 n = nu.isScalar() ? nu.toScalar() : nu.doubleData()[i];
        const keel::f64 xx = x.isScalar() ? x.toScalar() : x.doubleData()[i];
        dst[i] = stem::specfun::besselh(n, xx, hk);
    }
    return r;
}

EllipKE ellipke(const Value &m, keel::Allocator *mr)
{
    if (m.isScalar()) {
        const stem::specfun::EllipKE ke = stem::specfun::ellipke(m.toScalar());
        return {Value::scalar(ke.k, mr), Value::scalar(ke.e, mr)};
    }
    auto K = createLike(m, ValueType::DOUBLE, mr);
    auto E = createLike(m, ValueType::DOUBLE, mr);
    const keel::usize n = m.numel();
    for (keel::usize i = 0; i < n; ++i) {
        const stem::specfun::EllipKE ke = stem::specfun::ellipke(m.doubleData()[i]);
        K.doubleDataMut()[i] = ke.k;
        E.doubleDataMut()[i] = ke.e;
    }
    return {keel::move(K), keel::move(E)};
}

Value airy(keel::i32 k, const Value &x, keel::Allocator *mr)
{
    if (k < 0 || k > 3) {
        throw Error(keel::format("airy: kind k must be 0..3 (got {})", k),
                    0, 0, "airy", "", "numkit:airy:badK");
    }
    stem::specfun::AiryKind ak = stem::specfun::AiryKind::Ai;
    switch (k) {
        case 0: ak = stem::specfun::AiryKind::Ai; break;
        case 1: ak = stem::specfun::AiryKind::AiPrime; break;
        case 2: ak = stem::specfun::AiryKind::Bi; break;
        case 3: ak = stem::specfun::AiryKind::BiPrime; break;
        default: break;
    }
    return unaryDouble(x, [ak](keel::f64 v) { return stem::specfun::airy(v, ak); }, mr);
}

Value airy(const Value &z, keel::Allocator *mr)
{
    return airy(0, z, mr);
}

Value gammaincinv(const Value &P, const Value &a, keel::Allocator *mr)
{
    return elementwiseDouble(
        P, a, [](keel::f64 pp, keel::f64 aa) { return stem::specfun::gammaincinv(pp, aa); }, mr);
}

Value betaincinv(const Value &P, const Value &a, const Value &b, keel::Allocator *mr)
{
    if (P.isScalar() && a.isScalar() && b.isScalar()) {
        return Value::scalar(stem::specfun::betaincinv(P.toScalar(), a.toScalar(), b.toScalar()), mr);
    }
    const keel::usize np = P.numel(), na = a.numel(), nb = b.numel();
    const keel::usize n = keel::max({np, na, nb});
    auto pickShape = [&]() -> const Value & {
        if (np == n) return P;
        if (na == n) return a;
        return b;
    };
    auto r = createLike(pickShape(), ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 pi = (np == 1) ? P.toScalar() : P.doubleData()[i];
        const keel::f64 ai = (na == 1) ? a.toScalar() : a.doubleData()[i];
        const keel::f64 bi = (nb == 1) ? b.toScalar() : b.doubleData()[i];
        r.doubleDataMut()[i] = stem::specfun::betaincinv(pi, ai, bi);
    }
    return r;
}

EllipJ ellipj(const Value &u, const Value &m, keel::Allocator *mr)
{
    if (u.isScalar() && m.isScalar()) {
        const stem::specfun::EllipJ ej = stem::specfun::ellipj(u.toScalar(), m.toScalar());
        return {Value::scalar(ej.sn, mr), Value::scalar(ej.cn, mr), Value::scalar(ej.dn, mr)};
    }
    const keel::usize nu = u.numel(), nm = m.numel();
    const keel::usize n = keel::max(nu, nm);
    const Value &shape = (nu == n) ? u : m;
    auto sn = createLike(shape, ValueType::DOUBLE, mr);
    auto cn = createLike(shape, ValueType::DOUBLE, mr);
    auto dn = createLike(shape, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 ui = (nu == 1) ? u.toScalar() : u.doubleData()[i];
        const keel::f64 mi = (nm == 1) ? m.toScalar() : m.doubleData()[i];
        const stem::specfun::EllipJ ej = stem::specfun::ellipj(ui, mi);
        sn.doubleDataMut()[i] = ej.sn;
        cn.doubleDataMut()[i] = ej.cn;
        dn.doubleDataMut()[i] = ej.dn;
    }
    return {keel::move(sn), keel::move(cn), keel::move(dn)};
}

Value marcumq(const Value &a_v, const Value &b_v, keel::i32 m, keel::Allocator *mr)
{
    if (m < 1) m = 1;
    const keel::usize Na = a_v.numel(), Nb = b_v.numel();
    const keel::usize N = keel::max(Na, Nb);
    Value out = Value::matrix((Na > Nb) ? Na : Nb, 1, ValueType::DOUBLE, mr);
    if (N == 0) return out;
    keel::f64 *od = out.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> av = a_v.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> bv = b_v.viewDouble(scratch);
    for (keel::usize i = 0; i < N; ++i) {
        const keel::f64 a = av[Na > 1 ? i : 0];
        const keel::f64 b = bv[Nb > 1 ? i : 0];
        od[i] = stem::specfun::marcumq(a, b, keel::as<keel::i32>(m));
    }
    return out;
}

} // namespace numkit::builtin
