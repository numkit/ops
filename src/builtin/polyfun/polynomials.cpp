// toolboxes/builtin/src/math/elementary/polynomials.cpp
//
// Value-level polynomial builtins delegating numerical kernels to stem::poly.

#include <keel/arena.h>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <stem/interp.h>
#include <stem/poly.h>
#include <keel/ref.h>

#include <numkit/builtin/polyfun.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include <keel/tuple.h>
#include <keel/vmath.h>

#include "polynomials_detail.hpp"

namespace numkit::builtin {

namespace {

using detail::readPolyAsDouble;

keel::Array<keel::c64> readVecAsComplex(const Value &v, const char *fn, keel::Allocator *mr)
{
    if (!v.dims().isVector() && !v.isScalar() && !v.isEmpty())
        throw Error(keel::format("{}: argument must be a vector", fn),
                     0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    return v.toComplexArray(mr);
}

Value realColIfFlat(const keel::c64 *v, keel::usize n, keel::Allocator *mr)
{
    bool anyComplex = false;
    for (keel::usize i = 0; i < n; ++i)
        if (keel::abs(v[i].imag()) > 1e-12 * (keel::abs(v[i].real()) + 1.0)) {
            anyComplex = true;
            break;
        }
    if (!anyComplex) {
        auto out = Value::matrixUninit(n, 1, ValueType::DOUBLE, mr);
        if (n > 0)
            keel::vmath::real(v, out.doubleDataMut(), n);
        return out;
    }
    return Value::fromCol(keel::ArrayRef<keel::c64>(v, n), mr);
}

} // namespace

Value roots(const Value &p, keel::Allocator *mr)
{
    if (!p.dims().isVector() && !p.isScalar() && !p.isEmpty())
        throw Error("roots: argument must be a vector",
                     0, 0, "roots", "", "numkit:roots:notVector");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize n = p.numel();
    keel::Array<keel::c64> rs(scratch.allocator());
    if (p.type() == ValueType::COMPLEX) {
        auto rsRes = stem::poly::roots(keel::ArrayRef<keel::c64>(p.complexData(), n), scratch.allocator());
        if (!rsRes.is_ok())
            throw Error("roots: input must not contain NaN or Inf",
                        0, 0, "roots", "", "numkit:roots:nonFinite");
        rs = keel::move(*rsRes);
    } else {
        auto rsRes = stem::poly::roots(p.viewDouble(scratch), scratch.allocator());
        if (!rsRes.is_ok())
            throw Error("roots: input must not contain NaN or Inf",
                        0, 0, "roots", "", "numkit:roots:nonFinite");
        rs = keel::move(*rsRes);
    }
    const keel::usize k = rs.size();

    bool anyComplex = (p.type() == ValueType::COMPLEX);
    for (const auto &r : rs)
        if (keel::abs(r.imag()) > 1e-12 * (keel::abs(r.real()) + 1.0)) {
            anyComplex = true;
            break;
        }

    if (!anyComplex) {
        auto out = Value::matrix(k, 1, ValueType::DOUBLE, mr);
        for (keel::usize i = 0; i < k; ++i)
            out.doubleDataMut()[i] = rs[i].real();
        return out;
    }
    auto out = Value::complexMatrix(k, 1, mr);
    for (keel::usize i = 0; i < k; ++i)
        out.complexDataMut()[i] = rs[i];
    return out;
}

// ── polyder / polyint ───────────────────────────────────────────────

Value polyder(const Value &p, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto pv = readPolyAsDouble(p, "polyder", scratch.allocator());
    auto deriv = stem::poly::deriv(keel::ArrayRef<keel::f64>(pv.data(), pv.size()), scratch.allocator());
    return Value::fromRow(deriv.as_ref(), mr);
}

keel::Tuple<Value, Value>
polyder(const Value &b, const Value &a, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto bv = readPolyAsDouble(b, "polyder", scratch.allocator());
    auto av = readPolyAsDouble(a, "polyder", scratch.allocator());
    auto res = stem::poly::deriv_ratio(keel::ArrayRef<keel::f64>(bv.data(), bv.size()),
                                       keel::ArrayRef<keel::f64>(av.data(), av.size()),
                                       scratch.allocator());
    if (!res.is_ok())
        throw Error("polyder: denominator polynomial must be non-zero",
                     0, 0, "polyder", "", "numkit:polyder:zeroDenom");
    return keel::make_tuple(Value::fromRow(res->num.as_ref(), mr),
                           Value::fromRow(res->den.as_ref(), mr));
}

Value polyint(const Value &p, keel::f64 k, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto pv = readPolyAsDouble(p, "polyint", scratch.allocator());
    auto r = stem::poly::integ(keel::ArrayRef<keel::f64>(pv.data(), pv.size()), k, scratch.allocator());
    return Value::fromRow(r.as_ref(), mr);
}

// ── tf2zp / zp2tf ───────────────────────────────────────────────────
keel::Tuple<Value, Value, Value>
tf2zp(const Value &b, const Value &a, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto bv = readPolyAsDouble(b, "tf2zp", scratch.allocator());
    auto av = readPolyAsDouble(a, "tf2zp", scratch.allocator());
    if (av.empty() || av[0] == 0.0)
        throw Error("tf2zp: leading denominator coefficient must be non-zero",
                     0, 0, "tf2zp", "", "numkit:tf2zp:badDen");
    keel::usize bnz = 0;
    while (bnz < bv.size() && bv[bnz] == 0.0) ++bnz;
    if (bv.empty() || bnz == bv.size()) {
        auto z = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        auto pRootsRes = stem::poly::roots(keel::ArrayRef<keel::f64>(av.data(), av.size()), scratch.allocator());
        if (!pRootsRes.is_ok())
            throw Error("tf2zp: denominator must not contain NaN or Inf",
                        0, 0, "tf2zp", "", "numkit:tf2zp:nonFinite");
        auto p = realColIfFlat(pRootsRes->data(), pRootsRes->size(), mr);
        auto k = Value::scalar(0.0, mr);
        return keel::make_tuple(keel::move(z), keel::move(p), keel::move(k));
    }
    auto zRootsRes = stem::poly::roots(keel::ArrayRef<keel::f64>(bv.data(), bv.size()), scratch.allocator());
    auto pRootsRes = stem::poly::roots(keel::ArrayRef<keel::f64>(av.data(), av.size()), scratch.allocator());
    if (!zRootsRes.is_ok() || !pRootsRes.is_ok())
        throw Error("tf2zp: inputs must not contain NaN or Inf",
                    0, 0, "tf2zp", "", "numkit:tf2zp:nonFinite");
    const keel::f64 k = bv[bnz] / av[0];

    return keel::make_tuple(realColIfFlat(zRootsRes->data(), zRootsRes->size(), mr),
                           realColIfFlat(pRootsRes->data(), pRootsRes->size(), mr),
                           Value::scalar(k, mr));
}

keel::Tuple<Value, Value>
zp2tf(const Value &z, const Value &p, keel::f64 k, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto zv = readVecAsComplex(z, "zp2tf", scratch.allocator());
    auto pv = readVecAsComplex(p, "zp2tf", scratch.allocator());
    auto bRaw = stem::poly::from_roots(keel::ArrayRef<keel::c64>(zv.data(), zv.size()), scratch.allocator());
    auto aRaw = stem::poly::from_roots(keel::ArrayRef<keel::c64>(pv.data(), pv.size()), scratch.allocator());
    for (auto &v : bRaw) v *= k;
    if (bRaw.size() < aRaw.size()) {
        const keel::usize off = aRaw.size() - bRaw.size();
        keel::Array<keel::f64> bPad(aRaw.size(), scratch.allocator());
        for (keel::usize i = 0; i < aRaw.size(); ++i) bPad[i] = 0.0;
        for (keel::usize i = 0; i < bRaw.size(); ++i) bPad[off + i] = bRaw[i];
        return keel::make_tuple(Value::fromRow(bPad.as_ref(), mr),
                               Value::fromRow(aRaw.as_ref(), mr));
    }
    return keel::make_tuple(Value::fromRow(bRaw.as_ref(), mr),
                           Value::fromRow(aRaw.as_ref(), mr));
}

// ── poly / polyvalm / polydiv ────────────────────────────────────────

Value poly(const Value &r, keel::Allocator *mr)
{
    if (r.isEmpty()) return Value::matrix(1, 0, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize n = r.numel();
    auto cv = keel::Array<keel::c64>(n, scratch.allocator());
    if (r.isComplex()) {
        const keel::c64 *p = r.complexData();
        for (keel::usize i = 0; i < n; ++i) cv[i] = p[i];
    } else {
        const keel::f64 *p = r.doubleData();
        for (keel::usize i = 0; i < n; ++i) cv[i] = keel::c64(p[i], 0.0);
    }
    auto coeffs = stem::poly::from_roots(keel::ArrayRef<keel::c64>(cv.data(), n), scratch.allocator());
    return Value::fromRow(coeffs.as_ref(), mr);
}

Value polyvalm(const Value &p, const Value &A, keel::Allocator *mr)
{
    for (const Value *v : {&p, &A}) {
        if (isIntegerType(v->type()))
            throw Error(keel::format("polyvalm: inputs must be floats, namely single "
                                     "or double (got a {} array).",
                                     mtypeName(v->type())),
                        0, 0, "polyvalm", "",
                        "numkit:polyvalm:superiorfloat");
    }
    if (A.dims().ndim() > 2 || A.dims().rows() != A.dims().cols())
        throw Error("polyvalm: matrix must be square.",
                     0, 0, "polyvalm", "", "numkit:polyvalm:NonSquareMatrix");
    const keel::usize n = A.dims().rows();
    const keel::usize k = p.numel();

    const bool wantSingle = p.type() == ValueType::SINGLE
        || A.type() == ValueType::SINGLE;

    if (k == 0) {
        Value z = Value::matrix(n, n, ValueType::DOUBLE, mr);
        keel::fill(z.doubleDataMut(), z.doubleDataMut() + n * n, 0.0);
        return z;
    }
    if (n == 0) {
        if (p.isComplex() || A.isComplex())
            return Value::complexMatrix(0, 0, mr);
        return Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> pView = p.viewComplex(scratch);
    const keel::ArrayRef<keel::c64> aView = A.viewComplex(scratch);

    auto res = stem::poly::polyvalm(pView, keel::MatRef<keel::c64>(aView, n, n),
                                    scratch.allocator());
    if (!res.is_ok())
        throw Error("polyvalm: evaluation failed", 0, 0, "polyvalm", "", "numkit:polyvalm:failed");
    const auto &result = *res;

    bool anyImag = false;
    for (const keel::c64 &c : result)
        if (c.imag() != 0.0) { anyImag = true; break; }
    if (anyImag) {
        auto out = Value::complexMatrix(n, n, mr);
        keel::copy(result.begin(), result.end(), out.complexDataMut());
        return out;
    }
    if (wantSingle) {
        Value s = Value::matrix(n, n, ValueType::SINGLE, mr);
        keel::f32 *sd = s.singleDataMut();
        for (keel::usize i = 0; i < n * n; ++i)
            sd[i] = keel::as<keel::f32>(result[i].real());
        return s;
    }
    auto out = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::vmath::real(result.data(), out.doubleDataMut(), n * n);
    return out;
}

Value packComplexOrReal(keel::ArrayRef<keel::c64> v, keel::Allocator *mr)
{
    bool anyComplex = false;
    for (const auto &z : v)
        if (keel::abs(z.imag()) > 1e-10 * (keel::abs(z.real()) + 1.0)) {
            anyComplex = true; break;
        }
    if (!anyComplex) {
        auto out = Value::matrixUninit(v.size(), 1, ValueType::DOUBLE, mr);
        keel::vmath::real(v.data(), out.doubleDataMut(), v.size());
        return out;
    }
    return Value::fromCol(v, mr);
}

PolyDiv polydiv(const Value &b, const Value &a, keel::Allocator *mr)
{
    if (a.isEmpty() || a.numel() == 0)
        throw Error("polydiv: divisor must be non-empty",
                     0, 0, "polydiv", "", "numkit:polydiv:emptyA");
    const keel::usize na = a.numel();
    const keel::usize nb = b.numel();
    keel::usize aOff = 0;
    while (aOff + 1 < na && a.doubleData()[aOff] == 0.0) ++aOff;
    const keel::usize aEff = na - aOff;
    if (aEff == 0 || a.doubleData()[aOff] == 0.0)
        throw Error("polydiv: divisor is zero", 0, 0, "polydiv", "",
                     "numkit:polydiv:zeroDivisor");

    if (nb < aEff) {
        auto q = Value::matrix(1, 1, ValueType::DOUBLE, mr);
        q.doubleDataMut()[0] = 0.0;
        return { keel::move(q), b };
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::poly::div(keel::ArrayRef<keel::f64>(b.doubleData(), nb),
                               keel::ArrayRef<keel::f64>(a.doubleData(), na),
                               scratch.allocator());
    if (!res.is_ok())
        throw Error("polydiv: divisor is zero", 0, 0, "polydiv", "", "numkit:polydiv:zeroDivisor");
    return { Value::fromRow(res->q.as_ref(), mr),
             Value::fromRow(res->r.as_ref(), mr) };
}

// ── padecoef ─────────────────────────────────────────────────────────

PadeCoef padecoef(keel::f64 T, keel::i32 N, keel::Allocator *mr)
{
    if (N < 0)
        throw Error("padecoef: order N must be >= 0",
                     0, 0, "padecoef", "", "numkit:padecoef:badN");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::poly::pade_delay(T, keel::as<keel::i32>(N), scratch.allocator());
    if (!res.is_ok())
        throw Error("padecoef: invalid parameters", 0, 0, "padecoef", "", "numkit:padecoef:failed");
    return { Value::fromRow(res->num.as_ref(), mr),
             Value::fromRow(res->den.as_ref(), mr) };
}

// ── residue / residuez — partial fraction expansion ──────────────────

namespace {

keel::ArrayRef<keel::f64> readPolyRealForResidue(const Value &p, const char *fn, keel::ArenaTemp &scratch)
{
    if (p.type() == ValueType::COMPLEX)
        throw Error(keel::format("{}: complex coefficients not supported in v1", fn),
                     0, 0, fn, "", keel::format("numkit:{}:complex", fn));
    if (!p.isEmpty() && !p.dims().isVector() && !p.isScalar())
        throw Error(keel::format("{}: arguments must be vectors", fn),
                     0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    return p.viewDouble(scratch);
}

Value packDirectTerm(keel::ArrayRef<keel::f64> k, keel::Allocator *mr)
{
    if (k.empty() || (k.size() == 1 && k[0] == 0.0))
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    return Value::fromRow(k, mr);
}

} // namespace

ResidueResult residue(const Value &b, const Value &a, keel::Allocator *mr)
{
    const char *fn = "residue";
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *salloc = scratch.allocator();
    const auto A = readPolyRealForResidue(a, fn, scratch);
    const auto B = readPolyRealForResidue(b, fn, scratch);
    auto res = stem::poly::residue(B, A, salloc);
    if (!res.is_ok()) {
        if (res.error().code == keel::ErrorCode::Singular ||
            res.error().code == keel::ErrorCode::InvalidArgument) {
            throw Error("residue: denominator must be non-zero",
                        0, 0, fn, "", "numkit:residue:zeroDenom");
        }
        throw Error("residue: derivative vanishes at a pole — "
                    "likely repeated pole undetected by tolerance",
                    0, 0, fn, "", "numkit:residue:denomZero");
    }
    return {
        packComplexOrReal(res->r.as_ref(), mr),
        packComplexOrReal(res->p.as_ref(), mr),
        packDirectTerm(res->k.as_ref(), mr),
    };
}

ResidueResult residuez(const Value &b, const Value &a, keel::Allocator *mr)
{
    const char *fn = "residuez";
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *salloc = scratch.allocator();
    const auto A = readPolyRealForResidue(a, fn, scratch);
    const auto B = readPolyRealForResidue(b, fn, scratch);
    auto res = stem::poly::residuez(B, A, salloc);
    if (!res.is_ok()) {
        if (res.error().code == keel::ErrorCode::Singular ||
            res.error().code == keel::ErrorCode::InvalidArgument) {
            throw Error("residuez: denominator a[0] must be non-zero",
                        0, 0, fn, "", "numkit:residuez:zeroDenom");
        }
        throw Error("residuez: cover-up denominator vanishes",
                    0, 0, fn, "", "numkit:residuez:denomZero");
    }
    return {
        packComplexOrReal(keel::ArrayRef<keel::c64>(res->r.data(), res->r.size()), mr),
        packComplexOrReal(keel::ArrayRef<keel::c64>(res->p.data(), res->p.size()), mr),
        packDirectTerm(keel::ArrayRef<keel::f64>(res->k.data(), res->k.size()), mr),
    };
}

// ── Curve fitting / evaluation ───────────────────────────────────────

Value polyfit(const Value &x, const Value &y, keel::i32 deg, keel::Allocator *mr)
{
    const keel::usize m = x.numel();
    if (m == 0)
        throw Error("polyfit: not enough data points",
                     0, 0, "polyfit", "", "numkit:polyfit:tooFewPoints");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::poly::polyfit(keel::ArrayRef<keel::f64>(x.doubleData(), m),
                                   keel::ArrayRef<keel::f64>(y.doubleData(), y.numel()),
                                   keel::as<keel::i32>(deg), scratch.allocator());
    if (!res.is_ok())
        throw Error("polyfit: polynomial fit failed",
                    0, 0, "polyfit", "", "numkit:polyfit:failed");
    return Value::fromRow(res->as_ref(), mr);
}

Value polyval(const Value &p, const Value &x, keel::Allocator *mr)
{
    auto r = createLike(x, ValueType::DOUBLE, mr);
    (void)stem::poly::polyval_batch(keel::ArrayRef<keel::f64>(p.doubleData(), p.numel()),
                                    keel::ArrayRef<keel::f64>(x.doubleData(), x.numel()),
                                    keel::MutArrayRef<keel::f64>(r.doubleDataMut(), x.numel()));
    return r;
}

// ── Piecewise polynomials (mkpp / ppval) ─────────────────────────────

Value mkpp(const Value &breaks, const Value &coefs, keel::Allocator *mr)
{
    if (breaks.numel() < 2)
        throw Error("mkpp: breaks must have at least 2 entries",
                     0, 0, "mkpp", "", "numkit:mkpp:breaks");
    const keel::usize L = breaks.numel() - 1;  // pieces
    if (coefs.dims().ndim() > 2)
        throw Error("mkpp: only 2-D coefs (pieces × order) supported",
                     0, 0, "mkpp", "", "numkit:mkpp:rank");
    const keel::usize pieces = coefs.dims().rows();
    const keel::usize order  = coefs.dims().cols();
    if (pieces != L)
        throw Error("mkpp: rows(coefs) must equal numel(breaks) - 1",
                     0, 0, "mkpp", "", "numkit:mkpp:shape");

    auto pp = Value::structure(mr);
    pp.field("form")   = Value::fromString("pp", mr);
    pp.field("breaks") = breaks;
    pp.field("coefs")  = coefs;
    pp.field("pieces") = Value::scalar(keel::as<keel::f64>(L), mr);
    pp.field("order")  = Value::scalar(keel::as<keel::f64>(order), mr);
    pp.field("dim")    = Value::scalar(1.0, mr);
    return pp;
}

Value ppval(const Value &pp, const Value &x, keel::Allocator *mr)
{
    if (!pp.isStruct() || !pp.hasField("breaks") || !pp.hasField("coefs"))
        throw Error("ppval: first argument must be a pp struct",
                     0, 0, "ppval", "", "numkit:ppval:notPp");
    const Value &breaks = pp.field("breaks");
    const Value &coefs  = pp.field("coefs");
    const keel::usize L      = breaks.numel() - 1;
    const keel::usize order  = coefs.dims().cols();
    const keel::f64 *bp    = breaks.doubleData();
    const keel::f64 *cp    = coefs.doubleData();
    const keel::usize cR     = coefs.dims().rows();   // pieces (column-major stride)

    auto out = createLike(x, ValueType::DOUBLE, mr);
    const keel::usize N = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xq = x.viewDouble(scratch);
    (void)stem::interp::ppval({bp, L + 1}, keel::MatRef<keel::f64>({cp, cR * order}, cR, order), xq,
                      {out.doubleDataMut(), N});
    return out;
}

} // namespace numkit::builtin
