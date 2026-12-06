// toolboxes/.../interp_detail.hpp — private compute/register substrate (anon-in-
// header, internal linkage per TU) shared by interp.cpp + interp_reg.cpp.
// Thin Value adapters delegating to stem::interp (<stem/interp.h>).
#pragma once

#include <keel/arena.h>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <stem/interp.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/ops/reductions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>


namespace numkit::builtin {

namespace {

[[maybe_unused]] inline keel::Array<keel::f64> interpSpline(const keel::f64 *x, const keel::f64 *y, keel::usize n,
                                 const keel::f64 *xq, keel::usize nq, keel::Allocator *mr)
{
    keel::Array<keel::f64> yq(nq, mr);
    const stem::interp::Interp1Options opts{stem::interp::Interp1Method::Spline,
                                            stem::interp::ExtrapMode::Default, 0.0};
    (void)stem::interp::interp1({x, n}, {y, n}, {xq, nq}, opts, {yq.data(), nq}, mr);
    return yq;
}

[[maybe_unused]] inline keel::Array<keel::f64> interpPchip(const keel::f64 *x, const keel::f64 *y, keel::usize n,
                                const keel::f64 *xq, keel::usize nq, keel::Allocator *mr)
{
    keel::Array<keel::f64> yq(nq, mr);
    const stem::interp::Interp1Options opts{stem::interp::Interp1Method::Pchip,
                                            stem::interp::ExtrapMode::Default, 0.0};
    (void)stem::interp::interp1({x, n}, {y, n}, {xq, nq}, opts, {yq.data(), nq}, mr);
    return yq;
}

[[maybe_unused]] inline keel::Array<keel::f64> interpMakima(const keel::f64 *x, const keel::f64 *y, keel::usize n,
                                 const keel::f64 *xq, keel::usize nq, keel::Allocator *mr)
{
    if (n < 2)
        throw Error("makima: need at least 2 data points",
                     0, 0, "makima", "", "numkit:makima:tooFewPoints");
    keel::Array<keel::f64> yq(nq, mr);
    const stem::interp::Interp1Options opts{stem::interp::Interp1Method::Makima,
                                            stem::interp::ExtrapMode::Default, 0.0};
    (void)stem::interp::interp1({x, n}, {y, n}, {xq, nq}, opts, {yq.data(), nq}, mr);
    return yq;
}

Value packInterpResult(const keel::f64 *yq, keel::usize nq, const Value &xq, keel::Allocator *mr)
{
    const bool isRow = xq.dims().rows() == 1;
    auto r = isRow ? Value::matrix(1, nq, ValueType::DOUBLE, mr)
                   : Value::matrix(nq, 1, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < nq; ++i)
        r.doubleDataMut()[i] = yq[i];
    return r;
}

enum class Interp1Extrap { Default, Method, Const };

stem::interp::Interp1Method parseInterp1Method(keel::StringRef method)
{
    if (method == "linear")   return stem::interp::Interp1Method::Linear;
    if (method == "nearest")  return stem::interp::Interp1Method::Nearest;
    if (method == "previous") return stem::interp::Interp1Method::Previous;
    if (method == "next")     return stem::interp::Interp1Method::Next;
    if (method == "spline")   return stem::interp::Interp1Method::Spline;
    if (method == "pchip")    return stem::interp::Interp1Method::Pchip;
    if (method == "makima")   return stem::interp::Interp1Method::Makima;
    if (method == "cubic" || method == "v5cubic") return stem::interp::Interp1Method::Cubic;
    throw Error(keel::format("interp1: unknown method '{}'", method),
                 0, 0, "interp1", "", "numkit:interp1:badMethod");
}

stem::interp::ExtrapMode toKeelExtrap(Interp1Extrap mode) noexcept
{
    switch (mode) {
    case Interp1Extrap::Default: return stem::interp::ExtrapMode::Default;
    case Interp1Extrap::Method:  return stem::interp::ExtrapMode::Method;
    case Interp1Extrap::Const:   return stem::interp::ExtrapMode::Constant;
    }
    return stem::interp::ExtrapMode::Default;
}

Value interp1Dispatch(const Value &x, const Value &y, const Value &xq,
                      keel::StringRef method, Interp1Extrap mode,
                      keel::f64 fill, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    const keel::usize nq = xq.numel();

    if (n < 2)
        throw Error("interp1: need at least 2 data points",
                     0, 0, "interp1", "", "numkit:interp1:tooFewPoints");

    if (y.type() == ValueType::COMPLEX) {
        const keel::usize m = y.numel();
        Value yr = createLike(y, ValueType::DOUBLE, mr);
        Value yi = createLike(y, ValueType::DOUBLE, mr);
        keel::f64 *rp = yr.doubleDataMut();
        keel::f64 *ip = yi.doubleDataMut();
        const keel::c64 *c = y.complexData();
        for (keel::usize i = 0; i < m; ++i) { rp[i] = c[i].real(); ip[i] = c[i].imag(); }
        Value rr = interp1Dispatch(x, yr, xq, method, mode, fill, mr);
        Value ri = interp1Dispatch(x, yi, xq, method, mode, fill, mr);
        Value out = createLike(rr, ValueType::COMPLEX, mr);
        keel::c64 *o = out.complexDataMut();
        const keel::f64 *re = rr.doubleData(), *im = ri.doubleData();
        const keel::usize no = out.numel();
        for (keel::usize i = 0; i < no; ++i) o[i] = keel::c64(re[i], im[i]);
        return out;
    }

    const stem::interp::Interp1Method km = parseInterp1Method(method);
    const stem::interp::ExtrapMode ke = toKeelExtrap(mode);
    const stem::interp::Interp1Options opts{km, ke, fill};
    const keel::f64 *xd = x.doubleData();
    const keel::f64 *xqd = xq.doubleData();

    keel::ArenaTemp scratch = keel::get_scratch(mr);

    const bool yIsVector = y.dims().isVector() || y.isScalar();
    if (yIsVector) {
        if (n != y.numel())
            throw Error("interp1: x and y must have same length",
                         0, 0, "interp1", "", "numkit:interp1:lengthMismatch");
        keel::Array<keel::f64> yq(nq, scratch.allocator());
        (void)stem::interp::interp1({xd, n}, {y.doubleData(), n}, {xqd, nq}, opts,
                            {yq.data(), nq}, scratch.allocator());
        return packInterpResult(yq.data(), yq.size(), xq, mr);
    }

    if (y.dims().ndim() > 2)
        throw Error("interp1: N-D Y arrays are not supported in this "
                    "revision (vector or 2-D matrix only)",
                     0, 0, "interp1", "", "numkit:interp1:ndY");
    const keel::usize yr = keel::as<keel::usize>(y.dims().dim(0));
    const keel::usize yc = keel::as<keel::usize>(y.dims().dim(1));
    if (yr != n)
        throw Error("interp1: for a matrix Y, size(Y,1) must equal length(X)",
                     0, 0, "interp1", "", "numkit:interp1:lengthMismatch");
    const keel::f64 *yd = y.doubleData();
    auto out = Value::matrix(nq, yc, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize j = 0; j < yc; ++j) {
        (void)stem::interp::interp1({xd, n}, {yd + j * yr, n}, {xqd, nq}, opts,
                            {od + j * nq, nq}, scratch.allocator());
    }
    return out;
}

stem::interp::Interp2Method parseInterp2Method(keel::StringRef m, bool allowSeparable = false)
{
    if (m.empty() || m.equals_ignore_ascii_case("linear"))  return stem::interp::Interp2Method::Linear;
    if (m.equals_ignore_ascii_case("nearest"))              return stem::interp::Interp2Method::Nearest;
    if (m.equals_ignore_ascii_case("cubic"))                return stem::interp::Interp2Method::Cubic;
    if (allowSeparable && m.equals_ignore_ascii_case("spline")) return stem::interp::Interp2Method::Spline;
    if (m.equals_ignore_ascii_case("spline") || m.equals_ignore_ascii_case("pchip") ||
        m.equals_ignore_ascii_case("makima"))
        throw Error(keel::format("interp2: '{}' method not yet supported (linear / nearest / cubic / spline available)", m),
                     0, 0, "interp2", "", "numkit:interp2:unsupportedMethod");
    throw Error(keel::format("interp2: unknown method '{}'", m),
                 0, 0, "interp2", "", "numkit:interp2:badMethod");
}

stem::interp::Interp3Method parseInterp3Method(keel::StringRef m)
{
    if (m.empty() || m.equals_ignore_ascii_case("linear"))  return stem::interp::Interp3Method::Linear;
    if (m.equals_ignore_ascii_case("nearest"))              return stem::interp::Interp3Method::Nearest;
    if (m.equals_ignore_ascii_case("cubic") || m.equals_ignore_ascii_case("spline") ||
        m.equals_ignore_ascii_case("pchip") || m.equals_ignore_ascii_case("makima"))
        throw Error(keel::format("interp3: '{}' method not yet supported (linear / nearest available)", m),
                     0, 0, "interp3", "", "numkit:interp3:unsupportedMethod");
    throw Error(keel::format("interp3: unknown method '{}'", m),
                 0, 0, "interp3", "", "numkit:interp3:badMethod");
}

void validateMonotonicAscending(const keel::f64 *g, keel::usize n, const char *axis)
{
    if (!stem::interp::is_strictly_increasing({g, n}))
        throw Error(keel::format("interp2: {} must be strictly increasing", axis),
                     0, 0, "interp2", "", "numkit:interp2:notMonotonic");
}

[[maybe_unused]] void readGridAxis(const Value &g, keel::Array<keel::f64> &out, const char *axis)
{
    if (g.dims().isVector() || g.isScalar()) {
        out.resize(g.numel());
        for (keel::usize i = 0; i < g.numel(); ++i) out[i] = g.elemAsDouble(i);
        return;
    }
    const keel::usize r = g.dims().rows();
    const keel::usize c = g.dims().cols();
    const keel::usize p = g.dims().is3D() ? g.dims().pages() : 1;
    const keel::usize pageStride = r * c;

    auto extractAlong = [&](keel::i32 dim) {
        keel::usize n = (dim == 0) ? r : (dim == 1) ? c : p;
        keel::Array<keel::f64> v(n, out.allocator());
        for (keel::usize k = 0; k < n; ++k) {
            keel::usize flat = (dim == 0) ? k
                              : (dim == 1) ? (k * r)
                              : (k * pageStride);
            v[k] = g.elemAsDouble(flat);
        }
        return v;
    };
    auto isConst = [](const keel::Array<keel::f64> &v) {
        if (v.size() < 2) return true;
        for (keel::usize i = 1; i < v.size(); ++i)
            if (v[i] != v[0]) return false;
        return true;
    };

    const keel::StringRef ax(axis);
    keel::i32 preferred = (ax == "X") ? 1 : (ax == "Y") ? 0 : (ax == "Z") ? 2 : 1;
    for (keel::i32 tries = 0; tries < 3; ++tries) {
        keel::i32 dim = (preferred + tries) % 3;
        if (dim == 2 && !g.dims().is3D()) continue;
        auto v = extractAlong(dim);
        if (!isConst(v)) {
            out = keel::move(v);
            return;
        }
    }
    out = extractAlong(preferred);
}

[[maybe_unused]] Value interp2Impl(const Value &V, const keel::f64 *xGrid, keel::usize xN,
                                   const keel::f64 *yGrid, keel::usize yN, const Value &Xq,
                                   const Value &Yq, keel::StringRef method, keel::Allocator *mr)
{
    if (V.type() == ValueType::COMPLEX)
        throw Error("interp2: complex inputs are not supported",
                     0, 0, "interp2", "", "numkit:interp2:complex");
    if (V.dims().is3D() || V.dims().ndim() > 2)
        throw Error("interp2: V must be a 2D matrix",
                     0, 0, "interp2", "", "numkit:interp2:rank");

    const keel::usize R = V.dims().rows();
    const keel::usize C = V.dims().cols();
    if (xN != C)
        throw Error("interp2: length(X) must equal cols(V)",
                     0, 0, "interp2", "", "numkit:interp2:gridSize");
    if (yN != R)
        throw Error("interp2: length(Y) must equal rows(V)",
                     0, 0, "interp2", "", "numkit:interp2:gridSize");
    validateMonotonicAscending(xGrid, C, "X");
    validateMonotonicAscending(yGrid, R, "Y");

    const stem::interp::Interp2Method m = parseInterp2Method(method, /*allowSeparable=*/true);
    if (m == stem::interp::Interp2Method::Cubic) {
        if (R < 3 || C < 3)
            throw Error("interp2: 'cubic' requires at least 3 points in each dimension",
                         0, 0, "interp2", "", "numkit:interp2:cubicSize");
        if (!stem::interp::is_uniform_grid({xGrid, C}) || !stem::interp::is_uniform_grid({yGrid, R}))
            throw Error("interp2: 'cubic' requires a uniformly-spaced grid",
                         0, 0, "interp2", "", "numkit:interp2:cubicNonUniform");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> Vd(R * C, scratch.allocator());
    if (V.type() == ValueType::DOUBLE)
        keel::copy_n(V.doubleData(), R * C, Vd.data());
    else
        for (keel::usize i = 0; i < R * C; ++i) Vd[i] = V.elemAsDouble(i);

    const auto &xd = Xq.dims();
    const auto &yd = Yq.dims();
    const bool sameShape = (xd.rows() == yd.rows() && xd.cols() == yd.cols());
    const bool xqIsVec = xd.isVector() || Xq.isScalar();
    const bool yqIsVec = yd.isVector() || Yq.isScalar();

    if (sameShape || Xq.isScalar() || Yq.isScalar()) {
        const Value &shapeRef = (Xq.numel() >= Yq.numel()) ? Xq : Yq;
        const keel::usize nq = shapeRef.numel();
        keel::Array<keel::f64> xqv(nq, scratch.allocator());
        keel::Array<keel::f64> yqv(nq, scratch.allocator());
        for (keel::usize i = 0; i < nq; ++i) {
            xqv[i] = Xq.isScalar() ? Xq.elemAsDouble(0) : Xq.elemAsDouble(i);
            yqv[i] = Yq.isScalar() ? Yq.elemAsDouble(0) : Yq.elemAsDouble(i);
        }
        auto out = Value::matrix(shapeRef.dims().rows(), shapeRef.dims().cols(), ValueType::DOUBLE, mr);
        (void)stem::interp::interp2_pointwise(keel::MatRef<keel::f64>(Vd.as_ref(), R, C),
                                      {xGrid, C}, {yGrid, R},
                                      xqv.as_ref(), yqv.as_ref(), m,
                                      {out.doubleDataMut(), nq}, scratch.allocator());
        return out;
    }

    const bool xqRow = (xd.rows() == 1), xqCol = (xd.cols() == 1);
    const bool yqRow = (yd.rows() == 1), yqCol = (yd.cols() == 1);
    if (xqIsVec && yqIsVec && ((xqRow && yqCol) || (xqCol && yqRow))) {
        const keel::usize nx = Xq.numel();
        const keel::usize ny = Yq.numel();
        keel::Array<keel::f64> xqv(nx, scratch.allocator());
        keel::Array<keel::f64> yqv(ny, scratch.allocator());
        for (keel::usize j = 0; j < nx; ++j) xqv[j] = Xq.elemAsDouble(j);
        for (keel::usize i = 0; i < ny; ++i) yqv[i] = Yq.elemAsDouble(i);
        auto out = Value::matrix(ny, nx, ValueType::DOUBLE, mr);
        (void)stem::interp::interp2_grid(keel::MatRef<keel::f64>(Vd.as_ref(), R, C),
                                 {xGrid, C}, {yGrid, R},
                                 xqv.as_ref(), yqv.as_ref(), m,
                                 keel::MutMatRef<keel::f64>({out.doubleDataMut(), nx * ny}, ny, nx),
                                 scratch.allocator());
        return out;
    }

    throw Error("interp2: Xq and Yq must have the same size",
                 0, 0, "interp2", "", "numkit:interp2:queryShape");
}

[[maybe_unused]] Value interp3Impl(const Value &V, const keel::f64 *xGrid, keel::usize xN,
                                   const keel::f64 *yGrid, keel::usize yN, const keel::f64 *zGrid,
                                   keel::usize zN, const Value &Xq, const Value &Yq,
                                   const Value &Zq, keel::StringRef method, keel::Allocator *mr)
{
    if (V.type() == ValueType::COMPLEX)
        throw Error("interp3: complex inputs are not supported",
                     0, 0, "interp3", "", "numkit:interp3:complex");
    if (!V.dims().is3D())
        throw Error("interp3: V must be a 3D array",
                     0, 0, "interp3", "", "numkit:interp3:rank");
    if (Xq.numel() != Yq.numel() || Xq.numel() != Zq.numel())
        throw Error("interp3: Xq, Yq, Zq must have the same numel",
                     0, 0, "interp3", "", "numkit:interp3:queryShape");

    const keel::usize R = V.dims().rows();
    const keel::usize C = V.dims().cols();
    const keel::usize P = V.dims().pages();
    if (xN != C || yN != R || zN != P)
        throw Error("interp3: grid lengths must equal V's dim sizes",
                     0, 0, "interp3", "", "numkit:interp3:gridSize");
    validateMonotonicAscending(xGrid, C, "X");
    validateMonotonicAscending(yGrid, R, "Y");
    validateMonotonicAscending(zGrid, P, "Z");

    const stem::interp::Interp3Method m = parseInterp3Method(method);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> Vd(scratch.allocator());
    const keel::f64 *vPtr = nullptr;
    if (V.type() == ValueType::DOUBLE) {
        vPtr = V.doubleData();
    } else {
        Vd.resize(R * C * P);
        if (V.type() == ValueType::SINGLE) {
            const keel::f32 *vs = V.singleData();
            keel::f64 *vd       = Vd.data();
            numkit::detail::parallel_for(R * C * P, 65536u,
                [=](keel::usize beg, keel::usize end) {
                    for (keel::usize i = beg; i < end; ++i)
                        vd[i] = keel::as<keel::f64>(vs[i]);
                }, numkit::detail::kElementwiseMaxWorkers);
        } else {
            for (keel::usize i = 0u; i < R * C * P; ++i) Vd[i] = V.elemAsDouble(i);
        }
        vPtr = Vd.data();
    }

    const keel::usize nq = Xq.numel();
    if (nq == 0u) return ops::createLike(Xq, ValueType::DOUBLE, mr);

    auto asDoubleRef = [&](const Value &Q, keel::Array<keel::f64> &buf) -> keel::ArrayRef<keel::f64> {
        if (Q.type() == ValueType::DOUBLE)
            return keel::ArrayRef<keel::f64>(Q.doubleData(), nq);
        buf.resize(nq);
        keel::f64 *dst = buf.data();
        if (Q.type() == ValueType::SINGLE) {
            const keel::f32 *src = Q.singleData();
            numkit::detail::parallel_for(nq, 65536u,
                [=](keel::usize beg, keel::usize end) {
                    for (keel::usize i = beg; i < end; ++i)
                        dst[i] = keel::as<keel::f64>(src[i]);
                }, numkit::detail::kElementwiseMaxWorkers);
        } else {
            for (keel::usize i = 0u; i < nq; ++i) dst[i] = Q.elemAsDouble(i);
        }
        return buf.as_ref();
    };

    keel::Array<keel::f64> xqv(scratch.allocator());
    keel::Array<keel::f64> yqv(scratch.allocator());
    keel::Array<keel::f64> zqv(scratch.allocator());
    const keel::ArrayRef<keel::f64> xqRef = asDoubleRef(Xq, xqv);
    const keel::ArrayRef<keel::f64> yqRef = asDoubleRef(Yq, yqv);
    const keel::ArrayRef<keel::f64> zqRef = asDoubleRef(Zq, zqv);

    Value out          = ops::createLikeUninit(Xq, ValueType::DOUBLE, mr);
    keel::f64 *outData = out.doubleDataMut();
    const keel::VolRef<keel::f64> volRef({vPtr, R * C * P}, R, C, P);
    const keel::ArrayRef<keel::f64> xgRef(xGrid, C);
    const keel::ArrayRef<keel::f64> ygRef(yGrid, R);
    const keel::ArrayRef<keel::f64> zgRef(zGrid, P);

    numkit::detail::parallel_for(nq, 8192u,
        [=](keel::usize beg, keel::usize end) {
            const keel::usize len = end - beg;
            (void)stem::interp::interp3_pointwise(
                volRef, xgRef, ygRef, zgRef,
                keel::ArrayRef<keel::f64>(xqRef.data() + beg, len),
                keel::ArrayRef<keel::f64>(yqRef.data() + beg, len),
                keel::ArrayRef<keel::f64>(zqRef.data() + beg, len),
                m, keel::MutArrayRef<keel::f64>(outData + beg, len));
        });
    return out;
}

} // namespace

} // namespace numkit::builtin
