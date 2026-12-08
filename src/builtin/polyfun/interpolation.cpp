// toolboxes/builtin/src/math/interpolation/interp.cpp
//
// 1-D / 2-D / 3-D interpolation. polyfit / polyval moved to
// math/elementary/polynomials.cpp; trapz to math/integration/integration.cpp.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>
#include <stem/interp.h>
#include <numkit/builtin/polyfun.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <numkit/ops/helpers.hpp>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/ops/reductions.hpp>

#include "interp_detail.hpp"

namespace numkit::builtin {

// ── Internal algorithm helpers ────────────────────────────────────────

namespace {

inline keel::Array<keel::f64> interpSpline(const keel::f64 *x, const keel::f64 *y, keel::usize n,
                                           const keel::f64 *xq, keel::usize nq, keel::Allocator *mr)
{
    keel::Array<keel::f64> yq(nq, mr);
    const stem::interp::Interp1Options opts{stem::interp::Interp1Method::Spline,
                                            stem::interp::ExtrapMode::Default, 0.0};
    (void)stem::interp::interp1({x, n}, {y, n}, {xq, nq}, opts, {yq.data(), nq}, mr);
    return yq;
}

inline keel::Array<keel::f64> interpPchip(const keel::f64 *x, const keel::f64 *y, keel::usize n,
                                          const keel::f64 *xq, keel::usize nq, keel::Allocator *mr)
{
    keel::Array<keel::f64> yq(nq, mr);
    const stem::interp::Interp1Options opts{stem::interp::Interp1Method::Pchip,
                                            stem::interp::ExtrapMode::Default, 0.0};
    (void)stem::interp::interp1({x, n}, {y, n}, {xq, nq}, opts, {yq.data(), nq}, mr);
    return yq;
}

inline keel::Array<keel::f64> interpMakima(const keel::f64 *x, const keel::f64 *y, keel::usize n,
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

inline Value packInterpResult(const keel::f64 *yq, keel::usize nq, const Value &xq, keel::Allocator *mr)
{
    const bool isRow = xq.dims().rows() == 1;
    auto r = isRow ? Value::matrix(1, nq, ValueType::DOUBLE, mr)
                   : Value::matrix(nq, 1, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < nq; ++i)
        r.doubleDataMut()[i] = yq[i];
    return r;
}

stem::interp::Interp1Method parseInterp1Method(keel::StringRef method)
{
    if (method.empty() || method.equals_ignore_ascii_case("linear"))   return stem::interp::Interp1Method::Linear;
    if (method.equals_ignore_ascii_case("nearest"))                   return stem::interp::Interp1Method::Nearest;
    if (method.equals_ignore_ascii_case("previous"))                  return stem::interp::Interp1Method::Previous;
    if (method.equals_ignore_ascii_case("next"))                      return stem::interp::Interp1Method::Next;
    if (method.equals_ignore_ascii_case("spline"))                    return stem::interp::Interp1Method::Spline;
    if (method.equals_ignore_ascii_case("pchip"))                     return stem::interp::Interp1Method::Pchip;
    if (method.equals_ignore_ascii_case("makima"))                    return stem::interp::Interp1Method::Makima;
    if (method.equals_ignore_ascii_case("cubic") || method.equals_ignore_ascii_case("v5cubic"))
        return stem::interp::Interp1Method::Cubic;
    throw Error(keel::format("interp1: unknown method '{}'", method),
                 0, 0, "interp1", "", "numkit:interp1:badMethod");
}

stem::interp::ExtrapMode toKeelExtrap(detail::Interp1Extrap mode) noexcept
{
    switch (mode) {
    case detail::Interp1Extrap::Default: return stem::interp::ExtrapMode::Default;
    case detail::Interp1Extrap::Method:  return stem::interp::ExtrapMode::Method;
    case detail::Interp1Extrap::Const:   return stem::interp::ExtrapMode::Constant;
    }
    return stem::interp::ExtrapMode::Default;
}

template <typename ElemT>
inline ElemT makeInterpScalar(keel::f64 v) noexcept
{
    if constexpr (keel::IsSame<ElemT, keel::c64>) return keel::c64(v, 0.0);
    else return static_cast<ElemT>(v);
}

// Fast O(1) uniform-ascending-grid interpolation for Linear / Nearest / Previous / Next
// across DOUBLE, SINGLE, and COMPLEX.
template <typename ElemT>
void runUniformInterp1Cols(const keel::f64 *xd, keel::usize n, keel::f64 invStep,
                           const ElemT *yd, keel::usize yStride,
                           const keel::f64 *xqd, keel::usize nq,
                           stem::interp::Interp1Method km, detail::Interp1Extrap mode, keel::f64 fill,
                           ElemT *od, keel::usize oStride, keel::usize numCols) noexcept
{
    const keel::f64 x0     = xd[0];
    const keel::f64 xEnd   = xd[n - 1u];
    const ElemT nanVal     = []() noexcept -> ElemT {
        if constexpr (keel::IsSame<ElemT, keel::c64>) return keel::c64(keel::kNaN, keel::kNaN);
        else if constexpr (keel::IsSame<ElemT, keel::f32>) return keel::kNaNF;
        else return keel::kNaN;
    }();
    const ElemT constFill  = (mode == detail::Interp1Extrap::Const) ? makeInterpScalar<ElemT>(fill) : nanVal;
    const keel::usize maxI = n - 2u;

    auto evalColRange = [&](keel::usize q0, keel::usize q1, keel::usize c0, keel::usize c1) noexcept {
        for (keel::usize col = c0; col < c1; ++col) {
            const ElemT * __restrict yCol = yd + col * yStride;
            ElemT * __restrict oCol       = od + col * oStride;
            if (km == stem::interp::Interp1Method::Linear) {
                for (keel::usize k = q0; k < q1; ++k) {
                    const keel::f64 q = xqd[k];
                    if (keel::is_nan(q)) {
                        oCol[k] = nanVal;
                        continue;
                    }
                    if (q < x0 || q > xEnd) {
                        if (mode == detail::Interp1Extrap::Method) {
                            const keel::usize idx = (q < x0) ? 0u : maxI;
                            const keel::f64 t = (q - xd[idx]) / (xd[idx + 1u] - xd[idx]);
                            if constexpr (keel::IsSame<ElemT, keel::f32>) {
                                const keel::f64 v0 = keel::as<keel::f64>(yCol[idx]);
                                const keel::f64 v1 = keel::as<keel::f64>(yCol[idx + 1u]);
                                oCol[k] = keel::as<keel::f32>(v0 + (v1 - v0) * t);
                            } else {
                                oCol[k] = yCol[idx] + (yCol[idx + 1u] - yCol[idx]) * t;
                            }
                        } else {
                            oCol[k] = constFill;
                        }
                        continue;
                    }
                    if (q == xEnd) {
                        oCol[k] = yCol[n - 1u];
                        continue;
                    }
                    const keel::f64 u = (q - x0) * invStep;
                    keel::usize idx = (u <= 0.0) ? 0u : keel::min<keel::usize>(keel::as<keel::usize>(u), maxI);
                    if (q < xd[idx] && idx > 0u) --idx;
                    else if (q > xd[idx + 1u] && idx < maxI) ++idx;
                    const keel::f64 t = (q - xd[idx]) / (xd[idx + 1u] - xd[idx]);
                    if constexpr (keel::IsSame<ElemT, keel::f32>) {
                        const keel::f64 v0 = keel::as<keel::f64>(yCol[idx]);
                        const keel::f64 v1 = keel::as<keel::f64>(yCol[idx + 1u]);
                        oCol[k] = keel::as<keel::f32>(v0 + (v1 - v0) * t);
                    } else {
                        oCol[k] = yCol[idx] + (yCol[idx + 1u] - yCol[idx]) * t;
                    }
                }
            } else if (km == stem::interp::Interp1Method::Nearest) {
                for (keel::usize k = q0; k < q1; ++k) {
                    const keel::f64 q = xqd[k];
                    if (keel::is_nan(q)) { oCol[k] = nanVal; continue; }
                    if (q < x0 || q > xEnd) {
                        oCol[k] = (mode == detail::Interp1Extrap::Method) ? ((q < x0) ? yCol[0] : yCol[n - 1u]) : constFill;
                        continue;
                    }
                    if (q == xEnd) { oCol[k] = yCol[n - 1u]; continue; }
                    const keel::f64 u = (q - x0) * invStep;
                    keel::usize idx = (u <= 0.0) ? 0u : keel::min<keel::usize>(keel::as<keel::usize>(u), maxI);
                    if (q < xd[idx] && idx > 0u) --idx;
                    else if (q > xd[idx + 1u] && idx < maxI) ++idx;
                    const keel::f64 mid = 0.5 * (xd[idx] + xd[idx + 1u]);
                    oCol[k] = (q >= mid) ? yCol[idx + 1u] : yCol[idx];
                }
            } else if (km == stem::interp::Interp1Method::Previous) {
                for (keel::usize k = q0; k < q1; ++k) {
                    const keel::f64 q = xqd[k];
                    if (keel::is_nan(q)) { oCol[k] = nanVal; continue; }
                    if (q < x0) { oCol[k] = (mode == detail::Interp1Extrap::Const) ? constFill : nanVal; continue; }
                    if (q > xEnd) { oCol[k] = (mode == detail::Interp1Extrap::Method) ? yCol[n - 1u] : constFill; continue; }
                    if (q == xEnd) { oCol[k] = yCol[n - 1u]; continue; }
                    const keel::f64 u = (q - x0) * invStep;
                    keel::usize idx = (u <= 0.0) ? 0u : keel::min<keel::usize>(keel::as<keel::usize>(u), maxI);
                    if (q < xd[idx] && idx > 0u) --idx;
                    else if (q >= xd[idx + 1u] && idx < maxI) ++idx;
                    oCol[k] = (q >= xd[idx + 1u]) ? yCol[idx + 1u] : yCol[idx];
                }
            } else {
                for (keel::usize k = q0; k < q1; ++k) {
                    const keel::f64 q = xqd[k];
                    if (keel::is_nan(q)) { oCol[k] = nanVal; continue; }
                    if (q > xEnd) { oCol[k] = (mode == detail::Interp1Extrap::Const) ? constFill : nanVal; continue; }
                    if (q < x0) { oCol[k] = (mode == detail::Interp1Extrap::Method) ? yCol[0] : constFill; continue; }
                    if (q == x0) { oCol[k] = yCol[0]; continue; }
                    const keel::f64 u = (q - x0) * invStep;
                    keel::usize idx = (u <= 0.0) ? 0u : keel::min<keel::usize>(keel::as<keel::usize>(u), maxI);
                    if (q < xd[idx] && idx > 0u) --idx;
                    else if (q > xd[idx + 1u] && idx < maxI) ++idx;
                    oCol[k] = (q == xd[idx]) ? yCol[idx] : yCol[idx + 1u];
                }
            }
        }
    };

    if (numCols >= 2u && numCols * nq >= 16384u) {
        numkit::detail::parallel_for(numCols, 1u,
            [&](keel::usize c0, keel::usize c1) { evalColRange(0u, nq, c0, c1); });
    } else if (numCols == 1u && nq >= 16384u) {
        numkit::detail::parallel_for(nq, 8192u,
            [&](keel::usize q0, keel::usize q1) { evalColRange(q0, q1, 0u, 1u); });
    } else {
        evalColRange(0u, nq, 0u, numCols);
    }
}

Value allocInterpVectorResult(const Value &xq, keel::usize nq, ValueType vt, keel::Allocator *mr)
{
    if (!xq.dims().is3D() && xq.dims().ndim() <= 2 && (xq.dims().isVector() || xq.isScalar())) {
        const bool isRow = (xq.dims().rows() == 1u);
        return isRow ? Value::matrixUninit(1u, nq, vt, mr)
                     : Value::matrixUninit(nq, 1u, vt, mr);
    }
    return ops::createForDimsUninit(xq.dims(), vt, mr);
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

void readGridAxis(const Value &g, keel::Array<keel::f64> &out, const char *axis)
{
    keel::ArenaTemp scratch = keel::get_scratch(out.allocator());
    const keel::ArrayRef<keel::f64> gv = g.viewDouble(scratch);
    if (g.dims().isVector() || g.isScalar()) {
        out.resize(gv.size());
        if (!gv.empty())
            keel::copy_n(gv.data(), gv.size(), out.data());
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
            v[k] = gv[flat];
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

Value interp2Impl(const Value &V, const keel::f64 *xGrid, keel::usize xN,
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
    const keel::ArrayRef<keel::f64> Vv = V.viewDouble(scratch);

    const auto &xd = Xq.dims();
    const auto &yd = Yq.dims();
    const bool sameShape = (xd.rows() == yd.rows() && xd.cols() == yd.cols());
    const bool xqIsVec = xd.isVector() || Xq.isScalar();
    const bool yqIsVec = yd.isVector() || Yq.isScalar();

    if (sameShape || Xq.isScalar() || Yq.isScalar()) {
        const Value &shapeRef = (Xq.numel() >= Yq.numel()) ? Xq : Yq;
        const keel::usize nq = shapeRef.numel();
        keel::Array<keel::f64> xqFill(scratch.allocator()), yqFill(scratch.allocator());
        auto getQueryRef = [&](const Value &Q, keel::Array<keel::f64> &fillBuf) -> keel::ArrayRef<keel::f64> {
            if (Q.isScalar() && nq > 1u) {
                fillBuf.assign(nq, Q.toScalar());
                return fillBuf.as_ref();
            }
            return Q.viewDouble(scratch);
        };
        const keel::ArrayRef<keel::f64> xqv = getQueryRef(Xq, xqFill);
        const keel::ArrayRef<keel::f64> yqv = getQueryRef(Yq, yqFill);
        auto out = Value::matrix(shapeRef.dims().rows(), shapeRef.dims().cols(), ValueType::DOUBLE, mr);
        (void)stem::interp::interp2_pointwise(keel::MatRef<keel::f64>(Vv, R, C),
                                      {xGrid, C}, {yGrid, R},
                                      xqv, yqv, m,
                                      {out.doubleDataMut(), nq}, scratch.allocator());
        return out;
    }

    const bool xqRow = (xd.rows() == 1), xqCol = (xd.cols() == 1);
    const bool yqRow = (yd.rows() == 1), yqCol = (yd.cols() == 1);
    if (xqIsVec && yqIsVec && ((xqRow && yqCol) || (xqCol && yqRow))) {
        const keel::usize nx = Xq.numel();
        const keel::usize ny = Yq.numel();
        const keel::ArrayRef<keel::f64> xqv = Xq.viewDouble(scratch);
        const keel::ArrayRef<keel::f64> yqv = Yq.viewDouble(scratch);
        auto out = Value::matrix(ny, nx, ValueType::DOUBLE, mr);
        (void)stem::interp::interp2_grid(keel::MatRef<keel::f64>(Vv, R, C),
                                 {xGrid, C}, {yGrid, R},
                                 xqv, yqv, m,
                                 keel::MutMatRef<keel::f64>({out.doubleDataMut(), nx * ny}, ny, nx),
                                 scratch.allocator());
        return out;
    }

    throw Error("interp2: Xq and Yq must have the same size",
                 0, 0, "interp2", "", "numkit:interp2:queryShape");
}

Value interp3Impl(const Value &V, const keel::f64 *xGrid, keel::usize xN,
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
    if (V.type() == ValueType::SINGLE) {
        const keel::usize total = R * C * P;
        Vd.resize(total);
        keel::vmath::convert<keel::f32, keel::f64>(V.singleData(), Vd.data(), total);
        vPtr = Vd.data();
    } else {
        vPtr = V.viewDouble(scratch).data();
    }

    const keel::usize nq = Xq.numel();
    if (nq == 0u) return ops::createLike(Xq, ValueType::DOUBLE, mr);

    const keel::ArrayRef<keel::f64> xqRef = Xq.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> yqRef = Yq.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> zqRef = Zq.viewDouble(scratch);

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

namespace detail {

Value interp1Dispatch(const Value &x, const Value &y, const Value &xq,
                      keel::StringRef method, Interp1Extrap mode,
                      keel::f64 fill, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    const keel::usize nq = xq.numel();

    if (n < 2)
        throw Error("interp1: need at least 2 data points",
                     0, 0, "interp1", "", "numkit:interp1:tooFewPoints");

    const stem::interp::Interp1Method km = parseInterp1Method(method);
    const stem::interp::ExtrapMode ke    = toKeelExtrap(mode);
    const stem::interp::Interp1Options opts{km, ke, fill};

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv  = x.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> xqv = xq.viewDouble(scratch);
    const keel::f64 *xd  = xv.data();
    const keel::f64 *xqd = xqv.data();

    const bool yIsVector = y.dims().isVector() || y.isScalar();
    keel::usize yc = 1u;
    if (yIsVector) {
        if (n != y.numel())
            throw Error("interp1: x and y must have same length",
                         0, 0, "interp1", "", "numkit:interp1:lengthMismatch");
    } else {
        if (y.dims().ndim() > 2)
            throw Error("interp1: N-D Y arrays are not supported in this "
                        "revision (vector or 2-D matrix only)",
                         0, 0, "interp1", "", "numkit:interp1:ndY");
        const keel::usize yr = keel::as<keel::usize>(y.dims().dim(0));
        yc = keel::as<keel::usize>(y.dims().dim(1));
        if (yr != n)
            throw Error("interp1: for a matrix Y, size(Y,1) must equal length(X)",
                         0, 0, "interp1", "", "numkit:interp1:lengthMismatch");
    }

    const bool outSingle = (x.type() == ValueType::SINGLE || y.type() == ValueType::SINGLE
                            || xq.type() == ValueType::SINGLE || y.isSingleComplex());
    const bool isLocalPiecewise = (km == stem::interp::Interp1Method::Linear
                                   || km == stem::interp::Interp1Method::Nearest
                                   || km == stem::interp::Interp1Method::Previous
                                   || km == stem::interp::Interp1Method::Next);

    const keel::ArrayRef<keel::f64> xGridRef(xd, n);
    keel::f64 invStep = 0.0;
    bool uniformAsc = false;
    if (isLocalPiecewise && stem::interp::is_strictly_increasing(xGridRef)
        && stem::interp::is_uniform_grid(xGridRef)) {
        const keel::f64 step = (xd[n - 1u] - xd[0]) / keel::as<keel::f64>(n - 1u);
        invStep = 1.0 / step;
        uniformAsc = (step > 0.0) && keel::is_finite(step) && keel::is_finite(invStep);
    }

    auto makeOut = [&](ValueType vt) -> Value {
        Value o = yIsVector ? allocInterpVectorResult(xq, nq, vt, mr)
                            : Value::matrixUninit(nq, yc, vt, mr);
        if (vt == ValueType::COMPLEX && outSingle)
            o.setSingleComplex(true);
        return o;
    };

    if (nq == 0u)
        return makeOut(y.isComplex() ? ValueType::COMPLEX : (outSingle ? ValueType::SINGLE : ValueType::DOUBLE));

    if (uniformAsc) {
        if (y.isComplex()) {
            Value out = makeOut(ValueType::COMPLEX);
            runUniformInterp1Cols<keel::c64>(xd, n, invStep, y.complexData(), n,
                                             xqd, nq, km, mode, fill,
                                             out.complexDataMut(), nq, yc);
            return out;
        }
        if (outSingle && y.type() == ValueType::SINGLE) {
            Value out = makeOut(ValueType::SINGLE);
            runUniformInterp1Cols<keel::f32>(xd, n, invStep, y.singleData(), n,
                                             xqd, nq, km, mode, fill,
                                             out.singleDataMut(), nq, yc);
            return out;
        }
        if (y.type() == ValueType::DOUBLE && !outSingle) {
            Value out = makeOut(ValueType::DOUBLE);
            runUniformInterp1Cols<keel::f64>(xd, n, invStep, y.doubleData(), n,
                                             xqd, nq, km, mode, fill,
                                             out.doubleDataMut(), nq, yc);
            return out;
        }
    }

    if (y.isComplex()) {
        Value out = makeOut(ValueType::COMPLEX);
        const keel::c64 *ycPtr = y.complexData();
        keel::c64 *od          = out.complexDataMut();
        auto runCxCol = [&](keel::usize c0, keel::usize c1, keel::Allocator *sAlloc) {
            keel::Array<keel::f64> yr(n, sAlloc), yi(n, sAlloc), rr(nq, sAlloc), ri(nq, sAlloc);
            for (keel::usize j = c0; j < c1; ++j) {
                const keel::c64 *srcCol = ycPtr + j * n;
                for (keel::usize i = 0u; i < n; ++i) {
                    yr[i] = srcCol[i].real();
                    yi[i] = srcCol[i].imag();
                }
                (void)stem::interp::interp1({xd, n}, {yr.data(), n}, {xqd, nq}, opts, {rr.data(), nq}, sAlloc);
                (void)stem::interp::interp1({xd, n}, {yi.data(), n}, {xqd, nq}, opts, {ri.data(), nq}, sAlloc);
                keel::c64 *dstCol = od + j * nq;
                for (keel::usize k = 0u; k < nq; ++k)
                    dstCol[k] = keel::c64(rr[k], ri[k]);
            }
        };
        if (yc >= 2u && yc * nq >= 4096u) {
            numkit::detail::parallel_for(yc, 1u, [&](keel::usize c0, keel::usize c1) {
                keel::ArenaTemp ws = keel::get_scratch();
                runCxCol(c0, c1, ws.allocator());
            });
        } else {
            runCxCol(0u, yc, scratch.allocator());
        }
        return out;
    }

    if (outSingle) {
        Value out = makeOut(ValueType::SINGLE);
        keel::f32 *od = out.singleDataMut();
        const keel::ArrayRef<keel::f64> yv =
            (y.type() == ValueType::SINGLE) ? keel::ArrayRef<keel::f64>{} : y.viewDouble(scratch);
        auto runF32Col = [&](keel::usize c0, keel::usize c1, keel::Allocator *sAlloc) {
            keel::Array<keel::f64> yd64(sAlloc), o64(nq, sAlloc);
            if (y.type() == ValueType::SINGLE) yd64.resize(n);
            for (keel::usize j = c0; j < c1; ++j) {
                const keel::f64 *yColPtr = nullptr;
                if (y.type() == ValueType::SINGLE) {
                    keel::vmath::convert<keel::f32, keel::f64>(y.singleData() + j * n, yd64.data(), n);
                    yColPtr = yd64.data();
                } else {
                    yColPtr = yv.data() + j * n;
                }
                (void)stem::interp::interp1({xd, n}, {yColPtr, n}, {xqd, nq}, opts, {o64.data(), nq}, sAlloc);
                keel::vmath::convert<keel::f64, keel::f32>(o64.data(), od + j * nq, nq);
            }
        };
        if (yc >= 2u && yc * nq >= 4096u) {
            numkit::detail::parallel_for(yc, 1u, [&](keel::usize c0, keel::usize c1) {
                keel::ArenaTemp ws = keel::get_scratch();
                runF32Col(c0, c1, ws.allocator());
            });
        } else {
            runF32Col(0u, yc, scratch.allocator());
        }
        return out;
    }

    const keel::ArrayRef<keel::f64> yv = y.viewDouble(scratch);
    const keel::f64 *yd = yv.data();
    Value out = makeOut(ValueType::DOUBLE);
    keel::f64 *od = out.doubleDataMut();
    if (yc >= 2u && yc * nq >= 4096u) {
        numkit::detail::parallel_for(yc, 1u, [&](keel::usize c0, keel::usize c1) {
            keel::ArenaTemp ws = keel::get_scratch();
            for (keel::usize j = c0; j < c1; ++j) {
                (void)stem::interp::interp1({xd, n}, {yd + j * n, n}, {xqd, nq}, opts,
                                            {od + j * nq, nq}, ws.allocator());
            }
        });
    } else {
        for (keel::usize j = 0u; j < yc; ++j) {
            (void)stem::interp::interp1({xd, n}, {yd + j * n, n}, {xqd, nq}, opts,
                                        {od + j * nq, nq}, scratch.allocator());
        }
    }
    return out;
}

} // namespace detail


// ── interp1 ───────────────────────────────────────────────────────────
Value interp1(const Value &x, const Value &y, const Value &xq, keel::StringRef method, keel::Allocator *mr)
{
    // Public typed entry point: reference engine's default extrapolation policy
    // (NaN out-of-range except for spline/pchip/makima).
    return detail::interp1Dispatch(x, y, xq, method, detail::Interp1Extrap::Default,
                                   keel::kNaN, mr);
}

// ── interp2 ───────────────────────────────────────────────────────────

Value interp2(const Value &V, const Value &Xq, const Value &Yq, keel::StringRef method, keel::Allocator *mr)
{
    if (V.dims().is3D() || V.dims().ndim() > 2)
        throw Error("interp2: V must be a 2D matrix",
                     0, 0, "interp2", "", "numkit:interp2:rank");
    const keel::usize R = V.dims().rows();
    const keel::usize C = V.dims().cols();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xGrid = keel::Array<keel::f64>(C, scratch.allocator());
    auto yGrid = keel::Array<keel::f64>(R, scratch.allocator());
    for (keel::usize i = 0; i < C; ++i) xGrid[i] = keel::as<keel::f64>(i + 1);
    for (keel::usize i = 0; i < R; ++i) yGrid[i] = keel::as<keel::f64>(i + 1);
    return interp2Impl(V, xGrid.data(), xGrid.size(), yGrid.data(), yGrid.size(), Xq, Yq, method, mr);
}

Value interp2(const Value &X, const Value &Y, const Value &V, const Value &Xq, const Value &Yq, keel::StringRef method, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> xGrid(scratch.allocator()), yGrid(scratch.allocator());
    readGridAxis(X, xGrid, "X");
    readGridAxis(Y, yGrid, "Y");
    return interp2Impl(V, xGrid.data(), xGrid.size(), yGrid.data(), yGrid.size(), Xq, Yq, method, mr);
}

// ── interp3 ───────────────────────────────────────────────────────────

Value interp3(const Value &V, const Value &Xq, const Value &Yq, const Value &Zq, keel::StringRef method, keel::Allocator *mr)
{
    if (!V.dims().is3D())
        throw Error("interp3: V must be a 3D array",
                     0, 0, "interp3", "", "numkit:interp3:rank");
    const keel::usize R = V.dims().rows();
    const keel::usize C = V.dims().cols();
    const keel::usize P = V.dims().pages();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xGrid = keel::Array<keel::f64>(C, scratch.allocator());
    auto yGrid = keel::Array<keel::f64>(R, scratch.allocator());
    auto zGrid = keel::Array<keel::f64>(P, scratch.allocator());
    for (keel::usize i = 0; i < C; ++i) xGrid[i] = keel::as<keel::f64>(i + 1);
    for (keel::usize i = 0; i < R; ++i) yGrid[i] = keel::as<keel::f64>(i + 1);
    for (keel::usize i = 0; i < P; ++i) zGrid[i] = keel::as<keel::f64>(i + 1);
    return interp3Impl(V, xGrid.data(), xGrid.size(), yGrid.data(), yGrid.size(), zGrid.data(), zGrid.size(), Xq, Yq, Zq, method, mr);
}

Value interp3(const Value &X, const Value &Y, const Value &Z, const Value &V, const Value &Xq, const Value &Yq, const Value &Zq, keel::StringRef method, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> xGrid(scratch.allocator()), yGrid(scratch.allocator()),
                        zGrid(scratch.allocator());
    readGridAxis(X, xGrid, "X");
    readGridAxis(Y, yGrid, "Y");
    readGridAxis(Z, zGrid, "Z");
    return interp3Impl(V, xGrid.data(), xGrid.size(), yGrid.data(), yGrid.size(), zGrid.data(), zGrid.size(), Xq, Yq, Zq, method, mr);
}

// ── spline ────────────────────────────────────────────────────────────
Value spline(const Value &x, const Value &y, const Value &xq, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (n != y.numel())
        throw Error("spline: x and y must have same length",
                     0, 0, "spline", "", "numkit:spline:lengthMismatch");
    if (n < 2)
        throw Error("spline: need at least 2 data points",
                     0, 0, "spline", "", "numkit:spline:tooFewPoints");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto yq = interpSpline(x.doubleData(), y.doubleData(), n, xq.doubleData(), xq.numel(), scratch.allocator());
    return packInterpResult(yq.data(), yq.size(), xq, mr);
}

// ── pchip ─────────────────────────────────────────────────────────────
Value pchip(const Value &x, const Value &y, const Value &xq, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (n != y.numel())
        throw Error("pchip: x and y must have same length",
                     0, 0, "pchip", "", "numkit:pchip:lengthMismatch");
    if (n < 2)
        throw Error("pchip: need at least 2 data points",
                     0, 0, "pchip", "", "numkit:pchip:tooFewPoints");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto yq = interpPchip(x.doubleData(), y.doubleData(), n, xq.doubleData(), xq.numel(), scratch.allocator());
    return packInterpResult(yq.data(), yq.size(), xq, mr);
}

// ── makima (modified Akima) ───────────────────────────────────────────
//
// Same call shape as pchip / spline. v1 supports the explicit 3-arg
// form `yi = makima(x, y, xq)`; the 2-arg pp-form is a documented gap.
Value makima(const Value &x, const Value &y, const Value &xq,
             keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (n != y.numel())
        throw Error("makima: x and y must have same length",
                     0, 0, "makima", "", "numkit:makima:lengthMismatch");
    if (n < 2)
        throw Error("makima: need at least 2 data points",
                     0, 0, "makima", "", "numkit:makima:tooFewPoints");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto yq = interpMakima(x.doubleData(), y.doubleData(), n,
                            xq.doubleData(), xq.numel(), scratch.allocator());
    return packInterpResult(yq.data(), yq.size(), xq, mr);
}

} // namespace numkit::builtin
