// math/src/geom/geom.cpp
//
// Computational-geometry Value adapters delegating to stem::geom (<stem/geom.h>).

#include <keel/arena.h>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <stem/geom.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/builtin/polyfun.hpp>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>


namespace numkit::builtin {

namespace {

keel::Array<keel::f64> toDoubleArray(const Value &v, keel::Allocator *alloc)
{
    const keel::usize n = v.numel();
    keel::Array<keel::f64> out(n, alloc);
    if (v.type() == ValueType::DOUBLE && n > 0) {
        keel::copy_n(v.doubleData(), n, out.data());
    } else {
        for (keel::usize i = 0; i < n; ++i) out[i] = v.elemAsDouble(i);
    }
    return out;
}

} // namespace

// ── polyarea ─────────────────────────────────────────────────────────

Value polyarea(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (y.numel() != n)
        throw Error("polyarea: x and y must have the same numel",
                     0, 0, "polyarea", "", "numkit:polyarea:shape");
    if (n < 3)
        return Value::scalar(0.0, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xd = toDoubleArray(x, scratch.allocator());
    auto yd = toDoubleArray(y, scratch.allocator());
    const auto res = stem::geom::polyarea(xd.as_ref(), yd.as_ref());
    return Value::scalar(res.value_or(0.0), mr);
}

// ── inpolygon ────────────────────────────────────────────────────────

Value inpolygon(const Value &xq, const Value &yq, const Value &xv,
                const Value &yv, keel::Allocator *mr)
{
    if (xq.numel() != yq.numel())
        throw Error("inpolygon: xq and yq must have the same numel",
                     0, 0, "inpolygon", "", "numkit:inpolygon:queryShape");
    if (xv.numel() != yv.numel())
        throw Error("inpolygon: xv and yv must have the same numel",
                     0, 0, "inpolygon", "", "numkit:inpolygon:polyShape");
    const keel::usize nQ = xq.numel();
    auto out = Value::matrix(xq.dims().rows(), xq.dims().cols(), ValueType::LOGICAL, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xqd = toDoubleArray(xq, scratch.allocator());
    auto yqd = toDoubleArray(yq, scratch.allocator());
    auto xvd = toDoubleArray(xv, scratch.allocator());
    auto yvd = toDoubleArray(yv, scratch.allocator());
    (void)stem::geom::inpolygon(xqd.as_ref(), yqd.as_ref(), xvd.as_ref(), yvd.as_ref(),
                    keel::MutArrayRef<keel::u8>(out.logicalDataMut(), nQ));
    return out;
}

// ── convhull ─────────────────────────────────────────────────────────

Value convhull(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (y.numel() != n)
        throw Error("convhull: x and y must have the same numel",
                     0, 0, "convhull", "", "numkit:convhull:shape");
    if (n < 3) {
        auto out = Value::matrix(n + 1, 1, ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        for (keel::usize i = 0; i < n; ++i) dst[i] = keel::as<keel::f64>(i + 1);
        dst[n] = 1.0;
        return out;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xd = toDoubleArray(x, scratch.allocator());
    auto yd = toDoubleArray(y, scratch.allocator());
    auto hullRes = stem::geom::convhull(xd.as_ref(), yd.as_ref(), scratch.allocator());
    keel::Array<keel::usize> hull = hullRes.is_ok()
        ? keel::move(*hullRes)
        : keel::Array<keel::usize>(scratch.allocator());
    auto out = Value::matrix(hull.size(), 1, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize i = 0; i < hull.size(); ++i)
        dst[i] = keel::as<keel::f64>(hull[i] + 1);
    return out;
}

// ── boundary ─────────────────────────────────────────────────────────

Value boundary(const Value &x, const Value &y, keel::f64 shrink, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (y.numel() != n)
        throw Error("boundary: x and y must have the same numel",
                     0, 0, "boundary", "", "numkit:boundary:shape");
    if (n < 4)
        return convhull(x, y, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xd = toDoubleArray(x, scratch.allocator());
    auto yd = toDoubleArray(y, scratch.allocator());
    auto polyRes = stem::geom::boundary(xd.as_ref(), yd.as_ref(), shrink, scratch.allocator());
    keel::Array<keel::usize> poly = polyRes.is_ok()
        ? keel::move(*polyRes)
        : keel::Array<keel::usize>(scratch.allocator());
    auto out = Value::matrix(poly.size(), 1, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize i = 0; i < poly.size(); ++i)
        dst[i] = keel::as<keel::f64>(poly[i] + 1);
    return out;
}

// ── delaunay ─────────────────────────────────────────────────────────

Value delaunay(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (y.numel() != n)
        throw Error("delaunay: x and y must have the same numel",
                     0, 0, "delaunay", "", "numkit:delaunay:shape");
    if (n < 3)
        return Value::matrix(0, 3, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xd = toDoubleArray(x, scratch.allocator());
    auto yd = toDoubleArray(y, scratch.allocator());
    auto trisRes = stem::geom::delaunay(xd.as_ref(), yd.as_ref(), scratch.allocator());
    keel::Array<stem::geom::Triangle> tris = trisRes.is_ok()
        ? keel::move(*trisRes)
        : keel::Array<stem::geom::Triangle>(scratch.allocator());
    const keel::usize M = tris.size();
    auto out = Value::matrix(M, 3, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize i = 0; i < M; ++i) {
        dst[0 * M + i] = keel::as<keel::f64>(tris[i].v0 + 1);
        dst[1 * M + i] = keel::as<keel::f64>(tris[i].v1 + 1);
        dst[2 * M + i] = keel::as<keel::f64>(tris[i].v2 + 1);
    }
    return out;
}

// ── griddata (2-D) ───────────────────────────────────────────────────

Value griddata(const Value &x, const Value &y, const Value &v,
               const Value &xqIn, const Value &yqIn, keel::StringRef methodIn,
               keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (y.numel() != n || v.numel() != n)
        throw Error("griddata: x, y, v must have the same numel",
                     0, 0, "griddata", "", "numkit:griddata:shape");

    stem::geom::ScatteredMethod method = stem::geom::ScatteredMethod::Linear;
    if (methodIn.empty() || methodIn.equals_ignore_ascii_case("linear")) {
        method = stem::geom::ScatteredMethod::Linear;
    } else if (methodIn.equals_ignore_ascii_case("nearest")) {
        method = stem::geom::ScatteredMethod::Nearest;
    } else if (methodIn.equals_ignore_ascii_case("v4")) {
        method = stem::geom::ScatteredMethod::BiharmonicV4;
    } else if (methodIn.equals_ignore_ascii_case("natural")) {
        method = stem::geom::ScatteredMethod::Natural;
    } else if (methodIn.equals_ignore_ascii_case("cubic")) {
        method = stem::geom::ScatteredMethod::Cubic;
    } else {
        throw Error(keel::format("griddata: unknown method '{}'", methodIn),
                     0, 0, "griddata", "", "numkit:griddata:badMethod");
    }

    Value xqExpanded, yqExpanded;
    const bool bothVectors = xqIn.dims().isVector() && yqIn.dims().isVector();
    const bool diffOrient  = (xqIn.dims().rows() == 1) != (yqIn.dims().rows() == 1);
    if (bothVectors && (xqIn.numel() != yqIn.numel() || (diffOrient && xqIn.numel() > 1))) {
        const keel::usize rows = yqIn.numel();
        const keel::usize cols = xqIn.numel();
        xqExpanded = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
        yqExpanded = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
        keel::f64 *xd = xqExpanded.doubleDataMut();
        keel::f64 *yd = yqExpanded.doubleDataMut();
        for (keel::usize c = 0; c < cols; ++c) {
            const keel::f64 xv = xqIn.elemAsDouble(c);
            for (keel::usize r = 0; r < rows; ++r) {
                xd[c * rows + r] = xv;
                yd[c * rows + r] = yqIn.elemAsDouble(r);
            }
        }
    }
    const Value &xq = xqExpanded.isUnset() ? xqIn : xqExpanded;
    const Value &yq = yqExpanded.isUnset() ? yqIn : yqExpanded;

    if (xq.numel() != yq.numel())
        throw Error("griddata: xq and yq must have the same numel",
                     0, 0, "griddata", "", "numkit:griddata:queryShape");
    const keel::usize nq = xq.numel();
    auto out = Value::matrix(xq.dims().rows(), xq.dims().cols(), ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xd = toDoubleArray(x, scratch.allocator());
    auto yd = toDoubleArray(y, scratch.allocator());
    auto vd = toDoubleArray(v, scratch.allocator());
    auto xqd = toDoubleArray(xq, scratch.allocator());
    auto yqd = toDoubleArray(yq, scratch.allocator());
    (void)stem::geom::griddata(xd.as_ref(), yd.as_ref(), vd.as_ref(), xqd.as_ref(), yqd.as_ref(),
                         method, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), nq),
                         scratch.allocator());
    return out;
}

Value griddata(const Value &x, const Value &y, const Value &v,
               const Value &xq, const Value &yq, keel::Allocator *mr)
{
    return griddata(x, y, v, xq, yq, "linear", mr);
}

// ── histcounts2 ──────────────────────────────────────────────────────

Value histcounts2(const Value &x, const Value &y, const Value &xedgesV,
                  const Value &yedgesV, keel::Allocator *mr)
{
    const keel::usize n = keel::min(x.numel(), y.numel());
    if (xedgesV.numel() < 2 || yedgesV.numel() < 2 || n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    const keel::usize nx = xedgesV.numel() - 1;
    const keel::usize ny = yedgesV.numel() - 1;
    auto out = Value::matrix(nx, ny, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xd = toDoubleArray(x, scratch.allocator());
    auto yd = toDoubleArray(y, scratch.allocator());
    auto xe = toDoubleArray(xedgesV, scratch.allocator());
    auto ye = toDoubleArray(yedgesV, scratch.allocator());
    (void)stem::geom::histcounts2(xd.as_ref(), yd.as_ref(), xe.as_ref(), ye.as_ref(),
                      keel::MutMatRef<keel::f64>({out.doubleDataMut(), nx * ny}, nx, ny));
    return out;
}

// ── griddatan ────────────────────────────────────────────────────────

Value griddatan(const Value &Xv, const Value &vv, const Value &xi,
                keel::StringRef method, keel::Allocator *mr)
{
    const keel::usize m = Xv.dims().rows();
    const keel::usize n = Xv.dims().cols();
    if (vv.numel() != m)
        throw Error("griddatan: length(v) must equal rows(X)",
                     0, 0, "griddatan", "", "numkit:griddatan:shape");
    const keel::usize k    = xi.dims().rows();
    const keel::usize nQry = xi.dims().cols();
    if (nQry != n)
        throw Error("griddatan: cols(xi) must equal cols(X)",
                     0, 0, "griddatan", "", "numkit:griddatan:queryDim");
    auto out = Value::matrix(k, 1, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (method == "nearest") {
        if (k == 0) return out;
        auto xd = toDoubleArray(Xv, scratch.allocator());
        auto vd = toDoubleArray(vv, scratch.allocator());
        auto xid = toDoubleArray(xi, scratch.allocator());
        (void)stem::geom::griddatan_nearest(keel::MatRef<keel::f64>(xd.as_ref(), m, n),
                                      vd.as_ref(),
                                      keel::MatRef<keel::f64>(xid.as_ref(), k, n),
                                      keel::MutArrayRef<keel::f64>(out.doubleDataMut(), k));
        return out;
    }

    if (method == "linear") {
        if (n != 2)
            throw Error("griddatan: 'linear' method requires n == 2 (use "
                        "'nearest' for higher dimensions; N-D Delaunay "
                        "is a v1 KNOWN GAP)",
                         0, 0, "griddatan", "",
                         "numkit:griddatan:linearNDUnsupported");
        if (k == 0) return out;
        auto xd = toDoubleArray(Xv, scratch.allocator());
        auto vd = toDoubleArray(vv, scratch.allocator());
        auto xid = toDoubleArray(xi, scratch.allocator());
        (void)stem::geom::griddata(keel::ArrayRef<keel::f64>(xd.data(), m),
                             keel::ArrayRef<keel::f64>(xd.data() + m, m),
                             vd.as_ref(),
                             keel::ArrayRef<keel::f64>(xid.data(), k),
                             keel::ArrayRef<keel::f64>(xid.data() + k, k),
                             stem::geom::ScatteredMethod::Linear,
                             keel::MutArrayRef<keel::f64>(out.doubleDataMut(), k),
                             scratch.allocator());
        return out;
    }

    throw Error(keel::format("griddatan: unknown method '{}' (supported: 'linear', 'nearest')", method),
                 0, 0, "griddatan", "", "numkit:griddatan:badMethod");
}

Value griddatan(const Value &Xv, const Value &vv, const Value &xi, keel::Allocator *mr)
{
    return griddatan(Xv, vv, xi, "linear", mr);
}

// ── matchpairs ───────────────────────────────────────────────────────

MatchpairsResult matchpairs(const Value &C, keel::f64 cU, keel::StringRef mode,
                            keel::Allocator *mr)
{
    if (C.type() == ValueType::COMPLEX)
        throw Error("matchpairs: complex Cost not supported",
                     0, 0, "matchpairs", "", "numkit:matchpairs:complex");
    bool maximise = false;
    if (mode == "max") maximise = true;
    else if (!mode.empty() && mode != "min")
        throw Error("matchpairs: mode must be 'min' or 'max'",
                     0, 0, "matchpairs", "", "numkit:matchpairs:badMode");

    const keel::usize rows = C.dims().rows();
    const keel::usize cols = C.dims().cols();
    if (rows == 0 || cols == 0) {
        MatchpairsResult result;
        result.M = Value::matrix(0, 2, ValueType::DOUBLE, mr);
        result.uR = Value::matrix(rows, 1, ValueType::DOUBLE, mr);
        for (keel::usize r = 0; r < rows; ++r)
            result.uR.doubleDataMut()[r] = keel::as<keel::f64>(r + 1);
        result.uC = Value::matrix(cols, 1, ValueType::DOUBLE, mr);
        for (keel::usize c = 0; c < cols; ++c)
            result.uC.doubleDataMut()[c] = keel::as<keel::f64>(c + 1);
        return result;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto cd = toDoubleArray(C, scratch.allocator());
    auto mpRes = stem::geom::matchpairs(keel::MatRef<keel::f64>(cd.as_ref(), rows, cols),
                                        cU, maximise, scratch.allocator());
    if (!mpRes.is_ok()) {
        throw Error("matchpairs: invalid cost matrix",
                    0, 0, "matchpairs", "", "numkit:matchpairs:invalidCost");
    }
    const stem::geom::MatchpairsResult &mp = *mpRes;

    MatchpairsResult result;
    const keel::usize nm = mp.matches.size();
    result.M = Value::matrix(nm, 2, ValueType::DOUBLE, mr);
    keel::f64 *md = result.M.doubleDataMut();
    for (keel::usize k = 0; k < nm; ++k) {
        md[k] = keel::as<keel::f64>(mp.matches[k].row + 1);
        md[nm + k] = keel::as<keel::f64>(mp.matches[k].col + 1);
    }
    result.uR = Value::matrix(mp.unmatched_rows.size(), 1, ValueType::DOUBLE, mr);
    for (keel::usize k = 0; k < mp.unmatched_rows.size(); ++k)
        result.uR.doubleDataMut()[k] = keel::as<keel::f64>(mp.unmatched_rows[k] + 1);
    result.uC = Value::matrix(mp.unmatched_cols.size(), 1, ValueType::DOUBLE, mr);
    for (keel::usize k = 0; k < mp.unmatched_cols.size(); ++k)
        result.uC.doubleDataMut()[k] = keel::as<keel::f64>(mp.unmatched_cols[k] + 1);
    return result;
}

AssignmentOptimalResult assignmentoptimal(const Value &distMatrix, keel::Allocator *mr)
{
    if (distMatrix.isComplex())
        throw Error("assignmentoptimal: complex Cost not supported",
                     0, 0, "assignmentoptimal", "", "numkit:assignmentoptimal:complex");
    if (distMatrix.dims().ndim() > 2)
        throw Error("assignmentoptimal: cost matrix must be 2-D",
                     0, 0, "assignmentoptimal", "", "numkit:assignmentoptimal:ndims");

    const keel::usize nOfRows = distMatrix.dims().rows();
    const keel::usize nOfColumns = distMatrix.dims().cols();
    AssignmentOptimalResult out;
    out.assignment = Value::matrix(nOfRows, 1, ValueType::DOUBLE, mr);
    out.cost = Value::scalar(0.0, mr);
    if (nOfRows == 0u || nOfColumns == 0u)
        return out;

    keel::f64 *assignment = out.assignment.doubleDataMut();
    keel::mem_zero(assignment, nOfRows * sizeof(keel::f64));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto origArr = toDoubleArray(distMatrix, scratch.allocator());
    const keel::f64 *distMatrixIn = origArr.data();
    const keel::usize nOfElements = nOfRows * nOfColumns;

    keel::Array<keel::f64> work(nOfElements, scratch.allocator());
    keel::f64 *dm = work.data();

    keel::f64 maxFiniteValue = -1.0;
    bool infiniteValueFound = false;
    bool nanFound = false;
    for (keel::usize k = 0u; k < nOfElements; ++k) {
        const keel::f64 v = distMatrixIn[k];
        if (keel::is_finite(v)) {
            if (v < 0.0)
                throw Error("All matrix elements have to be non-negative.",
                             0, 0, "assignmentoptimal", "", "numkit:assignmentoptimal:negativeCost");
            if (v > maxFiniteValue)
                maxFiniteValue = v;
        } else if (keel::is_nan(v)) {
            nanFound = true;
            infiniteValueFound = true;
        } else {
            infiniteValueFound = true;
        }
        dm[k] = v;
    }

    if (nanFound || (infiniteValueFound && maxFiniteValue < 0.0))
        return out;

    if (infiniteValueFound) {
        const keel::f64 infValue = (maxFiniteValue > 0.0)
            ? (10.0 * maxFiniteValue * keel::as<keel::f64>(nOfElements))
            : 10.0;
        for (keel::usize k = 0u; k < nOfElements; ++k) {
            if (keel::is_inf(dm[k]))
                dm[k] = infValue;
        }
    }

    keel::Array<keel::u8> coveredColumns(nOfColumns, keel::u8{0}, scratch.allocator());
    keel::Array<keel::u8> coveredRows(nOfRows, keel::u8{0}, scratch.allocator());
    keel::Array<keel::u8> starMatrix(nOfElements, keel::u8{0}, scratch.allocator());
    keel::Array<keel::u8> primeMatrix(nOfElements, keel::u8{0}, scratch.allocator());
    keel::Array<keel::u8> newStarMatrix(nOfElements, keel::u8{0}, scratch.allocator());

    keel::u8 *covCols = coveredColumns.data();
    keel::u8 *covRows = coveredRows.data();
    keel::u8 *stars = starMatrix.data();
    keel::u8 *primes = primeMatrix.data();
    keel::u8 *newStars = newStarMatrix.data();

    const keel::usize minDim = keel::min(nOfRows, nOfColumns);
    if (nOfRows <= nOfColumns) {
        for (keel::usize row = 0u; row < nOfRows; ++row) {
            keel::f64 minValue = dm[row];
            for (keel::usize col = 1u; col < nOfColumns; ++col) {
                const keel::f64 v = dm[row + nOfRows * col];
                if (v < minValue)
                    minValue = v;
            }
            for (keel::usize col = 0u; col < nOfColumns; ++col)
                dm[row + nOfRows * col] -= minValue;
        }
        for (keel::usize row = 0u; row < nOfRows; ++row) {
            for (keel::usize col = 0u; col < nOfColumns; ++col) {
                if (dm[row + nOfRows * col] == 0.0 && covCols[col] == 0u) {
                    stars[row + nOfRows * col] = 1u;
                    covCols[col] = 1u;
                    break;
                }
            }
        }
    } else {
        for (keel::usize col = 0u; col < nOfColumns; ++col) {
            keel::f64 *colPtr = dm + nOfRows * col;
            keel::f64 minValue = colPtr[0];
            for (keel::usize row = 1u; row < nOfRows; ++row) {
                if (colPtr[row] < minValue)
                    minValue = colPtr[row];
            }
            for (keel::usize row = 0u; row < nOfRows; ++row)
                colPtr[row] -= minValue;
        }
        for (keel::usize col = 0u; col < nOfColumns; ++col) {
            for (keel::usize row = 0u; row < nOfRows; ++row) {
                if (dm[row + nOfRows * col] == 0.0 && covRows[row] == 0u) {
                    stars[row + nOfRows * col] = 1u;
                    covCols[col] = 1u;
                    covRows[row] = 1u;
                    break;
                }
            }
        }
        keel::mem_zero(covRows, nOfRows * sizeof(keel::u8));
    }

    enum class Step : keel::u8 { Step2a, Step2b, Step3, Step4, Step5, Done };
    Step step = Step::Step2b;
    keel::usize step4Row = 0u;
    keel::usize step4Col = 0u;

    while (step != Step::Done) {
        switch (step) {
        case Step::Step2a: {
            for (keel::usize col = 0u; col < nOfColumns; ++col) {
                const keel::u8 *colStars = stars + nOfRows * col;
                for (keel::usize row = 0u; row < nOfRows; ++row) {
                    if (colStars[row] != 0u) {
                        covCols[col] = 1u;
                        break;
                    }
                }
            }
            step = Step::Step2b;
            break;
        }
        case Step::Step2b: {
            keel::usize nCovered = 0u;
            for (keel::usize col = 0u; col < nOfColumns; ++col)
                nCovered += keel::as<keel::usize>(covCols[col] != 0u);
            if (nCovered == minDim) {
                for (keel::usize row = 0u; row < nOfRows; ++row) {
                    for (keel::usize col = 0u; col < nOfColumns; ++col) {
                        if (stars[row + nOfRows * col] != 0u) {
                            assignment[row] = keel::as<keel::f64>(col + 1u);
                            break;
                        }
                    }
                }
                step = Step::Done;
            } else {
                step = Step::Step3;
            }
            break;
        }
        case Step::Step3: {
            bool transitionedTo4 = false;
            bool zerosFound = true;
            while (zerosFound && !transitionedTo4) {
                zerosFound = false;
                for (keel::usize col = 0u; col < nOfColumns && !transitionedTo4; ++col) {
                    if (covCols[col] != 0u)
                        continue;
                    for (keel::usize row = 0u; row < nOfRows; ++row) {
                        if (covRows[row] == 0u && dm[row + nOfRows * col] == 0.0) {
                            primes[row + nOfRows * col] = 1u;
                            keel::usize starCol = 0u;
                            for (; starCol < nOfColumns; ++starCol) {
                                if (stars[row + nOfRows * starCol] != 0u)
                                    break;
                            }
                            if (starCol == nOfColumns) {
                                step4Row = row;
                                step4Col = col;
                                step = Step::Step4;
                                transitionedTo4 = true;
                                break;
                            }
                            covRows[row] = 1u;
                            covCols[starCol] = 0u;
                            zerosFound = true;
                            break;
                        }
                    }
                }
            }
            if (!transitionedTo4)
                step = Step::Step5;
            break;
        }
        case Step::Step4: {
            keel::mem_copy(newStars, stars, nOfElements * sizeof(keel::u8));
            newStars[step4Row + nOfRows * step4Col] = 1u;
            keel::usize starCol = step4Col;
            keel::usize starRow = 0u;
            for (; starRow < nOfRows; ++starRow) {
                if (stars[starRow + nOfRows * starCol] != 0u)
                    break;
            }
            while (starRow < nOfRows) {
                newStars[starRow + nOfRows * starCol] = 0u;
                const keel::usize primeRow = starRow;
                keel::usize primeCol = 0u;
                for (; primeCol < nOfColumns; ++primeCol) {
                    if (primes[primeRow + nOfRows * primeCol] != 0u)
                        break;
                }
                newStars[primeRow + nOfRows * primeCol] = 1u;
                starCol = primeCol;
                for (starRow = 0u; starRow < nOfRows; ++starRow) {
                    if (stars[starRow + nOfRows * starCol] != 0u)
                        break;
                }
            }
            keel::mem_zero(primes, nOfElements * sizeof(keel::u8));
            keel::mem_copy(stars, newStars, nOfElements * sizeof(keel::u8));
            keel::mem_zero(covRows, nOfRows * sizeof(keel::u8));
            step = Step::Step2a;
            break;
        }
        case Step::Step5: {
            keel::f64 h = keel::Limits<keel::f64>::infinity();
            for (keel::usize row = 0u; row < nOfRows; ++row) {
                if (covRows[row] != 0u)
                    continue;
                for (keel::usize col = 0u; col < nOfColumns; ++col) {
                    if (covCols[col] == 0u) {
                        const keel::f64 v = dm[row + nOfRows * col];
                        if (v < h)
                            h = v;
                    }
                }
            }
            for (keel::usize row = 0u; row < nOfRows; ++row) {
                if (covRows[row] != 0u) {
                    for (keel::usize col = 0u; col < nOfColumns; ++col)
                        dm[row + nOfRows * col] += h;
                }
            }
            for (keel::usize col = 0u; col < nOfColumns; ++col) {
                if (covCols[col] == 0u) {
                    for (keel::usize row = 0u; row < nOfRows; ++row)
                        dm[row + nOfRows * col] -= h;
                }
            }
            step = Step::Step3;
            break;
        }
        case Step::Done:
            break;
        }
    }

    keel::f64 totalCost = 0.0;
    for (keel::usize row = 0u; row < nOfRows; ++row) {
        if (assignment[row] >= 1.0) {
            const keel::usize col = keel::as<keel::usize>(assignment[row]) - 1u;
            const keel::f64 v = distMatrixIn[row + nOfRows * col];
            if (keel::is_finite(v)) {
                totalCost += v;
            } else {
                assignment[row] = 0.0;
            }
        }
    }
    out.cost = Value::scalar(totalCost, mr);
    return out;
}

} // namespace numkit::builtin
