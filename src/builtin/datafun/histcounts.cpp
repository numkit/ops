// src/builtin/src/datafun/sets.cpp

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/tuple.h>
#include <keel/memory.h>
#include <keel/complex.h>
#include <numkit/builtin/datafun.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/rows_helpers.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <numkit/ops/coercions.hpp>

namespace numkit::builtin {

namespace {

inline void validateEdges(const Value &edges, const char *fn)
{
    if (edges.numel() < 2)
        throw Error(keel::format("{}: edges must have length >= 2", fn),
                    0, 0, fn, "", keel::format("numkit:{}:shortEdges", fn));
    const keel::f64 *e = edges.doubleData();
    for (keel::usize i = 1; i < edges.numel(); ++i)
        if (!(e[i] >= e[i - 1]))
            throw Error(keel::format("{}: edges must be ascending", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badEdges", fn));
}

inline keel::usize histcBin(keel::f64 v, const keel::f64 *e, keel::usize nE)
{
    if (keel::is_nan(v) || v < e[0] || v > e[nE - 1])
        return keel::Limits<keel::usize>::kMax;
    if (v == e[nE - 1])
        return nE - 1;
    const keel::f64 *it = keel::upper_bound(e, e + nE, v);
    return keel::as<keel::usize>(it - e) - 1; // e[idx] <= v < e[idx+1]
}

} // namespace

// ── histcounts / discretize ────────────────────────────────────────

Value histcounts(const Value &x, const Value &edges, keel::Allocator *mr)
{
    validateEdges(edges, "histcounts");
    const keel::usize nBins = edges.numel() - 1;
    auto r = Value::matrixUninit(1, nBins, ValueType::DOUBLE, mr);
    keel::vmath::histcounts_1d(
        x.doubleData(), x.numel(),
        edges.doubleData(), edges.numel(),
        r.doubleDataMut());
    return r;
}

Value histcounts(const Value &x, const Value &edges, HistNorm norm, keel::Allocator *mr)
{
    Value counts = histcounts(x, edges, mr);   // raw count row vector
    if (norm == HistNorm::Count) return counts;

    const keel::usize nBins = counts.numel();
    keel::f64 *c = counts.doubleDataMut();
    const keel::f64 N = keel::as<keel::f64>(x.numel());
    const keel::f64 *e = edges.doubleData();

    switch (norm) {
    case HistNorm::Count:
        break;                              // handled above
    case HistNorm::Probability:
        if (N > 0) keel::linalg::blas::scal(nBins, 1.0 / N, c);
        break;
    case HistNorm::CountDensity:
        for (keel::usize i = 0; i < nBins; ++i) c[i] /= (e[i + 1] - e[i]);
        break;
    case HistNorm::Pdf:
        if (N > 0)
            for (keel::usize i = 0; i < nBins; ++i) c[i] /= (N * (e[i + 1] - e[i]));
        break;
    case HistNorm::CumCount:
        keel::vmath::cumsum(c, c, nBins);
        break;
    case HistNorm::Cdf:
        keel::vmath::cumsum(c, c, nBins);
        if (N > 0) keel::linalg::blas::scal(nBins, 1.0 / N, c);
        else keel::fill_n(c, nBins, 0.0);
        break;
    }
    return counts;
}

// ── automatic bin selection (reference engine binpicker rules) ───────────────
// Faithful port of reference engine R2025b's histcounts auto-binning:
//   datafun/histcounts.m (dispatch + scott/fd/sturges/sqrt/auto rules),
//   datafun/+reference engine/+internal/+math/{binpicker,binpickerbl}.m,
//   datafun/private/integerrule.m.
namespace {

// reference engine eps(x): distance from |x| to the next larger double.
inline keel::f64 matlabEps(keel::f64 x)
{
    return keel::ulp(x);
}

// Append the colon range lo:step:hi (reference engine colon point count, with the usual
// floating tolerance so an exact-multiple endpoint is included). step > 0.
void appendColon(keel::Array<keel::f64> &e, keel::f64 lo, keel::f64 step, keel::f64 hi)
{
    if (step <= 0.0 || !keel::is_finite(step)) { e.push_back(lo); return; }
    const keel::f64 span = (hi - lo) / step;
    const keel::f64 tol  = 4.0 * keel::Limits<keel::f64>::kEpsilon
                            * keel::max(keel::abs(span), 1.0);
    const keel::i64 n = keel::as<keel::i64>(keel::floor(span + tol));
    for (keel::i64 i = 0; i <= n; ++i) e.push_back(lo + keel::as<keel::f64>(i) * step);
}

// linspace(a, b, nbins+1) — nbins uniform bins, exact endpoints.
keel::Array<keel::f64> linspaceEdges(keel::f64 a, keel::f64 b, keel::i64 nbins, keel::Allocator *alloc)
{
    if (nbins < 1) nbins = 1;
    keel::Array<keel::f64> e(keel::as<keel::usize>(nbins) + 1, alloc);
    for (keel::i64 i = 0; i <= nbins; ++i)
        e[i] = a + (b - a) * (keel::as<keel::f64>(i) / keel::as<keel::f64>(nbins));
    e[0] = a; e[nbins] = b;
    return e;
}

keel::f64 sampleStd(keel::ArrayRef<keel::f64> x)
{
    const keel::usize n = x.size();
    if (n < 2) return 0.0;
    const keel::f64 m = keel::vmath::mean(x.data(), n);
    const keel::f64 s = keel::vmath::sum_sq_dev(x.data(), n, m);
    return keel::sqrt(s / keel::as<keel::f64>(n - 1));
}

// reference engine iqr = prctile(x,75) - prctile(x,25); prctile linearly interpolates the
// sorted samples placed at percentiles 100*((1:n)-0.5)/n.
keel::f64 iqrMatlab(keel::ArrayRef<keel::f64> x_in, keel::Allocator *alloc)
{
    const keel::usize n = x_in.size();
    if (n == 0) return 0.0;
    keel::Array<keel::f64> work(x_in, alloc);
    const keel::f64 q75 = keel::vmath::slice_quantile(work.as_mut_ref(), 0.75);
    const keel::f64 q25 = keel::vmath::slice_quantile(work.as_mut_ref(), 0.25);
    return q75 - q25;
}

// Assemble [leftEdge, leftEdge+1..n-1*binWidth, rightEdge] (binpicker tail).
keel::Array<keel::f64> niceEdges(keel::f64 leftEdge, keel::f64 binWidth,
                              keel::f64 rightEdge, keel::i64 nbins, keel::Allocator *alloc)
{
    if (nbins < 1) nbins = 1;
    if (!keel::is_finite(binWidth)) return linspaceEdges(leftEdge, rightEdge, nbins, alloc);
    keel::Array<keel::f64> e(keel::as<keel::usize>(nbins) + 1, alloc);
    e[0] = leftEdge;
    for (keel::i64 i = 1; i < nbins; ++i) e[i] = leftEdge + keel::as<keel::f64>(i) * binWidth;
    e[nbins] = rightEdge;
    return e;
}

keel::Array<keel::f64> binpicker(keel::f64 xmin, keel::f64 xmax,
                              bool haveNbins, keel::f64 nbins, keel::f64 rawBinWidth,
                              keel::Allocator *alloc)
{
    static const keel::f64 kSqrtEps = keel::sqrt(keel::Limits<keel::f64>::kEpsilon);
    const keel::f64 dmax    = keel::Limits<keel::f64>::kMax;
    const keel::f64 xscale  = keel::max(keel::abs(xmin), keel::abs(xmax));
    const keel::f64 xrange  = xmax - xmin;
    rawBinWidth = keel::max(rawBinWidth, matlabEps(xscale));

    if (xrange > keel::max(kSqrtEps * xscale, keel::Limits<keel::f64>::kMin)) {
        const keel::f64 powOfTen = keel::pow(10.0, keel::floor(keel::log10(rawBinWidth)));
        const keel::f64 relSize  = rawBinWidth / powOfTen;          // in [1, 10)
        keel::f64 binWidth, leftEdge, rightEdge, nbinsActual;
        if (!haveNbins) {                                        // automatic rule
            if      (relSize < 1.5) binWidth = 1.0  * powOfTen;
            else if (relSize < 2.5) binWidth = 2.0  * powOfTen;
            else if (relSize < 4.0) binWidth = 3.0  * powOfTen;
            else if (relSize < 7.5) binWidth = 5.0  * powOfTen;
            else                    binWidth = 10.0 * powOfTen;
            leftEdge    = keel::max(keel::min(binWidth * keel::floor(xmin / binWidth), xmin), -dmax);
            nbinsActual = keel::max(1.0, keel::ceil((xmax - leftEdge) / binWidth));
            rightEdge   = keel::min(keel::max(leftEdge + nbinsActual * binWidth, xmax), dmax);
        } else {                                                 // bin count fixed
            binWidth = powOfTen * keel::floor(relSize);
            leftEdge = keel::max(keel::min(binWidth * keel::floor(xmin / binWidth), xmin), -dmax);
            if (nbins > 1.0) {
                const keel::f64 ll  = (xmax - leftEdge) / nbins;
                const keel::f64 ul  = (xmax - leftEdge) / (nbins - 1.0);
                const keel::f64 p10 = keel::pow(10.0, keel::floor(keel::log10(ul - ll)));
                binWidth = p10 * keel::ceil(ll / p10);
            }
            nbinsActual = nbins;
            rightEdge   = keel::min(keel::max(leftEdge + nbinsActual * binWidth, xmax), dmax);
        }
        return niceEdges(leftEdge, binWidth, rightEdge, keel::as<keel::i64>(nbinsActual), alloc);
    }

    // nearly-constant data
    const keel::f64 nb       = haveNbins ? nbins : 1.0;
    const keel::f64 binRange = keel::max(1.0, keel::ceil(nb * matlabEps(xscale)));
    const keel::f64 leftEdge  = keel::floor(2.0 * (xmin - binRange / 4.0)) / 2.0;
    const keel::f64 rightEdge = keel::ceil(2.0 * (xmax + binRange / 4.0)) / 2.0;
    const keel::i64   nbi       = keel::as<keel::i64>(nb);
    return niceEdges(leftEdge, (rightEdge - leftEdge) / nb, rightEdge, nbi, alloc);
}

keel::Array<keel::f64> binpickerbl(keel::f64 dmin, keel::f64 dmax,
                                keel::f64 minlimit, keel::f64 maxlimit, keel::f64 binwidth,
                                keel::Allocator *alloc)
{
    static const keel::f64 kSqrtEps = keel::sqrt(keel::Limits<keel::f64>::kEpsilon);
    const keel::f64 xscale = keel::max(keel::abs(dmin), keel::abs(dmax));
    const keel::f64 xrange = dmax - dmin;
    binwidth = keel::max(binwidth, matlabEps(xscale));
    if (xrange > keel::max(kSqrtEps * xscale, keel::Limits<keel::f64>::kMin)) {
        const keel::i64 nbins = keel::max(keel::i64{1},
            keel::as<keel::i64>(keel::ceil((maxlimit - minlimit) / binwidth)));
        return linspaceEdges(minlimit, maxlimit, nbins, alloc);
    }
    return keel::Array<keel::f64>({minlimit, maxlimit}, alloc);
}

// integerrule (non-empty data). dataMin/dataMax/dataScale over the finite data.
keel::Array<keel::f64> integerrule(keel::f64 minx, keel::f64 maxx,
                                keel::f64 dataMin, keel::f64 dataMax, keel::f64 dataScale,
                                bool hardlimits, keel::f64 maximumbins,
                                keel::Allocator *alloc)
{
    const keel::f64 dataRange = dataMax - dataMin;
    keel::f64 bw;
    if (dataRange > maximumbins)
        bw = keel::pow(10.0, keel::ceil(keel::log10(dataRange / maximumbins)));
    else if (matlabEps(dataScale) > 1.0)
        bw = keel::pow(10.0, keel::ceil(keel::log10(matlabEps(dataScale))));
    else
        bw = 1.0;

    keel::Array<keel::f64> e(alloc);
    if (!hardlimits) {
        const keel::f64 mn = bw * keel::round(minx / bw);
        const keel::f64 mx = bw * keel::round(maxx / bw);
        appendColon(e, keel::floor(mn) - 0.5 * bw, bw, keel::ceil(mx) + 0.5 * bw);
    } else {
        e.push_back(minx);
        appendColon(e, bw * keel::ceil(minx / bw) + 0.5, bw, bw * keel::floor(maxx / bw) - 0.5);
        e.push_back(maxx);
    }
    return e;
}

// Apply a BinMethod to data `xc` (finite) with range [minx,maxx]. dmin/dmax are
// the finite-data extremes (== minx/maxx unless hardlimits restrict the data).
keel::Array<keel::f64> applyMethod(HistBinMethod m, keel::ArrayRef<keel::f64> xc,
                                keel::f64 minx, keel::f64 maxx, bool hard,
                                keel::f64 dmin, keel::f64 dmax,
                                keel::Allocator *alloc)
{
    const keel::f64 dataScale = keel::max(keel::abs(dmin), keel::abs(dmax));
    const keel::f64 maxbins   = 65536.0;
    const keel::f64 n         = keel::as<keel::f64>(xc.size());

    HistBinMethod eff = m;
    if (m == HistBinMethod::Auto) {
        bool integerLike = !xc.empty() && (maxx - minx) <= 50.0
                        && maxx <= 4503599627370496.0 && minx >= -4503599627370496.0;
        if (integerLike)
            for (keel::f64 v : xc) if (keel::round(v) != v) { integerLike = false; break; }
        eff = integerLike ? HistBinMethod::Integers : HistBinMethod::Scott;
    }

    switch (eff) {
    case HistBinMethod::Integers:
        return integerrule(minx, maxx, dmin, dmax, dataScale, hard, maxbins, alloc);
    case HistBinMethod::Scott: {
        const keel::f64 bw = 3.5 * sampleStd(xc) / keel::pow(n, 1.0 / 3.0);
        return hard ? binpickerbl(dmin, dmax, minx, maxx, bw, alloc)
                    : binpicker(minx, maxx, false, 0.0, bw, alloc);
    }
    case HistBinMethod::Fd: {
        keel::f64 bw;
        if (xc.size() > 1) {
            const keel::f64 iq = keel::max(iqrMatlab(xc, alloc), (dmax - dmin) / 10.0);
            bw = 2.0 * iq * keel::pow(n, -1.0 / 3.0);
        } else {
            bw = 1.0;
        }
        return hard ? binpickerbl(dmin, dmax, minx, maxx, bw, alloc)
                    : binpicker(minx, maxx, false, 0.0, bw, alloc);
    }
    case HistBinMethod::Sturges: {
        const keel::i64 nb = keel::max(keel::i64{1}, keel::as<keel::i64>(keel::ceil(keel::log2(n) + 1.0)));
        if (hard) return linspaceEdges(minx, maxx, nb, alloc);
        const keel::f64 bw = (maxx - minx) / keel::as<keel::f64>(nb);
        return keel::is_finite(bw) ? binpicker(minx, maxx, false, 0.0, bw, alloc)
                                 : binpicker(minx, maxx, true, keel::as<keel::f64>(nb), bw, alloc);
    }
    case HistBinMethod::Sqrt: {
        const keel::i64 nb = keel::max(keel::i64{1}, keel::as<keel::i64>(keel::ceil(keel::sqrt(n))));
        if (hard) return linspaceEdges(minx, maxx, nb, alloc);
        const keel::f64 bw = (maxx - minx) / keel::as<keel::f64>(nb);
        return keel::is_finite(bw) ? binpicker(minx, maxx, false, 0.0, bw, alloc)
                                 : binpicker(minx, maxx, true, keel::as<keel::f64>(nb), bw, alloc);
    }
    default:
        return binpicker(minx, maxx, false, 0.0, 0.0, alloc);
    }
}

} // namespace

Value histcountsAutoEdges(const Value &x, const HistBinSpec &spec,
                          keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *alloc = scratch.allocator();

    // Finite-data extremes (reference engine excludes Inf/NaN from the range).
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::usize nx = xv.size();
    keel::Array<keel::f64> xc(alloc);
    xc.reserve(nx);
    bool any = false;
    keel::f64 dmin = 0.0, dmax = 0.0;
    for (keel::usize k = 0; k < nx; ++k) {
        const keel::f64 v = xv[k];
        if (!keel::is_finite(v)) continue;
        xc.push_back(v);
        if (!any) { dmin = dmax = v; any = true; }
        else { if (v < dmin) dmin = v; if (v > dmax) dmax = v; }
    }

    keel::Array<keel::f64> edges(alloc);

    if (spec.hasBinLimits) {
        const keel::f64 lo = spec.limLo, hi = spec.limHi;
        if (spec.hasNumBins) {
            const keel::i64 n = keel::max(keel::i64{1}, keel::as<keel::i64>(spec.numBins));
            edges.resize(keel::as<keel::usize>(n) + 1);
            const keel::f64 w = (hi - lo) / keel::as<keel::f64>(n);
            for (keel::i64 i = 0; i < n; ++i) edges[i] = lo + keel::as<keel::f64>(i) * w;
            edges[n] = hi;
        } else if (spec.hasBinWidth) {
            const keel::f64 bw = keel::max(spec.binWidth, (hi - lo) / 65536.0);
            appendColon(edges, lo, bw, hi);
            if (edges.empty() || edges.back() < hi || edges.size() == 1) edges.push_back(hi);
        } else {
            keel::Array<keel::f64> xr(alloc);
            for (keel::f64 v : xc) if (v >= lo && v <= hi) xr.push_back(v);
            keel::f64 rmin = lo, rmax = hi;
            if (!xr.empty()) {
                rmin = *keel::min_element(xr.begin(), xr.end());
                rmax = *keel::max_element(xr.begin(), xr.end());
            }
            edges = applyMethod(spec.method, xr, lo, hi, true, rmin, rmax, alloc);
        }
    } else if (spec.hasNumBins) {
        const keel::i64 n = keel::max(keel::i64{1}, keel::as<keel::i64>(spec.numBins));
        if (!any) { edges.resize(keel::as<keel::usize>(n) + 1);
                    for (keel::i64 i = 0; i <= n; ++i) edges[i] = keel::as<keel::f64>(i); }
        else edges = binpicker(dmin, dmax, true, keel::as<keel::f64>(n),
                               (dmax - dmin) / keel::as<keel::f64>(n), alloc);
    } else if (spec.hasBinWidth) {
        const keel::f64 bw = spec.binWidth;
        if (!any) { edges = keel::Array<keel::f64>({0.0, bw}, alloc); }
        else {
            const keel::f64 xrange = dmax - dmin;
            keel::f64 binWidth = bw;
            keel::f64 leftEdge = binWidth * keel::floor(dmin / binWidth);
            keel::i64 nbins = keel::max(keel::i64{1}, keel::as<keel::i64>(keel::ceil((dmax - leftEdge) / binWidth)));
            const keel::f64 maxbins = 65536.0;
            if (keel::as<keel::f64>(nbins) > maxbins) {
                nbins = keel::as<keel::i64>(maxbins);
                binWidth = xrange / (maxbins - 1.0);
                leftEdge = binWidth * keel::floor(dmin / binWidth);
                if (dmax <= leftEdge + (nbins - 1) * binWidth) {
                    binWidth = xrange / maxbins;
                    leftEdge = dmin;
                }
            }
            edges.resize(keel::as<keel::usize>(nbins) + 1);
            for (keel::i64 i = 0; i <= nbins; ++i) edges[i] = leftEdge + keel::as<keel::f64>(i) * binWidth;
            if (edges.back() < dmax) edges.back() = dmax;
        }
    } else {  // BinMethod (default Auto)
        if (!any)
            edges = (spec.method == HistBinMethod::Integers)
                        ? keel::Array<keel::f64>({-0.5, 0.5}, alloc)
                        : keel::Array<keel::f64>({0.0, 1.0}, alloc);
        else
            edges = applyMethod(spec.method, xc, dmin, dmax, false, dmin, dmax, alloc);
    }

    return Value::fromRow(edges.as_ref(), mr);
}

Value discretize(const Value &x, const Value &edges, keel::Allocator *mr)
{
    validateEdges(edges, "discretize");
    auto r = createLikeUninit(x, ValueType::DOUBLE, mr);
    const keel::usize n = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> bins(n, scratch.allocator());
    keel::vmath::histcounts_1d(
        x.doubleData(), n,
        edges.doubleData(), edges.numel(),
        nullptr, bins.data());
    keel::f64 *dst = r.doubleDataMut();
    for (keel::usize i = 0; i < n; ++i) {
        dst[i] = (bins[i] == keel::Limits<keel::usize>::kMax)
                     ? keel::kNaN
                     : keel::as<keel::f64>(bins[i] + 1u);
    }
    return r;
}

// ── histc (legacy) ──────────────────────────────────────────────────
//
// 0-based bin for v given ascending edges e[0..nE-1]: k in [0, nE-2] when
// e[k] <= v < e[k+1]; nE-1 when v == e[nE-1] (last bin = exact equal to
// last edge). Returns SIZE_MAX when v is NaN or outside [e[0], e[nE-1]].

Value histc(const Value &x, const Value &edges, keel::Allocator *mr)
{
    validateEdges(edges, "histc");
    const keel::usize nE = edges.numel();
    const keel::f64 *e = edges.doubleData();

    if (x.isEmpty()) {
        return Value::matrix(nE, x.dims().cols(), ValueType::DOUBLE, mr);
    }

    const keel::usize rows = keel::as<keel::usize>(x.dims().rows());
    const keel::usize cols = x.numel() == 0 ? 0 : x.numel() / keel::max<keel::usize>(rows, 1);
    const keel::f64 *p = x.doubleData();

    // Row vector -> count along the row, return a 1 × nE row. Otherwise
    // (column vector / matrix) count each column -> nE × ncols.
    if (rows == 1) {
        Value r = Value::matrix(1, nE, ValueType::DOUBLE, mr);
        keel::f64 *dst = r.doubleDataMut();
        keel::fill(dst, dst + nE, 0.0);
        const keel::usize n = x.numel();
        for (keel::usize i = 0; i < n; ++i) {
            const keel::usize b = histcBin(p[i], e, nE);
            if (b != keel::Limits<keel::usize>::kMax) dst[b] += 1.0;
        }
        return r;
    }

    const keel::usize H = rows, W = cols;
    Value r = Value::matrix(nE, W, ValueType::DOUBLE, mr);
    keel::f64 *dst = r.doubleDataMut();
    keel::fill(dst, dst + nE * W, 0.0);
    for (keel::usize c = 0; c < W; ++c)
        for (keel::usize i = 0; i < H; ++i) {
            const keel::usize b = histcBin(p[c * H + i], e, nE);
            if (b != keel::Limits<keel::usize>::kMax) dst[c * nE + b] += 1.0;
        }
    return r;
}

Value histc(const Value &x, const Value &edges, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0)
        return histc(x, edges, mr);
    validateEdges(edges, "histc");
    const keel::usize nE = edges.numel();
    const keel::f64 *e = edges.doubleData();

    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    if (x.isEmpty()) {
        if (dim == 2)
            return Value::matrix(rows, nE, ValueType::DOUBLE, mr);
        return Value::matrix(nE, cols, ValueType::DOUBLE, mr);
    }

    const keel::f64 *p = x.doubleData();
    if (dim == 2) {
        Value r = Value::matrix(rows, nE, ValueType::DOUBLE, mr);
        keel::f64 *dst = r.doubleDataMut();
        keel::fill(dst, dst + rows * nE, 0.0);
        for (keel::usize c = 0u; c < cols; ++c) {
            for (keel::usize rw = 0u; rw < rows; ++rw) {
                const keel::usize b = histcBin(p[c * rows + rw], e, nE);
                if (b != keel::Limits<keel::usize>::kMax)
                    dst[b * rows + rw] += 1.0;
            }
        }
        return r;
    }

    const keel::usize H = rows;
    const keel::usize W = x.numel() / keel::max<keel::usize>(rows, 1u);
    Value r = Value::matrix(nE, W, ValueType::DOUBLE, mr);
    keel::f64 *dst = r.doubleDataMut();
    keel::fill(dst, dst + nE * W, 0.0);
    for (keel::usize c = 0u; c < W; ++c) {
        for (keel::usize i = 0u; i < H; ++i) {
            const keel::usize b = histcBin(p[c * H + i], e, nE);
            if (b != keel::Limits<keel::usize>::kMax)
                dst[c * nE + b] += 1.0;
        }
    }
    return r;
}

void histc(const Value &x, const Value &edges, keel::i32 dim, bool hasDim,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty())
        return;
    outs[0] = hasDim ? histc(x, edges, dim, mr) : histc(x, edges, mr);
    if (outs.size() < 2u)
        return;
    if (x.isEmpty()) {
        outs[1] = createLike(x, ValueType::DOUBLE, mr);
        return;
    }
    const keel::usize nE = edges.numel();
    const keel::f64 *e = edges.doubleData();
    Value binOut = createLike(x, ValueType::DOUBLE, mr);
    keel::f64 *bd = binOut.doubleDataMut();
    const keel::f64 *p = x.doubleData();
    const keel::usize n = x.numel();
    for (keel::usize i = 0u; i < n; ++i) {
        const keel::usize b = histcBin(p[i], e, nE);
        bd[i] = (b == keel::Limits<keel::usize>::kMax) ? 0.0 : keel::as<keel::f64>(b + 1u);
    }
    outs[1] = keel::move(binOut);
}

void histcounts(const Value &x, const Value &edgesIn, bool haveEdges,
                const HistBinSpec &spec, HistNorm norm,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty())
        return;
    Value edges = haveEdges ? edgesIn : histcountsAutoEdges(x, spec, mr);
    outs[0] = histcounts(x, edges, norm, mr);
    if (outs.size() >= 2u) {
        validateEdges(edges, "histcounts");
        outs[1] = ops::toDoubleArray(edges, mr).orientVector(/*asColumn=*/false, mr);
    }
    if (outs.size() >= 3u) {
        const keel::usize nx = x.numel();
        const keel::usize ne = edges.numel();
        const keel::usize nbins = (ne >= 2u) ? (ne - 1u) : 0u;
        const keel::f64 *ed = edges.doubleData();
        Value binOut = createLike(x, ValueType::DOUBLE, mr);
        keel::f64 *bd = binOut.doubleDataMut();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
        for (keel::usize idx = 0u; idx < nx; ++idx) {
            const keel::f64 v = xv[idx];
            if (nbins == 0u || keel::is_nan(v) || v < ed[0] || v > ed[nbins]) {
                bd[idx] = 0.0;
            } else {
                const keel::usize b = keel::as<keel::usize>(keel::upper_bound(ed, ed + nbins, v) - ed);
                bd[idx] = keel::as<keel::f64>(b);
            }
        }
        outs[2] = keel::move(binOut);
    }
}

} // namespace numkit::builtin
