// src/builtin/datafun/histcounts.cpp

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/builtin/datafun.hpp>
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

namespace numkit::builtin {

namespace {

inline stem::stats::HistBinMethod toStemBinMethod(HistBinMethod m) noexcept
{
    switch (m) {
    case HistBinMethod::Auto:     return stem::stats::HistBinMethod::Auto;
    case HistBinMethod::Scott:    return stem::stats::HistBinMethod::Scott;
    case HistBinMethod::Fd:       return stem::stats::HistBinMethod::Fd;
    case HistBinMethod::Integers: return stem::stats::HistBinMethod::Integers;
    case HistBinMethod::Sturges:  return stem::stats::HistBinMethod::Sturges;
    case HistBinMethod::Sqrt:     return stem::stats::HistBinMethod::Sqrt;
    }
    return stem::stats::HistBinMethod::Auto;
}

inline stem::stats::HistNorm toStemHistNorm(HistNorm norm) noexcept
{
    switch (norm) {
    case HistNorm::Count:        return stem::stats::HistNorm::Count;
    case HistNorm::Probability:  return stem::stats::HistNorm::Probability;
    case HistNorm::CountDensity: return stem::stats::HistNorm::CountDensity;
    case HistNorm::Pdf:          return stem::stats::HistNorm::Pdf;
    case HistNorm::CumCount:     return stem::stats::HistNorm::CumCount;
    case HistNorm::Cdf:          return stem::stats::HistNorm::Cdf;
    }
    return stem::stats::HistNorm::Count;
}

inline stem::stats::HistBinSpec toStemBinSpec(const HistBinSpec &spec) noexcept
{
    stem::stats::HistBinSpec out;
    out.method = toStemBinMethod(spec.method);
    out.has_num_bins = spec.hasNumBins;
    out.num_bins = spec.numBins;
    out.has_bin_width = spec.hasBinWidth;
    out.bin_width = spec.binWidth;
    out.has_bin_limits = spec.hasBinLimits;
    out.lim_lo = spec.limLo;
    out.lim_hi = spec.limHi;
    return out;
}

inline keel::ArrayRef<keel::f64> validateEdgesView(const Value &edges,
                                                   keel::ArenaTemp &scratch,
                                                   const char *fn)
{
    if (edges.numel() < 2u) {
        throw Error(keel::format("{}: edges must have length >= 2", fn),
                    0, 0, fn, "", keel::format("numkit:{}:shortEdges", fn));
    }
    const keel::ArrayRef<keel::f64> ev = edges.viewDouble(scratch);
    if (!stem::stats::is_nondecreasing(ev)) {
        throw Error(keel::format("{}: edges must be ascending", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badEdges", fn));
    }
    return ev;
}

} // namespace

Value histcounts(const Value &x, const Value &edges, keel::Allocator *mr)
{
    return histcounts(x, edges, HistNorm::Count, mr);
}

Value histcounts(const Value &x, const Value &edges, HistNorm norm, keel::Allocator *mr)
{
    Value out;
    histcounts(x, edges, true, HistBinSpec{}, norm, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value histcountsAutoEdges(const Value &x, const HistBinSpec &spec, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::Array<keel::f64> edges = stem::stats::hist_auto_edges(
        xv, toStemBinSpec(spec), scratch.allocator());
    return Value::fromRow(edges.as_ref(), mr);
}

void histcounts(const Value &x, const Value &edgesIn, bool haveEdges,
                const HistBinSpec &spec, HistNorm norm,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    Value edges = haveEdges ? edgesIn : histcountsAutoEdges(x, spec, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> ev = validateEdgesView(edges, scratch, "histcounts");
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::usize nBins = ev.size() - 1u;

    Value counts = Value::matrixUninit(1u, nBins, ValueType::DOUBLE, mr);
    Value binOut;
    keel::MutArrayRef<keel::f64> binRef{};
    if (outs.size() >= 3u) {
        if (x.isEmpty()) {
            binOut = createLike(x, ValueType::DOUBLE, mr);
        } else {
            binOut = createLikeUninit(x, ValueType::DOUBLE, mr);
            binRef = keel::MutArrayRef<keel::f64>(binOut.doubleDataMut(), x.numel());
        }
    }

    (void)stem::stats::histcounts_1d(
        xv, ev, toStemHistNorm(norm),
        keel::MutArrayRef<keel::f64>(counts.doubleDataMut(), nBins), binRef);

    outs[0] = keel::move(counts);
    if (outs.size() >= 2u) {
        outs[1] = ops::toDoubleArray(edges, mr).orientVector(/*asColumn=*/false, mr);
    }
    if (outs.size() >= 3u) {
        outs[2] = keel::move(binOut);
    }
}

Value discretize(const Value &x, const Value &edges, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> ev = validateEdgesView(edges, scratch, "discretize");
    if (x.isEmpty()) return createLike(x, ValueType::DOUBLE, mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    Value r = createLikeUninit(x, ValueType::DOUBLE, mr);
    (void)stem::stats::discretize_1d(
        xv, ev, keel::MutArrayRef<keel::f64>(r.doubleDataMut(), x.numel()));
    return r;
}

Value histc(const Value &x, const Value &edges, keel::Allocator *mr)
{
    Value out;
    histc(x, edges, 0, false, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value histc(const Value &x, const Value &edges, keel::i32 dim, keel::Allocator *mr)
{
    Value out;
    histc(x, edges, dim, dim > 0, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void histc(const Value &x, const Value &edges, keel::i32 dim, bool hasDim,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> ev = validateEdgesView(edges, scratch, "histc");
    const keel::usize nE = ev.size();
    const keel::i32 effDim = (hasDim && dim > 0) ? dim : 0;

    if (x.isEmpty()) {
        outs[0] = (effDim == 2)
            ? Value::matrix(x.dims().rows(), nE, ValueType::DOUBLE, mr)
            : Value::matrix(nE, x.dims().cols(), ValueType::DOUBLE, mr);
        if (outs.size() >= 2u) {
            outs[1] = createLike(x, ValueType::DOUBLE, mr);
        }
        return;
    }

    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    Value binOut;
    keel::MutArrayRef<keel::f64> binRef{};
    if (outs.size() >= 2u) {
        binOut = createLikeUninit(x, ValueType::DOUBLE, mr);
        binRef = keel::MutArrayRef<keel::f64>(binOut.doubleDataMut(), x.numel());
    }

    const keel::usize rows = x.dims().rows();
    if (effDim == 0 && rows == 1u) {
        Value counts = Value::matrixUninit(1u, nE, ValueType::DOUBLE, mr);
        (void)stem::stats::histc_1d(
            xv, ev, keel::MutArrayRef<keel::f64>(counts.doubleDataMut(), nE), binRef);
        outs[0] = keel::move(counts);
    } else if (effDim == 2) {
        Value counts = Value::matrixUninit(rows, nE, ValueType::DOUBLE, mr);
        const keel::usize cols = x.dims().cols();
        (void)stem::stats::histc_2d(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(xv.data(), rows * cols), rows, cols),
            ev, 2,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(counts.doubleDataMut(), rows * nE), rows, nE),
            binRef);
        outs[0] = keel::move(counts);
    } else {
        const keel::usize cols = x.numel() / keel::max<keel::usize>(rows, 1u);
        Value counts = Value::matrixUninit(nE, cols, ValueType::DOUBLE, mr);
        (void)stem::stats::histc_2d(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(xv.data(), rows * cols), rows, cols),
            ev, 1,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(counts.doubleDataMut(), nE * cols), nE, cols),
            binRef);
        outs[0] = keel::move(counts);
    }

    if (outs.size() >= 2u) {
        outs[1] = keel::move(binOut);
    }
}

} // namespace numkit::builtin
