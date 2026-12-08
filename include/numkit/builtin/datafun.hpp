// src/builtin/include/numkit/builtin/datafun.hpp
//
// Pure C++ Data analysis, reductions, random number generation, set operations.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tuple.h>
#include <numkit/value/value.hpp>
#include <numkit/ops/rng.hpp>

namespace numkit::builtin {

/// @addtogroup group_ops
/// @{


using ::numkit::ops::RngContext;
using ::numkit::ops::rand;
using ::numkit::ops::randn;
using ::numkit::ops::randND;
using ::numkit::ops::randnND;
using ::numkit::ops::randi;
using ::numkit::ops::randperm;

/// @file
/// @ingroup group_ops
/// @brief Data analysis, reductions, search, set operations, and random distributions.
///
/// Provides a clean, engine-free C++ API for reduction operators (sum, mean, min, max, prod),
/// pseudo-random number distributions, and set operations.

// ── Reductions ──────────────────────────────────────────────────────────────

// ── Reductions ──────────────────────────────────────────────────────────────

/// @brief Sum of array elements along first non-singleton dimension (`sum(x)`).
/// @param x Input array.
/// @param mr Memory resource for allocations.
/// @return Sum array.
/// @see prod, mean, cumsum
[[nodiscard]] Value sum(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Sum of array elements along specified dimension (`sum(x, dim)`).
/// @param x Input array.
/// @param dim Dimension along which to sum (1-based, 0 = first non-singleton).
/// @param mr Memory resource.
/// @return Sum array.
/// @see prod, mean, cumsum
[[nodiscard]] Value sum(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Product of array elements along first non-singleton dimension (`prod(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Product array.
/// @see sum, mean, cumprod
[[nodiscard]] Value prod(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Product of array elements along specified dimension (`prod(x, dim)`).
/// @param x Input array.
/// @param dim Dimension along which to operate (1-based, 0 = first non-singleton).
/// @param mr Memory resource.
/// @return Product array.
/// @see sum, mean, cumprod
[[nodiscard]] Value prod(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Mean (arithmetic average) of array elements (`mean(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Mean array.
/// @see sum, median
[[nodiscard]] Value mean(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Mean (arithmetic average) of array elements along dimension (`mean(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension (1-based, 0 = first non-singleton).
/// @param mr Memory resource.
/// @return Mean array.
/// @see sum, median
[[nodiscard]] Value mean(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Largest elements in array. Returns tuple `(values, indices)` (`[M, I] = max(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Tuple containing `{max_values, max_indices}`.
/// @see min, maxOmitNan
keel::Tuple<Value, Value> max(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Largest elements in array along specified dimension (`[M, I] = max(x, [], dim)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Tuple containing `{max_values, max_indices}`.
keel::Tuple<Value, Value> max(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Element-wise maximum of two arrays (`max(a, b)`).
/// @param a First array.
/// @param b Second array.
/// @param mr Memory resource.
/// @return Element-wise maximum array.
[[nodiscard]] Value max(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Largest elements in array along dimension omitting NaN values (`max(x, [], dim, 'omitnan')`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Tuple containing `{max_values, max_indices}`.
keel::Tuple<Value, Value> maxOmitNan(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Element-wise maximum of two arrays omitting NaNs (`max(a, b, 'omitnan')`).
/// @param a First array.
/// @param b Second array.
/// @param mr Memory resource.
/// @return Element-wise maximum.
[[nodiscard]] Value maxOmitNanBinary(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Smallest elements in array. Returns tuple `(values, indices)` (`[M, I] = min(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Tuple containing `{min_values, min_indices}`.
/// @see max, minOmitNan
keel::Tuple<Value, Value> min(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Smallest elements in array along dimension (`[M, I] = min(x, [], dim)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Tuple containing `{min_values, min_indices}`.
keel::Tuple<Value, Value> min(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Element-wise minimum of two arrays (`min(a, b)`).
/// @param a First array.
/// @param b Second array.
/// @param mr Memory resource.
/// @return Element-wise minimum.
[[nodiscard]] Value min(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Smallest elements in array along dimension omitting NaNs (`min(x, [], dim, 'omitnan')`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Tuple containing `{min_values, min_indices}`.
keel::Tuple<Value, Value> minOmitNan(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Element-wise minimum of two arrays omitting NaNs (`min(a, b, 'omitnan')`).
/// @param a First array.
/// @param b Second array.
/// @param mr Memory resource.
/// @return Element-wise minimum.
[[nodiscard]] Value minOmitNanBinary(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Cumulative sum of array elements (`cumsum(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Cumulative sum array.
/// @see sum, cumprod
[[nodiscard]] Value cumsum(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Cumulative sum of array elements along specified dimension (`cumsum(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Cumulative sum array.
[[nodiscard]] Value cumsum(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Cumulative product of array elements (`cumprod(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Cumulative product array.
/// @see prod, cumsum
[[nodiscard]] Value cumprod(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Cumulative product of array elements along specified dimension (`cumprod(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Cumulative product array.
[[nodiscard]] Value cumprod(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Cumulative maximum of array elements (`cummax(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Cumulative maximum array.
/// @see max, cummin
[[nodiscard]] Value cummax(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Cumulative maximum of array elements along dimension (`cummax(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Cumulative maximum array.
[[nodiscard]] Value cummax(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Cumulative minimum of array elements (`cummin(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Cumulative minimum array.
/// @see min, cummax
[[nodiscard]] Value cummin(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Cumulative minimum of array elements along dimension (`cummin(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension.
/// @param mr Memory resource.
/// @return Cumulative minimum array.
[[nodiscard]] Value cummin(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Differences between adjacent elements (`diff(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return First-order differences array.
[[nodiscard]] Value diff(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Nth-order differences between elements along dimension (`diff(x, n, dim)`).
/// @param x Input array.
/// @param n Difference order (default 1).
/// @param dim Operating dimension (default 0 for first non-singleton).
/// @param mr Memory resource.
/// @return Nth-order difference array.
[[nodiscard]] Value diff(const Value &x, keel::i32 n, keel::i32 dim = 0, keel::Allocator *mr = nullptr);

/// @brief True if any element along dimension is nonzero (`any(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension (0 for first non-singleton).
/// @param mr Memory resource.
/// @return Logical array.
[[nodiscard]] Value anyOf(const Value &x, keel::i32 dim = 0, keel::Allocator *mr = nullptr);

/// @brief True if all elements along dimension are nonzero (`all(x, dim)`).
/// @param x Input array.
/// @param dim Operating dimension (0 for first non-singleton).
/// @param mr Memory resource.
/// @return Logical array.
[[nodiscard]] Value allOf(const Value &x, keel::i32 dim = 0, keel::Allocator *mr = nullptr);

// ── Random Number Generation ────────────────────────────────────────────────
// See RngContext-taking declarations re-exported at header top.

/// @brief Binning method for histograms.
enum class HistBinMethod {
    Auto,
    Scott,
    Fd,
    Integers,
    Sturges,
    Sqrt
};

/// @brief Histogram normalization type.
enum class HistNorm {
    Count,
    Probability,
    CountDensity,
    Pdf,
    CumCount,
    Cdf
};

/// @brief Specification for automatic histogram bin estimation.
struct HistBinSpec {
    HistBinMethod method = HistBinMethod::Auto;
    bool hasNumBins = false;
    keel::f64 numBins = 0.0;
    bool hasBinWidth = false;
    keel::f64 binWidth = 0.0;
    bool hasBinLimits = false;
    keel::f64 limLo = 0.0;
    keel::f64 limHi = 0.0;
};

// ── Set Operations & Discrete Analysis ──────────────────────────────────────

/// @brief Unique values in array (`unique(x)`).
/// @param x Input array.
/// @param stable True to preserve original order, false to return sorted values.
/// @param mr Memory resource.
/// @return Vector of unique values.
/// @see ismember, setUnion
[[nodiscard]] Value unique(const Value &x, bool stable = false, keel::Allocator *mr = nullptr);

/// @brief Unique rows of 2-D matrix (`unique(x, 'rows')`).
/// @param x 2-D matrix.
/// @param stable True to preserve order.
/// @param mr Memory resource.
/// @return Matrix containing unique rows.
[[nodiscard]] Value uniqueRows(const Value &x, bool stable = false, keel::Allocator *mr = nullptr);

/// @brief Unique values with index mappings (`[C, ia, ic] = unique(x)`).
/// @param x Input array.
/// @param stable True for occurrence ordering.
/// @param last True to return last occurrence index instead of first.
/// @param mr Memory resource.
/// @return Tuple containing `{C, ia, ic}`.
keel::Tuple<Value, Value, Value> uniqueWithIndices(const Value &x, bool stable = false, bool last = false, keel::Allocator *mr = nullptr);

/// @brief Unique rows with index mappings (`[C, ia, ic] = unique(x, 'rows')`).
/// @param x 2-D matrix.
/// @param stable True for occurrence ordering.
/// @param last True to return last occurrence index.
/// @param mr Memory resource.
/// @return Tuple containing `{C, ia, ic}`.
keel::Tuple<Value, Value, Value> uniqueRowsWithIndices(const Value &x, bool stable = false, bool last = false, keel::Allocator *mr = nullptr);

/// @brief Tests if array elements are members of set (`ismember(a, b)`).
/// @param a Query array.
/// @param b Set array.
/// @param mr Memory resource.
/// @return Logical array matching shape of `a`.
/// @see unique, setIntersect, ismemberWithLoc, ismemberRows
[[nodiscard]] Value ismember(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Tests membership with 1-based match indices (`[lia, loc] = ismember(a, b)`).
/// @param a Query array.
/// @param b Set array.
/// @param mr Memory resource.
/// @return Pair `{lia, loc}`.
[[nodiscard]] keel::Pair<Value, Value> ismemberWithLoc(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Tests row-wise set membership (`[lia, loc] = ismember(A, B, 'rows')`).
/// @param a Query 2-D matrix.
/// @param b Set 2-D matrix.
/// @param wantLoc True to populate the second element with 1-based row indices.
/// @param mr Memory resource.
/// @return Pair `{lia, loc}`.
[[nodiscard]] keel::Pair<Value, Value> ismemberRows(const Value &a, const Value &b, bool wantLoc = true, keel::Allocator *mr = nullptr);

/// @brief Tests membership for complex/general types with location indices (`[lia, loc] = ismember(...)`).
/// @param a Query array.
/// @param b Set array.
/// @param wantLoc True to return matched index locations.
/// @param mr Memory resource.
/// @return Pair `{lia, loc}`.
keel::Pair<Value, Value> ismemberComplex(const Value &a, const Value &b, bool wantLoc, keel::Allocator *mr = nullptr);

/// @brief Set union of two arrays (`union(a, b)`).
/// @param a First set array.
/// @param b Second set array.
/// @param stable True to keep occurrence order.
/// @param mr Memory resource.
/// @return Combined unique values.
/// @see setIntersect, setDiff
[[nodiscard]] Value setUnion(const Value &a, const Value &b, bool stable = false, keel::Allocator *mr = nullptr);

/// @brief Set union with optional index mappings (`[c, ia, ib] = union(a, b, ...)`).
/// @param a First set array.
/// @param b Second set array.
/// @param stable True to keep occurrence order.
/// @param outs Output slots `{c}` / `{c, ia}` / `{c, ia, ib}`.
/// @param mr Memory resource.
void setUnion(const Value &a, const Value &b, bool stable, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N Number of outputs (`2` or `3`).
/// @param a First set array.
/// @param b Second set array.
/// @param stable True to keep occurrence order.
/// @param mr Memory resource.
/// @return Tuple `{c, ia}` or `{c, ia, ib}`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> setUnion(const Value &a, const Value &b, bool stable = false, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    setUnion(a, b, stable, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Row-wise set union (`[c, ia, ib] = union(A, B, 'rows')`).
/// @param a First 2-D matrix.
/// @param b Second 2-D matrix.
/// @param outs Output slots `{c}` / `{c, ia}` / `{c, ia, ib}`.
/// @param mr Memory resource.
void setUnionRows(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a First 2-D matrix.
/// @param b Second 2-D matrix.
/// @param mr Memory resource.
/// @return Matrix of sorted unique rows in `a` or `b`.
[[nodiscard]] inline Value setUnionRows(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    Value out;
    setUnionRows(a, b, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @overload
/// @tparam N Number of outputs (`2` or `3`).
/// @param a First 2-D matrix.
/// @param b Second 2-D matrix.
/// @param mr Memory resource.
/// @return Tuple `{c, ia}` or `{c, ia, ib}`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> setUnionRows(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    setUnionRows(a, b, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Set intersection of two arrays (`intersect(a, b)`).
/// @param a First set array.
/// @param b Second set array.
/// @param stable True to keep order.
/// @param mr Memory resource.
/// @return Common unique values.
/// @see setUnion, setDiff
[[nodiscard]] Value setIntersect(const Value &a, const Value &b, bool stable = false, keel::Allocator *mr = nullptr);

/// @brief Set intersection with optional index mappings (`[c, ia, ib] = intersect(a, b, ...)`).
/// @param a First set array.
/// @param b Second set array.
/// @param stable True to keep order.
/// @param outs Output slots `{c}` / `{c, ia}` / `{c, ia, ib}`.
/// @param mr Memory resource.
void setIntersect(const Value &a, const Value &b, bool stable, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N Number of outputs (`2` or `3`).
/// @param a First set array.
/// @param b Second set array.
/// @param stable True to keep order.
/// @param mr Memory resource.
/// @return Tuple `{c, ia}` or `{c, ia, ib}`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> setIntersect(const Value &a, const Value &b, bool stable = false, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    setIntersect(a, b, stable, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Row-wise set intersection (`[c, ia, ib] = intersect(A, B, 'rows')`).
/// @param a First 2-D matrix.
/// @param b Second 2-D matrix.
/// @param outs Output slots `{c}` / `{c, ia}` / `{c, ia, ib}`.
/// @param mr Memory resource.
void setIntersectRows(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a First 2-D matrix.
/// @param b Second 2-D matrix.
/// @param mr Memory resource.
/// @return Matrix of sorted unique rows common to `a` and `b`.
[[nodiscard]] inline Value setIntersectRows(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    Value out;
    setIntersectRows(a, b, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @overload
/// @tparam N Number of outputs (`2` or `3`).
/// @param a First 2-D matrix.
/// @param b Second 2-D matrix.
/// @param mr Memory resource.
/// @return Tuple `{c, ia}` or `{c, ia, ib}`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> setIntersectRows(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    setIntersectRows(a, b, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Set difference (`setdiff(a, b)`).
/// @param a First set array.
/// @param b Second set array.
/// @param stable True to keep order.
/// @param mr Memory resource.
/// @return Elements in `a` not in `b`.
/// @see setUnion, setxor
[[nodiscard]] Value setDiff(const Value &a, const Value &b, bool stable = false, keel::Allocator *mr = nullptr);

/// @brief Set difference with optional index mappings (`[c, ia] = setdiff(a, b, ...)`).
/// @param a First set array.
/// @param b Second set array.
/// @param stable True to keep order.
/// @param outs Output slots `{c}` / `{c, ia}`.
/// @param mr Memory resource.
void setDiff(const Value &a, const Value &b, bool stable, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N Number of outputs (`2`).
/// @param a First set array.
/// @param b Second set array.
/// @param stable True to keep order.
/// @param mr Memory resource.
/// @return Tuple `{c, ia}`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> setDiff(const Value &a, const Value &b, bool stable = false, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    setDiff(a, b, stable, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Row-wise set difference (`[c, ia] = setdiff(A, B, 'rows')`).
/// @param a First 2-D matrix.
/// @param b Second 2-D matrix.
/// @param outs Output slots `{c}` / `{c, ia}`.
/// @param mr Memory resource.
void setDiffRows(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a First 2-D matrix.
/// @param b Second 2-D matrix.
/// @param mr Memory resource.
/// @return Matrix of sorted unique rows in `a` not in `b`.
[[nodiscard]] inline Value setDiffRows(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    Value out;
    setDiffRows(a, b, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @overload
/// @tparam N Number of outputs (`2`).
/// @param a First 2-D matrix.
/// @param b Second 2-D matrix.
/// @param mr Memory resource.
/// @return Tuple `{c, ia}`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> setDiffRows(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    setDiffRows(a, b, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Set exclusive OR (`setxor(a, b)`).
/// @param a First set array.
/// @param b Second set array.
/// @param mr Memory resource.
/// @return Elements in either `a` or `b` but not both.
/// @see setUnion, setIntersect
[[nodiscard]] Value setxor(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Set exclusive OR with optional index mappings (`[c, ia, ib] = setxor(a, b)`).
/// @param a First set array.
/// @param b Second set array.
/// @param outs Output slots `{c}` / `{c, ia}` / `{c, ia, ib}`.
/// @param mr Memory resource.
void setxor(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N Number of outputs (`2` or `3`).
/// @param a First set array.
/// @param b Second set array.
/// @param mr Memory resource.
/// @return Tuple `{c, ia}` or `{c, ia, ib}`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> setxor(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    setxor(a, b, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Row-wise set exclusive OR (`[c, ia, ib] = setxor(A, B, 'rows')`).
/// @param a First 2-D matrix.
/// @param b Second 2-D matrix.
/// @param outs Output slots `{c}` / `{c, ia}` / `{c, ia, ib}`.
/// @param mr Memory resource.
void setxorRows(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a First 2-D matrix.
/// @param b Second 2-D matrix.
/// @param mr Memory resource.
/// @return Matrix of sorted unique rows in `a` xor `b`.
[[nodiscard]] inline Value setxorRows(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    Value out;
    setxorRows(a, b, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @overload
/// @tparam N Number of outputs (`2` or `3`).
/// @param a First 2-D matrix.
/// @param b Second 2-D matrix.
/// @param mr Memory resource.
/// @return Tuple `{c, ia}` or `{c, ia, ib}`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> setxorRows(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    setxorRows(a, b, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Groups numeric data into bins (`discretize(x, edges)`).
/// @param x Data array.
/// @param edges Bin edges vector.
/// @param mr Memory resource.
/// @return Bin indices array.
[[nodiscard]] Value discretize(const Value &x, const Value &edges, keel::Allocator *mr = nullptr);

/// @brief Histogram count of data into bins (`histc(x, edges)`).
/// @param x Data array.
/// @param edges Bin edges vector.
/// @param mr Memory resource.
/// @return Bin counts array.
[[nodiscard]] Value histc(const Value &x, const Value &edges, keel::Allocator *mr = nullptr);

/// @brief Histogram count of data into bins along dimension (`histc(x, edges, dim)`).
/// @param x Data array.
/// @param edges Bin edges vector.
/// @param dim Operating dimension (`1`-based).
/// @param mr Memory resource.
/// @return Bin counts array.
[[nodiscard]] Value histc(const Value &x, const Value &edges, keel::i32 dim, keel::Allocator *mr = nullptr);

/// @brief Multi-output `histc` (`[n, bin] = histc(x, edges[, dim])`).
/// @param x Data array.
/// @param edges Bin edges vector.
/// @param dim Operating dimension (`1`-based, ignored when `hasDim` is false).
/// @param hasDim True when an explicit dimension was supplied.
/// @param outs Output slots `{n}` or `{n, bin}`.
/// @param mr Memory resource.
void histc(const Value &x, const Value &edges, keel::i32 dim, bool hasDim, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N Number of outputs (`2`).
/// @param x Data array.
/// @param edges Bin edges vector.
/// @param dim Operating dimension (`1`-based, ignored when `hasDim` is false).
/// @param hasDim True when an explicit dimension was supplied.
/// @param mr Memory resource.
/// @return Tuple `{n, bin}`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> histc(const Value &x, const Value &edges, keel::i32 dim = 0, bool hasDim = false, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    histc(x, edges, dim, hasDim, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Computes histogram bin counts (`histcounts(x, edges)`).
/// @param x Data array.
/// @param edges Bin edges vector.
/// @param mr Memory resource.
/// @return Count of values in each bin.
[[nodiscard]] Value histcounts(const Value &x, const Value &edges, keel::Allocator *mr = nullptr);

/// @brief Computes normalized histogram bin values (`histcounts(x, edges, norm)`).
/// @param x Data array.
/// @param edges Bin edges vector.
/// @param norm Normalization scheme (`Count`, `Probability`, `Pdf`, etc.).
/// @param mr Memory resource.
/// @return Normalized bin values.
[[nodiscard]] Value histcounts(const Value &x, const Value &edges, HistNorm norm, keel::Allocator *mr = nullptr);

/// @brief Computes histogram with automatic bin edges selection (`histcounts(x, spec)`).
/// @param x Data array.
/// @param spec Bin specification struct.
/// @param mr Memory resource.
/// @return Bin counts array.
[[nodiscard]] Value histcountsAutoEdges(const Value &x, const HistBinSpec &spec, keel::Allocator *mr = nullptr);

/// @brief Multi-output `histcounts` (`[n, edges, bin] = histcounts(...)`).
/// @param x Data array.
/// @param edgesIn Explicit bin edges (ignored when `haveEdges` is false).
/// @param haveEdges True when `edgesIn` provides explicit edges.
/// @param spec Automatic bin selection specification.
/// @param norm Normalization scheme.
/// @param outs Output slots `{n}` / `{n, edges}` / `{n, edges, bin}`.
/// @param mr Memory resource.
void histcounts(const Value &x, const Value &edgesIn, bool haveEdges, const HistBinSpec &spec, HistNorm norm, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N Number of outputs (`2` or `3`).
/// @param x Data array.
/// @param edgesIn Explicit bin edges (ignored when `haveEdges` is false).
/// @param haveEdges True when `edgesIn` provides explicit edges.
/// @param spec Automatic bin selection specification.
/// @param norm Normalization scheme.
/// @param mr Memory resource.
/// @return Tuple `{n, edges}` or `{n, edges, bin}`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> histcounts(const Value &x, const Value &edgesIn, bool haveEdges, const HistBinSpec &spec, HistNorm norm, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    histcounts(x, edgesIn, haveEdges, spec, norm, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief True if all elements in array are unique (`allunique(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Logical scalar.
[[nodiscard]] Value allunique(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Number of unique elements in array (`numunique(x)`).
/// @param x Input array.
/// @param mr Memory resource.
/// @return Count of distinct values.
[[nodiscard]] Value numunique(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Membership test within numerical tolerance (`ismembertol(a, s, tol)`).
/// @param a Query array.
/// @param s Set array.
/// @param tol Relative/absolute tolerance.
/// @param mr Memory resource.
/// @return Logical array.
[[nodiscard]] Value ismembertol(const Value &a, const Value &s, keel::f64 tol = 1e-6, keel::Allocator *mr = nullptr);

/// @brief Unique elements within numerical tolerance (`uniquetol(x, tol)`).
/// @param x Input array.
/// @param tol Relative/absolute tolerance.
/// @param mr Memory resource.
/// @return Unique elements within tolerance.
[[nodiscard]] Value uniquetol(const Value &x, keel::f64 tol = 1e-6, keel::Allocator *mr = nullptr);

// ── Grouping Operations ─────────────────────────────────────────────────────

/// @brief Result of `findgroups` — `[G, ID]`.
struct FindgroupsResult {
    Value G;   ///< Group index per element (shape of input; NaN = missing).
    Value ID;  ///< Column of unique non-NaN values (sorted ascending).
};

/// @brief Assign 1-based group IDs (`[G, ID] = findgroups(g)`).
///
/// `G[i]` is the group ID of `g[i]`, based on the sorted-unique order of the
/// finite values of `g`; `ID` is the column of those unique values. `NaN`
/// entries are treated as missing (`G[i] = NaN`, excluded from `ID`),
/// matching reference engine semantics. `G` takes the shape of `g`.
///
/// @param g Grouping variable (numeric / logical / char).
/// @param mr Memory resource.
/// @return @ref FindgroupsResult `{ G, ID }`.
/// @see groupcounts, groupsummary, grouptransform
FindgroupsResult findgroups(const Value &g, keel::Allocator *mr = nullptr);

/// @brief Result of `groupcounts` — `[C, GR, P]`.
struct GroupcountsResult {
    Value C;   ///< Count per group (trailing NaN bucket if `g` has any NaN).
    Value GR;  ///< Group representatives (sorted unique; NaN trailing).
    Value P;   ///< Percentage `100 * count / total` per group.
};

/// @brief Count elements per group (`[C, GR, P] = groupcounts(g)`).
///
/// `C` is the per-group element count over the sorted-unique values of `g`;
/// `GR` the matching representatives; `P` the percentages. `NaN` entries
/// form a single trailing bucket (matching reference engine semantics).
///
/// @param g Grouping variable.
/// @param mr Memory resource.
/// @return @ref GroupcountsResult `{ C, GR, P }`.
/// @see findgroups, groupsummary
GroupcountsResult groupcounts(const Value &g, keel::Allocator *mr = nullptr);

/// @brief Result of the array form of `groupsummary` — `[B, BG, BC]`.
struct GroupsummaryResult {
    Value B;   ///< `nGroups x cols(A)` per-group, per-column reduction.
    Value BG;  ///< Group representatives (sorted unique; NaN trailing).
    Value BC;  ///< Element count per group.
};

/// @brief Per-group reduction (`[B, BG, BC] = groupsummary(A, G, method)`).
///
/// Groups the rows of `A` (length-`size(A,1)` grouping vector `G`) and
/// applies `method` per group, per column. Supported `method` strings:
/// `"sum"`, `"mean"`, `"median"`, `"max"`, `"min"`, `"std"`, `"var"`,
/// `"numunique"`, `"nnz"`, `"mode"`, `"all"`, `"any"`. `NaN` group values
/// form a single trailing bucket.
///
/// @param A Column vector or matrix (DOUBLE).
/// @param G Grouping vector, length `size(A,1)`.
/// @param method Reduction method string.
/// @param mr Memory resource.
/// @return @ref GroupsummaryResult `{ B, BG, BC }`.
/// @see findgroups, groupcounts, grouptransform
GroupsummaryResult groupsummary(const Value &A, const Value &G,
                                keel::StringRef method,
                                keel::Allocator *mr = nullptr);

/// @brief Group transformation (`grouptransform(A, G, method)`).
///
/// Supported string methods: `"meancenter"`, `"zscore"`, `"norm"`,
/// `"rescale"`, `"meanfill"`, `"linearfill"`.
///
/// @param A Column vector or matrix (DOUBLE).
/// @param G Grouping vector, length `size(A,1)`.
/// @param method Transformation method string.
/// @param mr Memory resource.
/// @return Transformed array with same shape as @p A.
/// @see groupsummary, findgroups
[[nodiscard]] Value grouptransform(const Value &A, const Value &G,
                     keel::StringRef method,
                     keel::Allocator *mr = nullptr);

/// @brief Built-in reducers recognised by @ref accumarray.
enum class AccumReducer {
    Sum,   ///< `@sum` (additive identity 0).
    Max,   ///< `@max`.
    Min,   ///< `@min`.
    Prod,  ///< `@prod` (multiplicative identity 1).
    Mean,  ///< `@mean`.
    Any,   ///< `@any` (logical OR).
    All    ///< `@all` (logical AND).
};

/// @brief Group-by reduction (`A = accumarray(subs, vals, sz, fn, fillVal)`).
///
/// Each row of `subs` is a 1-based multi-dim index into the output `A`.
/// `vals(i)` is contributed to `A(subs(i, :))` via the reducer `op`.
/// Output shape is `outShape`; pass empty span to auto-derive from
/// `max(subs)` per column. Cells with no contributions get `fillVal`.
///
/// @param subs      `N x D` matrix of 1-based subscripts.
/// @param vals      Length-`N` vector of contributions, or a scalar (broadcast).
/// @param outShape  Output shape; empty span -> derive from `max(subs)`.
/// @param op        Built-in reducer (see @ref AccumReducer).
/// @param fillVal   Default value for untouched cells (default 0).
/// @param mr        Memory resource (nullptr -> process default).
/// @return          Accumulated output array of shape `outShape`.
[[nodiscard]] Value accumarray(const Value &subs, const Value &vals, keel::ArrayRef<keel::usize> outShape,
                 AccumReducer op = AccumReducer::Sum, keel::f64 fillVal = 0.0,
                 keel::Allocator *mr = nullptr);


/// @}
} // namespace numkit::builtin
