// src/builtin/src/datafun/sets.cpp

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/tuple.h>
#include <keel/memory.h>
#include <keel/complex.h>
#include <numkit/builtin/datafun.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/rows_helpers.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>
#include <keel/math.h>


#include "discrete_detail.hpp"

namespace numkit::builtin {

namespace {

using detail::DoubleHashEq0;
using detail::RowKey;
using detail::RowKeyHash;
using detail::RowKeyEq;
using detail::rowHasNan;
using detail::extractRow;
using detail::rowLexCmp;
using detail::emptyRowsResult;
using detail::validateUniqueRowsInput;

struct IndexedVal {
    keel::f64 v;
    keel::usize origIdx;
};

inline Value emptyRow(keel::Allocator *alloc)
{
    return Value::matrix(1, 0, ValueType::DOUBLE, alloc);
}

inline bool cxUniqLess(keel::c64 a, keel::c64 b) noexcept
{
    const bool an = keel::is_nan(a.real()) || keel::is_nan(a.imag());
    const bool bn = keel::is_nan(b.real()) || keel::is_nan(b.imag());
    if (an || bn) return bn && !an; // non-NaN < NaN
    return ops::complexMagAngleLess(a, b);
}

inline bool cxUniqEqual(keel::c64 a, keel::c64 b) noexcept
{
    return a.real() == b.real() && a.imag() == b.imag(); // NaN never equal
}

keel::Tuple<Value, Value, Value>
uniqueComplexFull(const Value &x, bool stable, bool last, keel::Allocator *alloc)
{
    const keel::usize n = x.numel();
    const keel::c64 *p = x.complexData();
    keel::ArenaTemp scratch = keel::get_scratch(alloc);

    struct UC { keel::c64 v; keel::usize firstIdx; };
    keel::Array<UC> uniq(scratch.allocator());
    keel::Array<keel::usize> ic0(n, scratch.allocator()); // original -> 0-based pos in uniq
    for (keel::usize i = 0; i < n; ++i) {
        const keel::c64 z = p[i];
        const bool nanComp = keel::is_nan(z.real()) || keel::is_nan(z.imag());
        keel::usize found = keel::as<keel::usize>(-1);
        if (!nanComp)
            for (keel::usize k = 0; k < uniq.size(); ++k)
                if (cxUniqEqual(uniq[k].v, z)) { found = k; break; }
        if (found == keel::as<keel::usize>(-1)) { ic0[i] = uniq.size(); uniq.push_back({z, i}); }
        else { ic0[i] = found; if (last) uniq[found].firstIdx = i; }
    }

    const keel::usize u = uniq.size();
    keel::Array<keel::usize> perm(u, scratch.allocator());
    for (keel::usize k = 0; k < u; ++k) perm[k] = k;
    if (!stable)
        keel::stable_sort(perm.begin(), perm.end(),
                         [&](keel::usize a, keel::usize b) { return cxUniqLess(uniq[a].v, uniq[b].v); });
    keel::Array<keel::usize> newRank(u, scratch.allocator());
    for (keel::usize k = 0; k < u; ++k) newRank[perm[k]] = k;

    auto cOut  = Value::matrix(1, u, ValueType::COMPLEX, alloc);
    auto iaRow = Value::matrix(1, u, ValueType::DOUBLE, alloc);
    auto icRow = Value::matrix(1, n, ValueType::DOUBLE, alloc);
    keel::c64 *cd = cOut.complexDataMut();
    keel::f64 *ia = iaRow.doubleDataMut();
    keel::f64 *ici = icRow.doubleDataMut();
    for (keel::usize k = 0; k < u; ++k) {
        cd[k] = uniq[perm[k]].v;
        ia[k] = keel::as<keel::f64>(uniq[perm[k]].firstIdx + 1);
    }
    for (keel::usize i = 0; i < n; ++i)
        ici[i] = keel::as<keel::f64>(newRank[ic0[i]] + 1);
    return keel::make_tuple(keel::move(cOut), keel::move(iaRow), keel::move(icRow));
}

keel::HashSet<keel::f64, DoubleHashEq0>
hashSetNoNaN(const Value &x, keel::Allocator *alloc)
{
    keel::HashSet<keel::f64, DoubleHashEq0> s(alloc);
    s.reserve(x.numel() / 2 + 1);
    const keel::f64 *p = x.doubleData();
    const keel::usize n = x.numel();
    for (keel::usize i = 0; i < n; ++i)
        if (!keel::is_nan(p[i])) s.insert(p[i]);
    return s;
}

inline bool nearlyEqualTol(keel::f64 x, keel::f64 y, keel::f64 tol) noexcept
{
    if (x == y) return true;
    if (keel::is_nan(x) || keel::is_nan(y)) return false;
    const keel::f64 s = keel::max(keel::abs(x), keel::abs(y));
    return keel::abs(x - y) <= tol * keel::max(1.0, s);
}

} // namespace


// ── unique ─────────────────────────────────────────────────────────

Value unique(const Value &x, bool stable, keel::Allocator *alloc)
{
    const keel::usize n = x.numel();
    if (n == 0) return emptyRow(alloc);
    if (x.type() == ValueType::COMPLEX)
        return keel::get<0>(uniqueComplexFull(x, stable, false, alloc));

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const keel::f64 *p = x.doubleData();

    if (stable) {
        // First-occurrence order, no sort. Each NaN is distinct (kept).
        keel::HashSet<keel::f64, DoubleHashEq0> seen(scratch.allocator());
        seen.reserve(n / 2 + 1);
        keel::Array<keel::f64> out(scratch.allocator());
        out.reserve(n);
        for (keel::usize i = 0; i < n; ++i) {
            if (keel::is_nan(p[i])) out.push_back(keel::kNaN);
            else if (seen.insert(p[i])) out.push_back(p[i]);
        }
        return Value::fromRow(out.as_ref(), alloc);
    }

    keel::HashSet<keel::f64, DoubleHashEq0> seen(scratch.allocator());
    seen.reserve(n / 2 + 1);
    keel::usize nanCount = 0;
    for (keel::usize i = 0; i < n; ++i) {
        if (keel::is_nan(p[i])) ++nanCount;
        else seen.insert(p[i]);
    }

    keel::Array<keel::f64> out(scratch.allocator());
    out.reserve(seen.size() + nanCount);
    for (keel::f64 v : seen)
        out.push_back(v);
    keel::sort(out.begin(), out.end());
    for (keel::usize i = 0; i < nanCount; ++i)
        out.push_back(keel::kNaN);
    return Value::fromRow(out.as_ref(), alloc);
}

keel::Tuple<Value, Value, Value>
uniqueWithIndices(const Value &x, bool stable, bool last,
                  keel::Allocator *alloc)
{
    const keel::usize n = x.numel();
    if (n == 0) {
        return keel::make_tuple(emptyRow(alloc), emptyRow(alloc),
                               emptyRow(alloc));
    }
    if (x.type() == ValueType::COMPLEX)
        return uniqueComplexFull(x, stable, last, alloc);

    if (stable) {
        keel::ArenaTemp scratch = keel::get_scratch(alloc);
        keel::HashMap<keel::f64, keel::usize, DoubleHashEq0> posByVal(scratch.allocator());
        posByVal.reserve(n / 2 + 1);
        keel::Array<keel::f64> uVals(scratch.allocator());
        keel::Array<keel::f64> iaVec(scratch.allocator());
        keel::Array<keel::f64> ic(n, scratch.allocator());
        const keel::f64 *p = x.doubleData();
        if (last) {
            keel::HashMap<keel::f64, keel::usize, DoubleHashEq0> lastIdx(scratch.allocator());
            lastIdx.reserve(n / 2 + 1);
            for (keel::usize i = 0; i < n; ++i)
                if (!keel::is_nan(p[i]))
                    lastIdx.put(p[i], i);
            keel::HashSet<keel::f64, DoubleHashEq0> seen(scratch.allocator());
            seen.reserve(lastIdx.size() + n / 2);
            for (keel::usize i = 0; i < n; ++i) {
                if (keel::is_nan(p[i])) {
                    uVals.push_back(keel::kNaN);
                    iaVec.push_back(keel::as<keel::f64>(i + 1));
                    ic[i] = keel::as<keel::f64>(uVals.size());
                    continue;
                }
                if (const keel::usize *li = lastIdx.get(p[i]); li && *li == i) {
                    if (seen.insert(p[i])) {
                        posByVal.put(p[i], uVals.size());
                        uVals.push_back(p[i]);
                        iaVec.push_back(keel::as<keel::f64>(i + 1));
                    }
                }
            }
            for (keel::usize i = 0; i < n; ++i) {
                if (keel::is_nan(p[i])) continue;
                if (const keel::usize *pv = posByVal.get(p[i]))
                    ic[i] = keel::as<keel::f64>(*pv + 1);
            }
        } else {
            // 'stable' (default): first-occurrence order.
            for (keel::usize i = 0; i < n; ++i) {
                if (keel::is_nan(p[i])) {
                    uVals.push_back(keel::kNaN);
                    iaVec.push_back(keel::as<keel::f64>(i + 1));
                    ic[i] = keel::as<keel::f64>(uVals.size());
                } else {
                    auto res = posByVal.try_insert(p[i], uVals.size());
                    if (res.inserted) {
                        uVals.push_back(p[i]);
                        iaVec.push_back(keel::as<keel::f64>(i + 1));
                        ic[i] = keel::as<keel::f64>(uVals.size());
                    } else {
                        ic[i] = keel::as<keel::f64>(*res.value + 1);
                    }
                }
            }
        }
        auto cOut  = Value::matrix(1, uVals.size(), ValueType::DOUBLE, alloc);
        auto iaRow = Value::matrix(1, iaVec.size(), ValueType::DOUBLE, alloc);
        keel::copy(uVals.begin(), uVals.end(), cOut.doubleDataMut());
        keel::copy(iaVec.begin(), iaVec.end(), iaRow.doubleDataMut());
        auto icRow = Value::matrix(1, n, ValueType::DOUBLE, alloc);
        keel::copy(ic.begin(), ic.end(), icRow.doubleDataMut());
        return keel::make_tuple(keel::move(cOut), keel::move(iaRow), keel::move(icRow));
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    keel::HashMap<keel::f64, keel::usize, DoubleHashEq0> firstIdx(scratch.allocator());
    firstIdx.reserve(n / 2 + 1);
    keel::Array<keel::usize> nanIdxOrder(scratch.allocator());
    const keel::f64 *p = x.doubleData();
    for (keel::usize i = 0; i < n; ++i) {
        if (keel::is_nan(p[i])) {
            nanIdxOrder.push_back(i);
        } else if (last) {
            firstIdx.put(p[i], i);         // 'last': keep the last occurrence
        } else {
            firstIdx.try_insert(p[i], i);  // default: keep the first occurrence
        }
    }

    keel::Array<IndexedVal> sorted(scratch.allocator());
    sorted.reserve(firstIdx.size() + nanIdxOrder.size());
    for (const auto &entry : firstIdx)
        sorted.push_back({entry.key, entry.value});
    keel::sort(sorted.begin(), sorted.end(),
              [](const IndexedVal &a, const IndexedVal &b) {
                  return a.v < b.v;
              });
    for (keel::usize idx : nanIdxOrder)
        sorted.push_back({keel::kNaN, idx});

    keel::HashMap<keel::f64, keel::usize, DoubleHashEq0> rankByValue(scratch.allocator());
    rankByValue.reserve(firstIdx.size());
    const keel::usize nanRankBase = sorted.size() - nanIdxOrder.size();
    for (keel::usize r = 0; r < nanRankBase; ++r)
        rankByValue.put(sorted[r].v, r);

    keel::Array<keel::f64> ic(n, scratch.allocator());
    keel::usize nanSeen = 0;
    for (keel::usize i = 0; i < n; ++i) {
        if (keel::is_nan(p[i])) {
            ic[i] = keel::as<keel::f64>(nanRankBase + nanSeen + 1);
            ++nanSeen;
        } else {
            ic[i] = keel::as<keel::f64>(*rankByValue.get(p[i]) + 1);
        }
    }

    auto cOut = Value::matrix(1, sorted.size(), ValueType::DOUBLE, alloc);
    auto iaRow = Value::matrix(1, sorted.size(), ValueType::DOUBLE, alloc);
    for (keel::usize i = 0; i < sorted.size(); ++i) {
        cOut.doubleDataMut()[i]  = sorted[i].v;
        iaRow.doubleDataMut()[i] = keel::as<keel::f64>(sorted[i].origIdx + 1);
    }
    auto icRow = Value::matrix(1, n, ValueType::DOUBLE, alloc);
    keel::copy(ic.begin(), ic.end(), icRow.doubleDataMut());

    return keel::make_tuple(keel::move(cOut), keel::move(iaRow), keel::move(icRow));
}

// ── unique with 'rows' flag ────────────────────────────────────────

Value uniqueRows(const Value &x, bool stable, keel::Allocator *alloc)
{
    validateUniqueRowsInput(x, "unique");
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    if (rows == 0) return emptyRowsResult(cols, alloc);

    const keel::f64 *src = x.doubleData();
    keel::ArenaTemp scratch = keel::get_scratch(alloc);

    if (stable) {
        keel::HashMap<RowKey, keel::usize, RowKeyHash, RowKeyEq> seen(scratch.allocator());
        seen.reserve(rows);
        keel::Array<keel::usize> uniqRows(scratch.allocator());
        for (keel::usize r = 0; r < rows; ++r) {
            if (rowHasNan(src, cols, rows, r)) {
                uniqRows.push_back(r);
            } else if (seen.try_insert(extractRow(src, cols, rows, r, scratch.allocator()), r).inserted) {
                uniqRows.push_back(r);
            }
        }
        return numkit::ops::collectRowsByIndex(x, uniqRows.data(), uniqRows.size(), alloc);
    }

    keel::HashMap<RowKey, keel::usize, RowKeyHash, RowKeyEq> firstIdx(scratch.allocator());
    firstIdx.reserve(rows);
    keel::Array<keel::usize> nanRows(scratch.allocator());
    for (keel::usize r = 0; r < rows; ++r) {
        if (rowHasNan(src, cols, rows, r)) {
            nanRows.push_back(r);
        } else {
            firstIdx.try_insert(extractRow(src, cols, rows, r, scratch.allocator()), r);
        }
    }

    keel::Array<keel::usize> uniqRows(scratch.allocator());
    uniqRows.reserve(firstIdx.size() + nanRows.size());
    for (const auto &entry : firstIdx) uniqRows.push_back(entry.value);
    keel::sort(uniqRows.begin(), uniqRows.end(),
              [src, cols, rows](keel::usize a, keel::usize b) {
                  return rowLexCmp(src, cols, rows, a, b) < 0;
              });
    uniqRows.append(nanRows);

    return numkit::ops::collectRowsByIndex(x, uniqRows.data(), uniqRows.size(), alloc);
}

keel::Tuple<Value, Value, Value>
uniqueRowsWithIndices(const Value &x, bool stable, bool last,
                      keel::Allocator *alloc)
{
    validateUniqueRowsInput(x, "unique");
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    if (rows == 0) {
        return keel::make_tuple(emptyRowsResult(cols, alloc),
                               emptyRow(alloc), emptyRow(alloc));
    }

    const keel::f64 *src = x.doubleData();
    keel::ArenaTemp scratch = keel::get_scratch(alloc);

    if (stable) {
        keel::HashMap<RowKey, keel::usize, RowKeyHash, RowKeyEq> posByKey(scratch.allocator());
        keel::HashMap<keel::usize, keel::usize> posByNanRow(scratch.allocator());
        posByKey.reserve(rows);
        keel::Array<keel::usize> uniqRows(scratch.allocator());
        for (keel::usize r = 0; r < rows; ++r) {
            if (rowHasNan(src, cols, rows, r)) {
                posByNanRow.put(r, uniqRows.size());
                uniqRows.push_back(r);
            } else if (posByKey.try_insert(extractRow(src, cols, rows, r, scratch.allocator()),
                                           uniqRows.size()).inserted) {
                uniqRows.push_back(r);
            }
        }

        auto icRow = Value::matrix(rows, 1, ValueType::DOUBLE, alloc);
        keel::f64 *ic = icRow.doubleDataMut();
        for (keel::usize r = 0; r < rows; ++r) {
            const keel::usize pos = rowHasNan(src, cols, rows, r)
                ? *posByNanRow.get(r)
                : *posByKey.get(extractRow(src, cols, rows, r, scratch.allocator()));
            ic[r] = keel::as<keel::f64>(pos + 1);
        }

        auto iaCol = Value::matrix(uniqRows.size(), 1, ValueType::DOUBLE, alloc);
        keel::f64 *ia = iaCol.doubleDataMut();
        for (keel::usize i = 0; i < uniqRows.size(); ++i)
            ia[i] = keel::as<keel::f64>(uniqRows[i] + 1);

        return keel::make_tuple(
            numkit::ops::collectRowsByIndex(x, uniqRows.data(), uniqRows.size(), alloc),
            keel::move(iaCol), keel::move(icRow));
    }

    keel::HashMap<RowKey, keel::usize, RowKeyHash, RowKeyEq> firstIdx(scratch.allocator());
    firstIdx.reserve(rows);
    keel::Array<keel::usize> nanRowOrder(scratch.allocator());
    for (keel::usize r = 0; r < rows; ++r) {
        if (rowHasNan(src, cols, rows, r)) {
            nanRowOrder.push_back(r);
        } else if (last) {
            firstIdx.put(extractRow(src, cols, rows, r, scratch.allocator()), r);
        } else {
            firstIdx.try_insert(extractRow(src, cols, rows, r, scratch.allocator()), r);
        }
    }

    keel::Array<keel::usize> uniqRows(scratch.allocator());
    uniqRows.reserve(firstIdx.size() + nanRowOrder.size());
    for (const auto &entry : firstIdx) uniqRows.push_back(entry.value);
    keel::sort(uniqRows.begin(), uniqRows.end(),
              [src, cols, rows](keel::usize a, keel::usize b) {
                  return rowLexCmp(src, cols, rows, a, b) < 0;
              });
    const keel::usize nanRankBase = uniqRows.size();
    uniqRows.append(nanRowOrder);

    keel::HashMap<RowKey, keel::usize, RowKeyHash, RowKeyEq> rankByKey(scratch.allocator());
    rankByKey.reserve(nanRankBase);
    for (keel::usize r = 0; r < nanRankBase; ++r)
        rankByKey.put(extractRow(src, cols, rows, uniqRows[r], scratch.allocator()), r);

    auto icRow = Value::matrix(rows, 1, ValueType::DOUBLE, alloc);
    keel::f64 *ic = icRow.doubleDataMut();
    keel::usize nanSeen = 0;
    for (keel::usize r = 0; r < rows; ++r) {
        if (rowHasNan(src, cols, rows, r)) {
            ic[r] = keel::as<keel::f64>(nanRankBase + nanSeen + 1);
            ++nanSeen;
        } else {
            ic[r] = keel::as<keel::f64>(*rankByKey.get(extractRow(src, cols, rows, r, scratch.allocator())) + 1);
        }
    }

    auto iaCol = Value::matrix(uniqRows.size(), 1, ValueType::DOUBLE, alloc);
    keel::f64 *ia = iaCol.doubleDataMut();
    for (keel::usize i = 0; i < uniqRows.size(); ++i)
        ia[i] = keel::as<keel::f64>(uniqRows[i] + 1);

    return keel::make_tuple(numkit::ops::collectRowsByIndex(x, uniqRows.data(), uniqRows.size(), alloc),
                           keel::move(iaCol), keel::move(icRow));
}

// ── ismember ───────────────────────────────────────────────────────

keel::Pair<Value, Value>
ismemberComplex(const Value &a, const Value &b, bool wantLoc, keel::Allocator *alloc)
{
    const keel::usize na = a.numel(), nb = b.numel();
    Value tf = createLike(a, ValueType::LOGICAL, alloc);
    Value loc;
    keel::f64 *lo = nullptr;
    if (wantLoc) { loc = createLike(a, ValueType::DOUBLE, alloc); lo = loc.doubleDataMut(); }
    if (na == 0) return {keel::move(tf), keel::move(loc)};
    keel::u8 *out = tf.logicalDataMut();

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const keel::ArrayRef<keel::c64> av = a.viewComplex(scratch);
    const keel::ArrayRef<keel::c64> bv = b.viewComplex(scratch);
    keel::HashMap<keel::c64, keel::f64> idxB(scratch.allocator());
    idxB.reserve(nb);
    for (keel::usize i = 0; i < nb; ++i) {
        const keel::c64 z = bv[i];
        if (keel::is_nan(z.real()) || keel::is_nan(z.imag())) continue;
        idxB.try_insert(z, keel::as<keel::f64>(i + 1)); // lowest index wins
    }
    for (keel::usize i = 0; i < na; ++i) {
        const keel::c64 z = av[i];
        if (keel::is_nan(z.real()) || keel::is_nan(z.imag())) { out[i] = 0; if (lo) lo[i] = 0.0; continue; }
        const keel::f64 *hit = idxB.get(z);
        out[i] = hit ? 1 : 0;
        if (lo) lo[i] = hit ? *hit : 0.0;
    }
    return {keel::move(tf), keel::move(loc)};
}

enum class CxSetOp { Intersect, Union, Diff };
Value complexSetOp(const Value &a, const Value &b, CxSetOp op, bool stable,
                   keel::Allocator *alloc)
{
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const keel::ArrayRef<keel::c64> av = a.viewComplex(scratch);
    const keel::ArrayRef<keel::c64> bv = b.viewComplex(scratch);
    keel::HashSet<keel::c64> setB(scratch.allocator());
    setB.reserve(b.numel());
    for (keel::usize i = 0; i < b.numel(); ++i) {
        const keel::c64 z = bv[i];
        if (keel::is_nan(z.real()) || keel::is_nan(z.imag())) continue;
        setB.insert(z);
    }
    keel::HashSet<keel::c64> seen(scratch.allocator());
    seen.reserve(a.numel() + b.numel());
    keel::Array<keel::c64> out(scratch.allocator());

    auto consider = [&](keel::c64 z) {
        if (keel::is_nan(z.real()) || keel::is_nan(z.imag())) return;
        const bool inB = setB.contains(z);
        bool keep = (op == CxSetOp::Union) ? true
                  : (op == CxSetOp::Intersect) ? inB
                                               : !inB;
        if (keep && seen.insert(z)) out.push_back(z);
    };
    for (keel::usize i = 0; i < a.numel(); ++i) consider(av[i]);
    if (op == CxSetOp::Union)
        for (keel::usize i = 0; i < b.numel(); ++i) consider(bv[i]);

    if (!stable)
        keel::stable_sort(out.begin(), out.end(),
                         [](keel::c64 x, keel::c64 y) { return ops::complexMagAngleLess(x, y); });

    auto r = Value::matrix(1, out.size(), ValueType::COMPLEX, alloc);
    if (!out.empty())
        keel::copy(out.begin(), out.end(), r.complexDataMut());
    return r;
}

Value ismember(const Value &a, const Value &b, keel::Allocator *alloc)
{
    if (a.type() == ValueType::COMPLEX || b.type() == ValueType::COMPLEX)
        return ismemberComplex(a, b, /*wantLoc=*/false, alloc).first;
    const keel::usize na = a.numel();
    const keel::usize nb = b.numel();

    auto r = createLike(a, ValueType::LOGICAL, alloc);
    if (na == 0) return r;
    if (nb == 0) {
        keel::fill(r.logicalDataMut(), r.logicalDataMut() + na, keel::u8{0});
        return r;
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    keel::HashSet<keel::f64, DoubleHashEq0> setB(scratch.allocator());
    setB.reserve(nb);
    const keel::f64 *pb = b.doubleData();
    for (keel::usize i = 0; i < nb; ++i)
        if (!keel::is_nan(pb[i])) setB.insert(pb[i]);

    const keel::f64 *pa = a.doubleData();
    keel::u8 *out = r.logicalDataMut();
    for (keel::usize i = 0; i < na; ++i) {
        const keel::f64 v = pa[i];
        out[i] = (!keel::is_nan(v) && setB.contains(v)) ? 1 : 0;
    }
    return r;
}

// ── union / intersect / setdiff ────────────────────────────────────

Value setUnion(const Value &a, const Value &b, bool stable, keel::Allocator *alloc)
{
    if (a.type() == ValueType::COMPLEX || b.type() == ValueType::COMPLEX)
        return complexSetOp(a, b, CxSetOp::Union, stable, alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    if (stable) {
        keel::HashSet<keel::f64, DoubleHashEq0> seen(scratch.allocator());
        keel::Array<keel::f64> out(scratch.allocator());
        out.reserve(a.numel() + b.numel());
        const keel::f64 *pa = a.doubleData();
        for (keel::usize i = 0; i < a.numel(); ++i)
            if (!keel::is_nan(pa[i]) && seen.insert(pa[i])) out.push_back(pa[i]);
        const keel::f64 *pbS = b.doubleData();
        for (keel::usize i = 0; i < b.numel(); ++i)
            if (!keel::is_nan(pbS[i]) && seen.insert(pbS[i])) out.push_back(pbS[i]);
        return Value::fromRow(out.as_ref(), alloc);
    }
    auto s = hashSetNoNaN(a, scratch.allocator());
    const keel::f64 *pb = b.doubleData();
    for (keel::usize i = 0; i < b.numel(); ++i)
        if (!keel::is_nan(pb[i])) s.insert(pb[i]);
    keel::Array<keel::f64> out(scratch.allocator());
    out.reserve(s.size());
    for (keel::f64 v : s) out.push_back(v);
    keel::sort(out.begin(), out.end());
    return Value::fromRow(out.as_ref(), alloc);
}

Value setIntersect(const Value &a, const Value &b, bool stable, keel::Allocator *alloc)
{
    if (a.type() == ValueType::COMPLEX || b.type() == ValueType::COMPLEX)
        return complexSetOp(a, b, CxSetOp::Intersect, stable, alloc);
    if (stable) {
        keel::ArenaTemp scr = keel::get_scratch(alloc);
        auto setB = hashSetNoNaN(b, scr.allocator());
        keel::HashSet<keel::f64, DoubleHashEq0> seen(scr.allocator());
        keel::Array<keel::f64> out(scr.allocator());
        const keel::f64 *pa = a.doubleData();
        for (keel::usize i = 0; i < a.numel(); ++i) {
            const keel::f64 v = pa[i];
            if (!keel::is_nan(v) && setB.contains(v) && seen.insert(v))
                out.push_back(v);
        }
        return Value::fromRow(out.as_ref(), alloc);
    }
    const bool aSmaller = a.numel() <= b.numel();
    const Value &small = aSmaller ? a : b;
    const Value &large = aSmaller ? b : a;

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    auto smallSet = hashSetNoNaN(small, scratch.allocator());
    keel::HashSet<keel::f64, DoubleHashEq0> seenInLarge(scratch.allocator());
    seenInLarge.reserve(smallSet.size());
    keel::Array<keel::f64> out(scratch.allocator());
    out.reserve(smallSet.size());

    const keel::f64 *pl = large.doubleData();
    for (keel::usize i = 0; i < large.numel(); ++i) {
        const keel::f64 v = pl[i];
        if (keel::is_nan(v)) continue;
        if (smallSet.contains(v) && seenInLarge.insert(v))
            out.push_back(v);
    }
    keel::sort(out.begin(), out.end());
    return Value::fromRow(out.as_ref(), alloc);
}

Value setDiff(const Value &a, const Value &b, bool stable, keel::Allocator *alloc)
{
    if (a.type() == ValueType::COMPLEX || b.type() == ValueType::COMPLEX)
        return complexSetOp(a, b, CxSetOp::Diff, stable, alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    auto setB = hashSetNoNaN(b, scratch.allocator());
    keel::HashSet<keel::f64, DoubleHashEq0> seen(scratch.allocator());
    seen.reserve(a.numel() / 2 + 1);
    keel::Array<keel::f64> out(scratch.allocator());
    out.reserve(a.numel());
    const keel::f64 *pa = a.doubleData();
    for (keel::usize i = 0; i < a.numel(); ++i) {
        const keel::f64 v = pa[i];
        if (keel::is_nan(v)) continue;
        if (!setB.contains(v) && seen.insert(v))
            out.push_back(v);
    }
    if (!stable) keel::sort(out.begin(), out.end());
    return Value::fromRow(out.as_ref(), alloc);
}


// ════════════════════════════════════════════════════════════════════════
// Pack 16: setxor / allunique / numunique / ismembertol / uniquetol
// ════════════════════════════════════════════════════════════════════════
//
// Builds on the same hash-set / sort+merge primitives used by `unique` /
// `union` / `intersect`. The tolerant variants do an O(N²) sweep — fine
// for the typical cell sizes (≤ 1e4) where these get called.

Value setxor(const Value &a, const Value &b, keel::Allocator *alloc)
{
    // Symmetric difference: { x : x in A xor x in B }.
    if (a.numel() == 0 && b.numel() == 0) return emptyRow(alloc);

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    keel::HashSet<keel::f64, DoubleHashEq0> sa(scratch.allocator()), sb(scratch.allocator());
    sa.reserve(a.numel());
    sb.reserve(b.numel());
    for (keel::usize i = 0; i < a.numel(); ++i) sa.insert(a.doubleData()[i]);
    for (keel::usize i = 0; i < b.numel(); ++i) sb.insert(b.doubleData()[i]);

    keel::Array<keel::f64> out(scratch.allocator());
    out.reserve(sa.size() + sb.size());
    for (keel::f64 v : sa) if (!sb.contains(v)) out.push_back(v);
    for (keel::f64 v : sb) if (!sa.contains(v)) out.push_back(v);
    keel::sort(out.begin(), out.end());
    return Value::fromRow(out.as_ref(), alloc);
}

Value allunique(const Value &x, keel::Allocator *alloc)
{
    const keel::usize n = x.numel();
    if (n <= 1) return Value::logicalScalar(true, alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    keel::HashSet<keel::f64, DoubleHashEq0> seen(scratch.allocator());
    seen.reserve(n);
    const keel::f64 *p = x.doubleData();
    for (keel::usize i = 0; i < n; ++i) {
        if (keel::is_nan(p[i])) continue;
        if (!seen.insert(p[i]))
            return Value::logicalScalar(false, alloc);
    }
    return Value::logicalScalar(true, alloc);
}

Value numunique(const Value &x, keel::Allocator *alloc)
{
    const keel::usize n = x.numel();
    if (n == 0) return Value::scalar(0.0, alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    keel::HashSet<keel::f64, DoubleHashEq0> seen(scratch.allocator());
    seen.reserve(n);
    keel::usize nanCount = 0;
    const keel::f64 *p = x.doubleData();
    for (keel::usize i = 0; i < n; ++i) {
        if (keel::is_nan(p[i])) ++nanCount;
        else seen.insert(p[i]);
    }
    return Value::scalar(keel::as<keel::f64>(seen.size() + nanCount), alloc);
}


Value ismembertol(const Value &a, const Value &s, keel::f64 tol, keel::Allocator *mr)
{
    // Returns logical of size(a). For each a[i], true if there exists
    // s[j] with |a[i] - s[j]| ≤ tol * max(1, |a|, |s|). Naive O(|a||s|).
    auto r = createLike(a, ValueType::LOGICAL, mr);
    const keel::usize na = a.numel(), ns = s.numel();
    const keel::f64 *pa = a.doubleData();
    const keel::f64 *ps = s.doubleData();
    for (keel::usize i = 0; i < na; ++i) {
        bool hit = false;
        for (keel::usize j = 0; j < ns; ++j) {
            if (nearlyEqualTol(pa[i], ps[j], tol)) { hit = true; break; }
        }
        r.logicalDataMut()[i] = hit ? 1 : 0;
    }
    return r;
}

Value uniquetol(const Value &x, keel::f64 tol, keel::Allocator *mr)
{
    // reference engine convention (doc uniquetol): two values u and v are within
    // tolerance iff
    //     |u - v| <= tol * max(|A(:)|)
    // i.e. an ABSOLUTE global tolerance scaled by the input's largest
    // magnitude. Cluster representatives are kept in input/sort order
    // and a candidate joins an existing cluster iff it is within
    // tol*DS of the cluster's representative (i.e. the previously
    // emitted unique value, since input is sorted ascending).
    //
    // Per-pair relative scaling (the previous nk behaviour) gave
    // wildly different cluster counts on dense inputs because the
    // scale shifted with each comparison.
    const keel::usize n = x.numel();
    if (n == 0) return emptyRow(mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto vals = keel::Array<keel::f64>(scratch.allocator());
    vals.reserve(n);
    const keel::f64 *p = x.doubleData();
    keel::f64 dataScale = 0.0;
    for (keel::usize i = 0; i < n; ++i) {
        vals.push_back(p[i]);
        if (!keel::is_nan(p[i])) {
            const keel::f64 m = keel::abs(p[i]);
            if (m > dataScale) dataScale = m;
        }
    }
    keel::sort(vals.begin(), vals.end(),
              [](keel::f64 a, keel::f64 b) {
                  if (keel::is_nan(b)) return !keel::is_nan(a);
                  if (keel::is_nan(a)) return false;
                  return a < b;
              });
    const keel::f64 tolAbs = tol * dataScale;
    auto out = keel::Array<keel::f64>(scratch.allocator());
    out.reserve(n);
    for (keel::f64 v : vals) {
        if (keel::is_nan(v)) {
            // NaNs are unique to themselves -- always emit.
            out.push_back(v);
            continue;
        }
        if (out.empty() || keel::is_nan(out.back())
            || keel::abs(v - out.back()) > tolAbs) {
            out.push_back(v);
        }
    }
    return Value::fromRow(out.as_ref(), mr);
}

} // namespace numkit::builtin
