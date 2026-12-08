// src/builtin/datafun/sets_rows.cpp
//
// Row-wise set operations ('rows' flag) plus allunique, numunique, ismembertol, and uniquetol.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/hash.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/tuple.h>
#include <numkit/builtin/datafun.hpp>
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/rows_helpers.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

namespace {

using RowKey = keel::Array<keel::f64>;

inline bool rowHasNan(const keel::f64 *p, keel::usize cols, keel::usize rows, keel::usize r)
{
    for (keel::usize c = 0; c < cols; ++c)
        if (keel::is_nan(p[c * rows + r])) return true;
    return false;
}

inline RowKey extractRow(const keel::f64 *p, keel::usize cols, keel::usize rows,
                         keel::usize r, keel::Allocator *alloc)
{
    RowKey k(alloc);
    k.resize_uninit(cols);
    for (keel::usize c = 0; c < cols; ++c) {
        const keel::f64 v = p[c * rows + r];
        k[c] = (v == 0.0) ? 0.0 : v;
    }
    return k;
}

inline keel::i32 rowLexCmp(const keel::f64 *p, keel::usize cols, keel::usize rows,
                           keel::usize a, keel::usize b)
{
    for (keel::usize c = 0; c < cols; ++c) {
        const keel::f64 av = p[c * rows + a];
        const keel::f64 bv = p[c * rows + b];
        if (av < bv) return -1;
        if (av > bv) return  1;
    }
    return 0;
}

inline Value emptyRowsResult(keel::usize cols, keel::Allocator *alloc)
{
    return Value::matrix(0, cols, ValueType::DOUBLE, alloc);
}

inline void validateUniqueRowsInput(const Value &x, const char *fn)
{
    argcheck::ArgVoice voice;
    voice.badClass = "rowsType";
    voice.not2D    = "rowsND";
    argcheck::require(x, fn, "A", 1, argcheck::classMaskOf(argcheck::ClsDbl),
                      argcheck::Attr::Matrix2D, voice);
}

inline bool nearlyEqualTol(keel::f64 x, keel::f64 y, keel::f64 tol) noexcept
{
    if (x == y) return true;
    if (keel::is_nan(x) || keel::is_nan(y)) return false;
    const keel::f64 s = keel::max(keel::abs(x), keel::abs(y));
    return keel::abs(x - y) <= tol * keel::max(1.0, s);
}

enum class RowsOpKind { Union, Intersect, Setdiff };

void setOpRowsImpl(const Value &aIn, const Value &bIn, RowsOpKind kind, const char *fn,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    const ValueType outType = ops::preservedSetOpType(aIn.type(), bIn.type());
    const Value A = ops::widenToFloat64(aIn, mr);
    const Value B = ops::widenToFloat64(bIn, mr);
    validateUniqueRowsInput(A, fn);
    validateUniqueRowsInput(B, fn);
    const keel::usize ar = A.dims().rows(), ac = A.dims().cols();
    const keel::usize br = B.dims().rows(), bc = B.dims().cols();
    if (ar > 0 && br > 0 && ac != bc)
        throw Error(keel::format("{}: 'rows' inputs must have the same number of columns", fn),
                    0, 0, fn, "", keel::format("numkit:{}:rowsCols", fn));
    const keel::usize cols = (ar > 0) ? ac : bc;
    auto makeColVec = [&](keel::ArrayRef<keel::f64> v) {
        Value col = Value::matrix(v.size(), 1, ValueType::DOUBLE, mr);
        if (!v.empty()) keel::copy(v.begin(), v.end(), col.doubleDataMut());
        return col;
    };

    if (kind == RowsOpKind::Union) {
        const keel::usize nr = ar + br;
        if (nr == 0) {
            outs[0] = ops::narrowDoubleToType(emptyRowsResult(cols, mr), outType, mr);
            if (outs.size() >= 2) outs[1] = Value::matrix(0, 1, ValueType::DOUBLE, mr);
            if (outs.size() >= 3) outs[2] = Value::matrix(0, 1, ValueType::DOUBLE, mr);
            return;
        }
        auto combined = Value::matrix(nr, cols, ValueType::DOUBLE, mr);
        keel::f64 *cd = combined.doubleDataMut();
        const keel::f64 *ad = (ar > 0) ? A.doubleData() : nullptr;
        const keel::f64 *bd = (br > 0) ? B.doubleData() : nullptr;
        for (keel::usize c = 0; c < cols; ++c) {
            for (keel::usize r = 0; r < ar; ++r) cd[c * nr + r]      = ad[c * ar + r];
            for (keel::usize r = 0; r < br; ++r) cd[c * nr + ar + r] = bd[c * br + r];
        }
        if (outs.size() <= 1) {
            outs[0] = ops::narrowDoubleToType(uniqueRows(combined, false, mr), outType, mr);
            return;
        }
        auto [uRows, iaAll, icAll] = uniqueRowsWithIndices(combined, /*stable=*/false, /*last=*/false, mr);
        (void)icAll;
        keel::ArenaTemp scratchU = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> iaView = iaAll.viewDouble(scratchU);
        keel::Array<keel::f64> iaVec(scratchU.allocator()), ibVec(scratchU.allocator());
        for (keel::usize i = 0; i < iaView.size(); ++i) {
            const keel::usize idx1 = keel::as<keel::usize>(iaView[i]);
            if (idx1 <= ar) iaVec.push_back(keel::as<keel::f64>(idx1));
            else            ibVec.push_back(keel::as<keel::f64>(idx1 - ar));
        }
        outs[0] = ops::narrowDoubleToType(keel::move(uRows), outType, mr);
        if (outs.size() >= 2) outs[1] = makeColVec(iaVec);
        if (outs.size() >= 3) outs[2] = makeColVec(ibVec);
        return;
    }

    const bool wantInB = (kind == RowsOpKind::Intersect);
    if (ar == 0) {
        outs[0] = ops::narrowDoubleToType(emptyRowsResult(cols, mr), outType, mr);
        if (outs.size() >= 2) outs[1] = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        if (outs.size() >= 3 && wantInB) outs[2] = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        return;
    }
    const keel::f64 *ad = A.doubleData();
    const keel::f64 *bd = (br > 0) ? B.doubleData() : nullptr;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::HashMap<RowKey, keel::usize> bset(scratch.allocator());
    for (keel::usize r = 0; r < br; ++r)
        if (!rowHasNan(bd, bc, br, r))
            bset.try_insert(extractRow(bd, bc, br, r, scratch.allocator()), r + 1);

    keel::HashSet<RowKey> seen(scratch.allocator());
    auto nonNan = keel::Array<keel::usize>(scratch.allocator());
    auto nanIdx = keel::Array<keel::usize>(scratch.allocator());
    for (keel::usize r = 0; r < ar; ++r) {
        if (rowHasNan(ad, ac, ar, r)) {
            if (!wantInB) nanIdx.push_back(r);
            continue;
        }
        RowKey key = extractRow(ad, ac, ar, r, scratch.allocator());
        if (bset.contains(key) != wantInB) continue;
        if (seen.insert(keel::move(key))) nonNan.push_back(r);
    }
    keel::sort(nonNan.begin(), nonNan.end(),
               [ad, ac, ar](keel::usize a, keel::usize b) { return rowLexCmp(ad, ac, ar, a, b) < 0; });
    nonNan.append(nanIdx);
    if (outs.size() >= 2) {
        keel::Array<keel::f64> iaVec(nonNan.size(), scratch.allocator());
        for (keel::usize i = 0; i < nonNan.size(); ++i)
            iaVec[i] = keel::as<keel::f64>(nonNan[i] + 1);
        outs[1] = makeColVec(iaVec);
    }
    if (wantInB && outs.size() >= 3) {
        keel::Array<keel::f64> ibVec(nonNan.size(), scratch.allocator());
        for (keel::usize i = 0; i < nonNan.size(); ++i) {
            RowKey key = extractRow(ad, ac, ar, nonNan[i], scratch.allocator());
            ibVec[i] = keel::as<keel::f64>(*bset.get(key));
        }
        outs[2] = makeColVec(ibVec);
    }
    Value res = nonNan.empty()
        ? emptyRowsResult(cols, mr)
        : numkit::ops::collectRowsByIndex(A, nonNan.data(), nonNan.size(), mr);
    outs[0] = ops::narrowDoubleToType(keel::move(res), outType, mr);
}

} // namespace

Value uniqueRows(const Value &xIn, bool stable, keel::Allocator *alloc)
{
    const ValueType origType = xIn.type();
    const Value x = ops::widenToFloat64(xIn, alloc);
    validateUniqueRowsInput(x, "unique");
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    if (rows == 0)
        return ops::narrowDoubleToType(emptyRowsResult(cols, alloc), origType, alloc);

    const keel::f64 *src = x.doubleData();
    keel::ArenaTemp scratch = keel::get_scratch(alloc);

    if (stable) {
        keel::HashMap<RowKey, keel::usize> seen(scratch.allocator());
        seen.reserve(rows);
        keel::Array<keel::usize> uniqRows(scratch.allocator());
        for (keel::usize r = 0; r < rows; ++r) {
            if (rowHasNan(src, cols, rows, r)) {
                uniqRows.push_back(r);
            } else if (seen.try_insert(extractRow(src, cols, rows, r, scratch.allocator()), r).inserted) {
                uniqRows.push_back(r);
            }
        }
        return ops::narrowDoubleToType(
            numkit::ops::collectRowsByIndex(x, uniqRows.data(), uniqRows.size(), alloc), origType, alloc);
    }

    keel::HashMap<RowKey, keel::usize> firstIdx(scratch.allocator());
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

    return ops::narrowDoubleToType(
        numkit::ops::collectRowsByIndex(x, uniqRows.data(), uniqRows.size(), alloc), origType, alloc);
}

keel::Tuple<Value, Value, Value>
uniqueRowsWithIndices(const Value &xIn, bool stable, bool last, keel::Allocator *alloc)
{
    const ValueType origType = xIn.type();
    const Value x = ops::widenToFloat64(xIn, alloc);
    validateUniqueRowsInput(x, "unique");
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    if (rows == 0) {
        return keel::make_tuple(
            ops::narrowDoubleToType(emptyRowsResult(cols, alloc), origType, alloc),
            Value::matrix(0, 1, ValueType::DOUBLE, alloc),
            Value::matrix(0, 1, ValueType::DOUBLE, alloc));
    }

    const keel::f64 *src = x.doubleData();
    keel::ArenaTemp scratch = keel::get_scratch(alloc);

    if (stable) {
        keel::HashMap<RowKey, keel::usize> posByKey(scratch.allocator());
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

        auto icCol = Value::matrix(rows, 1, ValueType::DOUBLE, alloc);
        keel::f64 *ic = icCol.doubleDataMut();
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
            ops::narrowDoubleToType(
                numkit::ops::collectRowsByIndex(x, uniqRows.data(), uniqRows.size(), alloc), origType, alloc),
            keel::move(iaCol), keel::move(icCol));
    }

    keel::HashMap<RowKey, keel::usize> firstIdx(scratch.allocator());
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

    keel::HashMap<RowKey, keel::usize> rankByKey(scratch.allocator());
    rankByKey.reserve(nanRankBase);
    for (keel::usize r = 0; r < nanRankBase; ++r)
        rankByKey.put(extractRow(src, cols, rows, uniqRows[r], scratch.allocator()), r);

    auto icCol = Value::matrix(rows, 1, ValueType::DOUBLE, alloc);
    keel::f64 *ic = icCol.doubleDataMut();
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

    return keel::make_tuple(
        ops::narrowDoubleToType(
            numkit::ops::collectRowsByIndex(x, uniqRows.data(), uniqRows.size(), alloc), origType, alloc),
        keel::move(iaCol), keel::move(icCol));
}

keel::Pair<Value, Value>
ismemberRows(const Value &aIn, const Value &bIn, bool wantLoc, keel::Allocator *mr)
{
    const Value A = ops::widenToFloat64(aIn, mr);
    const Value B = ops::widenToFloat64(bIn, mr);
    validateUniqueRowsInput(A, "ismember");
    validateUniqueRowsInput(B, "ismember");
    const keel::usize ar = A.dims().rows(), ac = A.dims().cols();
    const keel::usize br = B.dims().rows(), bc = B.dims().cols();
    if (ar > 0 && br > 0 && ac != bc)
        throw Error("ismember: 'rows' inputs must have the same number of columns",
                    0, 0, "ismember", "", "numkit:ismember:rowsCols");

    Value tf = Value::matrix(ar, 1, ValueType::LOGICAL, mr);
    keel::u8 *tfd = (ar > 0) ? tf.logicalDataMut() : nullptr;
    Value loc;
    keel::f64 *lo = nullptr;
    if (wantLoc) {
        loc = Value::matrix(ar, 1, ValueType::DOUBLE, mr);
        if (ar > 0) lo = loc.doubleDataMut();
    }
    if (ar == 0) return {keel::move(tf), keel::move(loc)};

    const keel::f64 *ad = A.doubleData();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::HashMap<RowKey, keel::f64> bmap(scratch.allocator());
    if (br > 0) {
        const keel::f64 *bd = B.doubleData();
        for (keel::usize r = 0; r < br; ++r)
            if (!rowHasNan(bd, bc, br, r))
                bmap.try_insert(extractRow(bd, bc, br, r, scratch.allocator()),
                                keel::as<keel::f64>(r + 1));
    }
    for (keel::usize r = 0; r < ar; ++r) {
        if (rowHasNan(ad, ac, ar, r)) {
            tfd[r] = 0;
            if (lo) lo[r] = 0.0;
            continue;
        }
        RowKey key = extractRow(ad, ac, ar, r, scratch.allocator());
        const keel::f64 *found = bmap.get(key);
        tfd[r] = found ? 1 : 0;
        if (lo) lo[r] = found ? *found : 0.0;
    }
    return {keel::move(tf), keel::move(loc)};
}

void setUnionRows(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    setOpRowsImpl(a, b, RowsOpKind::Union, "union", outs, mr);
}

void setIntersectRows(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    setOpRowsImpl(a, b, RowsOpKind::Intersect, "intersect", outs, mr);
}

void setDiffRows(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    setOpRowsImpl(a, b, RowsOpKind::Setdiff, "setdiff", outs, mr);
}

void setxorRows(const Value &aIn, const Value &bIn, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    const ValueType outType = ops::preservedSetOpType(aIn.type(), bIn.type());
    const Value A = ops::widenToFloat64(aIn, mr);
    const Value B = ops::widenToFloat64(bIn, mr);
    validateUniqueRowsInput(A, "setxor");
    validateUniqueRowsInput(B, "setxor");
    const keel::usize ar = A.dims().rows(), ac = A.dims().cols();
    const keel::usize br = B.dims().rows(), bc = B.dims().cols();
    if (ar > 0 && br > 0 && ac != bc)
        throw Error("setxor: 'rows' inputs must have the same number of columns",
                    0, 0, "setxor", "", "numkit:setxor:rowsCols");
    const keel::usize cols = (ar > 0) ? ac : bc;
    const keel::usize nr = ar + br;
    auto makeColVec = [&](keel::ArrayRef<keel::f64> v) {
        Value col = Value::matrix(v.size(), 1, ValueType::DOUBLE, mr);
        if (!v.empty()) keel::copy(v.begin(), v.end(), col.doubleDataMut());
        return col;
    };
    if (nr == 0) {
        outs[0] = ops::narrowDoubleToType(emptyRowsResult(cols, mr), outType, mr);
        if (outs.size() >= 2) outs[1] = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        if (outs.size() >= 3) outs[2] = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        return;
    }

    auto combined = Value::matrix(nr, cols, ValueType::DOUBLE, mr);
    keel::f64 *cd = combined.doubleDataMut();
    const keel::f64 *ad = (ar > 0) ? A.doubleData() : nullptr;
    const keel::f64 *bd = (br > 0) ? B.doubleData() : nullptr;
    for (keel::usize c = 0; c < cols; ++c) {
        for (keel::usize r = 0; r < ar; ++r) cd[c * nr + r]      = ad[c * ar + r];
        for (keel::usize r = 0; r < br; ++r) cd[c * nr + ar + r] = bd[c * br + r];
    }
    const keel::f64 *cdp = combined.doubleData();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::HashSet<RowKey> aset(scratch.allocator()), bset(scratch.allocator());
    for (keel::usize r = 0; r < ar; ++r)
        if (!rowHasNan(cdp, cols, nr, r))
            aset.insert(extractRow(cdp, cols, nr, r, scratch.allocator()));
    for (keel::usize r = 0; r < br; ++r)
        if (!rowHasNan(cdp, cols, nr, ar + r))
            bset.insert(extractRow(cdp, cols, nr, ar + r, scratch.allocator()));

    keel::HashSet<RowKey> seen(scratch.allocator());
    auto nonNan = keel::Array<keel::usize>(scratch.allocator());
    auto nanIdx = keel::Array<keel::usize>(scratch.allocator());
    for (keel::usize ci = 0; ci < nr; ++ci) {
        const bool fromA = (ci < ar);
        if (rowHasNan(cdp, cols, nr, ci)) { nanIdx.push_back(ci); continue; }
        RowKey key = extractRow(cdp, cols, nr, ci, scratch.allocator());
        const auto &other = fromA ? bset : aset;
        if (other.contains(key)) continue;
        if (seen.insert(keel::move(key))) nonNan.push_back(ci);
    }
    keel::sort(nonNan.begin(), nonNan.end(),
               [cdp, cols, nr](keel::usize a, keel::usize b) { return rowLexCmp(cdp, cols, nr, a, b) < 0; });
    nonNan.append(nanIdx);
    if (outs.size() >= 2) {
        keel::Array<keel::f64> iaVec(scratch.allocator()), ibVec(scratch.allocator());
        for (keel::usize ci : nonNan) {
            if (ci < ar) iaVec.push_back(keel::as<keel::f64>(ci + 1));
            else         ibVec.push_back(keel::as<keel::f64>(ci - ar + 1));
        }
        outs[1] = makeColVec(iaVec);
        if (outs.size() >= 3) outs[2] = makeColVec(ibVec);
    }
    Value res = nonNan.empty()
        ? emptyRowsResult(cols, mr)
        : numkit::ops::collectRowsByIndex(combined, nonNan.data(), nonNan.size(), mr);
    outs[0] = ops::narrowDoubleToType(keel::move(res), outType, mr);
}

Value allunique(const Value &xIn, keel::Allocator *alloc)
{
    const Value x = ops::widenToFloat64(xIn, alloc);
    const keel::usize n = x.numel();
    if (n <= 1) return Value::logicalScalar(true, alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    keel::HashSet<keel::f64> seen(scratch.allocator());
    seen.reserve(n);
    const keel::f64 *p = x.doubleData();
    for (keel::usize i = 0; i < n; ++i) {
        if (keel::is_nan(p[i])) continue;
        if (!seen.insert(p[i]))
            return Value::logicalScalar(false, alloc);
    }
    return Value::logicalScalar(true, alloc);
}

Value numunique(const Value &xIn, keel::Allocator *alloc)
{
    const Value x = ops::widenToFloat64(xIn, alloc);
    const keel::usize n = x.numel();
    if (n == 0) return Value::scalar(0.0, alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    keel::HashSet<keel::f64> seen(scratch.allocator());
    seen.reserve(n);
    keel::usize nanCount = 0;
    const keel::f64 *p = x.doubleData();
    for (keel::usize i = 0; i < n; ++i) {
        if (keel::is_nan(p[i])) ++nanCount;
        else seen.insert(p[i]);
    }
    return Value::scalar(keel::as<keel::f64>(seen.size() + nanCount), alloc);
}

Value ismembertol(const Value &aIn, const Value &sIn, keel::f64 tol, keel::Allocator *mr)
{
    const Value a = ops::widenToFloat64(aIn, mr);
    const Value s = ops::widenToFloat64(sIn, mr);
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

Value uniquetol(const Value &xIn, keel::f64 tol, keel::Allocator *mr)
{
    const Value x = ops::widenToFloat64(xIn, mr);
    const keel::usize n = x.numel();
    if (n == 0) return Value::matrix(1, 0, ValueType::DOUBLE, mr);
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
