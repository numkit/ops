// src/builtin/datafun/sets_ops.cpp
//
// Elementwise set operations: unique, ismember, union, intersect, setdiff, setxor.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/hash.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <numkit/builtin/datafun.hpp>
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

namespace {

inline Value emptyRow(keel::Allocator *alloc)
{
    return Value::matrix(1, 0, ValueType::DOUBLE, alloc);
}

inline bool isRowVecShape(const Value &x) noexcept
{
    return !x.dims().is3D() && x.dims().rows() == 1;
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
uniqueStringOrCell(const Value &in, bool stable, bool last, keel::Allocator *mr)
{
    const ValueType origType = in.type();
    const keel::usize n = in.numel();
    const bool isRow = !in.dims().is3D() && in.dims().rows() == 1 && in.dims().cols() > 1;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();
    auto getElemStr = [&](keel::usize idx) -> keel::String {
        if (origType == ValueType::STRING)
            return in.stringElem(idx);
        const Value &el = in.cellAt(idx);
        if (el.isText())
            return el.toString();
        throw Error("unique: cell array elements must be character vectors",
                    0, 0, "unique", "", "numkit:unique:cellNotChar");
    };
    keel::Array<keel::String> uniqStrs(sa);
    keel::Array<keel::usize> iaVec(sa);
    keel::Array<keel::f64> icVec(n, 0.0, sa);
    if (stable) {
        keel::HashMap<keel::String, keel::usize> seen(sa);
        for (keel::usize i = 0; i < n; ++i) {
            keel::String s = getElemStr(i);
            if (const keel::usize *found = seen.get(s.as_ref())) {
                if (last) iaVec[*found] = i;
                icVec[i] = keel::as<keel::f64>(*found + 1);
            } else {
                keel::usize pos = uniqStrs.size();
                seen.put(s.clone(sa), pos);
                uniqStrs.push_back(keel::move(s));
                iaVec.push_back(i);
                icVec[i] = keel::as<keel::f64>(pos + 1);
            }
        }
    } else {
        keel::HashMap<keel::String, keel::usize> idxMap(sa);
        for (keel::usize i = 0; i < n; ++i) {
            keel::String s = getElemStr(i);
            if (last) idxMap.put(keel::move(s), i);
            else idxMap.try_insert(keel::move(s), i);
        }
        struct StrIdxPair {
            keel::String str;
            keel::usize idx;
        };
        keel::Array<StrIdxPair> sorted(sa);
        sorted.reserve(idxMap.size());
        for (auto [kv, v] : idxMap)
            sorted.push_back(StrIdxPair{kv.clone(sa), v});
        keel::sort(sorted.begin(), sorted.end(),
                   [](const StrIdxPair &a, const StrIdxPair &b) { return a.str.as_ref() < b.str.as_ref(); });
        keel::HashMap<keel::String, keel::usize> rankMap(sa);
        for (keel::usize k = 0; k < sorted.size(); ++k) {
            rankMap.put(sorted[k].str.clone(sa), k);
            uniqStrs.push_back(keel::move(sorted[k].str));
            iaVec.push_back(sorted[k].idx);
        }
        for (keel::usize i = 0; i < n; ++i) {
            keel::String s = getElemStr(i);
            const keel::usize *rk = rankMap.get(s.as_ref());
            icVec[i] = keel::as<keel::f64>((rk ? *rk : 0) + 1);
        }
    }
    const keel::usize k = uniqStrs.size();
    const keel::usize outR = (n == 0) ? 0 : (isRow ? 1 : k);
    const keel::usize outC = (n == 0) ? 0 : (isRow ? k : 1);
    Value cOut = (origType == ValueType::STRING)
        ? Value::stringArray(outR, outC, mr)
        : Value::cell(outR, outC, mr);
    for (keel::usize j = 0; j < k; ++j) {
        if (origType == ValueType::STRING)
            cOut.stringElemSet(j, uniqStrs[j]);
        else
            cOut.cellAt(j) = Value::fromString(uniqStrs[j], mr);
    }
    Value iaOut = Value::matrix(k, k == 0 ? 0 : 1, ValueType::DOUBLE, mr);
    for (keel::usize j = 0; j < k; ++j)
        iaOut.doubleDataMut()[j] = keel::as<keel::f64>(iaVec[j] + 1);
    Value icOut = Value::matrix(n, n == 0 ? 0 : 1, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < n; ++i)
        icOut.doubleDataMut()[i] = icVec[i];
    return keel::make_tuple(keel::move(cOut), keel::move(iaOut), keel::move(icOut));
}

keel::Tuple<Value, Value, Value>
uniqueComplexFull(const Value &x, bool stable, bool last, keel::Allocator *alloc)
{
    const keel::usize n = x.numel();
    const keel::c64 *p = x.complexData();
    keel::ArenaTemp scratch = keel::get_scratch(alloc);

    struct UC { keel::c64 v; keel::usize firstIdx; };
    keel::Array<UC> uniq(scratch.allocator());
    keel::Array<keel::usize> ic0(n, scratch.allocator());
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
    auto iaCol = Value::matrix(u, 1, ValueType::DOUBLE, alloc);
    auto icCol = Value::matrix(n, 1, ValueType::DOUBLE, alloc);
    keel::c64 *cd = cOut.complexDataMut();
    keel::f64 *ia = iaCol.doubleDataMut();
    keel::f64 *ici = icCol.doubleDataMut();
    for (keel::usize k = 0; k < u; ++k) {
        cd[k] = uniq[perm[k]].v;
        ia[k] = keel::as<keel::f64>(uniq[perm[k]].firstIdx + 1);
    }
    for (keel::usize i = 0; i < n; ++i)
        ici[i] = keel::as<keel::f64>(newRank[ic0[i]] + 1);
    return keel::make_tuple(keel::move(cOut), keel::move(iaCol), keel::move(icCol));
}

keel::HashSet<keel::f64>
hashSetNoNaN(const Value &x, keel::Allocator *alloc)
{
    keel::HashSet<keel::f64> s(alloc);
    s.reserve(x.numel() / 2 + 1);
    const keel::f64 *p = x.doubleData();
    const keel::usize n = x.numel();
    for (keel::usize i = 0; i < n; ++i)
        if (!keel::is_nan(p[i])) s.insert(p[i]);
    return s;
}

enum class SetOpKind { Intersect, Setdiff, Union };

void buildFirstIndexMap(keel::ArrayRef<keel::f64> xv, keel::HashMap<keel::f64, keel::usize> &m)
{
    const keel::usize n = xv.size();
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = xv[i];
        if (!keel::is_nan(v)) m.try_insert(v, i + 1);
    }
}

keel::usize setopFirstIndex(keel::ArrayRef<keel::f64> xv,
                            const keel::HashMap<keel::f64, keel::usize> &m,
                            keel::f64 v)
{
    if (keel::is_nan(v)) {
        const keel::usize n = xv.size();
        for (keel::usize i = 0; i < n; ++i)
            if (keel::is_nan(xv[i])) return i + 1;
        return 0;
    }
    const keel::usize *p = m.get(v);
    return p ? *p : 0;
}

void emitSetopIndices(SetOpKind kind, const Value &A, const Value &B,
                      const Value &result, keel::MutArrayRef<Value> outs,
                      keel::Allocator *mr, const char *fn)
{
    if (A.type() == ValueType::COMPLEX || B.type() == ValueType::COMPLEX)
        throw Error(keel::format("{}: index outputs are not supported for complex inputs", fn),
                    0, 0, fn, "", keel::format("numkit:{}:complexIdx", fn));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> av = A.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> rv = result.viewDouble(scratch);
    keel::HashMap<keel::f64, keel::usize> mapA(scratch.allocator());
    buildFirstIndexMap(av, mapA);

    if (kind == SetOpKind::Union) {
        const keel::ArrayRef<keel::f64> bv = B.viewDouble(scratch);
        keel::HashMap<keel::f64, keel::usize> mapB(scratch.allocator());
        buildFirstIndexMap(bv, mapB);
        auto iaVec = keel::Array<keel::f64>(scratch.allocator());
        auto ibVec = keel::Array<keel::f64>(scratch.allocator());
        const keel::usize k = rv.size();
        for (keel::usize i = 0; i < k; ++i) {
            const keel::f64 v = rv[i];
            const keel::usize ai = setopFirstIndex(av, mapA, v);
            if (ai != 0) iaVec.push_back(keel::as<keel::f64>(ai));
            else ibVec.push_back(keel::as<keel::f64>(setopFirstIndex(bv, mapB, v)));
        }
        auto colOf = [&](const keel::Array<keel::f64> &v) {
            Value c = Value::matrix(v.size(), 1, ValueType::DOUBLE, mr);
            if (!v.empty()) keel::copy(v.begin(), v.end(), c.doubleDataMut());
            return c;
        };
        if (outs.size() >= 2) outs[1] = colOf(iaVec);
        if (outs.size() >= 3) outs[2] = colOf(ibVec);
        return;
    }

    const keel::usize k = rv.size();
    Value ia = Value::matrix(k, 1, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < k; ++i)
        ia.doubleDataMut()[i] = keel::as<keel::f64>(setopFirstIndex(av, mapA, rv[i]));
    if (outs.size() >= 2) outs[1] = ia;

    if (kind == SetOpKind::Intersect && outs.size() >= 3) {
        const keel::ArrayRef<keel::f64> bv = B.viewDouble(scratch);
        keel::HashMap<keel::f64, keel::usize> mapB(scratch.allocator());
        buildFirstIndexMap(bv, mapB);
        Value ib = Value::matrix(k, 1, ValueType::DOUBLE, mr);
        for (keel::usize i = 0; i < k; ++i)
            ib.doubleDataMut()[i] = keel::as<keel::f64>(setopFirstIndex(bv, mapB, rv[i]));
        outs[2] = ib;
    }
}

struct IndexedVal {
    keel::f64 v;
    keel::usize origIdx;
};

} // namespace

// ── unique ─────────────────────────────────────────────────────────

Value unique(const Value &xIn, bool stable, keel::Allocator *alloc)
{
    const ValueType origType = xIn.type();
    if (origType == ValueType::CELL || origType == ValueType::STRING)
        return keel::get<0>(uniqueStringOrCell(xIn, stable, /*last=*/false, alloc));

    const bool cIsRow = isRowVecShape(xIn);
    const keel::usize n = xIn.numel();
    if (n == 0)
        return ops::narrowDoubleToType(emptyRow(alloc), origType, alloc);
    const Value x = ops::widenToFloat64(xIn, alloc);
    if (x.type() == ValueType::COMPLEX) {
        Value c = keel::get<0>(uniqueComplexFull(x, stable, false, alloc));
        return ops::narrowDoubleToType(c.orientVector(!cIsRow, alloc), origType, alloc);
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const keel::f64 *p = x.doubleData();
    Value res;
    if (stable) {
        keel::HashSet<keel::f64> seen(scratch.allocator());
        seen.reserve(n / 2 + 1);
        keel::Array<keel::f64> out(scratch.allocator());
        out.reserve(n);
        for (keel::usize i = 0; i < n; ++i) {
            if (keel::is_nan(p[i])) out.push_back(keel::kNaN);
            else if (seen.insert(p[i])) out.push_back(p[i]);
        }
        res = Value::fromRow(out.as_ref(), alloc);
    } else {
        keel::HashSet<keel::f64> seen(scratch.allocator());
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
        res = Value::fromRow(out.as_ref(), alloc);
    }
    return ops::narrowDoubleToType(res.orientVector(!cIsRow, alloc), origType, alloc);
}

keel::Tuple<Value, Value, Value>
uniqueWithIndices(const Value &xIn, bool stable, bool last, keel::Allocator *alloc)
{
    const ValueType origType = xIn.type();
    if (origType == ValueType::CELL || origType == ValueType::STRING)
        return uniqueStringOrCell(xIn, stable, last, alloc);

    const bool cIsRow = isRowVecShape(xIn);
    const keel::usize n = xIn.numel();
    if (n == 0) {
        return keel::make_tuple(ops::narrowDoubleToType(emptyRow(alloc), origType, alloc),
                                emptyRow(alloc), emptyRow(alloc));
    }
    const Value x = ops::widenToFloat64(xIn, alloc);
    if (x.type() == ValueType::COMPLEX) {
        auto [c, ia, ic] = uniqueComplexFull(x, stable, last, alloc);
        return keel::make_tuple(
            ops::narrowDoubleToType(c.orientVector(!cIsRow, alloc), origType, alloc),
            keel::move(ia), keel::move(ic));
    }

    if (stable) {
        keel::ArenaTemp scratch = keel::get_scratch(alloc);
        keel::HashMap<keel::f64, keel::usize> posByVal(scratch.allocator());
        posByVal.reserve(n / 2 + 1);
        keel::Array<keel::f64> uVals(scratch.allocator());
        keel::Array<keel::f64> iaVec(scratch.allocator());
        keel::Array<keel::f64> ic(n, scratch.allocator());
        const keel::f64 *p = x.doubleData();
        if (last) {
            keel::HashMap<keel::f64, keel::usize> lastIdx(scratch.allocator());
            lastIdx.reserve(n / 2 + 1);
            for (keel::usize i = 0; i < n; ++i)
                if (!keel::is_nan(p[i]))
                    lastIdx.put(p[i], i);
            keel::HashSet<keel::f64> seen(scratch.allocator());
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
        auto iaCol = Value::matrix(iaVec.size(), 1, ValueType::DOUBLE, alloc);
        keel::copy(uVals.begin(), uVals.end(), cOut.doubleDataMut());
        keel::copy(iaVec.begin(), iaVec.end(), iaCol.doubleDataMut());
        auto icCol = Value::matrix(n, 1, ValueType::DOUBLE, alloc);
        keel::copy(ic.begin(), ic.end(), icCol.doubleDataMut());
        return keel::make_tuple(
            ops::narrowDoubleToType(cOut.orientVector(!cIsRow, alloc), origType, alloc),
            keel::move(iaCol), keel::move(icCol));
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    keel::HashMap<keel::f64, keel::usize> firstIdx(scratch.allocator());
    firstIdx.reserve(n / 2 + 1);
    keel::Array<keel::usize> nanIdxOrder(scratch.allocator());
    const keel::f64 *p = x.doubleData();
    for (keel::usize i = 0; i < n; ++i) {
        if (keel::is_nan(p[i])) {
            nanIdxOrder.push_back(i);
        } else if (last) {
            firstIdx.put(p[i], i);
        } else {
            firstIdx.try_insert(p[i], i);
        }
    }

    keel::Array<IndexedVal> sorted(scratch.allocator());
    sorted.reserve(firstIdx.size() + nanIdxOrder.size());
    for (const auto &entry : firstIdx)
        sorted.push_back({entry.key, entry.value});
    keel::sort(sorted.begin(), sorted.end(),
               [](const IndexedVal &a, const IndexedVal &b) { return a.v < b.v; });
    for (keel::usize idx : nanIdxOrder)
        sorted.push_back({keel::kNaN, idx});

    keel::HashMap<keel::f64, keel::usize> rankByValue(scratch.allocator());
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

    auto cOut  = Value::matrix(1, sorted.size(), ValueType::DOUBLE, alloc);
    auto iaCol = Value::matrix(sorted.size(), 1, ValueType::DOUBLE, alloc);
    for (keel::usize i = 0; i < sorted.size(); ++i) {
        cOut.doubleDataMut()[i]  = sorted[i].v;
        iaCol.doubleDataMut()[i] = keel::as<keel::f64>(sorted[i].origIdx + 1);
    }
    auto icCol = Value::matrix(n, 1, ValueType::DOUBLE, alloc);
    keel::copy(ic.begin(), ic.end(), icCol.doubleDataMut());

    return keel::make_tuple(
        ops::narrowDoubleToType(cOut.orientVector(!cIsRow, alloc), origType, alloc),
        keel::move(iaCol), keel::move(icCol));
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
        idxB.try_insert(z, keel::as<keel::f64>(i + 1));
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

Value ismember(const Value &aIn, const Value &bIn, keel::Allocator *alloc)
{
    if (aIn.isComplex() || bIn.isComplex())
        return ismemberComplex(aIn, bIn, /*wantLoc=*/false, alloc).first;
    const Value a = ops::widenToFloat64(aIn, alloc);
    const Value b = ops::widenToFloat64(bIn, alloc);
    const keel::usize na = a.numel();
    const keel::usize nb = b.numel();

    auto r = createLike(a, ValueType::LOGICAL, alloc);
    if (na == 0) return r;
    if (nb == 0) {
        keel::fill(r.logicalDataMut(), r.logicalDataMut() + na, keel::u8{0});
        return r;
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    keel::HashSet<keel::f64> setB(scratch.allocator());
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

keel::Pair<Value, Value> ismemberWithLoc(const Value &aIn, const Value &bIn, keel::Allocator *alloc)
{
    if (aIn.isComplex() || bIn.isComplex())
        return ismemberComplex(aIn, bIn, /*wantLoc=*/true, alloc);
    const Value a = ops::widenToFloat64(aIn, alloc);
    const Value b = ops::widenToFloat64(bIn, alloc);
    const keel::usize na = a.numel();
    const keel::usize nb = b.numel();

    Value tf = createLike(a, ValueType::LOGICAL, alloc);
    Value loc = createLike(a, ValueType::DOUBLE, alloc);
    if (na == 0) return {keel::move(tf), keel::move(loc)};

    keel::u8 *tfd = tf.logicalDataMut();
    keel::f64 *lo = loc.doubleDataMut();
    if (nb == 0) {
        keel::fill(tfd, tfd + na, keel::u8{0});
        keel::fill(lo, lo + na, 0.0);
        return {keel::move(tf), keel::move(loc)};
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    keel::HashMap<keel::f64, keel::f64> idxB(scratch.allocator());
    idxB.reserve(nb);
    const keel::f64 *pb = b.doubleData();
    for (keel::usize i = 0; i < nb; ++i)
        if (!keel::is_nan(pb[i]))
            idxB.try_insert(pb[i], keel::as<keel::f64>(i + 1));

    const keel::f64 *pa = a.doubleData();
    for (keel::usize i = 0; i < na; ++i) {
        const keel::f64 v = pa[i];
        const keel::f64 *found = keel::is_nan(v) ? nullptr : idxB.get(v);
        tfd[i] = found ? 1 : 0;
        lo[i] = found ? *found : 0.0;
    }
    return {keel::move(tf), keel::move(loc)};
}

// ── union / intersect / setdiff / setxor ──────────────────────────

namespace {

Value setUnionDouble(const Value &a, const Value &b, bool stable, keel::Allocator *alloc)
{
    if (a.isComplex() || b.isComplex())
        return complexSetOp(a, b, CxSetOp::Union, stable, alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    if (stable) {
        keel::HashSet<keel::f64> seen(scratch.allocator());
        keel::Array<keel::f64> out(scratch.allocator());
        out.reserve(a.numel() + b.numel());
        const keel::f64 *pa = a.doubleData();
        for (keel::usize i = 0; i < a.numel(); ++i)
            if (!keel::is_nan(pa[i]) && seen.insert(pa[i])) out.push_back(pa[i]);
        const keel::f64 *pb = b.doubleData();
        for (keel::usize i = 0; i < b.numel(); ++i)
            if (!keel::is_nan(pb[i]) && seen.insert(pb[i])) out.push_back(pb[i]);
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

Value setIntersectDouble(const Value &a, const Value &b, bool stable, keel::Allocator *alloc)
{
    if (a.isComplex() || b.isComplex())
        return complexSetOp(a, b, CxSetOp::Intersect, stable, alloc);
    if (stable) {
        keel::ArenaTemp scr = keel::get_scratch(alloc);
        auto setB = hashSetNoNaN(b, scr.allocator());
        keel::HashSet<keel::f64> seen(scr.allocator());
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
    keel::HashSet<keel::f64> seenInLarge(scratch.allocator());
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

Value setDiffDouble(const Value &a, const Value &b, bool stable, keel::Allocator *alloc)
{
    if (a.isComplex() || b.isComplex())
        return complexSetOp(a, b, CxSetOp::Diff, stable, alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    auto setB = hashSetNoNaN(b, scratch.allocator());
    keel::HashSet<keel::f64> seen(scratch.allocator());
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
    return Value::fromRow(out.as_ref(), alloc).orientVector(!isRowVecShape(a), alloc);
}

Value setxorDouble(const Value &a, const Value &b, keel::Allocator *alloc)
{
    if (a.numel() == 0 && b.numel() == 0) return emptyRow(alloc);

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    keel::HashSet<keel::f64> sa(scratch.allocator()), sb(scratch.allocator());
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

template <typename KernelFn>
void runBinarySetOp(const Value &aIn, const Value &bIn, bool stable, KernelFn &&kernel,
                    SetOpKind idxKind, const char *fn, keel::MutArrayRef<Value> outs,
                    keel::Allocator *alloc)
{
    if (outs.empty()) return;
    const ValueType outType = ops::preservedSetOpType(aIn.type(), bIn.type());
    const Value a = ops::widenToFloat64(aIn, alloc);
    const Value b = ops::widenToFloat64(bIn, alloc);
    Value res = kernel(a, b, stable, alloc);
    if (outs.size() >= 2)
        emitSetopIndices(idxKind, a, b, res, outs, alloc, fn);
    outs[0] = ops::narrowDoubleToType(keel::move(res), outType, alloc);
}

Value runBinarySetOpSingle(const Value &aIn, const Value &bIn, bool stable,
                           Value (*kernel)(const Value &, const Value &, bool, keel::Allocator *),
                           keel::Allocator *alloc)
{
    Value out;
    runBinarySetOp(aIn, bIn, stable, kernel, SetOpKind::Union, "", keel::MutArrayRef<Value>(&out, 1u), alloc);
    return out;
}

} // namespace

Value setUnion(const Value &a, const Value &b, bool stable, keel::Allocator *alloc)
{
    return runBinarySetOpSingle(a, b, stable, setUnionDouble, alloc);
}

void setUnion(const Value &a, const Value &b, bool stable, keel::MutArrayRef<Value> outs, keel::Allocator *alloc)
{
    runBinarySetOp(a, b, stable, setUnionDouble, SetOpKind::Union, "union", outs, alloc);
}

Value setIntersect(const Value &a, const Value &b, bool stable, keel::Allocator *alloc)
{
    return runBinarySetOpSingle(a, b, stable, setIntersectDouble, alloc);
}

void setIntersect(const Value &a, const Value &b, bool stable, keel::MutArrayRef<Value> outs, keel::Allocator *alloc)
{
    runBinarySetOp(a, b, stable, setIntersectDouble, SetOpKind::Intersect, "intersect", outs, alloc);
}

Value setDiff(const Value &a, const Value &b, bool stable, keel::Allocator *alloc)
{
    return runBinarySetOpSingle(a, b, stable, setDiffDouble, alloc);
}

void setDiff(const Value &a, const Value &b, bool stable, keel::MutArrayRef<Value> outs, keel::Allocator *alloc)
{
    runBinarySetOp(a, b, stable, setDiffDouble, SetOpKind::Setdiff, "setdiff", outs, alloc);
}

Value setxor(const Value &a, const Value &b, keel::Allocator *alloc)
{
    Value out;
    setxor(a, b, keel::MutArrayRef<Value>(&out, 1u), alloc);
    return out;
}

void setxor(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *alloc)
{
    auto k = [](const Value &aa, const Value &bb, bool, keel::Allocator *mr) { return setxorDouble(aa, bb, mr); };
    runBinarySetOp(a, b, false, k, SetOpKind::Union, "setxor", outs, alloc);
}

} // namespace numkit::builtin
