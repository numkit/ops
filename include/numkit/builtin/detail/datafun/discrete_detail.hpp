// include/numkit/builtin/detail/datafun/discrete_detail.hpp — shared detail
// substrate for datafun/sets_ops, datafun/histcounts, and register/math_discrete.
#pragma once

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {

// Hash that normalises -0 -> +0 so the two share a bucket.
struct DoubleHashEq0 {
    keel::u64 operator()(keel::f64 v) const noexcept
    {
        if (v == 0.0) return 0; // covers both +0 and -0
        keel::u64 bits = keel::bit_cast<keel::u64>(v);
        bits ^= bits >> 33;
        bits *= 0xff51afd7ed558ccdULL;
        bits ^= bits >> 33;
        bits *= 0xc4ceb9fe1a85ec53ULL;
        bits ^= bits >> 33;
        return bits;
    }
};

// ── 'rows' helpers ──────────────────────────────────────────────────────────

using RowKey = keel::Array<keel::f64>;

struct RowKeyHash {
    keel::u64 operator()(const RowKey &k) const noexcept
    {
        keel::u64 h = 0xcbf29ce484222325ULL;
        for (keel::f64 v : k) {
            keel::u64 bits = (v == 0.0) ? 0ULL : keel::bit_cast<keel::u64>(v);
            bits ^= bits >> 33;
            bits *= 0xff51afd7ed558ccdULL;
            bits ^= bits >> 33;
            h ^= bits + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }
};

struct RowKeyEq {
    bool operator()(const RowKey &a, const RowKey &b) const noexcept
    {
        if (a.size() != b.size()) return false;
        for (keel::usize i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) return false;
        }
        return true;
    }
};

inline bool rowHasNan(const keel::f64 *p, keel::usize cols, keel::usize rows, keel::usize r)
{
    for (keel::usize c = 0; c < cols; ++c)
        if (keel::is_nan(p[c * rows + r])) return true;
    return false;
}

inline RowKey extractRow(const keel::f64 *p, keel::usize cols, keel::usize rows,
                         keel::usize r, keel::Allocator *alloc)
{
    RowKey k(cols, alloc);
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
    if (keel::is_nan(v) || v < e[0] || v > e[nE - 1]) return keel::Limits<keel::usize>::kMax;
    if (v == e[nE - 1]) return nE - 1;
    const keel::f64 *it = keel::upper_bound(e, e + nE, v);
    return keel::as<keel::usize>(it - e) - 1; // e[idx] <= v < e[idx+1]
}

} // namespace numkit::builtin::detail
