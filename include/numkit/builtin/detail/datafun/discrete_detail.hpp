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

// ── 'rows' helpers ──────────────────────────────────────────────────────────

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
