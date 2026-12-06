// include/numkit/ops/vecdim.hpp
//
// Canonical vecdim machinery shared across all reduction families (math
// reductions in numkit::builtin and statistical reductions in numkit::stats).
//
// Reference-probed contract (R2025b):
//   * a dim-slot VECTOR must be unique positive integers; entries beyond
//     the input's rank are legal singletons (sum(ones(2,2),7) is the
//     identity; sum(ones(2,2),[1 2 7]) is the full reduction);
//   * [] keeps the DEFAULT dim (first non-singleton) — it is NOT 'all';
//   * the output keeps the original dimension POSITIONS with the listed
//     dims reduced to 1; trailing singletons are trimmed (minimum 2-D):
//     sum(ones(2,3,4),[1 2]) is 1x1x4, median(ones(2,3,4),[2 3]) is 2x1;
//   * duplicate entries are their own rejection class
//     ("Elements of a dimension vector must be unique").

#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/small_array.h>
#include <keel/string.h>

#include <numkit/builtin/elmat.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::vecdim {

using DimSet = keel::SmallArray<keel::i32, 8>;

// Parse the VECTOR form of a dim slot into unique positive integers.
inline DimSet parseDimSet(const Value &a, keel::StringRef fn)
{
    if (!a.dims().isVector())
        throw Error(keel::format("{}: dimension argument must be a "
                                 "scalar or a vector of unique positive integers "
                                 "(argument is {}).",
                                 fn, a.shapeString()),
                    0, 0, fn, "",
                    keel::format_small<96>("numkit:{}:dimNotVector", fn));
    auto scratch = keel::get_scratch();
    const auto av = a.viewDouble(scratch);
    DimSet set;
    set.reserve(av.size());
    for (keel::f64 v : av)
        set.push_back(argcheck::dimArg(v, fn));
    DimSet sorted = set.clone();
    keel::sort(sorted.begin(), sorted.end());
    for (keel::usize i = 1; i < sorted.size(); ++i)
        if (sorted[i] == sorted[i - 1])
            throw Error(keel::format("{}: dimension vector entries "
                                     "must be unique ({} repeats).",
                                     fn, sorted[i]),
                        0, 0, fn, "",
                        keel::format_small<96>("numkit:{}:dimNotUnique", fn));
    return set;
}

// Real rank of x per the reference semantics: every array is at least 2-D.
inline keel::i32 realRank(const Value &x) noexcept
{
    return keel::max(2, x.dims().ndim());
}

// True when every real dimension of x is listed.
inline bool coversAllDims(keel::ArrayRef<keel::i32> set, const Value &x)
{
    const keel::i32 rank = realRank(x);
    keel::SmallArray<char, 16> seen(keel::as<keel::usize>(rank) + 1, '\0');
    for (keel::i32 d : set)
        if (d <= rank)
            seen[keel::as<keel::usize>(d)] = 1;
    for (keel::i32 d = 1; d <= rank; ++d)
        if (!seen[keel::as<keel::usize>(d)])
            return false;
    return true;
}

// Collapse the listed dims into one trailing reduction dim. Type-preserving.
inline Value collapseDims(const Value &x, keel::ArrayRef<keel::i32> set,
                          keel::Allocator *mr)
{
    const keel::i32 nd = x.dims().ndim();
    keel::SmallArray<char, 16> listed(keel::as<keel::usize>(nd) + 1, '\0');
    for (keel::i32 d : set)
        if (d <= nd)
            listed[keel::as<keel::usize>(d)] = 1;
    DimSet order;
    order.reserve(keel::as<keel::usize>(nd));
    keel::usize red = 1;
    for (keel::i32 d = 1; d <= nd; ++d)
        if (!listed[keel::as<keel::usize>(d)])
            order.push_back(d);
    for (keel::i32 d = 1; d <= nd; ++d)
        if (listed[keel::as<keel::usize>(d)])
            red *= x.dims().dim(d - 1);
    for (keel::i32 d = 1; d <= nd; ++d)
        if (listed[keel::as<keel::usize>(d)])
            order.push_back(d);
    Value p = builtin::permute(x, keel::ArrayRef<keel::i32>(order.data(), order.size()), mr);
    keel::SmallArray<keel::usize, 8> shape;
    for (keel::i32 d = 1; d <= nd; ++d)
        if (!listed[keel::as<keel::usize>(d)])
            shape.push_back(x.dims().dim(d - 1));
    if (shape.empty())
        shape.push_back(1);
    shape.push_back(red);
    return builtin::reshape(keel::move(p),
                            keel::ArrayRef<keel::usize>(shape.data(), shape.size()), mr);
}

// Reshape a reduction RESULT of the collapsed array back to the
// position-preserving output shape.
inline Value expandReduced(Value reduced, const Value &x, keel::ArrayRef<keel::i32> set,
                           keel::Allocator *mr)
{
    const keel::i32 nd = x.dims().ndim();
    keel::SmallArray<char, 16> listed(keel::as<keel::usize>(nd) + 1, '\0');
    for (keel::i32 d : set)
        if (d <= nd)
            listed[keel::as<keel::usize>(d)] = 1;
    keel::SmallArray<keel::usize, 8> shape;
    for (keel::i32 d = 1; d <= nd; ++d)
        shape.push_back(listed[keel::as<keel::usize>(d)] ? 1 : x.dims().dim(d - 1));
    while (shape.size() > 2 && shape.back() == 1)
        shape.pop_back();
    if (shape.size() == 1)
        shape.push_back(1);
    return builtin::reshape(keel::move(reduced),
                            keel::ArrayRef<keel::usize>(shape.data(), shape.size()), mr);
}

// Parse a dim slot that accepts a positive integer scalar, a vecdim
// vector of unique positive integers, or 'all'.
inline void parseDimSlot(const Value &x, const Value &a, keel::StringRef fn,
                         keel::i32 &dim, DimSet &vecdimSet)
{
    dim = 0;
    vecdimSet.clear();
    if (a.isEmpty())
        return;
    if (a.isChar() || a.isString()) {
        keel::String raw = a.toString();
        keel::String s = raw.clone();
        s.to_ascii_lower_in_place();
        if (s == "all") {
            const keel::i32 rank = realRank(x);
            vecdimSet.reserve(keel::as<keel::usize>(rank));
            for (keel::i32 d = 1; d <= rank; ++d)
                vecdimSet.push_back(d);
            return;
        }
        throw Error(keel::format("{}: unknown flag '{}'", fn, raw),
                    0, 0, fn, "",
                    keel::format_small<96>("numkit:{}:unknownFlag", fn));
    }
    if (a.numel() == 1) {
        dim = argcheck::dimArg(a, fn);
        return;
    }
    vecdimSet = parseDimSet(a, fn);
}

// Restore a shape-preserving transform result (such as zscore's Z)
// computed along the last dimension of collapseDims(x, set, mr) back
// to x's original dimension order and shape.
inline Value uncollapseFull(Value collapsedOut, const Value &x,
                            keel::ArrayRef<keel::i32> set,
                            keel::Allocator *mr)
{
    const keel::i32 nd = x.dims().ndim();
    keel::SmallArray<char, 16> listed(keel::as<keel::usize>(nd) + 1, '\0');
    for (keel::i32 d : set)
        if (d <= nd)
            listed[keel::as<keel::usize>(d)] = 1;
    DimSet order;
    order.reserve(keel::as<keel::usize>(nd));
    for (keel::i32 d = 1; d <= nd; ++d)
        if (!listed[keel::as<keel::usize>(d)])
            order.push_back(d);
    for (keel::i32 d = 1; d <= nd; ++d)
        if (listed[keel::as<keel::usize>(d)])
            order.push_back(d);
    keel::SmallArray<keel::usize, 8> permShape(keel::as<keel::usize>(nd));
    DimSet invOrder(keel::as<keel::usize>(nd));
    for (keel::i32 i = 0; i < nd; ++i) {
        const keel::usize ui = keel::as<keel::usize>(i);
        permShape[ui] = x.dims().dim(order[ui] - 1);
        invOrder[keel::as<keel::usize>(order[ui] - 1)] = i + 1;
    }
    Value r = builtin::reshape(
        keel::move(collapsedOut),
        keel::ArrayRef<keel::usize>(permShape.data(), permShape.size()), mr);
    return builtin::permute(
        r, keel::ArrayRef<keel::i32>(invOrder.data(), invOrder.size()), mr);
}

} // namespace numkit::vecdim
