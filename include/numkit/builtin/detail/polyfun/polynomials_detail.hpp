// include/numkit/builtin/detail/polyfun/polynomials_detail.hpp — shared detail
// helpers for polyfun/polynomials.cpp and register/math_polynomials.cpp.
#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/poly.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {

inline keel::Array<keel::f64> readPolyAsDouble(const Value &p, const char *fn, keel::Allocator *mr)
{
    argcheck::ArgVoice voice;
    voice.notReal = "complex";
    argcheck::require(p, fn, "p", 1,
                      argcheck::kRealNumeric | argcheck::ClsLog | argcheck::ClsChr,
                      argcheck::Attr::Real, voice);
    if (!p.dims().isVector() && !p.isScalar() && !p.isEmpty())
        throw Error(keel::format("{}: argument must be a vector", fn),
                     0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    return p.toDoubleArray(mr);
}

inline keel::Array<keel::f64> polyConv(const keel::f64 *a, keel::usize na,
                                       const keel::f64 *b, keel::usize nb,
                                       keel::Allocator *mr)
{
    return stem::poly::mul(keel::ArrayRef<keel::f64>(a, na),
                           keel::ArrayRef<keel::f64>(b, nb), mr);
}

inline keel::Array<keel::f64> polyderRaw(const keel::f64 *p, keel::usize pn,
                                         keel::Allocator *mr)
{
    return stem::poly::deriv(keel::ArrayRef<keel::f64>(p, pn), mr);
}

inline void trimLeadingZeros(keel::Array<keel::f64> &v)
{
    keel::usize lo = 0;
    while (lo + 1 < v.size() && v[lo] == 0.0) ++lo;
    if (lo > 0) v.assign(v.slice(lo));
}

} // namespace numkit::builtin::detail
