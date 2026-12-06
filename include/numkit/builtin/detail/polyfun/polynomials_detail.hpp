// toolboxes/.../polynomials_detail.hpp — private compute/register substrate (anon-in-
// header, internal linkage per TU) shared by polynomials.cpp + polynomials_reg.cpp.
// Phase 2b compute/register split — see project_layering_refactor memory.
#pragma once

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/memory.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/math.h>
#include <stem/poly.h>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/ops/reductions.hpp>  // engine-free numkit::builtin::detail dim-infra (ops re-export)



namespace numkit::builtin {

namespace {

keel::Array<keel::f64> readPolyAsDouble(const Value &p, const char *fn, keel::Allocator *mr)
{
    if (p.type() == ValueType::COMPLEX)
        throw Error(keel::format("{}: complex coefficient input is not supported", fn),
                     0, 0, fn, "", keel::format("numkit:{}:complex", fn));
    if (!p.dims().isVector() && !p.isScalar() && !p.isEmpty())
        throw Error(keel::format("{}: argument must be a vector", fn),
                     0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    const keel::usize n = p.numel();
    keel::Array<keel::f64> v(n, mr);
    p.copyAsDouble(v.as_mut_ref());
    return v;
}

[[maybe_unused]] keel::Array<keel::f64> polyConv(const keel::f64 *a, keel::usize na, const keel::f64 *b, keel::usize nb, keel::Allocator *mr)
{
    return stem::poly::mul(keel::ArrayRef<keel::f64>(a, na), keel::ArrayRef<keel::f64>(b, nb), mr);
}

[[maybe_unused]] keel::Array<keel::f64> polyderRaw(const keel::f64 *p, keel::usize pn, keel::Allocator *mr)
{
    return stem::poly::deriv(keel::ArrayRef<keel::f64>(p, pn), mr);
}

[[maybe_unused]] Value rowFromVec(const keel::f64 *v, keel::usize n, keel::Allocator *mr)
{
    return Value::fromRow(keel::ArrayRef<keel::f64>(v, n), mr);
}

[[maybe_unused]] void trimLeadingZeros(keel::Array<keel::f64> &v)
{
    keel::usize lo = 0;
    while (lo + 1 < v.size() && v[lo] == 0.0) ++lo;
    if (lo > 0) v.assign(v.slice(lo));
}

} // namespace
namespace {

[[maybe_unused]] keel::Array<keel::c64> readVecAsComplex(const Value &v, const char *fn, keel::Allocator *mr)
{
    if (!v.dims().isVector() && !v.isScalar() && !v.isEmpty())
        throw Error(keel::format("{}: argument must be a vector", fn),
                     0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    const keel::usize n = v.numel();
    keel::Array<keel::c64> r(n, mr);
    v.copyAsComplex(r.as_mut_ref());
    return r;
}

Value complexColFromVec(const keel::c64 *v, keel::usize n, keel::Allocator *mr)
{
    return Value::fromCol(keel::ArrayRef<keel::c64>(v, n), mr);
}

[[maybe_unused]] Value realColIfFlat(const keel::c64 *v, keel::usize n, keel::Allocator *mr)
{
    bool anyComplex = false;
    for (keel::usize i = 0; i < n; ++i)
        if (keel::abs(v[i].imag()) > 1e-12 * (keel::abs(v[i].real()) + 1.0)) {
            anyComplex = true;
            break;
        }
    if (!anyComplex) {
        auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
        for (keel::usize i = 0; i < n; ++i)
            out.doubleDataMut()[i] = v[i].real();
        return out;
    }
    return complexColFromVec(v, n, mr);
}

} // namespace

} // namespace numkit::builtin
