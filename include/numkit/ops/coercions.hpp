#pragma once
// ops/include/numkit/ops/coercions.hpp
//
// Canonical N-D (1D..32D), SIMD-accelerated, uninitialized-allocation numeric
// and complex coercions over `numkit::Value` powered by `keel::vmath`.

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <numkit/value/value.hpp>

namespace numkit::ops {

/// Widen a SINGLE Value to DOUBLE (1D..32D shape-preserving); returns `v` unchanged (O(1)) for all other types.
[[nodiscard]] inline Value widenSingleToDouble(const Value &v, keel::Allocator *mr = nullptr)
{
    if (v.type() != ValueType::SINGLE)
        return v;
    const keel::usize n = v.numel();
    if (n == 0u)
        return Value::forDims(v.dims(), ValueType::DOUBLE, mr);
    Value out = Value::forDimsUninit(v.dims(), ValueType::DOUBLE, mr);
    keel::vmath::convert<keel::f32, keel::f64>(v.singleData(), out.doubleDataMut(), n);
    return out;
}

/// Narrow a DOUBLE Value to SINGLE (1D..32D shape-preserving); marks COMPLEX as single-complex if requested.
[[nodiscard]] inline Value narrowDoubleToSingle(const Value &v, keel::Allocator *mr = nullptr)
{
    if (v.type() == ValueType::COMPLEX) {
        if (v.isSingleComplex())
            return v;
        Value out = v;
        out.setSingleComplex(true);
        return out;
    }
    if (v.type() != ValueType::DOUBLE)
        return v;
    const keel::usize n = v.numel();
    if (n == 0u)
        return Value::forDims(v.dims(), ValueType::SINGLE, mr);
    Value out = Value::forDimsUninit(v.dims(), ValueType::SINGLE, mr);
    keel::vmath::convert<keel::f64, keel::f32>(v.doubleData(), out.singleDataMut(), n);
    return out;
}

[[nodiscard]] inline Value narrowDoubleToSingleIf(const Value &v, bool wantSingle, keel::Allocator *mr = nullptr)
{
    return wantSingle ? narrowDoubleToSingle(v, mr) : v;
}

/// Demote COMPLEX to DOUBLE (or SINGLE if `isSingleComplex()`) when all imaginary parts are exactly +0.0/-0.0.
[[nodiscard]] inline Value narrowComplexIfReal(const Value &v, keel::Allocator *mr = nullptr)
{
    if (v.type() != ValueType::COMPLEX)
        return v;
    const keel::usize n = v.numel();
    if (n == 0u) {
        return Value::forDims(v.dims(), v.isSingleComplex() ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    }
    const keel::c64 *cd = v.complexData();
    if (!keel::vmath::all_imag_zero(cd, n))
        return v;
    if (v.isSingleComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto re64 = scratch.alloc_slice<keel::f64>(n);
        keel::vmath::real(cd, re64.data(), n);
        Value out = Value::forDimsUninit(v.dims(), ValueType::SINGLE, mr);
        keel::vmath::convert<keel::f64, keel::f32>(re64.data(), out.singleDataMut(), n);
        return out;
    }
    if (v.isScalar())
        return Value::scalar(cd[0].real(), mr);
    Value out = Value::forDimsUninit(v.dims(), ValueType::DOUBLE, mr);
    keel::vmath::real(cd, out.doubleDataMut(), n);
    return out;
}

/// Coerce any numeric/logical/char Value to a contiguous DOUBLE Value (O(1) pass-through if already DOUBLE).
[[nodiscard]] inline Value toDoubleArray(const Value &x, keel::Allocator *mr = nullptr)
{
    if (x.type() == ValueType::DOUBLE)
        return x;
    const keel::usize n = x.numel();
    if (n == 0u)
        return Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    if (x.isScalar() && x.type() != ValueType::OBJECT)
        return Value::scalar(x.elemAsDouble(0u), mr);
    Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    switch (x.type()) {
    case ValueType::SINGLE:  keel::vmath::convert<keel::f32, keel::f64>(x.singleData(),  dst, n); break;
    case ValueType::INT8:    keel::vmath::convert<keel::i8,  keel::f64>(x.int8Data(),    dst, n); break;
    case ValueType::INT16:   keel::vmath::convert<keel::i16, keel::f64>(x.int16Data(),   dst, n); break;
    case ValueType::INT32:   keel::vmath::convert<keel::i32, keel::f64>(x.int32Data(),   dst, n); break;
    case ValueType::INT64:   keel::vmath::convert<keel::i64, keel::f64>(x.int64Data(),   dst, n); break;
    case ValueType::UINT8:   keel::vmath::convert<keel::u8,  keel::f64>(x.uint8Data(),   dst, n); break;
    case ValueType::UINT16:  keel::vmath::convert<keel::u16, keel::f64>(x.uint16Data(),  dst, n); break;
    case ValueType::UINT32:  keel::vmath::convert<keel::u32, keel::f64>(x.uint32Data(),  dst, n); break;
    case ValueType::UINT64:  keel::vmath::convert<keel::u64, keel::f64>(x.uint64Data(),  dst, n); break;
    case ValueType::LOGICAL: keel::vmath::logical_to_float<keel::f64>(x.logicalData(),   dst, n); break;
    case ValueType::COMPLEX: keel::vmath::real(x.complexData(),                          dst, n); break;
    default:                 x.copyAsDouble(dst);                                                 break;
    }
    return out;
}

} // namespace numkit::ops
