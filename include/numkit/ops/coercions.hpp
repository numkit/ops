#pragma once
// ops/include/numkit/ops/coercions.hpp
//
// Canonical N-D (1D..32D), SIMD-accelerated, uninitialized-allocation numeric
// and complex coercions over `numkit::Value` powered by `keel::vmath`.

#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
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
        return Value::scalar(x.toScalar(), mr);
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

/// Validate `2 + tail.size()` square float matrices of matching `n x n` dimensions,
/// packing them contiguously into `cpxPacked` (if any is complex) or `realPacked`.
inline void packSquareMatrixSequence(const Value &a0, const Value &a1,
                                     keel::ArrayRef<Value> tail, keel::StringRef fn,
                                     keel::usize &nOut, keel::usize &countOut,
                                     bool &anySingleOut, bool &anyComplexOut,
                                     keel::Array<keel::f64> &realPacked,
                                     keel::Array<keel::c64> &cpxPacked)
{
    countOut = 2u + tail.size();
    anySingleOut = false;
    anyComplexOut = false;

    auto getMat = [&](keel::usize idx) -> const Value & {
        if (idx == 0u) return a0;
        if (idx == 1u) return a1;
        return tail[idx - 2u];
    };

    for (keel::usize i = 0u; i < countOut; ++i) {
        const Value &m = getMat(i);
        argcheck::requireFloat(m, fn, "A", keel::as<keel::i32>(i + 1u));
        if (m.dims().ndim() != 2)
            throw Error(keel::format("{}: coefficient matrices must be 2D square", fn),
                        0, 0, fn, "", keel::format("numkit:{}:notMatrix", fn));
        if (m.type() == ValueType::SINGLE || (m.isComplex() && m.isSingleComplex()))
            anySingleOut = true;
        if (m.isComplex()) anyComplexOut = true;
    }

    nOut = keel::as<keel::usize>(a0.dims().dim(0));
    if (nOut != keel::as<keel::usize>(a0.dims().dim(1)))
        throw Error(keel::format("{}: coefficient matrices must be square", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notSquare", fn));
    for (keel::usize i = 1u; i < countOut; ++i) {
        const Value &m = getMat(i);
        if (keel::as<keel::usize>(m.dims().dim(0)) != nOut
            || keel::as<keel::usize>(m.dims().dim(1)) != nOut) {
            throw Error(keel::format("{}: all coefficient matrices must be n x n with matching n", fn),
                        0, 0, fn, "", keel::format("numkit:{}:shapeMismatch", fn));
        }
    }

    const keel::usize nn = nOut * nOut;
    if (anyComplexOut) {
        cpxPacked.resize(countOut * nn);
        if (nn > 0u) {
            for (keel::usize i = 0u; i < countOut; ++i)
                getMat(i).copyAsComplex({cpxPacked.data() + i * nn, nn});
        }
    } else {
        realPacked.resize(countOut * nn);
        if (nn > 0u) {
            for (keel::usize i = 0u; i < countOut; ++i)
                getMat(i).copyAsDouble({realPacked.data() + i * nn, nn});
        }
    }
}

/// Widen real numeric/logical/char inputs to DOUBLE while keeping DOUBLE and COMPLEX unchanged.
[[nodiscard]] inline Value widenToFloat64(const Value &v, keel::Allocator *mr = nullptr)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX)
        return v;
    if (t == ValueType::SINGLE || t == ValueType::LOGICAL
        || t == ValueType::CHAR || isIntegerType(t)) {
        return toDoubleArray(v, mr);
    }
    return v;
}

/// Canonical lexicographic complex ordering: sort by magnitude squared, then phase angle `atan2(im, re)`.
[[nodiscard]] inline bool complexMagAngleLess(keel::c64 a, keel::c64 b) noexcept
{
    const keel::f64 ma = a.real() * a.real() + a.imag() * a.imag();
    const keel::f64 mb = b.real() * b.real() + b.imag() * b.imag();
    if (ma != mb) return ma < mb;
    return keel::atan2(a.imag(), a.real()) < keel::atan2(b.imag(), b.real());
}

/// Coerce single/logical/char/int/string scalars to DOUBLE while preserving DOUBLE and COMPLEX.
[[nodiscard]] inline Value toDoubleMatrixWithStringCodes(const Value &v, keel::Allocator *mr = nullptr)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX)
        return v;
    if (t == ValueType::STRING) {
        const keel::String sv = v.toString(mr);
        Value out = Value::matrixUninit(1u, sv.size(), ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        for (keel::usize i = 0u; i < sv.size(); ++i)
            od[i] = keel::as<keel::f64>(keel::as<keel::u8>(sv.data()[i]));
        return out;
    }
    return widenToFloat64(v, mr);
}

/// Build a `1 x numel(v)` DOUBLE or COMPLEX row scaled by `factor`.
[[nodiscard]] inline Value scaleRealOrComplexRow(const Value &v, keel::f64 factor,
                                                 keel::Allocator *mr = nullptr)
{
    const keel::usize n = v.numel();
    if (v.isComplex()) {
        Value out = Value::matrixUninit(1u, n, ValueType::COMPLEX, mr);
        if (n > 0u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto src = v.viewComplex(scratch);
            keel::c64 *dst = out.complexDataMut();
            for (keel::usize i = 0u; i < n; ++i) dst[i] = src[i] * factor;
        }
        return out;
    }
    Value out = Value::matrixUninit(1u, n, ValueType::DOUBLE, mr);
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto src = v.viewDouble(scratch);
        keel::f64 *dst = out.doubleDataMut();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = src[i] * factor;
    }
    return out;
}

/// Narrow a DOUBLE (or promoted) Value back to `targetType` (`DOUBLE`, `SINGLE`, `LOGICAL`, `CHAR`, or `INT8..UINT64`).
[[nodiscard]] inline Value narrowDoubleToType(const Value &d, ValueType targetType,
                                              keel::Allocator *mr = nullptr)
{
    if (d.isComplex())
        return (targetType == ValueType::SINGLE) ? narrowDoubleToSingle(d, mr) : d;
    if (d.type() == targetType || targetType == ValueType::DOUBLE)
        return d;
    if (targetType == ValueType::SINGLE)
        return narrowDoubleToSingle(d, mr);
    if (targetType != ValueType::LOGICAL && targetType != ValueType::CHAR
        && !isIntegerType(targetType))
        return d;
    const keel::usize n = d.numel();
    if (n == 0u)
        return Value::forDims(d.dims(), targetType, mr);
    if (targetType == ValueType::LOGICAL) {
        if (d.isScalar())
            return Value::logicalScalar(d.toScalar() != 0.0, mr);
        Value r = Value::forDimsUninit(d.dims(), ValueType::LOGICAL, mr);
        if (d.type() == ValueType::DOUBLE) {
            keel::vmath::nonzero_to_u8<keel::f64>(d.doubleData(), r.logicalDataMut(), n);
        } else {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto dv = d.viewDouble(scratch);
            keel::vmath::nonzero_to_u8<keel::f64>(dv.data(), r.logicalDataMut(), n);
        }
        return r;
    }
    if (targetType == ValueType::CHAR) {
        Value r = Value::forDimsUninit(d.dims(), ValueType::CHAR, mr);
        char *dst = r.charDataMut();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto dv = d.viewDouble(scratch);
        for (keel::usize i = 0u; i < n; ++i)
            dst[i] = keel::as<char>(keel::as<keel::i32>(dv[i]));
        return r;
    }
    return Value::convertSaturateRound(d, targetType, mr);
}

/// Output class for binary set operations (`union` / `intersect` / `setdiff` / `setxor`) given operand classes.
[[nodiscard]] constexpr ValueType preservedSetOpType(ValueType ta, ValueType tb) noexcept
{
    if (ta == ValueType::COMPLEX || tb == ValueType::COMPLEX)
        return ValueType::COMPLEX;
    if (ta == tb && (ta == ValueType::SINGLE || ta == ValueType::LOGICAL
                     || ta == ValueType::CHAR || isIntegerType(ta)))
        return ta;
    if ((ta == ValueType::SINGLE || tb == ValueType::SINGLE)
        && !isIntegerType(ta) && !isIntegerType(tb))
        return ValueType::SINGLE;
    return ValueType::DOUBLE;
}

} // namespace numkit::ops
