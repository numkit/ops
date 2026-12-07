// ops/include/numkit/ops/value_factory.hpp
//
// Value-shape factories shared by the op kernels and the toolboxes: allocate a
// Value of a given shape/type. Built only on the Value substrate (value.hpp) —
// no engine, no toolbox — so they live at the L0.5 ops layer and every layer
// above can use them.
//
// (Historically in toolboxes/builtin/src/helpers.hpp under namespace nk;
// helpers.hpp now re-exports these into numkit:: so existing unqualified
// callers are unaffected.)

#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <numkit/value/value.hpp>


namespace numkit::ops {

// 2D/3D shape descriptor for createMatrix (pages == 0 → 2D).
struct DimsArg
{
    keel::usize rows = 1, cols = 1, pages = 0;
};

// Create a zero matrix / 3D array with the given dimensions + element type.
inline Value createMatrix(DimsArg d, ValueType type, keel::Allocator *mr = nullptr)
{
    if (d.pages > 0)
        return Value::matrix3d(d.rows, d.cols, d.pages, type, mr);
    return Value::matrix(d.rows, d.cols, type, mr);
}

// Create an uninitialized POD numeric/logical/char matrix / 3D array.
// Caller must overwrite every element before exposing the Value.
inline Value createMatrixUninit(DimsArg d, ValueType type, keel::Allocator *mr = nullptr)
{
    if (d.pages > 0)
        return Value::matrix3dUninit(d.rows, d.cols, d.pages, type, mr);
    return Value::matrixUninit(d.rows, d.cols, type, mr);
}

// Allocate a Value with the given Dims, picking the rank-appropriate ctor
// (matrix / matrix3d / matrixND).
inline Value createForDims(const Dims &d, ValueType type, keel::Allocator *mr = nullptr)
{
    return Value::forDims(d, type, mr);
}

inline Value createForDimsUninit(const Dims &d, ValueType type, keel::Allocator *mr = nullptr)
{
    return Value::forDimsUninit(d, type, mr);
}

// Allocate a Value with the same shape as `src`, optionally of a different
// type. Required for any elementwise output (a numel()-into-2D allocation
// corrupts the heap when src is 3D+).
inline Value createLike(const Value &src, ValueType type, keel::Allocator *mr = nullptr)
{
    return createForDims(src.dims(), type, mr);
}

inline Value createLikeUninit(const Value &src, ValueType type, keel::Allocator *mr = nullptr)
{
    return createForDimsUninit(src.dims(), type, mr);
}

// SIMD-backed construction of DOUBLE Values from typed contiguous buffers.
template <class Src>
    requires(keel::IsIntegral<keel::RemoveCvRef<Src>> && !keel::IsSame<keel::RemoveCvRef<Src>, bool>)
         || keel::IsFloatingPoint<keel::RemoveCvRef<Src>>
inline Value fromBufferDouble(const Dims &d, keel::ArrayRef<Src> src, keel::Allocator *mr = nullptr)
{
    using CleanSrc = keel::RemoveCvRef<Src>;
    const keel::usize n = d.numel();
    if (n == 0u) return Value::forDims(d, ValueType::DOUBLE, mr);
    Value out = Value::forDimsUninit(d, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    const CleanSrc *s = src.data();
    if constexpr (keel::IsSame<CleanSrc, keel::f64>) {
        keel::mem_copy(dst, s, n * sizeof(keel::f64));
    } else if constexpr (keel::IsSame<CleanSrc, keel::f32> ||
                         keel::IsSame<CleanSrc, keel::i8>  || keel::IsSame<CleanSrc, keel::i16> ||
                         keel::IsSame<CleanSrc, keel::i32> || keel::IsSame<CleanSrc, keel::i64> ||
                         keel::IsSame<CleanSrc, keel::u8>  || keel::IsSame<CleanSrc, keel::u16> ||
                         keel::IsSame<CleanSrc, keel::u32> || keel::IsSame<CleanSrc, keel::u64>) {
        keel::vmath::convert<CleanSrc, keel::f64>(s, dst, n);
    } else if constexpr (keel::IsUnsigned<CleanSrc> && sizeof(CleanSrc) == 8) {
        keel::vmath::convert<keel::u64, keel::f64>(reinterpret_cast<const keel::u64 *>(s), dst, n);
    } else if constexpr (keel::IsUnsigned<CleanSrc> && sizeof(CleanSrc) == 4) {
        keel::vmath::convert<keel::u32, keel::f64>(reinterpret_cast<const keel::u32 *>(s), dst, n);
    } else if constexpr (!keel::IsUnsigned<CleanSrc> && sizeof(CleanSrc) == 8) {
        keel::vmath::convert<keel::i64, keel::f64>(reinterpret_cast<const keel::i64 *>(s), dst, n);
    } else if constexpr (!keel::IsUnsigned<CleanSrc> && sizeof(CleanSrc) == 4) {
        keel::vmath::convert<keel::i32, keel::f64>(reinterpret_cast<const keel::i32 *>(s), dst, n);
    } else {
        for (keel::usize i = 0u; i < n; ++i) dst[i] = keel::as<keel::f64>(s[i]);
    }
    return out;
}

template <class Src>
inline Value fromVectorDouble(keel::ArrayRef<Src> src, bool asRow = false, keel::Allocator *mr = nullptr)
{
    const keel::usize n = src.size();
    return fromBufferDouble(Dims(asRow ? 1u : n, asRow ? n : 1u), src, mr);
}

// SIMD-backed construction of 1-based DOUBLE index arrays from 0-based 32/64-bit integer buffers.
template <class Idx>
    requires(keel::IsIntegral<keel::RemoveCvRef<Idx>> && !keel::IsSame<keel::RemoveCvRef<Idx>, bool>
             && (sizeof(Idx) == 4 || sizeof(Idx) == 8))
inline Value fromIndices0Based(const Dims &d, keel::ArrayRef<Idx> idx, keel::Allocator *mr = nullptr)
{
    const keel::usize n = d.numel();
    if (n == 0u) return Value::forDims(d, ValueType::DOUBLE, mr);
    Value out = Value::forDimsUninit(d, ValueType::DOUBLE, mr);
    keel::vmath::indices_0_to_1_f64(idx.data(), out.doubleDataMut(), n);
    return out;
}

template <class Idx>
inline Value fromIndices0Based(keel::ArrayRef<Idx> idx, bool asRow = false, keel::Allocator *mr = nullptr)
{
    const keel::usize n = idx.size();
    return fromIndices0Based(Dims(asRow ? 1u : n, asRow ? n : 1u), idx, mr);
}

} // namespace numkit::ops
