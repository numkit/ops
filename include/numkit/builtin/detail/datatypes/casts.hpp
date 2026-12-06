// include/numkit/builtin/detail/datatypes/casts.hpp
//
// Internal header shared by casts_highway.cpp / casts_portable.cpp
// and consumed by types.cpp's numericConstructor fast-path.
//
// - `doubleTo*`: MATLAB-spec cast from double (NaN->0, round half-away-from-zero,
//   saturate to target [min, max]; double->single uses IEEE round-to-nearest).
// - `*ToDouble`: exact SIMD widening + multi-threaded conversion to double.

#pragma once

#include <keel/core.h>

namespace numkit::builtin::detail {

void doubleToInt8  (const keel::f64 *in, keel::i8  *out, keel::usize n);
void doubleToInt16 (const keel::f64 *in, keel::i16 *out, keel::usize n);
void doubleToInt32 (const keel::f64 *in, keel::i32 *out, keel::usize n);
void doubleToInt64 (const keel::f64 *in, keel::i64 *out, keel::usize n);
void doubleToUInt8 (const keel::f64 *in, keel::u8  *out, keel::usize n);
void doubleToUInt16(const keel::f64 *in, keel::u16 *out, keel::usize n);
void doubleToUInt32(const keel::f64 *in, keel::u32 *out, keel::usize n);
void doubleToUInt64(const keel::f64 *in, keel::u64 *out, keel::usize n);
void doubleToSingle(const keel::f64 *in, keel::f32 *out, keel::usize n);

void int8ToDouble  (const keel::i8  *in, keel::f64 *out, keel::usize n);
void int16ToDouble (const keel::i16 *in, keel::f64 *out, keel::usize n);
void int32ToDouble (const keel::i32 *in, keel::f64 *out, keel::usize n);
void int64ToDouble (const keel::i64 *in, keel::f64 *out, keel::usize n);
void uint8ToDouble (const keel::u8  *in, keel::f64 *out, keel::usize n);
void uint16ToDouble(const keel::u16 *in, keel::f64 *out, keel::usize n);
void uint32ToDouble(const keel::u32 *in, keel::f64 *out, keel::usize n);
void uint64ToDouble(const keel::u64 *in, keel::f64 *out, keel::usize n);
void singleToDouble(const keel::f32 *in, keel::f64 *out, keel::usize n);

} // namespace numkit::builtin::detail
