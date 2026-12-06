// src/builtin/datatypes/casts_simd.cpp
//
// Thin adapters forwarding numeric array casts to `keel::vmath` SIMD + parallel kernels.

#include <keel/core.h>
#include <keel/vmath.h>
#include "casts.hpp"

namespace numkit::builtin::detail {

void doubleToInt8  (const keel::f64 *in, keel::i8  *out, keel::usize n) { keel::vmath::convert_saturate_round<keel::i8 >(in, out, n); }
void doubleToInt16 (const keel::f64 *in, keel::i16 *out, keel::usize n) { keel::vmath::convert_saturate_round<keel::i16>(in, out, n); }
void doubleToInt32 (const keel::f64 *in, keel::i32 *out, keel::usize n) { keel::vmath::convert_saturate_round<keel::i32>(in, out, n); }
void doubleToInt64 (const keel::f64 *in, keel::i64 *out, keel::usize n) { keel::vmath::convert_saturate_round<keel::i64>(in, out, n); }
void doubleToUInt8 (const keel::f64 *in, keel::u8  *out, keel::usize n) { keel::vmath::convert_saturate_round<keel::u8 >(in, out, n); }
void doubleToUInt16(const keel::f64 *in, keel::u16 *out, keel::usize n) { keel::vmath::convert_saturate_round<keel::u16>(in, out, n); }
void doubleToUInt32(const keel::f64 *in, keel::u32 *out, keel::usize n) { keel::vmath::convert_saturate_round<keel::u32>(in, out, n); }
void doubleToUInt64(const keel::f64 *in, keel::u64 *out, keel::usize n) { keel::vmath::convert_saturate_round<keel::u64>(in, out, n); }
void doubleToSingle(const keel::f64 *in, keel::f32 *out, keel::usize n) { keel::vmath::convert<keel::f64, keel::f32>(in, out, n); }

void int8ToDouble  (const keel::i8  *in, keel::f64 *out, keel::usize n) { keel::vmath::convert<keel::i8,  keel::f64>(in, out, n); }
void int16ToDouble (const keel::i16 *in, keel::f64 *out, keel::usize n) { keel::vmath::convert<keel::i16, keel::f64>(in, out, n); }
void int32ToDouble (const keel::i32 *in, keel::f64 *out, keel::usize n) { keel::vmath::convert<keel::i32, keel::f64>(in, out, n); }
void int64ToDouble (const keel::i64 *in, keel::f64 *out, keel::usize n) { keel::vmath::convert<keel::i64, keel::f64>(in, out, n); }
void uint8ToDouble (const keel::u8  *in, keel::f64 *out, keel::usize n) { keel::vmath::convert<keel::u8,  keel::f64>(in, out, n); }
void uint16ToDouble(const keel::u16 *in, keel::f64 *out, keel::usize n) { keel::vmath::convert<keel::u16, keel::f64>(in, out, n); }
void uint32ToDouble(const keel::u32 *in, keel::f64 *out, keel::usize n) { keel::vmath::convert<keel::u32, keel::f64>(in, out, n); }
void uint64ToDouble(const keel::u64 *in, keel::f64 *out, keel::usize n) { keel::vmath::convert<keel::u64, keel::f64>(in, out, n); }
void singleToDouble(const keel::f32 *in, keel::f64 *out, keel::usize n) { keel::vmath::convert<keel::f32, keel::f64>(in, out, n); }

} // namespace numkit::builtin::detail
