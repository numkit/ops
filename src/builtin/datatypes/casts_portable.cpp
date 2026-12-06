// src/builtin/datatypes/casts_portable.cpp
//
// Reference scalar + multi-threaded implementation of numeric array casts.
// Compiled when NUMKIT_WITH_SIMD=OFF; matches casts_highway.cpp bit-for-bit.

#include <keel/core.h>
#include <keel/math.h>
#include "casts.hpp"

#include <numkit/ops/parallel_for.hpp>
#include <numkit/value/error.hpp>

namespace numkit::builtin::detail {

namespace {

constexpr keel::usize kCastParallelThreshold = 32 * 1024;

template <typename T>
inline T saturate_cast(keel::f64 v)
{
    if (keel::is_nan(v)) return 0;
    v = keel::round(v);
    constexpr keel::f64 lo = keel::as<keel::f64>(keel::Limits<T>::kMin);
    constexpr keel::f64 hi = keel::as<keel::f64>(keel::Limits<T>::kMax);
    if (v <= lo) return keel::Limits<T>::kMin;
    if (v >= hi) return keel::Limits<T>::kMax;
    return static_cast<T>(v);
}

template <typename T>
void doubleToIntLoopScalar(const keel::f64 *in, T *out, keel::usize n)
{
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) out[i] = saturate_cast<T>(in[i]);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

template <typename Src, typename Dst>
void widenLoopScalar(const Src *in, Dst *out, keel::usize n)
{
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) out[i] = keel::as<Dst>(in[i]);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

} // namespace

void doubleToInt8  (const keel::f64 *in, keel::i8  *out, keel::usize n) { doubleToIntLoopScalar<keel::i8 >(in, out, n); }
void doubleToInt16 (const keel::f64 *in, keel::i16 *out, keel::usize n) { doubleToIntLoopScalar<keel::i16>(in, out, n); }
void doubleToInt32 (const keel::f64 *in, keel::i32 *out, keel::usize n) { doubleToIntLoopScalar<keel::i32>(in, out, n); }
void doubleToInt64 (const keel::f64 *in, keel::i64 *out, keel::usize n) { doubleToIntLoopScalar<keel::i64>(in, out, n); }
void doubleToUInt8 (const keel::f64 *in, keel::u8  *out, keel::usize n) { doubleToIntLoopScalar<keel::u8 >(in, out, n); }
void doubleToUInt16(const keel::f64 *in, keel::u16 *out, keel::usize n) { doubleToIntLoopScalar<keel::u16>(in, out, n); }
void doubleToUInt32(const keel::f64 *in, keel::u32 *out, keel::usize n) { doubleToIntLoopScalar<keel::u32>(in, out, n); }
void doubleToUInt64(const keel::f64 *in, keel::u64 *out, keel::usize n) { doubleToIntLoopScalar<keel::u64>(in, out, n); }
void doubleToSingle(const keel::f64 *in, keel::f32 *out, keel::usize n) { widenLoopScalar<keel::f64, keel::f32>(in, out, n); }

void int8ToDouble  (const keel::i8  *in, keel::f64 *out, keel::usize n) { widenLoopScalar<keel::i8,  keel::f64>(in, out, n); }
void int16ToDouble (const keel::i16 *in, keel::f64 *out, keel::usize n) { widenLoopScalar<keel::i16, keel::f64>(in, out, n); }
void int32ToDouble (const keel::i32 *in, keel::f64 *out, keel::usize n) { widenLoopScalar<keel::i32, keel::f64>(in, out, n); }
void int64ToDouble (const keel::i64 *in, keel::f64 *out, keel::usize n) { widenLoopScalar<keel::i64, keel::f64>(in, out, n); }
void uint8ToDouble (const keel::u8  *in, keel::f64 *out, keel::usize n) { widenLoopScalar<keel::u8,  keel::f64>(in, out, n); }
void uint16ToDouble(const keel::u16 *in, keel::f64 *out, keel::usize n) { widenLoopScalar<keel::u16, keel::f64>(in, out, n); }
void uint32ToDouble(const keel::u32 *in, keel::f64 *out, keel::usize n) { widenLoopScalar<keel::u32, keel::f64>(in, out, n); }
void uint64ToDouble(const keel::u64 *in, keel::f64 *out, keel::usize n) { widenLoopScalar<keel::u64, keel::f64>(in, out, n); }
void singleToDouble(const keel::f32 *in, keel::f64 *out, keel::usize n) { widenLoopScalar<keel::f32, keel::f64>(in, out, n); }

} // namespace numkit::builtin::detail
