// src/builtin/datatypes/casts_highway.cpp
//
// Highway dynamic-dispatch + multi-threaded numeric array casts:
//   - double -> int8/16/32/64, uint8/16/32/64 (MATLAB semantics: NaN->0,
//     round half-away-from-zero, saturate to [min, max])
//   - double <-> single
//   - int8/16/32/64, uint8/16/32/64 -> double

#include <keel/core.h>
#include <keel/math.h>
#include "casts.hpp"

#include <numkit/ops/parallel_for.hpp>
#include <numkit/value/error.hpp>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "builtin/datatypes/casts_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace numkit::builtin::detail {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <typename T>
inline T saturate_cast_scalar(keel::f64 v)
{
    if (keel::is_nan(v)) return 0;
    v = keel::round(v);
    constexpr keel::f64 lo = keel::as<keel::f64>(keel::Limits<T>::kMin);
    constexpr keel::f64 hi = keel::as<keel::f64>(keel::Limits<T>::kMax);
    if (v <= lo) return keel::Limits<T>::kMin;
    if (v >= hi) return keel::Limits<T>::kMax;
    return static_cast<T>(v);
}

#if HWY_TARGET != HWY_SCALAR
template <class D, class V>
HWY_INLINE V round_half_away_simd(D d, V v)
{
    const auto half = hn::Set(d, 0.5);
    const auto one  = hn::Set(d, 1.0);
    const auto t    = hn::Trunc(v);
    const auto f    = hn::Sub(v, t);
    return hn::IfThenElse(hn::Ge(hn::Abs(f), half),
                          hn::Add(t, hn::CopySign(one, v)), t);
}

template <class D, class V>
HWY_INLINE V round_half_away_nonneg_simd(D d, V v)
{
    const auto half = hn::Set(d, 0.5);
    const auto one  = hn::Set(d, 1.0);
    const auto t    = hn::Floor(v);
    return hn::IfThenElse(hn::Ge(hn::Sub(v, t), half), hn::Add(t, one), t);
}
#endif

void DoubleToInt8Loop(const keel::f64 *HWY_RESTRICT in, keel::i8 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d;
    const hn::Rebind<keel::i32, decltype(d)> di32;
    const hn::Rebind<keel::i8, decltype(d)> di8;
    const auto zero = hn::Zero(d);
    const auto lo   = hn::Set(d, -128.0);
    const auto hi   = hn::Set(d, 127.0);
    const keel::usize N = hn::Lanes(d);
    for (; i + N <= n; i += N) {
        auto v = hn::LoadU(d, in + i);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, lo), hi);
        v = round_half_away_simd(d, v);
        hn::StoreU(hn::DemoteTo(di8, hn::DemoteTo(di32, v)), di8, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = saturate_cast_scalar<keel::i8>(in[i]);
}

void DoubleToUInt8Loop(const keel::f64 *HWY_RESTRICT in, keel::u8 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d;
    const hn::Rebind<keel::u32, decltype(d)> du32;
    const hn::Rebind<keel::u8, decltype(d)> du8;
    const auto zero = hn::Zero(d);
    const auto hi   = hn::Set(d, 255.0);
    const keel::usize N = hn::Lanes(d);
    for (; i + N <= n; i += N) {
        auto v = hn::LoadU(d, in + i);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, zero), hi);
        v = round_half_away_nonneg_simd(d, v);
        hn::StoreU(hn::DemoteTo(du8, hn::DemoteTo(du32, v)), du8, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = saturate_cast_scalar<keel::u8>(in[i]);
}

void DoubleToInt16Loop(const keel::f64 *HWY_RESTRICT in, keel::i16 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d;
    const hn::Rebind<keel::i32, decltype(d)> di32;
    const hn::Rebind<keel::i16, decltype(d)> di16;
    const auto zero = hn::Zero(d);
    const auto lo   = hn::Set(d, -32768.0);
    const auto hi   = hn::Set(d, 32767.0);
    const keel::usize N = hn::Lanes(d);
    for (; i + N <= n; i += N) {
        auto v = hn::LoadU(d, in + i);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, lo), hi);
        v = round_half_away_simd(d, v);
        hn::StoreU(hn::DemoteTo(di16, hn::DemoteTo(di32, v)), di16, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = saturate_cast_scalar<keel::i16>(in[i]);
}

void DoubleToUInt16Loop(const keel::f64 *HWY_RESTRICT in, keel::u16 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d;
    const hn::Rebind<keel::u32, decltype(d)> du32;
    const hn::Rebind<keel::u16, decltype(d)> du16;
    const auto zero = hn::Zero(d);
    const auto hi   = hn::Set(d, 65535.0);
    const keel::usize N = hn::Lanes(d);
    for (; i + N <= n; i += N) {
        auto v = hn::LoadU(d, in + i);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, zero), hi);
        v = round_half_away_nonneg_simd(d, v);
        hn::StoreU(hn::DemoteTo(du16, hn::DemoteTo(du32, v)), du16, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = saturate_cast_scalar<keel::u16>(in[i]);
}

void DoubleToInt32Loop(const keel::f64 *HWY_RESTRICT in, keel::i32 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d;
    const hn::Rebind<keel::i32, decltype(d)> di_rebind;
    const auto zero = hn::Zero(d);
    const auto lo   = hn::Set(d, keel::as<keel::f64>(keel::Limits<keel::i32>::kMin));
    const auto hi   = hn::Set(d, keel::as<keel::f64>(keel::Limits<keel::i32>::kMax));
    const keel::usize N = hn::Lanes(d);
    for (; i + N <= n; i += N) {
        auto v = hn::LoadU(d, in + i);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, lo), hi);
        v = round_half_away_simd(d, v);
        hn::StoreU(hn::DemoteTo(di_rebind, v), di_rebind, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = saturate_cast_scalar<keel::i32>(in[i]);
}

void DoubleToUInt32Loop(const keel::f64 *HWY_RESTRICT in, keel::u32 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d;
    const hn::Rebind<keel::u32, decltype(d)> du_rebind;
    const auto zero = hn::Zero(d);
    const auto hi   = hn::Set(d, keel::as<keel::f64>(keel::Limits<keel::u32>::kMax));
    const keel::usize N = hn::Lanes(d);
    for (; i + N <= n; i += N) {
        auto v = hn::LoadU(d, in + i);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, zero), hi);
        v = round_half_away_nonneg_simd(d, v);
        hn::StoreU(hn::DemoteTo(du_rebind, v), du_rebind, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = saturate_cast_scalar<keel::u32>(in[i]);
}

void DoubleToInt64Loop(const keel::f64 *HWY_RESTRICT in, keel::i64 *HWY_RESTRICT out, keel::usize n)
{
    for (keel::usize i = 0; i < n; ++i) out[i] = saturate_cast_scalar<keel::i64>(in[i]);
}

void DoubleToUInt64Loop(const keel::f64 *HWY_RESTRICT in, keel::u64 *HWY_RESTRICT out, keel::usize n)
{
    for (keel::usize i = 0; i < n; ++i) out[i] = saturate_cast_scalar<keel::u64>(in[i]);
}

void DoubleToSingleLoop(const keel::f64 *HWY_RESTRICT in, keel::f32 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d64;
    const hn::Rebind<keel::f32, decltype(d64)> d32;
    const keel::usize N = hn::Lanes(d64);
    for (; i + N <= n; i += N) {
        hn::StoreU(hn::DemoteTo(d32, hn::LoadU(d64, in + i)), d32, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = keel::as<keel::f32>(in[i]);
}

void Int8ToDoubleLoop(const keel::i8 *HWY_RESTRICT in, keel::f64 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d64;
    const hn::Rebind<keel::i32, decltype(d64)> di32;
    const hn::Rebind<keel::i8, decltype(d64)> di8;
    const keel::usize N = hn::Lanes(d64);
    for (; i + N <= n; i += N) {
        hn::StoreU(hn::PromoteTo(d64, hn::PromoteTo(di32, hn::LoadU(di8, in + i))), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = keel::as<keel::f64>(in[i]);
}

void Int16ToDoubleLoop(const keel::i16 *HWY_RESTRICT in, keel::f64 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d64;
    const hn::Rebind<keel::i32, decltype(d64)> di32;
    const hn::Rebind<keel::i16, decltype(d64)> di16;
    const keel::usize N = hn::Lanes(d64);
    for (; i + N <= n; i += N) {
        hn::StoreU(hn::PromoteTo(d64, hn::PromoteTo(di32, hn::LoadU(di16, in + i))), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = keel::as<keel::f64>(in[i]);
}

void Int32ToDoubleLoop(const keel::i32 *HWY_RESTRICT in, keel::f64 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d64;
    const hn::Rebind<keel::i32, decltype(d64)> di32;
    const keel::usize N = hn::Lanes(d64);
    for (; i + N <= n; i += N) {
        hn::StoreU(hn::PromoteTo(d64, hn::LoadU(di32, in + i)), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = keel::as<keel::f64>(in[i]);
}

void UInt8ToDoubleLoop(const keel::u8 *HWY_RESTRICT in, keel::f64 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d64;
    const hn::Rebind<keel::u32, decltype(d64)> du32;
    const hn::Rebind<keel::u8, decltype(d64)> du8;
    const keel::usize N = hn::Lanes(d64);
    for (; i + N <= n; i += N) {
        hn::StoreU(hn::PromoteTo(d64, hn::PromoteTo(du32, hn::LoadU(du8, in + i))), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = keel::as<keel::f64>(in[i]);
}

void UInt16ToDoubleLoop(const keel::u16 *HWY_RESTRICT in, keel::f64 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d64;
    const hn::Rebind<keel::u32, decltype(d64)> du32;
    const hn::Rebind<keel::u16, decltype(d64)> du16;
    const keel::usize N = hn::Lanes(d64);
    for (; i + N <= n; i += N) {
        hn::StoreU(hn::PromoteTo(d64, hn::PromoteTo(du32, hn::LoadU(du16, in + i))), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = keel::as<keel::f64>(in[i]);
}

void UInt32ToDoubleLoop(const keel::u32 *HWY_RESTRICT in, keel::f64 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d64;
    const hn::Rebind<keel::u32, decltype(d64)> du32;
    const keel::usize N = hn::Lanes(d64);
    for (; i + N <= n; i += N) {
        hn::StoreU(hn::PromoteTo(d64, hn::LoadU(du32, in + i)), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = keel::as<keel::f64>(in[i]);
}

void SingleToDoubleLoop(const keel::f32 *HWY_RESTRICT in, keel::f64 *HWY_RESTRICT out, keel::usize n)
{
    keel::usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f64> d64;
    const hn::Rebind<keel::f32, decltype(d64)> d32;
    const keel::usize N = hn::Lanes(d64);
    for (; i + N <= n; i += N) {
        hn::StoreU(hn::PromoteTo(d64, hn::LoadU(d32, in + i)), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = keel::as<keel::f64>(in[i]);
}

} // namespace HWY_NAMESPACE
} // namespace numkit::builtin::detail
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace numkit::builtin::detail {

HWY_EXPORT(DoubleToInt8Loop);
HWY_EXPORT(DoubleToUInt8Loop);
HWY_EXPORT(DoubleToInt16Loop);
HWY_EXPORT(DoubleToUInt16Loop);
HWY_EXPORT(DoubleToInt32Loop);
HWY_EXPORT(DoubleToUInt32Loop);
HWY_EXPORT(DoubleToInt64Loop);
HWY_EXPORT(DoubleToUInt64Loop);
HWY_EXPORT(DoubleToSingleLoop);

HWY_EXPORT(Int8ToDoubleLoop);
HWY_EXPORT(Int16ToDoubleLoop);
HWY_EXPORT(Int32ToDoubleLoop);
HWY_EXPORT(UInt8ToDoubleLoop);
HWY_EXPORT(UInt16ToDoubleLoop);
HWY_EXPORT(UInt32ToDoubleLoop);
HWY_EXPORT(SingleToDoubleLoop);

namespace {
constexpr keel::usize kCastParallelThreshold = 32 * 1024;
} // namespace

void doubleToInt8(const keel::f64 *in, keel::i8 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(DoubleToInt8Loop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void doubleToInt16(const keel::f64 *in, keel::i16 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(DoubleToInt16Loop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void doubleToInt32(const keel::f64 *in, keel::i32 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(DoubleToInt32Loop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void doubleToInt64(const keel::f64 *in, keel::i64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(DoubleToInt64Loop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void doubleToUInt8(const keel::f64 *in, keel::u8 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(DoubleToUInt8Loop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void doubleToUInt16(const keel::f64 *in, keel::u16 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(DoubleToUInt16Loop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void doubleToUInt32(const keel::f64 *in, keel::u32 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(DoubleToUInt32Loop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void doubleToUInt64(const keel::f64 *in, keel::u64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(DoubleToUInt64Loop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void doubleToSingle(const keel::f64 *in, keel::f32 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(DoubleToSingleLoop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}

void int8ToDouble(const keel::i8 *in, keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(Int8ToDoubleLoop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void int16ToDouble(const keel::i16 *in, keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(Int16ToDoubleLoop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void int32ToDouble(const keel::i32 *in, keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(Int32ToDoubleLoop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void int64ToDouble(const keel::i64 *in, keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) out[i] = keel::as<keel::f64>(in[i]);
        },
        numkit::detail::kElementwiseMaxWorkers);
}
void uint8ToDouble(const keel::u8 *in, keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(UInt8ToDoubleLoop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void uint16ToDouble(const keel::u16 *in, keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(UInt16ToDoubleLoop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void uint32ToDouble(const keel::u32 *in, keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(UInt32ToDoubleLoop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}
void uint64ToDouble(const keel::u64 *in, keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) out[i] = keel::as<keel::f64>(in[i]);
        },
        numkit::detail::kElementwiseMaxWorkers);
}
void singleToDouble(const keel::f32 *in, keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, kCastParallelThreshold,
        [=](keel::usize s, keel::usize e) { HWY_DYNAMIC_DISPATCH(SingleToDoubleLoop)(in + s, out + s, e - s); },
        numkit::detail::kElementwiseMaxWorkers);
}

} // namespace numkit::builtin::detail

#endif // HWY_ONCE
