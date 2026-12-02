// src/builtin/elfun/trigonometry.cpp
//
// Unified trigonometric, hyperbolic, degree, pi-scaled, reciprocal, angle
// wrapping, and coordinate-transform implementations backed by keel::vmath.

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>
#include <numkit/builtin/elfun.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include "_unary_hint.hpp"
#include "vmath_dispatch.hpp"

namespace numkit::builtin {

namespace {

constexpr keel::f64 kDeg2Rad = keel::kPi / 180.0;
constexpr keel::f64 kRad2Deg = 180.0 / keel::kPi;

inline bool inUnitDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || (v >= -1.0 && v <= 1.0);
}

inline bool inGeOneDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || (v >= 1.0);
}

inline bool inAsecDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || v <= -1.0 || v >= 1.0;
}

inline bool inAcscDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || v == 0.0 || v <= -1.0 || v >= 1.0;
}

inline bool inAsechDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || (v >= 0.0 && v <= 1.0);
}

inline bool inAcothDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || v <= -1.0 || v >= 1.0;
}

inline keel::c64 asecRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v)) return keel::c64(v, 0.0);
    if (v <= -1.0 || v >= 1.0) return keel::c64(keel::acos(1.0 / v), 0.0);
    return vmath_detail::acosRealToComplex(1.0 / v);
}

inline keel::c64 acscRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v) || v == 0.0) return keel::c64(keel::asin(1.0 / v), 0.0);
    if (v <= -1.0 || v >= 1.0) return keel::c64(keel::asin(1.0 / v), 0.0);
    return vmath_detail::asinRealToComplex(1.0 / v);
}

inline keel::c64 asechRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v)) return keel::c64(v, 0.0);
    if (v >= 0.0 && v <= 1.0) return keel::c64(keel::acosh(1.0 / v), 0.0);
    return keel::acosh(keel::c64(1.0 / v, 0.0));
}

inline keel::c64 acothRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v)) return keel::c64(v, 0.0);
    if (v <= -1.0 || v >= 1.0) return keel::c64(keel::atanh(1.0 / v), 0.0);
    return vmath_detail::atanhRealToComplex(1.0 / v);
}

} // namespace

// ── Primary Radian Trigonometry ─────────────────────────────────────────────

Value sin(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sin(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sin(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::sin(in, out, n); },
        [](keel::f64 v) { return keel::sin(v); },
        [](const keel::c64 &c) { return keel::sin(c); },
        mr);
}

Value cos(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cos(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cos(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::cos(in, out, n); },
        [](keel::f64 v) { return keel::cos(v); },
        [](const keel::c64 &c) { return keel::cos(c); },
        mr);
}

Value tan(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::tan(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::tan(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::tan(in, out, n); },
        [](keel::f64 v) { return keel::tan(v); },
        [](const keel::c64 &c) { return keel::tan(c); },
        mr);
}

Value asin(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_asin(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_asin(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::asin(in, out, n); },
        inUnitDomain,
        [](keel::f64 v) { return keel::asin(v); },
        vmath_detail::asinRealToComplex,
        [](const keel::c64 &c) { return keel::asin(c); },
        mr);
}

Value acos(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acos(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acos(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acos(in, out, n); },
        inUnitDomain,
        [](keel::f64 v) { return keel::acos(v); },
        vmath_detail::acosRealToComplex,
        [](const keel::c64 &c) { return keel::acos(c); },
        mr);
}

Value atan(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::atan(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::atan(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::atan(in, out, n); },
        [](keel::f64 v) { return keel::atan(v); },
        [](const keel::c64 &c) { return keel::atan(c); },
        mr);
}

Value atan2(const Value &y, const Value &x, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealBinarySameOrBroadcast(
        y, x,
        [](const keel::f32 *yy, const keel::f32 *xx, keel::f32 *out, keel::usize n) {
            keel::vmath::atan2(yy, xx, out, n);
        },
        [](const keel::f64 *yy, const keel::f64 *xx, keel::f64 *out, keel::usize n) {
            keel::vmath::atan2(yy, xx, out, n);
        },
        [](keel::f64 yy, keel::f64 xx) { return keel::atan2(yy, xx); },
        mr);
}

Value hypot(const Value &a, const Value &b, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealBinarySameOrBroadcast(
        a, b,
        [](const keel::f32 *aa, const keel::f32 *bb, keel::f32 *out, keel::usize n) {
            keel::vmath::hypot(aa, bb, out, n);
        },
        [](const keel::f64 *aa, const keel::f64 *bb, keel::f64 *out, keel::usize n) {
            keel::vmath::hypot(aa, bb, out, n);
        },
        [](keel::f64 aa, keel::f64 bb) { return keel::hypot(aa, bb); },
        mr);
}

// ── Hyperbolic Functions ────────────────────────────────────────────────────

Value sinh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sinh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sinh(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::sinh(in, out, n); },
        [](keel::f64 v) { return keel::sinh(v); },
        [](const keel::c64 &c) { return keel::sinh(c); },
        mr);
}

Value cosh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cosh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cosh(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::cosh(in, out, n); },
        [](keel::f64 v) { return keel::cosh(v); },
        [](const keel::c64 &c) { return keel::cosh(c); },
        mr);
}

Value tanh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::tanh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::tanh(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::tanh(in, out, n); },
        [](keel::f64 v) { return keel::tanh(v); },
        [](const keel::c64 &c) { return keel::tanh(c); },
        mr);
}

Value asinh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::asinh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::asinh(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::asinh(in, out, n); },
        [](keel::f64 v) { return keel::asinh(v); },
        [](const keel::c64 &c) { return keel::asinh(c); },
        mr);
}

Value acosh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acosh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acosh(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acosh(in, out, n); },
        inGeOneDomain,
        [](keel::f64 v) { return keel::acosh(v); },
        vmath_detail::acoshRealToComplex,
        [](const keel::c64 &c) { return keel::acosh(c); },
        mr);
}

Value atanh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_atanh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_atanh(in, out, n); },
        [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::atanh(in, out, n); },
        inUnitDomain,
        [](keel::f64 v) { return keel::atanh(v); },
        vmath_detail::atanhRealToComplex,
        [](const keel::c64 &c) { return keel::atanh(c); },
        mr);
}

// ── Degree & Pi-Scaled Trigonometry ─────────────────────────────────────────

Value sind(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sind(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sind(in, out, n); },
        [](keel::f64 v) { return keel::sind(v); },
        [](const keel::c64 &c) { return keel::sin(c * kDeg2Rad); },
        mr);
}

Value cosd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cosd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cosd(in, out, n); },
        [](keel::f64 v) { return keel::cosd(v); },
        [](const keel::c64 &c) { return keel::cos(c * kDeg2Rad); },
        mr);
}

Value tand(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::tand(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::tand(in, out, n); },
        [](keel::f64 v) { return keel::tand(v); },
        [](const keel::c64 &c) { return keel::tan(c * kDeg2Rad); },
        mr);
}

Value asind(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::asind(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::asind(in, out, n); },
        [](keel::f64 v) { return keel::asind(v); },
        [](const keel::c64 &c) { return keel::asin(c) * kRad2Deg; },
        mr);
}

Value acosd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::acosd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::acosd(in, out, n); },
        [](keel::f64 v) { return keel::acosd(v); },
        [](const keel::c64 &c) { return keel::acos(c) * kRad2Deg; },
        mr);
}

Value atand(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::atand(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::atand(in, out, n); },
        [](keel::f64 v) { return keel::atand(v); },
        [](const keel::c64 &c) { return keel::atan(c) * kRad2Deg; },
        mr);
}

Value atan2d(const Value &y, const Value &x, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealBinarySameOrBroadcast(
        y, x,
        [](const keel::f32 *yy, const keel::f32 *xx, keel::f32 *out, keel::usize n) {
            keel::vmath::atan2d(yy, xx, out, n);
        },
        [](const keel::f64 *yy, const keel::f64 *xx, keel::f64 *out, keel::usize n) {
            keel::vmath::atan2d(yy, xx, out, n);
        },
        [](keel::f64 yy, keel::f64 xx) { return keel::atan2d(yy, xx); },
        mr);
}

Value sinpi(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sinpi(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sinpi(in, out, n); },
        [](keel::f64 v) { return keel::sinpi(v); },
        [](const keel::c64 &c) { return keel::sin(keel::kPi * c); },
        mr);
}

Value cospi(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cospi(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cospi(in, out, n); },
        [](keel::f64 v) { return keel::cospi(v); },
        [](const keel::c64 &c) { return keel::cos(keel::kPi * c); },
        mr);
}

// ── Reciprocal & Inverse Reciprocal Trigonometry ────────────────────────────

Value sec(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sec(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sec(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::cos(v); },
        [](const keel::c64 &c) { return keel::c64(1.0, 0.0) / keel::cos(c); },
        mr);
}

Value csc(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::csc(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::csc(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::sin(v); },
        [](const keel::c64 &c) { return keel::c64(1.0, 0.0) / keel::sin(c); },
        mr);
}

Value cot(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cot(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cot(in, out, n); },
        [](keel::f64 v) { return keel::cos(v) / keel::sin(v); },
        [](const keel::c64 &c) { return keel::cos(c) / keel::sin(c); },
        mr);
}

Value sech(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sech(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sech(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::cosh(v); },
        [](const keel::c64 &c) { return keel::c64(1.0, 0.0) / keel::cosh(c); },
        mr);
}

Value csch(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::csch(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::csch(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::sinh(v); },
        [](const keel::c64 &c) { return keel::c64(1.0, 0.0) / keel::sinh(c); },
        mr);
}

Value coth(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::coth(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::coth(in, out, n); },
        [](keel::f64 v) { return keel::cosh(v) / keel::sinh(v); },
        [](const keel::c64 &c) { return keel::cosh(c) / keel::sinh(c); },
        mr);
}

Value secd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::secd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::secd(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::cosd(v); },
        [](const keel::c64 &c) { return keel::c64(1.0, 0.0) / keel::cos(c * kDeg2Rad); },
        mr);
}

Value cscd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cscd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cscd(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::sind(v); },
        [](const keel::c64 &c) { return keel::c64(1.0, 0.0) / keel::sin(c * kDeg2Rad); },
        mr);
}

Value cotd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cotd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cotd(in, out, n); },
        [](keel::f64 v) { return keel::cosd(v) / keel::sind(v); },
        [](const keel::c64 &c) { return keel::cos(c * kDeg2Rad) / keel::sin(c * kDeg2Rad); },
        mr);
}

Value asec(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_asec(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_asec(in, out, n); },
        inAsecDomain,
        [](keel::f64 v) { return keel::acos(1.0 / v); },
        asecRealToComplex,
        [](const keel::c64 &c) { return keel::acos(keel::c64(1.0, 0.0) / c); },
        mr);
}

Value acsc(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acsc(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acsc(in, out, n); },
        inAcscDomain,
        [](keel::f64 v) { return keel::asin(1.0 / v); },
        acscRealToComplex,
        [](const keel::c64 &c) { return keel::asin(keel::c64(1.0, 0.0) / c); },
        mr);
}

Value acot(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::acot(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::acot(in, out, n); },
        [](keel::f64 v) { return keel::atan(1.0 / v); },
        [](const keel::c64 &c) { return keel::atan(keel::c64(1.0, 0.0) / c); },
        mr);
}

Value asech(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_asech(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_asech(in, out, n); },
        inAsechDomain,
        [](keel::f64 v) { return keel::acosh(1.0 / v); },
        asechRealToComplex,
        [](const keel::c64 &c) { return keel::acosh(keel::c64(1.0, 0.0) / c); },
        mr);
}

Value acsch(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::acsch(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::acsch(in, out, n); },
        [](keel::f64 v) { return keel::asinh(1.0 / v); },
        [](const keel::c64 &c) { return keel::asinh(keel::c64(1.0, 0.0) / c); },
        mr);
}

Value acoth(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTryDomainUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acoth(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acoth(in, out, n); },
        inAcothDomain,
        [](keel::f64 v) { return keel::atanh(1.0 / v); },
        acothRealToComplex,
        [](const keel::c64 &c) { return keel::atanh(keel::c64(1.0, 0.0) / c); },
        mr);
}

Value asecd(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (!x.isComplex() && x.isScalar() && x.type() != ValueType::SINGLE) {
        const keel::f64 v = x.elemAsDouble(0);
        if (v > -1.0 && v < 1.0)
            return Value::complexScalar(vmath_detail::acosRealToComplex(1.0 / v) * kRad2Deg, mr);
    }
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::asecd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::asecd(in, out, n); },
        [](keel::f64 v) { return keel::acosd(1.0 / v); },
        [](const keel::c64 &c) { return keel::acos(keel::c64(1.0, 0.0) / c) * kRad2Deg; },
        mr);
}

Value acscd(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (!x.isComplex() && x.isScalar() && x.type() != ValueType::SINGLE) {
        const keel::f64 v = x.elemAsDouble(0);
        if (v > -1.0 && v < 1.0 && v != 0.0)
            return Value::complexScalar(vmath_detail::asinRealToComplex(1.0 / v) * kRad2Deg, mr);
    }
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::acscd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::acscd(in, out, n); },
        [](keel::f64 v) { return keel::asind(1.0 / v); },
        [](const keel::c64 &c) { return keel::asin(keel::c64(1.0, 0.0) / c) * kRad2Deg; },
        mr);
}

Value acotd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::acotd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::acotd(in, out, n); },
        [](keel::f64 v) { return keel::atand(1.0 / v); },
        [](const keel::c64 &c) { return keel::atan(keel::c64(1.0, 0.0) / c) * kRad2Deg; },
        mr);
}

// ── Degree / Radian Conversions & Angle Wrapping ────────────────────────────

Value deg2rad(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::deg_to_rad(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::deg_to_rad(in, out, n); },
        [](keel::f64 v) { return v * kDeg2Rad; },
        [](const keel::c64 &c) { return c * kDeg2Rad; },
        mr);
}

Value rad2deg(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::rad_to_deg(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::rad_to_deg(in, out, n); },
        [](keel::f64 v) { return v * kRad2Deg; },
        [](const keel::c64 &c) { return c * kRad2Deg; },
        mr);
}

Value wrapToPi(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::wrap_to_pi(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::wrap_to_pi(in, out, n); },
        [](keel::f64 v) { return keel::wrap_to_pi(v); },
        mr);
}

Value wrapTo2Pi(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::wrap_to_2pi(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::wrap_to_2pi(in, out, n); },
        [](keel::f64 v) { return keel::wrap_to_2pi(v); },
        mr);
}

Value wrapTo180(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::wrap_to_180(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::wrap_to_180(in, out, n); },
        [](keel::f64 v) { return keel::wrap_to_180(v); },
        mr);
}

Value wrapTo360(const Value &x, Value *hint, keel::Allocator *mr)
{
    return vmath_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::wrap_to_360(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::wrap_to_360(in, out, n); },
        [](keel::f64 v) { return keel::wrap_to_360(v); },
        mr);
}

// ── 2-Arg Public Wrappers ───────────────────────────────────────────────────

#define NUMKIT_DEFINE_UNARY_FORWARDER(fn) \
    Value fn(const Value &x, keel::Allocator *mr) { return fn(x, nullptr, mr); }

NUMKIT_DEFINE_UNARY_FORWARDER(sin)
NUMKIT_DEFINE_UNARY_FORWARDER(cos)
NUMKIT_DEFINE_UNARY_FORWARDER(tan)
NUMKIT_DEFINE_UNARY_FORWARDER(asin)
NUMKIT_DEFINE_UNARY_FORWARDER(acos)
NUMKIT_DEFINE_UNARY_FORWARDER(atan)
NUMKIT_DEFINE_UNARY_FORWARDER(sinh)
NUMKIT_DEFINE_UNARY_FORWARDER(cosh)
NUMKIT_DEFINE_UNARY_FORWARDER(tanh)
NUMKIT_DEFINE_UNARY_FORWARDER(asinh)
NUMKIT_DEFINE_UNARY_FORWARDER(acosh)
NUMKIT_DEFINE_UNARY_FORWARDER(atanh)
NUMKIT_DEFINE_UNARY_FORWARDER(sind)
NUMKIT_DEFINE_UNARY_FORWARDER(cosd)
NUMKIT_DEFINE_UNARY_FORWARDER(tand)
NUMKIT_DEFINE_UNARY_FORWARDER(asind)
NUMKIT_DEFINE_UNARY_FORWARDER(acosd)
NUMKIT_DEFINE_UNARY_FORWARDER(atand)
NUMKIT_DEFINE_UNARY_FORWARDER(sinpi)
NUMKIT_DEFINE_UNARY_FORWARDER(cospi)
NUMKIT_DEFINE_UNARY_FORWARDER(sec)
NUMKIT_DEFINE_UNARY_FORWARDER(csc)
NUMKIT_DEFINE_UNARY_FORWARDER(cot)
NUMKIT_DEFINE_UNARY_FORWARDER(sech)
NUMKIT_DEFINE_UNARY_FORWARDER(csch)
NUMKIT_DEFINE_UNARY_FORWARDER(coth)
NUMKIT_DEFINE_UNARY_FORWARDER(secd)
NUMKIT_DEFINE_UNARY_FORWARDER(cscd)
NUMKIT_DEFINE_UNARY_FORWARDER(cotd)
NUMKIT_DEFINE_UNARY_FORWARDER(asec)
NUMKIT_DEFINE_UNARY_FORWARDER(acsc)
NUMKIT_DEFINE_UNARY_FORWARDER(acot)
NUMKIT_DEFINE_UNARY_FORWARDER(asech)
NUMKIT_DEFINE_UNARY_FORWARDER(acsch)
NUMKIT_DEFINE_UNARY_FORWARDER(acoth)
NUMKIT_DEFINE_UNARY_FORWARDER(asecd)
NUMKIT_DEFINE_UNARY_FORWARDER(acscd)
NUMKIT_DEFINE_UNARY_FORWARDER(acotd)
NUMKIT_DEFINE_UNARY_FORWARDER(deg2rad)
NUMKIT_DEFINE_UNARY_FORWARDER(rad2deg)
NUMKIT_DEFINE_UNARY_FORWARDER(wrapToPi)
NUMKIT_DEFINE_UNARY_FORWARDER(wrapTo2Pi)
NUMKIT_DEFINE_UNARY_FORWARDER(wrapTo180)
NUMKIT_DEFINE_UNARY_FORWARDER(wrapTo360)

#undef NUMKIT_DEFINE_UNARY_FORWARDER

// ── Coordinate Transforms ───────────────────────────────────────────────────

PolarPair cart2pol(const Value &x, const Value &y, keel::Allocator *mr)
{
    if (!x.isComplex() && !y.isComplex() && x.dims() == y.dims()) {
        if (x.type() == ValueType::DOUBLE && y.type() == ValueType::DOUBLE) {
            if (x.isScalar()) {
                const keel::f64 xx = x.toScalar(), yy = y.toScalar();
                return {Value::scalar(keel::atan2(yy, xx), mr),
                        Value::scalar(keel::hypot(xx, yy), mr)};
            }
            if (x.numel() == 0)
                return {createLike(x, ValueType::DOUBLE, mr), createLike(x, ValueType::DOUBLE, mr)};
            Value theta = createLikeUninit(x, ValueType::DOUBLE, mr);
            Value rho   = createLikeUninit(x, ValueType::DOUBLE, mr);
            keel::vmath::cart2pol(x.doubleData(), y.doubleData(),
                                  theta.doubleDataMut(), rho.doubleDataMut(), x.numel());
            return {keel::move(theta), keel::move(rho)};
        }
        if (x.type() == ValueType::SINGLE && y.type() == ValueType::SINGLE) {
            if (x.numel() == 0)
                return {createLike(x, ValueType::SINGLE, mr), createLike(x, ValueType::SINGLE, mr)};
            Value theta = createLikeUninit(x, ValueType::SINGLE, mr);
            Value rho   = createLikeUninit(x, ValueType::SINGLE, mr);
            keel::vmath::cart2pol(x.singleData(), y.singleData(),
                                  theta.singleDataMut(), rho.singleDataMut(), x.numel());
            return {keel::move(theta), keel::move(rho)};
        }
    }
    Value theta = atan2(y, x, mr);
    Value rho   = hypot(x, y, mr);
    return {keel::move(theta), keel::move(rho)};
}

CylTriple cart2pol(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    auto [theta, rho] = cart2pol(x, y, mr);
    return {keel::move(theta), keel::move(rho), z};
}

CartPair pol2cart(const Value &theta, const Value &rho, keel::Allocator *mr)
{
    if (!theta.isComplex() && !rho.isComplex() && theta.dims() == rho.dims()) {
        if (theta.type() == ValueType::DOUBLE && rho.type() == ValueType::DOUBLE) {
            if (theta.isScalar()) {
                const keel::f64 t = theta.toScalar(), r = rho.toScalar();
                return {Value::scalar(r * keel::cos(t), mr),
                        Value::scalar(r * keel::sin(t), mr)};
            }
            if (theta.numel() == 0)
                return {createLike(theta, ValueType::DOUBLE, mr), createLike(theta, ValueType::DOUBLE, mr)};
            Value xv = createLikeUninit(theta, ValueType::DOUBLE, mr);
            Value yv = createLikeUninit(theta, ValueType::DOUBLE, mr);
            keel::vmath::pol2cart(theta.doubleData(), rho.doubleData(),
                                  xv.doubleDataMut(), yv.doubleDataMut(), theta.numel());
            return {keel::move(xv), keel::move(yv)};
        }
        if (theta.type() == ValueType::SINGLE && rho.type() == ValueType::SINGLE) {
            if (theta.numel() == 0)
                return {createLike(theta, ValueType::SINGLE, mr), createLike(theta, ValueType::SINGLE, mr)};
            Value xv = createLikeUninit(theta, ValueType::SINGLE, mr);
            Value yv = createLikeUninit(theta, ValueType::SINGLE, mr);
            keel::vmath::pol2cart(theta.singleData(), rho.singleData(),
                                  xv.singleDataMut(), yv.singleDataMut(), theta.numel());
            return {keel::move(xv), keel::move(yv)};
        }
    }
    Value xv = elementwiseDouble(rho, theta,
        [](keel::f64 r, keel::f64 t) { return r * keel::cos(t); }, mr);
    Value yv = elementwiseDouble(rho, theta,
        [](keel::f64 r, keel::f64 t) { return r * keel::sin(t); }, mr);
    return {keel::move(xv), keel::move(yv)};
}

CartTriple pol2cart(const Value &theta, const Value &rho, const Value &z, keel::Allocator *mr)
{
    auto [xv, yv] = pol2cart(theta, rho, mr);
    return {keel::move(xv), keel::move(yv), z};
}

SphTriple cart2sph(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    if (!x.isComplex() && !y.isComplex() && !z.isComplex()
        && x.dims() == y.dims() && x.dims() == z.dims()) {
        if (x.type() == ValueType::DOUBLE && y.type() == ValueType::DOUBLE
            && z.type() == ValueType::DOUBLE && !x.isScalar()) {
            const keel::usize n = x.numel();
            if (n == 0) {
                return {createLike(x, ValueType::DOUBLE, mr),
                        createLike(x, ValueType::DOUBLE, mr),
                        createLike(x, ValueType::DOUBLE, mr)};
            }
            Value az  = createLikeUninit(x, ValueType::DOUBLE, mr);
            Value rxy = createLikeUninit(x, ValueType::DOUBLE, mr);
            Value el  = createLikeUninit(x, ValueType::DOUBLE, mr);
            Value r   = createLikeUninit(x, ValueType::DOUBLE, mr);
            keel::vmath::cart2pol(x.doubleData(), y.doubleData(),
                                  az.doubleDataMut(), rxy.doubleDataMut(), n);
            keel::vmath::atan2(z.doubleData(), rxy.doubleData(), el.doubleDataMut(), n);
            keel::vmath::hypot(rxy.doubleData(), z.doubleData(), r.doubleDataMut(), n);
            return {keel::move(az), keel::move(el), keel::move(r)};
        }
    }
    Value az = elementwiseDouble(y, x,
        [](keel::f64 yy, keel::f64 xx) { return keel::atan2(yy + 0.0, xx + 0.0); }, mr);
    Value rxy = elementwiseDouble(x, y,
        [](keel::f64 xx, keel::f64 yy) { return keel::hypot(xx, yy); }, mr);
    Value el = elementwiseDouble(z, rxy,
        [](keel::f64 zz, keel::f64 rr) { return keel::atan2(zz + 0.0, rr + 0.0); }, mr);
    Value r = elementwiseDouble(rxy, z,
        [](keel::f64 rxy_v, keel::f64 zz) { return keel::hypot(rxy_v, zz); }, mr);
    return {keel::move(az), keel::move(el), keel::move(r)};
}

CartTriple sph2cart(const Value &az, const Value &el, const Value &r, keel::Allocator *mr)
{
    if (!az.isComplex() && !el.isComplex() && !r.isComplex()
        && az.dims() == el.dims() && az.dims() == r.dims()) {
        if (az.type() == ValueType::DOUBLE && el.type() == ValueType::DOUBLE
            && r.type() == ValueType::DOUBLE && !az.isScalar()) {
            const keel::usize n = az.numel();
            if (n == 0) {
                return {createLike(az, ValueType::DOUBLE, mr),
                        createLike(az, ValueType::DOUBLE, mr),
                        createLike(az, ValueType::DOUBLE, mr)};
            }
            Value zv      = createLikeUninit(az, ValueType::DOUBLE, mr);
            Value rcos_el = createLikeUninit(az, ValueType::DOUBLE, mr);
            Value xv      = createLikeUninit(az, ValueType::DOUBLE, mr);
            Value yv      = createLikeUninit(az, ValueType::DOUBLE, mr);
            keel::vmath::pol2cart(el.doubleData(), r.doubleData(),
                                  rcos_el.doubleDataMut(), zv.doubleDataMut(), n);
            keel::vmath::pol2cart(az.doubleData(), rcos_el.doubleData(),
                                  xv.doubleDataMut(), yv.doubleDataMut(), n);
            return {keel::move(xv), keel::move(yv), keel::move(zv)};
        }
    }
    Value rcos_el = elementwiseDouble(r, el,
        [](keel::f64 rr, keel::f64 ee) { return rr * keel::cos(ee); }, mr);
    Value xv = elementwiseDouble(rcos_el, az,
        [](keel::f64 rce, keel::f64 aa) { return rce * keel::cos(aa); }, mr);
    Value yv = elementwiseDouble(rcos_el, az,
        [](keel::f64 rce, keel::f64 aa) { return rce * keel::sin(aa); }, mr);
    Value zv = elementwiseDouble(r, el,
        [](keel::f64 rr, keel::f64 ee) { return rr * keel::sin(ee); }, mr);
    return {keel::move(xv), keel::move(yv), keel::move(zv)};
}

Value cart2pol(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.size() < 2)
        throw Error("cart2pol: requires at least 2 arguments (x, y)",
                     0, 0, "cart2pol", "", "numkit:cart2pol:nargin");
    return cart2pol(args[0], args[1], mr).theta;
}

Value pol2cart(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.size() < 2)
        throw Error("pol2cart: requires at least 2 arguments (theta, rho)",
                     0, 0, "pol2cart", "", "numkit:pol2cart:nargin");
    return pol2cart(args[0], args[1], mr).x;
}

Value cart2sph(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.size() < 3)
        throw Error("cart2sph: requires 3 arguments (x, y, z)",
                     0, 0, "cart2sph", "", "numkit:cart2sph:nargin");
    return cart2sph(args[0], args[1], args[2], mr).az;
}

Value sph2cart(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.size() < 3)
        throw Error("sph2cart: requires 3 arguments (az, el, r)",
                     0, 0, "sph2cart", "", "numkit:sph2cart:nargin");
    return sph2cart(args[0], args[1], args[2], mr).x;
}

} // namespace numkit::builtin
