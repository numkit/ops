// include/numkit/builtin/detail/datafun/cumsum.hpp
//
// Thin inline wrappers delegating prefix scans (cumsum / cumprod /
// cummax / cummin) to keel::vmath.

#pragma once

#include <keel/core.h>
#include <keel/vmath.h>

namespace numkit::builtin {

inline void cumsumScan(const keel::f64 *src, keel::f64 *dst, keel::usize n) noexcept
{
    keel::vmath::cumsum<keel::f64>(src, dst, n);
}

inline void cumprodScan(const keel::f64 *src, keel::f64 *dst, keel::usize n) noexcept
{
    keel::vmath::cumprod<keel::f64>(src, dst, n);
}

inline void cummaxScan(const keel::f64 *src, keel::f64 *dst, keel::usize n) noexcept
{
    keel::vmath::cummax_nan<keel::f64>(src, dst, n);
}

inline void cumminScan(const keel::f64 *src, keel::f64 *dst, keel::usize n) noexcept
{
    keel::vmath::cummin_nan<keel::f64>(src, dst, n);
}

} // namespace numkit::builtin
