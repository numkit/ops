// include/numkit/builtin/detail/datafun/isfinite.hpp
//
// Thin inline wrappers delegating double isnan/isinf/isfinite predicate
// mask scans to keel::vmath.

#pragma once

#include <keel/core.h>
#include <keel/vmath.h>

namespace numkit::builtin::detail {

inline void doubleIsNaNLoop(const keel::f64 *in, keel::u8 *out, keel::usize n) noexcept
{
    keel::vmath::is_nan_mask<keel::f64>(in, out, n);
}

inline void doubleIsInfLoop(const keel::f64 *in, keel::u8 *out, keel::usize n) noexcept
{
    keel::vmath::is_inf_mask<keel::f64>(in, out, n);
}

inline void doubleIsFiniteLoop(const keel::f64 *in, keel::u8 *out, keel::usize n) noexcept
{
    keel::vmath::is_finite_mask<keel::f64>(in, out, n);
}

} // namespace numkit::builtin::detail
