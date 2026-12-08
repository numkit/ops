// ops/include/numkit/ops/nan_reductions.hpp
//
// reference engine-semantics NaN-skipping reductions backed by keel::vmath.

#pragma once

#include <keel/core.h>
#include <keel/math.h>
#include <keel/vmath.h>

namespace numkit::ops {

inline keel::f64 nanSumScan(const keel::f64 *p, keel::usize n) noexcept
{
    return keel::vmath::nan_sum<keel::f64>(p, n);
}

using NanSumCount = keel::vmath::NanSumCount<keel::f64>;

inline NanSumCount nanSumCountScan(const keel::f64 *p, keel::usize n) noexcept
{
    return keel::vmath::nan_sum_count<keel::f64>(p, n);
}

inline keel::f64 nanMaxScan(const keel::f64 *p, keel::usize n) noexcept
{
    return keel::vmath::nan_max<keel::f64>(p, n);
}

inline keel::f64 nanMinScan(const keel::f64 *p, keel::usize n) noexcept
{
    return keel::vmath::nan_min<keel::f64>(p, n);
}

inline keel::f64 nanVarianceTwoPass(const keel::f64 *p, keel::usize n, keel::i32 normFlag) noexcept
{
    if (n == 0u) return keel::kNaN;
    const auto sc = keel::vmath::nan_sum_count<keel::f64>(p, n);
    if (sc.count == 0u) return keel::kNaN;
    // reference engine rule: variance over a single non-NaN value is 0 for BOTH N-1 and N normalizations.
    if (sc.count == 1u) return 0.0;
    const keel::f64 mean  = sc.sum / keel::as<keel::f64>(sc.count);
    const keel::f64 ss    = keel::vmath::nan_sum_sq_dev<keel::f64>(p, n, mean);
    const keel::f64 denom = (normFlag == 1) ? keel::as<keel::f64>(sc.count)
                                            : keel::as<keel::f64>(sc.count - 1u);
    return ss / denom;
}

} // namespace numkit::ops
