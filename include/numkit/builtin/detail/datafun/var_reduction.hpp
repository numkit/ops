// include/numkit/builtin/detail/datafun/var_reduction.hpp
//
// reference engine-semantics two-pass variance / row-accumulation adapters backed by
// keel::vmath and keel::linalg::blas.

#pragma once

#include <keel/core.h>
#include <keel/linalg/blas1.h>
#include <keel/math.h>
#include <keel/vmath.h>

namespace numkit::builtin {

inline keel::f64 sumScan(const keel::f64 *p, keel::usize n) noexcept
{
    return keel::vmath::sum<keel::f64>(p, n);
}

inline keel::f64 sumSquaredDeviationsScan(const keel::f64 *p, keel::usize n, keel::f64 mean) noexcept
{
    return keel::vmath::sum_sq_dev<keel::f64>(p, n, mean);
}

inline void addInto(keel::f64 *dst, const keel::f64 *src, keel::usize n) noexcept
{
    keel::linalg::blas::axpy<keel::f64>(n, 1.0, src, dst);
}

inline keel::f64 varianceTwoPass(const keel::f64 *p, keel::usize n, keel::i32 normFlag) noexcept
{
    if (n == 0u) return keel::kNaN;
    // reference engine rule: variance of a single observation is 0 for BOTH N-1 and N normalizations.
    if (n == 1u) return 0.0;
    const keel::f64 mean  = keel::vmath::sum<keel::f64>(p, n) / keel::as<keel::f64>(n);
    const keel::f64 ss    = keel::vmath::sum_sq_dev<keel::f64>(p, n, mean);
    const keel::f64 denom = (normFlag == 1) ? keel::as<keel::f64>(n)
                                            : keel::as<keel::f64>(n - 1u);
    return ss / denom;
}

} // namespace numkit::builtin
