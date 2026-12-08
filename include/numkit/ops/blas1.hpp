// ops/include/numkit/ops/blas1.hpp
#pragma once

#include <keel/complex.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/vmath.h>

namespace numkit::ops {

using keel::linalg::blas::axpy;
using keel::linalg::blas::dot;
using keel::linalg::blas::dotc;
using keel::linalg::blas::dotu;
using keel::linalg::blas::nrm2;
using keel::linalg::blas::scal;

using keel::linalg::axpy;
using keel::linalg::dot;
using keel::linalg::dotc;
using keel::linalg::dotu;
using keel::linalg::nrm2;
using keel::linalg::scal;

/// @brief Inner product kernel for contiguous 1x1 matrix multiply fast-paths.
template <typename T>
[[nodiscard]] inline T dotMatScalar(const T *xp, const T *yp, keel::usize K,
                                    bool conjX, bool conjY) noexcept
{
    if constexpr (keel::IsSame<T, keel::c64>) {
        // Note: keel::vmath::dot_conj(u, v) computes sum(u * conj(v)).
        if (!conjX && !conjY) return keel::vmath::dot<keel::c64>(xp, yp, K);
        if (conjX && !conjY)  return keel::vmath::dot_conj<keel::c64>(yp, xp, K);
        if (!conjX && conjY)  return keel::vmath::dot_conj<keel::c64>(xp, yp, K);
        return keel::conj(keel::vmath::dot<keel::c64>(xp, yp, K));
    }
    return keel::vmath::dot<T>(xp, yp, K);
}

} // namespace numkit::ops
