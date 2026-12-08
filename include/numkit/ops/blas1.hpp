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
    if (K <= 256u) {
        T s0{}, s1{};
        if constexpr (keel::IsSame<T, keel::c64>) {
            keel::usize k = 0u;
            if (!conjX && !conjY) {
                for (; k + 2u <= K; k += 2u) { s0 += xp[k] * yp[k]; s1 += xp[k + 1u] * yp[k + 1u]; }
                for (; k < K; ++k) s0 += xp[k] * yp[k];
            } else if (conjX && !conjY) {
                for (; k + 2u <= K; k += 2u) { s0 += keel::conj(xp[k]) * yp[k]; s1 += keel::conj(xp[k + 1u]) * yp[k + 1u]; }
                for (; k < K; ++k) s0 += keel::conj(xp[k]) * yp[k];
            } else if (!conjX && conjY) {
                for (; k + 2u <= K; k += 2u) { s0 += xp[k] * keel::conj(yp[k]); s1 += xp[k + 1u] * keel::conj(yp[k + 1u]); }
                for (; k < K; ++k) s0 += xp[k] * keel::conj(yp[k]);
            } else {
                for (; k + 2u <= K; k += 2u) { s0 += xp[k] * yp[k]; s1 += xp[k + 1u] * yp[k + 1u]; }
                for (; k < K; ++k) s0 += xp[k] * yp[k];
                return keel::conj(s0 + s1);
            }
            return s0 + s1;
        }
        keel::usize k = 0u;
        for (; k + 2u <= K; k += 2u) { s0 += xp[k] * yp[k]; s1 += xp[k + 1u] * yp[k + 1u]; }
        for (; k < K; ++k) s0 += xp[k] * yp[k];
        return s0 + s1;
    }
    if constexpr (keel::IsSame<T, keel::c64>) {
        // Note: keel::vmath::dot_conj(u, v) computes sum(u * conj(v)).
        if (!conjX && !conjY)      return keel::vmath::dot<keel::c64>(xp, yp, K);
        if (conjX && !conjY)       return keel::vmath::dot_conj<keel::c64>(yp, xp, K);
        if (!conjX && conjY)       return keel::vmath::dot_conj<keel::c64>(xp, yp, K);
        return keel::conj(keel::vmath::dot<keel::c64>(xp, yp, K));
    }
    return keel::vmath::dot<T>(xp, yp, K);
}

} // namespace numkit::ops
