// ops/include/numkit/ops/la_solve.hpp
//
// Linear-solve and blocked LU kernels (re-exported from keel::linalg).

#pragma once

#include <keel/linalg.h>

namespace numkit::ops {

template <keel::linalg::LinalgScalar T>
[[nodiscard]] inline bool la_solve(
    const T *A,
    keel::usize m,
    keel::usize n,
    const T *B,
    keel::usize nrhs,
    T *X,
    keel::Allocator *alloc = nullptr)
{
    return keel::linalg::lapack::la_solve(m, n, nrhs, A, m, B, m, X, n, alloc);
}

inline bool lu_factor_inplace(keel::f64 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n) noexcept {
    return keel::linalg::lapack::lu_factor(m, n, A, lda, piv);
}

inline bool lu_factor_inplace(keel::c64 *A, keel::usize lda, keel::i32 *piv, keel::usize m, keel::usize n) noexcept {
    return keel::linalg::lapack::lu_factor(m, n, A, lda, piv);
}

} // namespace numkit::ops
