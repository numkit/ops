// include/numkit/builtin/detail/ops/transpose_kernels.hpp
//
// Thin inline wrappers delegating 2D column-major matrix transpose kernels
// to keel::linalg::blas.

#pragma once

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/linalg/blas3.h>

namespace numkit::builtin::detail {

inline void transposeBytes2D(const void *src, void *dst,
                             keel::usize rows, keel::usize cols, keel::usize elemSize) noexcept
{
    keel::linalg::blas::transpose_bytes_2d(src, dst, rows, cols, elemSize);
}

inline void transposeComplex2D(const keel::c64 *src, keel::c64 *dst,
                               keel::usize rows, keel::usize cols, bool conjugate) noexcept
{
    keel::linalg::blas::transpose_complex_2d<keel::c64>(src, dst, rows, cols, conjugate);
}

} // namespace numkit::builtin::detail
