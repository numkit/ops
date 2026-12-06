// include/numkit/builtin/detail/ops/transpose_kernels.hpp
//
// Cache-blocked SIMD + multi-threaded 2D column-major matrix transpose kernels.
// Input `src` has shape (rows x cols) in column-major layout (`src[j * rows + i]`).
// Output `dst` has shape (cols x rows) in column-major layout (`dst[i * cols + j]`).

#pragma once

#include <keel/core.h>
#include <keel/complex.h>

namespace numkit::builtin::detail {

void transposeBytes2D(const void *src, void *dst,
                      keel::usize rows, keel::usize cols, keel::usize elemSize);

void transposeComplex2D(const keel::c64 *src, keel::c64 *dst,
                        keel::usize rows, keel::usize cols, bool conjugate);

} // namespace numkit::builtin::detail
