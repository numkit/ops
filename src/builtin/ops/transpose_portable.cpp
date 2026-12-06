// src/builtin/ops/transpose_portable.cpp
//
// Cache-blocked portable + multi-threaded 2D matrix transpose kernels
// (NUMKIT_WITH_SIMD=OFF fallback).

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/memory.h>
#include <keel/complex.h>
#include "transpose_kernels.hpp"

#include <numkit/ops/parallel_for.hpp>

namespace numkit::builtin::detail {

namespace {
#if defined(__EMSCRIPTEN__)
constexpr keel::usize kTransposeParallelBytes = 4 * 1024 * 1024;
#else
constexpr keel::usize kTransposeParallelBytes = 256 * 1024;
#endif

template <typename T, keel::usize kTile, keel::usize kPad>
void transposeTyped2D(const T *src, T *dst, keel::usize rows, keel::usize cols)
{
    const keel::usize nBlocks = (rows + kTile - 1) / kTile;
    const keel::usize totalBytes = rows * cols * sizeof(T);
    const keel::usize thresh = (totalBytes >= kTransposeParallelBytes && nBlocks >= 2) ? 2u : (nBlocks + 1u);

    numkit::detail::parallel_for(nBlocks, thresh,
        [=](keel::usize b0, keel::usize b1) {
            alignas(64) T tile[kTile][kPad];
            for (keel::usize b = b0; b < b1; ++b) {
                const keel::usize i0   = b * kTile;
                const keel::usize i1   = (i0 + kTile <= rows) ? (i0 + kTile) : rows;
                const keel::usize iLen = i1 - i0;
                for (keel::usize j0 = 0; j0 < cols; j0 += kTile) {
                    const keel::usize j1   = (j0 + kTile <= cols) ? (j0 + kTile) : cols;
                    const keel::usize jLen = j1 - j0;
                    for (keel::usize jj = 0; jj < jLen; ++jj) {
                        const T *sp = src + (j0 + jj) * rows + i0;
                        for (keel::usize ii = 0; ii < iLen; ++ii)
                            tile[ii][jj] = sp[ii];
                    }
                    for (keel::usize ii = 0; ii < iLen; ++ii)
                        keel::copy_n(&tile[ii][0], jLen, dst + (i0 + ii) * cols + j0);
                }
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

} // namespace

void transposeBytes2D(const void *src, void *dst,
                      keel::usize rows, keel::usize cols, keel::usize elemSize)
{
    if (rows == 0 || cols == 0 || elemSize == 0)
        return;
    if (rows == 1 || cols == 1) {
        keel::mem_copy(dst, src, rows * cols * elemSize);
        return;
    }

    switch (elemSize) {
    case 8:
        transposeTyped2D<keel::u64, 32, 33>(
            static_cast<const keel::u64 *>(src), static_cast<keel::u64 *>(dst), rows, cols);
        return;
    case 4:
        transposeTyped2D<keel::u32, 64, 65>(
            static_cast<const keel::u32 *>(src), static_cast<keel::u32 *>(dst), rows, cols);
        return;
    case 2:
        transposeTyped2D<keel::u16, 64, 65>(
            static_cast<const keel::u16 *>(src), static_cast<keel::u16 *>(dst), rows, cols);
        return;
    case 1:
        transposeTyped2D<keel::u8, 64, 65>(
            static_cast<const keel::u8 *>(src), static_cast<keel::u8 *>(dst), rows, cols);
        return;
    case 16:
        transposeComplex2D(static_cast<const keel::c64 *>(src),
                           static_cast<keel::c64 *>(dst), rows, cols, false);
        return;
    default: {
        const auto *s = static_cast<const keel::u8 *>(src);
        auto *d       = static_cast<keel::u8 *>(dst);
        for (keel::usize i = 0; i < rows; ++i)
            for (keel::usize j = 0; j < cols; ++j)
                keel::mem_copy(d + (i * cols + j) * elemSize,
                               s + (j * rows + i) * elemSize, elemSize);
        return;
    }
    }
}

void transposeComplex2D(const keel::c64 *src, keel::c64 *dst,
                        keel::usize rows, keel::usize cols, bool conjugate)
{
    if (rows == 0 || cols == 0)
        return;
    const keel::usize total = rows * cols;
    if (rows == 1 || cols == 1) {
        if (!conjugate) {
            keel::copy_n(src, total, dst);
        } else {
            const keel::usize thresh = (total * sizeof(keel::c64) >= kTransposeParallelBytes) ? 16384u : (total + 1u);
            numkit::detail::parallel_for(total, thresh,
                [=](keel::usize s, keel::usize e) {
                    for (keel::usize k = s; k < e; ++k)
                        dst[k] = keel::conj(src[k]);
                },
                numkit::detail::kElementwiseMaxWorkers);
        }
        return;
    }

    constexpr keel::usize kTile = 32;
    constexpr keel::usize kPad  = 33;
    const keel::usize nBlocks = (rows + kTile - 1) / kTile;
    const keel::usize totalBytes = total * sizeof(keel::c64);
    const keel::usize thresh = (totalBytes >= kTransposeParallelBytes && nBlocks >= 2) ? 2u : (nBlocks + 1u);

    numkit::detail::parallel_for(nBlocks, thresh,
        [=](keel::usize b0, keel::usize b1) {
            alignas(64) keel::c64 tile[kTile][kPad];
            for (keel::usize b = b0; b < b1; ++b) {
                const keel::usize i0   = b * kTile;
                const keel::usize i1   = (i0 + kTile <= rows) ? (i0 + kTile) : rows;
                const keel::usize iLen = i1 - i0;
                for (keel::usize j0 = 0; j0 < cols; j0 += kTile) {
                    const keel::usize j1   = (j0 + kTile <= cols) ? (j0 + kTile) : cols;
                    const keel::usize jLen = j1 - j0;
                    if (conjugate) {
                        for (keel::usize jj = 0; jj < jLen; ++jj) {
                            const keel::c64 *sp = src + (j0 + jj) * rows + i0;
                            for (keel::usize ii = 0; ii < iLen; ++ii)
                                tile[ii][jj] = keel::conj(sp[ii]);
                        }
                    } else {
                        for (keel::usize jj = 0; jj < jLen; ++jj) {
                            const keel::c64 *sp = src + (j0 + jj) * rows + i0;
                            for (keel::usize ii = 0; ii < iLen; ++ii)
                                tile[ii][jj] = sp[ii];
                        }
                    }
                    for (keel::usize ii = 0; ii < iLen; ++ii)
                        keel::copy_n(&tile[ii][0], jLen, dst + (i0 + ii) * cols + j0);
                }
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

} // namespace numkit::builtin::detail
