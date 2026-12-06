// src/builtin/ops/transpose_highway.cpp
//
// Cache-blocked Highway SIMD + multi-threaded 2D matrix transpose kernels
// for 1B, 2B, 4B, 8B, and 16B (complex) column-major arrays.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/memory.h>
#include <keel/complex.h>
#include "transpose_kernels.hpp"

#include <numkit/ops/parallel_for.hpp>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "builtin/ops/transpose_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace numkit::builtin::detail {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void TransposeTileU64(const keel::u64 *HWY_RESTRICT src,
                      keel::u64 *HWY_RESTRICT dst,
                      keel::usize rows, keel::usize cols,
                      keel::usize i0, keel::usize i1)
{
    constexpr keel::usize kTile = 32;
    constexpr keel::usize kPad  = 34; // odd multiple of 2 u64s -> avoids L1 set/bank aliasing
    alignas(64) keel::u64 tile[kTile][kPad];

    const keel::usize iLen = i1 - i0;
    for (keel::usize j0 = 0; j0 < cols; j0 += kTile) {
        const keel::usize j1   = (j0 + kTile <= cols) ? (j0 + kTile) : cols;
        const keel::usize jLen = j1 - j0;

#if HWY_TARGET != HWY_SCALAR
        if (iLen == kTile && jLen == kTile) {
            const hn::FixedTag<keel::u64, 2> d64;
            for (keel::usize jj = 0; jj < kTile; jj += 4) {
                const keel::u64 *s0 = src + (j0 + jj + 0) * rows + i0;
                const keel::u64 *s1 = src + (j0 + jj + 1) * rows + i0;
                const keel::u64 *s2 = src + (j0 + jj + 2) * rows + i0;
                const keel::u64 *s3 = src + (j0 + jj + 3) * rows + i0;
                for (keel::usize ii = 0; ii < kTile; ii += 4) {
                    const auto c0_lo = hn::LoadU(d64, s0 + ii);
                    const auto c1_lo = hn::LoadU(d64, s1 + ii);
                    const auto c2_lo = hn::LoadU(d64, s2 + ii);
                    const auto c3_lo = hn::LoadU(d64, s3 + ii);

                    hn::StoreU(hn::InterleaveLower(d64, c0_lo, c1_lo), d64, &tile[ii + 0][jj + 0]);
                    hn::StoreU(hn::InterleaveUpper(d64, c0_lo, c1_lo), d64, &tile[ii + 1][jj + 0]);
                    hn::StoreU(hn::InterleaveLower(d64, c2_lo, c3_lo), d64, &tile[ii + 0][jj + 2]);
                    hn::StoreU(hn::InterleaveUpper(d64, c2_lo, c3_lo), d64, &tile[ii + 1][jj + 2]);

                    const auto c0_hi = hn::LoadU(d64, s0 + ii + 2);
                    const auto c1_hi = hn::LoadU(d64, s1 + ii + 2);
                    const auto c2_hi = hn::LoadU(d64, s2 + ii + 2);
                    const auto c3_hi = hn::LoadU(d64, s3 + ii + 2);

                    hn::StoreU(hn::InterleaveLower(d64, c0_hi, c1_hi), d64, &tile[ii + 2][jj + 0]);
                    hn::StoreU(hn::InterleaveUpper(d64, c0_hi, c1_hi), d64, &tile[ii + 3][jj + 0]);
                    hn::StoreU(hn::InterleaveLower(d64, c2_hi, c3_hi), d64, &tile[ii + 2][jj + 2]);
                    hn::StoreU(hn::InterleaveUpper(d64, c2_hi, c3_hi), d64, &tile[ii + 3][jj + 2]);
                }
            }
            for (keel::usize ii = 0; ii < kTile; ++ii)
                keel::copy_n(&tile[ii][0], kTile, dst + (i0 + ii) * cols + j0);
            continue;
        }
#endif
        for (keel::usize jj = 0; jj < jLen; ++jj) {
            const keel::u64 *sp = src + (j0 + jj) * rows + i0;
            for (keel::usize ii = 0; ii < iLen; ++ii)
                tile[ii][jj] = sp[ii];
        }
        for (keel::usize ii = 0; ii < iLen; ++ii)
            keel::copy_n(&tile[ii][0], jLen, dst + (i0 + ii) * cols + j0);
    }
}

void TransposeTileU32(const keel::u32 *HWY_RESTRICT src,
                      keel::u32 *HWY_RESTRICT dst,
                      keel::usize rows, keel::usize cols,
                      keel::usize i0, keel::usize i1)
{
    constexpr keel::usize kTile = 64;
    constexpr keel::usize kPad  = 68;
    alignas(64) keel::u32 tile[kTile][kPad];

    const keel::usize iLen = i1 - i0;
    for (keel::usize j0 = 0; j0 < cols; j0 += kTile) {
        const keel::usize j1   = (j0 + kTile <= cols) ? (j0 + kTile) : cols;
        const keel::usize jLen = j1 - j0;

#if HWY_TARGET != HWY_SCALAR
        if (iLen == kTile && jLen == kTile) {
            const hn::FixedTag<keel::u32, 4> d32;
            const hn::FixedTag<keel::u64, 2> d64;
            for (keel::usize jj = 0; jj < kTile; jj += 4) {
                const keel::u32 *s0 = src + (j0 + jj + 0) * rows + i0;
                const keel::u32 *s1 = src + (j0 + jj + 1) * rows + i0;
                const keel::u32 *s2 = src + (j0 + jj + 2) * rows + i0;
                const keel::u32 *s3 = src + (j0 + jj + 3) * rows + i0;
                for (keel::usize ii = 0; ii < kTile; ii += 4) {
                    const auto c0 = hn::LoadU(d32, s0 + ii);
                    const auto c1 = hn::LoadU(d32, s1 + ii);
                    const auto c2 = hn::LoadU(d32, s2 + ii);
                    const auto c3 = hn::LoadU(d32, s3 + ii);

                    const auto t0 = hn::BitCast(d64, hn::InterleaveLower(d32, c0, c1));
                    const auto t1 = hn::BitCast(d64, hn::InterleaveUpper(d32, c0, c1));
                    const auto t2 = hn::BitCast(d64, hn::InterleaveLower(d32, c2, c3));
                    const auto t3 = hn::BitCast(d64, hn::InterleaveUpper(d32, c2, c3));

                    hn::StoreU(hn::BitCast(d32, hn::InterleaveLower(d64, t0, t2)), d32, &tile[ii + 0][jj]);
                    hn::StoreU(hn::BitCast(d32, hn::InterleaveUpper(d64, t0, t2)), d32, &tile[ii + 1][jj]);
                    hn::StoreU(hn::BitCast(d32, hn::InterleaveLower(d64, t1, t3)), d32, &tile[ii + 2][jj]);
                    hn::StoreU(hn::BitCast(d32, hn::InterleaveUpper(d64, t1, t3)), d32, &tile[ii + 3][jj]);
                }
            }
            for (keel::usize ii = 0; ii < kTile; ++ii)
                keel::copy_n(&tile[ii][0], kTile, dst + (i0 + ii) * cols + j0);
            continue;
        }
#endif
        for (keel::usize jj = 0; jj < jLen; ++jj) {
            const keel::u32 *sp = src + (j0 + jj) * rows + i0;
            for (keel::usize ii = 0; ii < iLen; ++ii)
                tile[ii][jj] = sp[ii];
        }
        for (keel::usize ii = 0; ii < iLen; ++ii)
            keel::copy_n(&tile[ii][0], jLen, dst + (i0 + ii) * cols + j0);
    }
}

void TransposeTileU16(const keel::u16 *HWY_RESTRICT src,
                      keel::u16 *HWY_RESTRICT dst,
                      keel::usize rows, keel::usize cols,
                      keel::usize i0, keel::usize i1)
{
    constexpr keel::usize kTile = 64;
    constexpr keel::usize kPad  = 72;
    alignas(64) keel::u16 tile[kTile][kPad];

    const keel::usize iLen = i1 - i0;
    for (keel::usize j0 = 0; j0 < cols; j0 += kTile) {
        const keel::usize j1   = (j0 + kTile <= cols) ? (j0 + kTile) : cols;
        const keel::usize jLen = j1 - j0;

#if HWY_TARGET != HWY_SCALAR
        if (iLen == kTile && jLen == kTile) {
            const hn::FixedTag<keel::u16, 8> d16;
            const hn::FixedTag<keel::u32, 4> d32;
            const hn::FixedTag<keel::u64, 2> d64;
            for (keel::usize jj = 0; jj < kTile; jj += 8) {
                const keel::u16 *s0 = src + (j0 + jj + 0) * rows + i0;
                const keel::u16 *s1 = src + (j0 + jj + 1) * rows + i0;
                const keel::u16 *s2 = src + (j0 + jj + 2) * rows + i0;
                const keel::u16 *s3 = src + (j0 + jj + 3) * rows + i0;
                const keel::u16 *s4 = src + (j0 + jj + 4) * rows + i0;
                const keel::u16 *s5 = src + (j0 + jj + 5) * rows + i0;
                const keel::u16 *s6 = src + (j0 + jj + 6) * rows + i0;
                const keel::u16 *s7 = src + (j0 + jj + 7) * rows + i0;
                for (keel::usize ii = 0; ii < kTile; ii += 8) {
                    const auto c0 = hn::LoadU(d16, s0 + ii);
                    const auto c1 = hn::LoadU(d16, s1 + ii);
                    const auto c2 = hn::LoadU(d16, s2 + ii);
                    const auto c3 = hn::LoadU(d16, s3 + ii);
                    const auto c4 = hn::LoadU(d16, s4 + ii);
                    const auto c5 = hn::LoadU(d16, s5 + ii);
                    const auto c6 = hn::LoadU(d16, s6 + ii);
                    const auto c7 = hn::LoadU(d16, s7 + ii);

                    const auto a01_lo = hn::BitCast(d32, hn::InterleaveLower(d16, c0, c1));
                    const auto a01_hi = hn::BitCast(d32, hn::InterleaveUpper(d16, c0, c1));
                    const auto a23_lo = hn::BitCast(d32, hn::InterleaveLower(d16, c2, c3));
                    const auto a23_hi = hn::BitCast(d32, hn::InterleaveUpper(d16, c2, c3));
                    const auto a45_lo = hn::BitCast(d32, hn::InterleaveLower(d16, c4, c5));
                    const auto a45_hi = hn::BitCast(d32, hn::InterleaveUpper(d16, c4, c5));
                    const auto a67_lo = hn::BitCast(d32, hn::InterleaveLower(d16, c6, c7));
                    const auto a67_hi = hn::BitCast(d32, hn::InterleaveUpper(d16, c6, c7));

                    const auto b0 = hn::BitCast(d64, hn::InterleaveLower(d32, a01_lo, a23_lo));
                    const auto b1 = hn::BitCast(d64, hn::InterleaveUpper(d32, a01_lo, a23_lo));
                    const auto b2 = hn::BitCast(d64, hn::InterleaveLower(d32, a45_lo, a67_lo));
                    const auto b3 = hn::BitCast(d64, hn::InterleaveUpper(d32, a45_lo, a67_lo));

                    const auto b4 = hn::BitCast(d64, hn::InterleaveLower(d32, a01_hi, a23_hi));
                    const auto b5 = hn::BitCast(d64, hn::InterleaveUpper(d32, a01_hi, a23_hi));
                    const auto b6 = hn::BitCast(d64, hn::InterleaveLower(d32, a45_hi, a67_hi));
                    const auto b7 = hn::BitCast(d64, hn::InterleaveUpper(d32, a45_hi, a67_hi));

                    hn::StoreU(hn::BitCast(d16, hn::InterleaveLower(d64, b0, b2)), d16, &tile[ii + 0][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveUpper(d64, b0, b2)), d16, &tile[ii + 1][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveLower(d64, b1, b3)), d16, &tile[ii + 2][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveUpper(d64, b1, b3)), d16, &tile[ii + 3][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveLower(d64, b4, b6)), d16, &tile[ii + 4][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveUpper(d64, b4, b6)), d16, &tile[ii + 5][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveLower(d64, b5, b7)), d16, &tile[ii + 6][jj]);
                    hn::StoreU(hn::BitCast(d16, hn::InterleaveUpper(d64, b5, b7)), d16, &tile[ii + 7][jj]);
                }
            }
            for (keel::usize ii = 0; ii < kTile; ++ii)
                keel::copy_n(&tile[ii][0], kTile, dst + (i0 + ii) * cols + j0);
            continue;
        }
#endif
        for (keel::usize jj = 0; jj < jLen; ++jj) {
            const keel::u16 *sp = src + (j0 + jj) * rows + i0;
            for (keel::usize ii = 0; ii < iLen; ++ii)
                tile[ii][jj] = sp[ii];
        }
        for (keel::usize ii = 0; ii < iLen; ++ii)
            keel::copy_n(&tile[ii][0], jLen, dst + (i0 + ii) * cols + j0);
    }
}

void TransposeTileU8(const keel::u8 *HWY_RESTRICT src,
                     keel::u8 *HWY_RESTRICT dst,
                     keel::usize rows, keel::usize cols,
                     keel::usize i0, keel::usize i1)
{
    constexpr keel::usize kTile = 64;
    constexpr keel::usize kPad  = 72;
    alignas(64) keel::u8 tile[kTile][kPad];

    const keel::usize iLen = i1 - i0;
    for (keel::usize j0 = 0; j0 < cols; j0 += kTile) {
        const keel::usize j1   = (j0 + kTile <= cols) ? (j0 + kTile) : cols;
        const keel::usize jLen = j1 - j0;

#if HWY_TARGET != HWY_SCALAR
        if (iLen == kTile && jLen == kTile) {
            const hn::FixedTag<keel::u8,  8> d8;
            const hn::FixedTag<keel::u16, 4> d16;
            const hn::FixedTag<keel::u32, 2> d32;
            for (keel::usize jj = 0; jj < kTile; jj += 8) {
                const keel::u8 *s0 = src + (j0 + jj + 0) * rows + i0;
                const keel::u8 *s1 = src + (j0 + jj + 1) * rows + i0;
                const keel::u8 *s2 = src + (j0 + jj + 2) * rows + i0;
                const keel::u8 *s3 = src + (j0 + jj + 3) * rows + i0;
                const keel::u8 *s4 = src + (j0 + jj + 4) * rows + i0;
                const keel::u8 *s5 = src + (j0 + jj + 5) * rows + i0;
                const keel::u8 *s6 = src + (j0 + jj + 6) * rows + i0;
                const keel::u8 *s7 = src + (j0 + jj + 7) * rows + i0;
                for (keel::usize ii = 0; ii < kTile; ii += 8) {
                    const auto c0 = hn::LoadU(d8, s0 + ii);
                    const auto c1 = hn::LoadU(d8, s1 + ii);
                    const auto c2 = hn::LoadU(d8, s2 + ii);
                    const auto c3 = hn::LoadU(d8, s3 + ii);
                    const auto c4 = hn::LoadU(d8, s4 + ii);
                    const auto c5 = hn::LoadU(d8, s5 + ii);
                    const auto c6 = hn::LoadU(d8, s6 + ii);
                    const auto c7 = hn::LoadU(d8, s7 + ii);

                    const auto a01_lo = hn::BitCast(d16, hn::InterleaveLower(d8, c0, c1));
                    const auto a01_hi = hn::BitCast(d16, hn::InterleaveUpper(d8, c0, c1));
                    const auto a23_lo = hn::BitCast(d16, hn::InterleaveLower(d8, c2, c3));
                    const auto a23_hi = hn::BitCast(d16, hn::InterleaveUpper(d8, c2, c3));
                    const auto a45_lo = hn::BitCast(d16, hn::InterleaveLower(d8, c4, c5));
                    const auto a45_hi = hn::BitCast(d16, hn::InterleaveUpper(d8, c4, c5));
                    const auto a67_lo = hn::BitCast(d16, hn::InterleaveLower(d8, c6, c7));
                    const auto a67_hi = hn::BitCast(d16, hn::InterleaveUpper(d8, c6, c7));

                    const auto b0 = hn::BitCast(d32, hn::InterleaveLower(d16, a01_lo, a23_lo));
                    const auto b1 = hn::BitCast(d32, hn::InterleaveUpper(d16, a01_lo, a23_lo));
                    const auto b2 = hn::BitCast(d32, hn::InterleaveLower(d16, a45_lo, a67_lo));
                    const auto b3 = hn::BitCast(d32, hn::InterleaveUpper(d16, a45_lo, a67_lo));

                    const auto b4 = hn::BitCast(d32, hn::InterleaveLower(d16, a01_hi, a23_hi));
                    const auto b5 = hn::BitCast(d32, hn::InterleaveUpper(d16, a01_hi, a23_hi));
                    const auto b6 = hn::BitCast(d32, hn::InterleaveLower(d16, a45_hi, a67_hi));
                    const auto b7 = hn::BitCast(d32, hn::InterleaveUpper(d16, a45_hi, a67_hi));

                    hn::StoreU(hn::BitCast(d8, hn::InterleaveLower(d32, b0, b2)), d8, &tile[ii + 0][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveUpper(d32, b0, b2)), d8, &tile[ii + 1][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveLower(d32, b1, b3)), d8, &tile[ii + 2][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveUpper(d32, b1, b3)), d8, &tile[ii + 3][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveLower(d32, b4, b6)), d8, &tile[ii + 4][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveUpper(d32, b4, b6)), d8, &tile[ii + 5][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveLower(d32, b5, b7)), d8, &tile[ii + 6][jj]);
                    hn::StoreU(hn::BitCast(d8, hn::InterleaveUpper(d32, b5, b7)), d8, &tile[ii + 7][jj]);
                }
            }
            for (keel::usize ii = 0; ii < kTile; ++ii)
                keel::copy_n(&tile[ii][0], kTile, dst + (i0 + ii) * cols + j0);
            continue;
        }
#endif
        for (keel::usize jj = 0; jj < jLen; ++jj) {
            const keel::u8 *sp = src + (j0 + jj) * rows + i0;
            for (keel::usize ii = 0; ii < iLen; ++ii)
                tile[ii][jj] = sp[ii];
        }
        for (keel::usize ii = 0; ii < iLen; ++ii)
            keel::copy_n(&tile[ii][0], jLen, dst + (i0 + ii) * cols + j0);
    }
}

} // namespace HWY_NAMESPACE
} // namespace numkit::builtin::detail
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace numkit::builtin::detail {

HWY_EXPORT(TransposeTileU64);
HWY_EXPORT(TransposeTileU32);
HWY_EXPORT(TransposeTileU16);
HWY_EXPORT(TransposeTileU8);

namespace {
#if defined(__EMSCRIPTEN__)
constexpr keel::usize kTransposeParallelBytes = 4 * 1024 * 1024;
#else
constexpr keel::usize kTransposeParallelBytes = 256 * 1024;
#endif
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

    const keel::usize totalBytes = rows * cols * elemSize;

    if (elemSize == 8) {
        constexpr keel::usize kTile = 32;
        const keel::usize nBlocks = (rows + kTile - 1) / kTile;
        const keel::usize thresh  = (totalBytes >= kTransposeParallelBytes && nBlocks >= 2) ? 2u : (nBlocks + 1u);
        const auto *s = static_cast<const keel::u64 *>(src);
        auto *d       = static_cast<keel::u64 *>(dst);
        numkit::detail::parallel_for(nBlocks, thresh,
            [=](keel::usize b0, keel::usize b1) {
                for (keel::usize b = b0; b < b1; ++b) {
                    const keel::usize i0 = b * kTile;
                    const keel::usize i1 = (i0 + kTile <= rows) ? (i0 + kTile) : rows;
                    HWY_DYNAMIC_DISPATCH(TransposeTileU64)(s, d, rows, cols, i0, i1);
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return;
    }

    if (elemSize == 4) {
        constexpr keel::usize kTile = 64;
        const keel::usize nBlocks = (rows + kTile - 1) / kTile;
        const keel::usize thresh  = (totalBytes >= kTransposeParallelBytes && nBlocks >= 2) ? 2u : (nBlocks + 1u);
        const auto *s = static_cast<const keel::u32 *>(src);
        auto *d       = static_cast<keel::u32 *>(dst);
        numkit::detail::parallel_for(nBlocks, thresh,
            [=](keel::usize b0, keel::usize b1) {
                for (keel::usize b = b0; b < b1; ++b) {
                    const keel::usize i0 = b * kTile;
                    const keel::usize i1 = (i0 + kTile <= rows) ? (i0 + kTile) : rows;
                    HWY_DYNAMIC_DISPATCH(TransposeTileU32)(s, d, rows, cols, i0, i1);
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return;
    }

    if (elemSize == 2) {
        constexpr keel::usize kTile = 64;
        const keel::usize nBlocks = (rows + kTile - 1) / kTile;
        const keel::usize thresh  = (totalBytes >= kTransposeParallelBytes && nBlocks >= 2) ? 2u : (nBlocks + 1u);
        const auto *s = static_cast<const keel::u16 *>(src);
        auto *d       = static_cast<keel::u16 *>(dst);
        numkit::detail::parallel_for(nBlocks, thresh,
            [=](keel::usize b0, keel::usize b1) {
                for (keel::usize b = b0; b < b1; ++b) {
                    const keel::usize i0 = b * kTile;
                    const keel::usize i1 = (i0 + kTile <= rows) ? (i0 + kTile) : rows;
                    HWY_DYNAMIC_DISPATCH(TransposeTileU16)(s, d, rows, cols, i0, i1);
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return;
    }

    if (elemSize == 1) {
        constexpr keel::usize kTile = 64;
        const keel::usize nBlocks = (rows + kTile - 1) / kTile;
        const keel::usize thresh  = (totalBytes >= kTransposeParallelBytes && nBlocks >= 2) ? 2u : (nBlocks + 1u);
        const auto *s = static_cast<const keel::u8 *>(src);
        auto *d       = static_cast<keel::u8 *>(dst);
        numkit::detail::parallel_for(nBlocks, thresh,
            [=](keel::usize b0, keel::usize b1) {
                for (keel::usize b = b0; b < b1; ++b) {
                    const keel::usize i0 = b * kTile;
                    const keel::usize i1 = (i0 + kTile <= rows) ? (i0 + kTile) : rows;
                    HWY_DYNAMIC_DISPATCH(TransposeTileU8)(s, d, rows, cols, i0, i1);
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return;
    }

    if (elemSize == 16) {
        transposeComplex2D(static_cast<const keel::c64 *>(src),
                           static_cast<keel::c64 *>(dst), rows, cols, false);
        return;
    }

    const auto *s = static_cast<const keel::u8 *>(src);
    auto *d       = static_cast<keel::u8 *>(dst);
    for (keel::usize i = 0; i < rows; ++i)
        for (keel::usize j = 0; j < cols; ++j)
            keel::mem_copy(d + (i * cols + j) * elemSize,
                           s + (j * rows + i) * elemSize, elemSize);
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

#endif // HWY_ONCE
