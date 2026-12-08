// toolboxes/builtin/src/lang/arrays/nd_manip.cpp
//
// Phase 6: N-D array manipulation. nk's Value is capped at
// 3D so the perm vector must have length 2 or 3. The general
// approach: compute output dims from input dims via the permutation,
// then iterate over output indices and compute the corresponding
// input index. Pure scalar gather; no SIMD opportunity in the
// general case (input strides differ per axis after permutation).

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <numkit/builtin/elmat.hpp>

#include <numkit/builtin/elmat.hpp>  // reshape, horzcat, vertcat
#include <numkit/value/value.hpp>
#include <numkit/value/shape_ops.hpp>      // computeStridesColMajor, incrementCoords
#include <numkit/value/error.hpp>

#include <keel/complex.h>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/builtin/detail/ops/transpose_kernels.hpp>


namespace numkit::builtin {

namespace {

#if defined(__EMSCRIPTEN__)
constexpr keel::usize kPermuteParallelBytes = 4u * 1024u * 1024u;
#else
constexpr keel::usize kPermuteParallelBytes = 256u * 1024u;
#endif

// Check the perm list is a valid 1-based permutation of [1..N].
// Throws on bad input. Stack-mounted scratch (perm length is bounded
// by Dims::kMaxRank); no heap traffic.
void validatePerm(const keel::i32 *perm, keel::usize N, const char *fn)
{
    if (N == 0)
        throw Error(keel::format("{}: perm vector must not be empty", fn),
                     0, 0, fn, "", keel::format("numkit:{}:emptyPerm", fn));
    if (N > Dims::kMaxRank)
        throw Error(keel::format("{}: perm length exceeds 32", fn),
                     0, 0, fn, "", keel::format("numkit:{}:tooManyDims", fn));
    keel::i32 sorted[Dims::kMaxRank];
    for (keel::usize i = 0; i < N; ++i) sorted[i] = perm[i];
    keel::sort(sorted, sorted + N);
    for (keel::usize i = 0; i < N; ++i) {
        if (sorted[i] != keel::as<keel::i32>(i + 1))
            throw Error(keel::format("{}: perm must be a permutation of 1..N", fn),
                         0, 0, fn, "", keel::format("numkit:{}:badPerm", fn));
    }
}

template <typename Elem, keel::usize kTile>
void permuteBlockedNDTyped(const Elem *src, Elem *dst,
                           const keel::usize *cDim, const keel::usize *cInStride,
                           const keel::usize *cOutStride, keel::i32 m,
                           keel::i32 axIn0, keel::usize totalBytes)
{
    // Build list of outer axes (every coalesced axis except `0` and `axIn0`).
    keel::usize oDim[Dims::kMaxRank];
    keel::usize oInStride[Dims::kMaxRank];
    keel::usize oOutStride[Dims::kMaxRank];
    keel::i32   nOuter = 0;
    keel::usize outerCount = 1;
    for (keel::i32 k = 1; k < m; ++k) {
        if (k == axIn0) continue;
        oDim[nOuter]       = cDim[k];
        oInStride[nOuter]  = cInStride[k];
        oOutStride[nOuter] = cOutStride[k];
        outerCount        *= cDim[k];
        ++nOuter;
    }

    const keel::usize d0        = cDim[0];
    const keel::usize d1        = cDim[axIn0];
    const keel::usize s0In      = cInStride[0];      // stride in `src` along output axis 0
    const keel::usize s1Out     = cOutStride[axIn0]; // stride in `dst` along `axIn0` (s1In == 1!)
    const keel::usize nTiles0   = (d0 + kTile - 1u) / kTile;
    const keel::usize nTiles1   = (d1 + kTile - 1u) / kTile;
    const keel::usize totalJobs = outerCount * nTiles0 * nTiles1;
    const keel::usize thresh    = (totalBytes >= kPermuteParallelBytes && totalJobs >= 2u)
                                      ? 1u
                                      : (totalJobs + 1u);

    numkit::detail::parallel_for(totalJobs, thresh,
        [=](keel::usize j0, keel::usize j1) {
            // +1 padding avoids L1 cache bank conflicts on powers-of-two tiles.
            Elem tile[kTile][kTile + 1u];
            for (keel::usize job = j0; job < j1; ++job) {
                const keel::usize t1   = job % nTiles1;
                const keel::usize rem1 = job / nTiles1;
                const keel::usize t0   = rem1 % nTiles0;
                keel::usize       remO = rem1 / nTiles0;

                keel::usize baseIn  = 0;
                keel::usize baseOut = 0;
                for (keel::i32 ok = 0; ok < nOuter; ++ok) {
                    const keel::usize coord = remO % oDim[ok];
                    remO    /= oDim[ok];
                    baseIn  += coord * oInStride[ok];
                    baseOut += coord * oOutStride[ok];
                }

                const keel::usize i0Start = t0 * kTile;
                const keel::usize i0Len   = keel::min(kTile, d0 - i0Start);
                const keel::usize i1Start = t1 * kTile;
                const keel::usize i1Len   = keel::min(kTile, d1 - i1Start);

                // Unit-stride contiguous loads along `axIn0` (`cInStride[axIn0] == 1`)!
                for (keel::usize a = 0; a < i0Len; ++a) {
                    const Elem *srcRow = src + baseIn + (i0Start + a) * s0In + i1Start;
                    for (keel::usize b = 0; b < i1Len; ++b)
                        tile[b][a] = srcRow[b];
                }
                // Unit-stride contiguous stores along output axis 0 (`cOutStride[0] == 1`)!
                for (keel::usize b = 0; b < i1Len; ++b) {
                    Elem *dstCol = dst + baseOut + (i1Start + b) * s1Out + i0Start;
                    keel::mem_copy(dstCol, &tile[b][0], i0Len * sizeof(Elem));
                }
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void permutePodCoalesced(const void *srcRaw, void *dstRaw,
                         const keel::usize *inDims, const keel::usize *outDimsArr,
                         const keel::i32 *p, keel::i32 inNd, keel::usize es)
{
    const keel::usize totalElems = Dims(inDims, inNd).numel();
    const keel::usize totalBytes = totalElems * es;
    if (totalBytes == 0)
        return;

    keel::usize inStrides[Dims::kMaxRank];
    computeStridesColMajor(Dims(inDims, inNd), inStrides);

    // 1. Strip singleton output axes and coalesce adjacent contiguous axes in both layouts.
    keel::usize cDim[Dims::kMaxRank];
    keel::usize cInStride[Dims::kMaxRank];
    keel::i32   m = 0;
    for (keel::i32 k = 0; k < inNd; ++k) {
        const keel::usize dk = outDimsArr[k];
        if (dk <= 1u)
            continue;
        const keel::usize sk = inStrides[p[k] - 1];
        if (m > 0 && sk == cInStride[m - 1] * cDim[m - 1]) {
            cDim[m - 1] *= dk;
        } else {
            cDim[m]      = dk;
            cInStride[m] = sk;
            ++m;
        }
    }

    // Identity after dropping singletons & coalescing -> single contiguous copy!
    if (m <= 1) {
        if (totalBytes >= (keel::usize{1} << 20)) {
            const char *s = static_cast<const char *>(srcRaw);
            char       *d = static_cast<char *>(dstRaw);
            numkit::detail::parallel_for(totalBytes, keel::usize{1} << 19,
                [s, d](keel::usize b0, keel::usize b1) {
                    keel::mem_copy(d + b0, s + b0, b1 - b0);
                },
                numkit::detail::kElementwiseMaxWorkers);
        } else {
            keel::mem_copy(dstRaw, srcRaw, totalBytes);
        }
        return;
    }

    // Coalesced rank == 2 (covers 2D [2 1] AND 3D [2 3 1], [3 1 2], etc.!) ->
    // exact 2D transpose of `(inRows x inCols)` where `cDim = {inCols, inRows}`!
    if (m == 2 && cInStride[1] == 1u && cInStride[0] == cDim[1]) {
        detail::transposeBytes2D(srcRaw, dstRaw, cDim[1], cDim[0], es);
        return;
    }

    // Output column-major strides for the coalesced tensor.
    keel::usize cOutStride[Dims::kMaxRank];
    cOutStride[0] = 1u;
    for (keel::i32 k = 1; k < m; ++k)
        cOutStride[k] = cOutStride[k - 1] * cDim[k - 1];

    // Case A: `cInStride[0] == 1` (e.g. [1 3 2], [1 4 3 2]): every leading column of
    // length `cDim[0] * es` is contiguous in BOTH `src` and `dst`!
    if (cInStride[0] == 1u) {
        const keel::usize colBytes   = cDim[0] * es;
        const keel::usize outerCount = totalElems / cDim[0];
        const char       *s          = static_cast<const char *>(srcRaw);
        char             *d          = static_cast<char *>(dstRaw);
        const keel::usize thresh     = (totalBytes >= kPermuteParallelBytes && outerCount >= 2u)
                                           ? keel::max<keel::usize>(1u, (64u * 1024u) / colBytes)
                                           : (outerCount + 1u);
        numkit::detail::parallel_for(outerCount, thresh,
            [=](keel::usize o0, keel::usize o1) {
                for (keel::usize o = o0; o < o1; ++o) {
                    keel::usize rem   = o;
                    keel::usize srcEl = 0;
                    for (keel::i32 k = 1; k < m; ++k) {
                        const keel::usize ck = rem % cDim[k];
                        rem   /= cDim[k];
                        srcEl += ck * cInStride[k];
                    }
                    keel::mem_copy(d + o * colBytes, s + srcEl * es, colBytes);
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return;
    }

    // Case B: `m == 3 && cInStride[1] == 1 && cInStride[0] == cDim[1]` (e.g. [2 1 3]
    // or batched 2-D page transpose `[2 1 3 4]`): `cDim[2]` independent pages!
    if (m == 3 && cInStride[1] == 1u && cInStride[0] == cDim[1]
        && cInStride[2] == cDim[0] * cDim[1]) {
        const keel::usize inR       = cDim[1];
        const keel::usize inC       = cDim[0];
        const keel::usize pages     = cDim[2];
        const keel::usize pageBytes = inR * inC * es;
        const char       *s         = static_cast<const char *>(srcRaw);
        char             *d         = static_cast<char *>(dstRaw);
        if (pages == 1u || pageBytes >= kPermuteParallelBytes) {
            for (keel::usize pp = 0; pp < pages; ++pp)
                detail::transposeBytes2D(s + pp * pageBytes, d + pp * pageBytes, inR, inC, es);
            return;
        }
    }

    // Case C: General HPTT cache-blocked 2-axis tile transpose on `(0, axIn0)` where
    // `cInStride[axIn0] == 1`, giving 100% unit-stride loads AND unit-stride stores!
    keel::i32 axIn0 = -1;
    for (keel::i32 k = 1; k < m; ++k) {
        if (cInStride[k] == 1u) {
            axIn0 = k;
            break;
        }
    }
    if (axIn0 > 0) {
        switch (es) {
        case 1:
            permuteBlockedNDTyped<keel::u8, 64>(
                static_cast<const keel::u8 *>(srcRaw), static_cast<keel::u8 *>(dstRaw),
                cDim, cInStride, cOutStride, m, axIn0, totalBytes);
            return;
        case 2:
            permuteBlockedNDTyped<keel::u16, 64>(
                static_cast<const keel::u16 *>(srcRaw), static_cast<keel::u16 *>(dstRaw),
                cDim, cInStride, cOutStride, m, axIn0, totalBytes);
            return;
        case 4:
            permuteBlockedNDTyped<keel::u32, 64>(
                static_cast<const keel::u32 *>(srcRaw), static_cast<keel::u32 *>(dstRaw),
                cDim, cInStride, cOutStride, m, axIn0, totalBytes);
            return;
        case 8:
            permuteBlockedNDTyped<keel::u64, 32>(
                static_cast<const keel::u64 *>(srcRaw), static_cast<keel::u64 *>(dstRaw),
                cDim, cInStride, cOutStride, m, axIn0, totalBytes);
            return;
        case 16:
            permuteBlockedNDTyped<keel::c64, 32>(
                static_cast<const keel::c64 *>(srcRaw), static_cast<keel::c64 *>(dstRaw),
                cDim, cInStride, cOutStride, m, axIn0, totalBytes);
            return;
        default:
            break;
        }
    }

    // Generic byte fallback (unreachable for standard 1/2/4/8/16-byte POD types).
    const char *s = static_cast<const char *>(srcRaw);
    char       *d = static_cast<char *>(dstRaw);
    for (keel::usize idx = 0; idx < totalElems; ++idx) {
        keel::usize rem   = idx;
        keel::usize srcEl = 0;
        for (keel::i32 k = 0; k < m; ++k) {
            const keel::usize ck = rem % cDim[k];
            rem   /= cDim[k];
            srcEl += ck * cInStride[k];
        }
        keel::mem_copy(d + idx * es, s + srcEl * es, es);
    }
}

} // namespace

// ────────────────────────────────────────────────────────────────────
// permute / ipermute
// ────────────────────────────────────────────────────────────────────
//
// Semantics (reference engine):
//   B(i_1, i_2, ..., i_N) = A(i_{p_1}, i_{p_2}, ..., i_{p_N})
// i.e. output axis k corresponds to input axis perm[k]. So the size
// of output along axis k equals the size of input along perm[k].
Value permute(const Value &x, keel::ArrayRef<keel::i32> perm, keel::Allocator *mr)
{
    const keel::usize n = perm.size();
    validatePerm(perm.data(), n, "permute");

    const auto &dd = x.dims();
    const keel::i32 inNd = keel::max<keel::i32>(dd.ndim(), keel::as<keel::i32>(n));
    if (inNd > Dims::kMaxRank)
        throw Error("permute: rank exceeds 32",
                     0, 0, "permute", "", "numkit:permute:tooManyDims");

    // All shape arrays on the stack — no per-call heap traffic. Avoids
    // 4 std::vector allocs that dominated cost at small sizes (post-ND
    // generalisation regressed BM_Permute3D /16 by 1.77× before this).
    keel::i32 p[Dims::kMaxRank];
    keel::usize inDims[Dims::kMaxRank];
    keel::usize outDimsArr[Dims::kMaxRank];
    for (keel::i32 i = 0; i < inNd; ++i)
        p[i] = (i < keel::as<keel::i32>(n)) ? perm[i] : (i + 1);
    for (keel::i32 i = 0; i < inNd; ++i) inDims[i] = dd.dim(i);
    for (keel::i32 k = 0; k < inNd; ++k) outDimsArr[k] = inDims[p[k] - 1];

    // OBJECT: permute dimensions via the strided gather map → objectGather.
    if (x.isObject()) {
        Dims outDimsObj(outDimsArr, inNd);
        if (x.numel() == 0)
            return x.objectGather(nullptr, outDimsObj, mr);
        keel::usize inStrides[Dims::kMaxRank];
        computeStridesColMajor(Dims(inDims, inNd), inStrides);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> map(x.numel(), scratch.allocator());
        keel::usize outCoords[Dims::kMaxRank] = {0};
        keel::usize dstOff = 0;
        do {
            keel::usize srcOff = 0;
            for (keel::i32 k = 0; k < inNd; ++k)
                srcOff += outCoords[k] * inStrides[p[k] - 1];
            map[dstOff++] = srcOff;
        } while (incrementCoords(outCoords, outDimsObj));
        return x.objectGather(map.data(), outDimsObj, mr);
    }

    const ValueType t = x.type();
    if (t == ValueType::STRING || t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE)
        throw Error(keel::format("permute: does not support type '{}'", mtypeName(t)),
                     0, 0, "permute", "", "numkit:permute:type");

    if (t == ValueType::CELL) {
        if (inNd > 2)
            throw Error("permute: cell array rank > 2 not supported",
                         0, 0, "permute", "", "numkit:permute:cellND");
        Value r = Value::cell(outDimsArr[0], inNd >= 2 ? outDimsArr[1] : 1, mr);
        if (x.numel() == 0) return r;
        keel::usize inStrides[Dims::kMaxRank];
        computeStridesColMajor(Dims(inDims, inNd), inStrides);
        keel::usize outCoords[Dims::kMaxRank] = {0};
        Dims outDimsObj(outDimsArr, inNd);
        keel::usize dstOff = 0;
        do {
            keel::usize srcOff = 0;
            for (keel::i32 k = 0; k < inNd; ++k)
                srcOff += outCoords[k] * inStrides[p[k] - 1];
            r.cellAt(dstOff) = x.cellAt(srcOff);
            ++dstOff;
        } while (incrementCoords(outCoords, outDimsObj));
        return r;
    }

    // Zero-copy identity permutation shortcut when output shape equals input shape.
    bool isExactIdentity = (inNd == dd.ndim());
    for (keel::i32 k = 0; k < inNd && isExactIdentity; ++k)
        if (p[k] != k + 1) isExactIdentity = false;
    if (isExactIdentity)
        return x;

    Value r = Value::matrixNDUninit(outDimsArr, inNd, t, mr);
    r.setSingleComplex(x.isSingleComplex());
    if (x.numel() == 0)
        return r;

    permutePodCoalesced(x.rawData(), r.rawDataMut(), inDims, outDimsArr, p, inNd, elementSize(t));
    return r;
}

Value ipermute(const Value &x, keel::ArrayRef<keel::i32> perm, keel::Allocator *mr)
{
    const keel::usize n = perm.size();
    validatePerm(perm.data(), n, "ipermute");
    // Compute inverse permutation: invPerm[perm[i] - 1] = i + 1.
    // Stack-mounted: perm length is bounded by Dims::kMaxRank.
    keel::i32 inv[Dims::kMaxRank];
    for (keel::usize i = 0; i < n; ++i)
        inv[perm[i] - 1] = keel::as<keel::i32>(i + 1);
    return permute(x, keel::ArrayRef<keel::i32>(inv, n), mr);
}

// ────────────────────────────────────────────────────────────────────
// squeeze
// ────────────────────────────────────────────────────────────────────
//
// reference engine squeeze removes singleton dimensions but leaves scalars and
// 2D matrices alone (it never reduces below 2D). So:
//   1×3×4  → 3×4
//   3×1×4  → 3×4
//   3×4×1  → 3×4 (already effectively 2D)
//   3×4    → 3×4 (no-op)
//   1×3    → 1×3 (no-op, reference engine convention)
//
// Since the underlying data is the same (column-major + page stride),
// squeeze is essentially reshape-with-new-dims. For 1×3×4 this means
// the data layout still matches: the singleton dim collapses cleanly
// because a stride of 1 doesn't introduce gaps.
Value squeeze(const Value &x, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    keel::i32 nd = dd.ndim();
    while (nd > 2 && dd.dim(nd - 1) == 1)
        --nd;

    // 2D and below: shape preserved (reference engine never collapses below 2D).
    if (nd <= 2)
        return reshape(x, dd.rows(), dd.cols(), 0, mr);

    // ND (≥ 3): drop every singleton dim, preserve the rest in order.
    // Pad to at least 2 dims with trailing 1s so a fully-singleton input
    // (1×1×1, 1×1×1×1, etc.) collapses to scalar shape (1×1) rather than
    // an invalid 0D shape.
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto kept = keel::Array<keel::usize>(scratch.allocator());
    kept.reserve(nd);
    for (keel::i32 i = 0; i < nd; ++i) {
        const keel::usize d = dd.dim(i);
        if (d != 1) kept.push_back(d);
    }
    while (kept.size() < 2) kept.push_back(1);

    return reshape(x, keel::ArrayRef<keel::usize>(kept.data(), kept.size()), mr);
}

// ────────────────────────────────────────────────────────────────────
// cat(dim, ...)
// ────────────────────────────────────────────────────────────────────
//
// dim=1 → vertcat (delegate); dim=2 → horzcat (delegate); dim=3 →
// stack 2D pages or extend 3D page count. Other dims throw.
namespace {

Value catDim3(const Value *values, keel::usize count, keel::Allocator *mr)
{
    if (count == 0) return Value();

    // First non-empty input fixes (R, C); empties are tolerated and
    // skipped (matches reference engine).
    keel::usize R = 0, C = 0;
    bool anchored = false;
    keel::usize totalPages = 0;
    ValueType outType = ValueType::DOUBLE;
    for (keel::usize i = 0; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0) continue;
        const ValueType t = v.type();
        // STRING / STRUCT / FUNC_HANDLE along dim 3 deferred; same-type only
        // (mixed-type promotion not implemented), matching ND cat.
        if (t == ValueType::STRING || t == ValueType::STRUCT
            || t == ValueType::FUNC_HANDLE)
            throw Error(keel::format("cat: dim 3 does not support type '{}'", mtypeName(t)),
                         0, 0, "cat", "", "numkit:cat:typeDim3");
        const auto &dd = v.dims();
        if (!anchored) {
            R = dd.rows();
            C = dd.cols();
            outType = t;
            anchored = true;
        } else {
            if (dd.rows() != R || dd.cols() != C)
                throw Error("cat: dim 3 inputs must agree on rows and cols",
                             0, 0, "cat", "", "numkit:cat:badDims");
            if (t != outType)
                throw Error("cat: dim 3 requires all inputs to share a type",
                             0, 0, "cat", "", "numkit:cat:typeMismatchDim3");
        }
        totalPages += dd.is3D() ? dd.pages() : 1;
    }
    if (!anchored) return Value();

    // OBJECT arrays: dim-3 cat is an ordered page-stack, i.e. appending each
    // input's column-major states in turn → exactly objectConcatN.
    if (outType == ValueType::OBJECT)
        return Value::objectConcatN(values, count, Dims(R, C, totalPages), mr);

    // CELL permutes element-wise (Value copy); POD types copy raw bytes.
    // cat is a pure rearrangement, so it is type-preserving.
    const bool isCell = (outType == ValueType::CELL);
    Value r = isCell ? Value::cell3D(R, C, totalPages, mr)
                     : Value::matrix3dUninit(R, C, totalPages, outType, mr);
    if (isCell) {
        keel::usize pageOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            const auto &v = values[i];
            if (v.isEmpty() || v.numel() == 0) continue;
            const keel::usize P = v.dims().is3D() ? v.dims().pages() : 1;
            const keel::usize base = pageOff * R * C, n = R * C * P;
            for (keel::usize e = 0; e < n; ++e) r.cellAt(base + e) = v.cellAt(e);
            pageOff += P;
        }
        return r;
    }
    const keel::usize es = elementSize(outType);
    char *dst = static_cast<char *>(r.rawDataMut());
    keel::usize pageOff = 0;
    for (keel::usize i = 0; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0) continue;
        const keel::usize P = v.dims().is3D() ? v.dims().pages() : 1;
        keel::mem_copy(dst + pageOff * R * C * es,
                    static_cast<const char *>(v.rawData()), R * C * P * es);
        pageOff += P;
    }
    return r;
}

// ND cat for dim >= 4. All non-cat axes must agree across inputs (treating
// ranks past an input's actual ndim as trailing 1s). Result rank =
// max(dim, max input ndim). All numeric types supported via byte-copy
// (elementSize-based). All inputs must share a type (no implicit
// promotion). CELL / STRUCT / STRING / FUNC_HANDLE rejected.
Value catND(keel::i32 dim, const Value *values, keel::usize count, keel::Allocator *mr)
{
    if (count == 0) return Value();
    const keel::i32 k = dim - 1;

    // Determine output rank: at least `dim`, plus any input may force higher.
    keel::i32 outNdim = dim;
    for (keel::usize i = 0; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0) continue;
        outNdim = keel::max(outNdim, v.dims().ndim());
    }
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (outNdim > kMaxNd)
        throw Error("cat: rank exceeds 32",
                     0, 0, "cat", "", "numkit:cat:tooManyDims");

    keel::usize outDim[kMaxNd];
    for (keel::i32 j = 0; j < outNdim; ++j) outDim[j] = 0;
    bool anchored = false;
    ValueType outType = ValueType::DOUBLE;

    for (keel::usize i = 0; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0) continue;
        const ValueType t = v.type();
        if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
            || t == ValueType::FUNC_HANDLE)
            throw Error(keel::format("cat: ND cat does not support type '{}'", mtypeName(t)),
                         0, 0, "cat", "", "numkit:cat:typeND");
        const auto &d = v.dims();
        if (!anchored) {
            for (keel::i32 j = 0; j < outNdim; ++j)
                outDim[j] = (j < d.ndim()) ? d.dim(j) : 1;
            outType = t;
            anchored = true;
        } else {
            if (t != outType)
                throw Error("cat: ND cat requires all inputs to share a type",
                             0, 0, "cat", "", "numkit:cat:typeMismatchND");
            for (keel::i32 j = 0; j < outNdim; ++j) {
                const keel::usize vd = (j < d.ndim()) ? d.dim(j) : 1;
                if (j == k) {
                    outDim[j] += vd;
                } else if (vd != outDim[j]) {
                    throw Error(keel::format("cat: dim {} inputs must agree on all axes except dim {}", dim, dim),
                                 0, 0, "cat", "", "numkit:cat:badDims");
                }
            }
        }
    }
    if (!anchored) return Value();

    // Inner block size B = prod(outDim[0..k-1]); outer count O = prod(outDim[k+1..]).
    keel::usize B = 1;
    for (keel::i32 j = 0; j < k; ++j) B *= outDim[j];
    keel::usize O = 1;
    for (keel::i32 j = k + 1; j < outNdim; ++j) O *= outDim[j];

    auto result = Value::matrixNDUninit(outDim, outNdim, outType, mr);
    if (B == 0 || O == 0 || outDim[k] == 0) return result;

    const keel::usize es = elementSize(outType);
    char *dst = static_cast<char *>(result.rawDataMut());
    const keel::usize resultOuterStride = outDim[k] * B;
    keel::usize accumK = 0;
    for (keel::usize i = 0; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0) continue;
        const auto &d = v.dims();
        const keel::usize inputDimK = (k < d.ndim()) ? d.dim(k) : 1;
        if (inputDimK == 0) continue;
        const char *src = static_cast<const char *>(v.rawData());
        const keel::usize inputOuterStride = inputDimK * B;
        const keel::usize blockBytes = inputDimK * B * es;
        if (O * blockBytes >= kPermuteParallelBytes && O >= 2u) {
            numkit::detail::parallel_for(O, 1u,
                [=](keel::usize o0, keel::usize o1) {
                    for (keel::usize o = o0; o < o1; ++o) {
                        keel::mem_copy(dst + (o * resultOuterStride + accumK * B) * es,
                                       src + o * inputOuterStride * es,
                                       blockBytes);
                    }
                },
                numkit::detail::kElementwiseMaxWorkers);
        } else {
            for (keel::usize o = 0; o < O; ++o) {
                keel::mem_copy(dst + (o * resultOuterStride + accumK * B) * es,
                               src + o * inputOuterStride * es,
                               blockBytes);
            }
        }
        accumK += inputDimK;
    }
    return result;
}

} // namespace

Value cat(keel::i32 dim, keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    if (dim < 1)
        throw Error("cat: dim must be a positive integer",
                     0, 0, "cat", "", "numkit:cat:badDim");
    switch (dim) {
        case 1: return vertcat(values, mr);
        case 2: return horzcat(values, mr);
        case 3: return catDim3(values.data(), values.size(), mr);
        default: return catND(dim, values.data(), values.size(), mr);
    }
}

// ────────────────────────────────────────────────────────────────────
// blkdiag
// ────────────────────────────────────────────────────────────────────
//
// Block-diagonal matrix: diagonal blocks are the inputs (in order),
// off-diagonal regions are zero. 2D inputs only.
Value blkdiag(keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    const keel::usize count = values.size();
    if (count == 0) return Value();

    // Type-preserving: anchor the output type on the first NON-EMPTY block
    // (empties contribute neither size on the diagonal mismatch nor a type
    // vote). CHAR / LOGICAL / SINGLE / int / COMPLEX preserved via raw-byte
    // copy into a zero-filled output. CELL / STRING / STRUCT rejected; mixed
    // input types deferred (reference engine would promote — out of scope here).
    keel::usize totalRows = 0, totalCols = 0;
    ValueType t = ValueType::DOUBLE;
    bool typeSet = false;
    for (keel::usize i = 0; i < count; ++i) {
        if (values[i].dims().is3D())
            throw Error("blkdiag: 3D inputs are not supported",
                         0, 0, "blkdiag", "", "numkit:blkdiag:3D");
        totalRows += values[i].dims().rows();
        totalCols += values[i].dims().cols();
        if (values[i].numel() == 0) continue;
        const ValueType vt = values[i].type();
        if (vt == ValueType::CELL || vt == ValueType::STRING ||
            vt == ValueType::STRUCT || vt == ValueType::FUNC_HANDLE)
            throw Error("blkdiag: inputs must be numeric, char, or logical",
                         0, 0, "blkdiag", "", "numkit:blkdiag:badType");
        if (!typeSet) { t = vt; typeSet = true; }
        else if (vt != t)
            throw Error("blkdiag: mixed input types are not supported",
                         0, 0, "blkdiag", "", "numkit:blkdiag:mixedType");
    }

    auto r = Value::matrix(totalRows, totalCols, t, mr);
    const keel::usize es = elementSize(t);
    char *dst = static_cast<char *>(r.rawDataMut());
    // Zero-init (matrix() may return an uninitialised buffer in some builds);
    // the zero byte pattern is the canonical zero for every supported type.
    keel::mem_zero(dst, totalRows * totalCols * es);

    keel::usize rowOff = 0, colOff = 0;
    for (keel::usize k = 0; k < count; ++k) {
        const auto &v = values[k];
        const keel::usize R = v.dims().rows(), C = v.dims().cols();
        if (v.numel() > 0) {
            const char *src = static_cast<const char *>(v.rawData());
            for (keel::usize c = 0; c < C; ++c) {
                const keel::usize dstColStart = ((colOff + c) * totalRows + rowOff) * es;
                keel::mem_copy(dst + dstColStart, src + c * R * es, R * es);
            }
        }
        rowOff += R;
        colOff += C;
    }
    return r;
}

// ────────────────────────────────────────────────────────────────────
// shiftdim
// ────────────────────────────────────────────────────────────────────
//
// shiftdim(A, n) cyclically shifts the dim ordering. n > 0 promotes
// permute([n+1..N, 1..n]); n < 0 prepends |n| singleton dims via
// reshape; n == 0 is the identity. The auto form `[B, k] =
// shiftdim(A)` drops leading singletons and reports the count.
//
// Cyclic semantics: n is taken mod N for n > 0 (so shiftdim(A, N) is
// the identity, matching reference engine).

Value shiftdim(const Value &x, keel::i32 n, keel::Allocator *mr)
{
    if (n == 0) return x;

    const auto &d = x.dims();
    const keel::i32 N = d.ndim();

    if (n > 0) {
        // Reduce n mod N — shifting by N is the identity.
        const keel::i32 eff = (N > 0) ? (n % N) : 0;
        if (eff == 0) return x;
        constexpr keel::i32 kMaxNd = Dims::kMaxRank;
        keel::i32 perm[kMaxNd];
        for (keel::i32 i = 0; i < N; ++i)
            perm[i] = ((i + eff) % N) + 1;  // 1-based
        return permute(x, keel::ArrayRef<keel::i32>(perm, keel::as<keel::usize>(N)), mr);
    }

    // n < 0: prepend |n| singleton dims via reshape.
    const keel::i32 k = -n;
    const keel::i32 newN = N + k;
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (newN > kMaxNd)
        throw Error("shiftdim: rank exceeds 32",
                     0, 0, "shiftdim", "", "numkit:shiftdim:tooManyDims");
    keel::usize newDims[kMaxNd];
    for (keel::i32 i = 0; i < k; ++i) newDims[i] = 1;
    for (keel::i32 i = 0; i < N; ++i) newDims[k + i] = d.dim(i);
    return reshape(x, keel::ArrayRef<keel::usize>(newDims, keel::as<keel::usize>(newN)), mr);
}

ShiftDimAuto shiftdimAuto(const Value &x, keel::Allocator *mr)
{
    const auto &d = x.dims();
    const keel::i32 N = d.ndim();
    keel::i32 k = 0;
    while (k < N && d.dim(k) == 1) ++k;
    if (k == 0) return { x, 0 };
    // Avoid collapsing all dims to "scalar with rank 0" — keep at least
    // 1D worth of structure (matches reference engine: shiftdim(ones(1,1,3))
    // returns a 1×3 row, not a 0-D scalar).
    if (k == N) k = N - 1;
    if (k <= 0) return { x, 0 };
    Value y = shiftdim(x, k, mr);
    // reference engine-spec: the auto form ALSO strips trailing singletons (so
    // shiftdim(ones(1,1000,1000)) returns a 2-D 1000x1000, not a
    // 3-D 1000x1000x1). The explicit shiftdim(A, n) form does not.
    // See BUGS.md #20.
    const auto &yd = y.dims();
    const keel::i32 Ny = yd.ndim();
    keel::i32 newN = Ny;
    while (newN > 2 && yd.dim(newN - 1) == 1) --newN;
    if (newN < Ny) {
        constexpr keel::i32 kMaxNd = Dims::kMaxRank;
        keel::usize trimmed[kMaxNd];
        for (keel::i32 i = 0; i < newN; ++i) trimmed[i] = yd.dim(i);
        y = reshape(y, keel::ArrayRef<keel::usize>(trimmed, keel::as<keel::usize>(newN)), mr);
    }
    return { keel::move(y), k };
}

} // namespace numkit::builtin
