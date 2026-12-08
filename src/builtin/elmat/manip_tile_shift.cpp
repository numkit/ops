// toolboxes/builtin/src/lang/arrays/manip.cpp
//
// Phase-5 array manipulation kernels. All input/output is column-major
// double; 3D layout stored as page-stride R*C. Most ops are pure data
// movement (memcpy where possible) — no SIMD opportunity beyond what
// the compiler auto-vectorises in the inner copy loops.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <numkit/builtin/elmat.hpp>
#include <numkit/builtin/ops.hpp>
#include <numkit/builtin/datafun.hpp>
#include <numkit/builtin/elfun.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/error.hpp>

#include <keel/math.h>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/parallel_for.hpp>

#include "manip_detail.hpp"

namespace numkit::builtin {

namespace {

inline void rot90OncePage(const keel::f64 *src, keel::f64 *dst, keel::usize R, keel::usize C)
{
    for (keel::usize c = 0; c < C; ++c)
        for (keel::usize rr = 0; rr < R; ++rr)
            dst[rr * C + (C - 1 - c)] = src[c * R + rr];
}

inline void rot180Page(const keel::f64 *src, keel::f64 *dst, keel::usize R, keel::usize C)
{
    for (keel::usize c = 0; c < C; ++c)
        for (keel::usize rr = 0; rr < R; ++rr)
            dst[(C - 1 - c) * R + (R - 1 - rr)] = src[c * R + rr];
}

inline void rot270Page(const keel::f64 *src, keel::f64 *dst, keel::usize R, keel::usize C)
{
    for (keel::usize c = 0; c < C; ++c)
        for (keel::usize rr = 0; rr < R; ++rr)
            dst[(R - 1 - rr) * C + c] = src[c * R + rr];
}

inline void rot90OncePageBytes(const char *src, char *dst,
                               keel::usize R, keel::usize C, keel::usize es)
{
    for (keel::usize c = 0; c < C; ++c)
        for (keel::usize rr = 0; rr < R; ++rr)
            keel::mem_copy(dst + (rr * C + (C - 1 - c)) * es,
                           src + (c * R + rr) * es, es);
}

inline void rot180PageBytes(const char *src, char *dst,
                            keel::usize R, keel::usize C, keel::usize es)
{
    for (keel::usize c = 0; c < C; ++c)
        for (keel::usize rr = 0; rr < R; ++rr)
            keel::mem_copy(dst + ((C - 1 - c) * R + (R - 1 - rr)) * es,
                           src + (c * R + rr) * es, es);
}

inline void rot270PageBytes(const char *src, char *dst,
                            keel::usize R, keel::usize C, keel::usize es)
{
    for (keel::usize c = 0; c < C; ++c)
        for (keel::usize rr = 0; rr < R; ++rr)
            keel::mem_copy(dst + ((R - 1 - rr) * C + c) * es,
                           src + (c * R + rr) * es, es);
}

Value rot90CellStr(const Value &x, keel::i32 kMod, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("rot90: cell/string arrays support up to 2-D",
                    0, 0, "rot90", "", "numkit:rot90:cellRank");
    const keel::usize R = d.rows(), C = d.cols();
    const ValueType t = x.type();
    if (kMod == 0 || kMod == 2) {
        Value r = detail::makeCellOrString(t, R, C, mr);
        if (x.numel() == 0) return r;
        for (keel::usize c = 0; c < C; ++c)
            for (keel::usize rr = 0; rr < R; ++rr) {
                const keel::usize outIdx = c * R + rr;
                const keel::usize srcIdx = (kMod == 0)
                    ? (c * R + rr)
                    : ((C - 1 - c) * R + (R - 1 - rr));
                detail::copyCellElem(r, outIdx, x, srcIdx);
            }
        return r;
    }
    Value r = detail::makeCellOrString(t, C, R, mr);
    if (x.numel() == 0) return r;
    for (keel::usize c = 0; c < C; ++c)
        for (keel::usize rr = 0; rr < R; ++rr) {
            const keel::usize srcIdx = c * R + rr;
            const keel::usize outIdx = (kMod == 1)
                ? ((C - 1 - c) + rr * C)
                : (c + (R - 1 - rr) * C);
            detail::copyCellElem(r, outIdx, x, srcIdx);
        }
    return r;
}

} // namespace

// ────────────────────────────────────────────────────────────────────
// repmat
// ────────────────────────────────────────────────────────────────────
//
// Tile the input matrix m × n times (and optionally p times along
// pages for the 3D form). Output dims: (R*m) × (C*n) × (P*p).
Value repmat(const Value &x, keel::usize m, keel::usize n, keel::usize p, keel::Allocator *mr)
{
    // STRING / CELL / non-DOUBLE types delegate to the ND path which
    // handles them. The fast 2-D DOUBLE memcpy loop below assumes
    // contiguous double storage. See BUGS.md #6.
    const ValueType t = x.type();
    if (t != ValueType::DOUBLE) {
        const keel::usize tiles[3] = { m, n, p };
        const keel::usize nd = (p > 1 || x.dims().is3D()) ? 3 : 2;
        return repmatND(x, keel::ArrayRef<keel::usize>(tiles, nd), mr);
    }
    const auto &dd = x.dims();
    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    const keel::usize outR = R * m, outC = C * n, outP = P * p;
    const bool out3D = (outP > 1) || dd.is3D();

    auto r = out3D ? Value::matrix3d(outR, outC, outP, ValueType::DOUBLE, mr)
                   : Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    if (R == 0 || C == 0 || P == 0 || m == 0 || n == 0 || p == 0)
        return r;

    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = r.doubleDataMut();

    // Phase P6: build the first output page once, then replicate via
    // page memcpy for the remaining p-1 page tiles. The within-page
    // copy is the same m*n*C tile-of-memcpy structure as before — the
    // total bytes written floor at outR*outC*outP, no algorithmic
    // shortcut on the per-page cost. The win here is ONLY for p > 1
    // (page replication) where one big memcpy per page beats redoing
    // the per-column tile loop.
    for (keel::usize srcPage = 0; srcPage < P; ++srcPage) {
        keel::f64 *firstPage = dst + (0 * P + srcPage) * outR * outC;
        for (keel::usize cTile = 0; cTile < n; ++cTile) {
            for (keel::usize c = 0; c < C; ++c) {
                const keel::f64 *colSrc = src + srcPage * R * C + c * R;
                for (keel::usize rTile = 0; rTile < m; ++rTile) {
                    keel::f64 *colDst = firstPage + (cTile * C + c) * outR
                                                 + rTile * R;
                    keel::copy_n(colSrc, R, colDst);
                }
            }
        }
        for (keel::usize pTile = 1; pTile < p; ++pTile) {
            keel::f64 *targetPage = dst + (pTile * P + srcPage) * outR * outC;
            keel::copy_n(firstPage, outR * outC, targetPage);
        }
    }
    return r;
}

// ND repmat — tile vector of arbitrary length. Outer-coord walk maps
// each output column-of-axis-0 back to its source column via per-axis
// modulo, then memcpys axis-0-bytes tilesPadded[0] times to fill the
// output column. Type-preserving via byte-copy (elementSize-based).
Value repmatND(const Value &x, keel::ArrayRef<keel::usize> tiles, keel::Allocator *mr)
{
    const ValueType t = x.type();
    if (t == ValueType::FUNC_HANDLE)
        throw Error(keel::format("repmat: ND repmat does not support type '{}'", mtypeName(t)),
                     0, 0, "repmat", "", "numkit:repmat:typeND");

    const auto &inDims = x.dims();
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    const keel::i32 ntiles = keel::as<keel::i32>(tiles.size());
    keel::i32 outNdim = keel::max(inDims.ndim(), ntiles);
    if (outNdim > kMaxNd)
        throw Error("repmat: rank exceeds 32",
                     0, 0, "repmat", "", "numkit:repmat:tooManyDims");
    if (outNdim < 1) outNdim = 1;

    // OBJECT arrays store per-element state — build the tile→source index
    // map (per-axis modulo, same as the CELL path) and gather.
    if (x.isObject()) {
        keel::usize inDP[kMaxNd], tilesP[kMaxNd], outD[kMaxNd];
        for (keel::i32 i = 0; i < outNdim; ++i) {
            inDP[i] = (i < inDims.ndim()) ? inDims.dim(i) : 1;
            tilesP[i] = (i < ntiles) ? tiles[i] : 1;
            outD[i] = inDP[i] * tilesP[i];
        }
        Dims outDims(outD, outNdim);
        const keel::usize total = outDims.numel();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> srcMap(total, keel::as<keel::usize>(0), scratch.allocator());
        if (x.numel() > 0 && total > 0) {
            keel::usize outStrides[kMaxNd], srcStrides[kMaxNd];
            computeStridesColMajor(outDims, outStrides);
            computeStridesColMajor(inDims, srcStrides);
            for (keel::i32 i = inDims.ndim(); i < outNdim; ++i) srcStrides[i] = 0;
            for (keel::usize outIdx = 0; outIdx < total; ++outIdx) {
                keel::usize rem = outIdx, srcIdx = 0;
                for (keel::i32 d = outNdim - 1; d >= 0; --d) {
                    const keel::usize coord = rem / outStrides[d];
                    rem -= coord * outStrides[d];
                    if (d < inDims.ndim())
                        srcIdx += (coord % inDP[d]) * srcStrides[d];
                }
                srcMap[outIdx] = srcIdx;
            }
        }
        return x.objectGather(srcMap.data(), outDims, mr);
    }

    // STRING / CELL / STRUCT store contents as non-POD containers, not a
    // contiguous byte buffer — the memcpy paths below would dereference
    // a null rawData(). Walk by element and copy Values directly.
    // See BUGS.md #6 and #7-related cell-array handling.
    if (t == ValueType::STRING || t == ValueType::CELL || t == ValueType::STRUCT) {
        keel::usize inDP[kMaxNd];
        keel::usize tilesP[kMaxNd];
        keel::usize outD[kMaxNd];
        for (keel::i32 i = 0; i < outNdim; ++i) {
            inDP[i]   = (i < inDims.ndim()) ? inDims.dim(i) : 1;
            tilesP[i] = (i < ntiles)        ? tiles[i]      : 1;
            outD[i]   = inDP[i] * tilesP[i];
        }
        keel::i32 effNdim = outNdim;
        while (effNdim > 2 && outD[effNdim - 1] == 1) --effNdim;
        // Build output of the same value-type (STRING, CELL, or STRUCT) with
        // the new shape.
        Value r;
        if (t == ValueType::STRING) {
            if (effNdim <= 2)
                r = Value::stringArray(outD[0], effNdim >= 2 ? outD[1] : 1, mr);
            else if (effNdim == 3)
                r = Value::stringArray3D(outD[0], outD[1], outD[2], mr);
            else
                throw Error("repmat: ND > 3 not supported for string",
                             0, 0, "repmat", "", "numkit:repmat:tooManyDimsStr");
        } else if (t == ValueType::CELL) {
            if (effNdim <= 2)
                r = Value::cell(outD[0], effNdim >= 2 ? outD[1] : 1, mr);
            else
                throw Error("repmat: ND > 2 not supported for cell",
                             0, 0, "repmat", "", "numkit:repmat:tooManyDimsCell");
        } else { // STRUCT
            if (effNdim <= 2) {
                r = Value::structArray(outD[0], effNdim >= 2 ? outD[1] : 1, mr);
            } else {
                r = Value::structArray(0, 0, mr);
                keel::usize maxCoords[kMaxNd];
                bool anyZero = false;
                for (keel::i32 i = 0; i < effNdim; ++i) {
                    if (outD[i] == 0) { anyZero = true; break; }
                    maxCoords[i] = outD[i] - 1;
                }
                if (!anyZero)
                    r.growStructArrayND(maxCoords, effNdim, mr);
            }
        }
        if (x.numel() == 0 || r.numel() == 0) return r;

        keel::usize outStrides[kMaxNd];
        computeStridesColMajor(r.dims(), outStrides);
        keel::usize srcStrides[kMaxNd];
        computeStridesColMajor(inDims, srcStrides);
        for (keel::i32 i = inDims.ndim(); i < outNdim; ++i) srcStrides[i] = 0;

        const keel::Array<keel::String> structFieldsOrder =
            (t == ValueType::STRUCT) ? x.fieldNamesInOrder() : keel::Array<keel::String>(mr);

        const keel::usize total = r.numel();
        for (keel::usize outIdx = 0; outIdx < total; ++outIdx) {
            // Recover output coord, map back to source coord by per-axis modulo.
            keel::usize rem = outIdx;
            keel::usize srcIdx = 0;
            for (keel::i32 d = outNdim - 1; d >= 0; --d) {
                const keel::usize coord = rem / outStrides[d];
                rem -= coord * outStrides[d];
                if (d < inDims.ndim())
                    srcIdx += (coord % inDP[d]) * srcStrides[d];
            }
            if (t == ValueType::STRING) {
                r.stringElemSet(outIdx, x.stringElem(srcIdx));
            } else if (t == ValueType::CELL) {
                r.cellAt(outIdx) = x.cellAt(srcIdx);
            } else {
                const auto &srcFields = x.isStructArray() ? x.structArrayElem(srcIdx) : x.structFields();
                for (const auto &fname : structFieldsOrder) {
                    const Value *val = srcFields.get(fname);
                    if (val)
                        r.setField(outIdx, fname, *val);
                }
            }
        }
        return r;
    }

    keel::usize inDimPadded[kMaxNd];
    keel::usize tilesPadded[kMaxNd];
    keel::usize outDim[kMaxNd];
    for (keel::i32 i = 0; i < outNdim; ++i) {
        inDimPadded[i] = (i < inDims.ndim()) ? inDims.dim(i) : 1;
        tilesPadded[i] = (i < ntiles) ? tiles[i] : 1;
        outDim[i] = inDimPadded[i] * tilesPadded[i];
    }

    auto r = Value::matrixND(outDim, outNdim, t, mr);
    if (r.numel() == 0 || x.numel() == 0) return r;

    const keel::usize es = elementSize(t);
    const char *src = static_cast<const char *>(x.rawData());
    char *dst = static_cast<char *>(r.rawDataMut());

    // 1D special case: input is a row/col, output is `tilesPadded[0]` copies.
    if (outNdim == 1) {
        for (keel::usize k = 0; k < tilesPadded[0]; ++k)
            keel::mem_copy(dst + k * inDimPadded[0] * es, src,
                        inDimPadded[0] * es);
        return r;
    }

    keel::usize outStrides[kMaxNd];
    computeStridesColMajor(r.dims(), outStrides);
    keel::usize srcStrides[kMaxNd];
    computeStridesColMajor(inDims, srcStrides);
    for (keel::i32 i = inDims.ndim(); i < outNdim; ++i) srcStrides[i] = 0;

    keel::usize outerDimsArr[kMaxNd];
    for (keel::i32 i = 1; i < outNdim; ++i) outerDimsArr[i - 1] = outDim[i];
    Dims outerIter(outerDimsArr, outNdim - 1);

    keel::usize outerCoords[kMaxNd] = {0};
    do {
        keel::usize srcOff = 0;
        keel::usize dstOff = 0;
        for (keel::i32 i = 1; i < outNdim; ++i) {
            const keel::usize oc = outerCoords[i - 1];
            const keel::usize inDimI = inDimPadded[i];
            srcOff += (oc % inDimI) * srcStrides[i];
            dstOff += oc * outStrides[i];
        }
        for (keel::usize k = 0; k < tilesPadded[0]; ++k)
            keel::mem_copy(dst + (dstOff + k * inDimPadded[0]) * es,
                        src + srcOff * es,
                        inDimPadded[0] * es);
    } while (incrementCoords(outerCoords, outerIter));

    return r;
}

// ────────────────────────────────────────────────────────────────────
// fliplr / flipud
// ────────────────────────────────────────────────────────────────────


namespace {
#if defined(__EMSCRIPTEN__)
constexpr keel::usize kFlipParallelBytes = 4 * 1024 * 1024;
#else
constexpr keel::usize kFlipParallelBytes = 256 * 1024;
#endif

template <typename T>
inline void reverseColTyped(const T *src, T *dst, keel::usize R)
{
    for (keel::usize rr = 0; rr < R; ++rr)
        dst[rr] = src[R - 1 - rr];
}
} // namespace

Value fliplr(const Value &x, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    if (detail::isCellOrString(x.type())) return detail::flipCellStr(x, 1, "fliplr", mr);
    if (x.isObject()) return detail::flipNDAlongAxis(x, 1, "fliplr", mr); // flip dim 2
    if (dd.ndim() >= 4) return detail::flipNDAlongAxis(x, 1, "fliplr", mr);

    // POD types (DOUBLE/CHAR/LOGICAL/COMPLEX/single/int) copy raw bytes — flip
    // is a pure rearrangement, so it is type-preserving (cell/string handled
    // above via flipCellStr).
    const ValueType t = x.type();
    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    auto r = dd.is3D() ? Value::matrix3dUninit(R, C, P, t, mr)
                       : Value::matrixUninit(R, C, t, mr);
    if (x.numel() == 0) return r;

    const keel::usize es = elementSize(t);
    const char *src = static_cast<const char *>(x.rawData());
    char *dst = static_cast<char *>(r.rawDataMut());
    const keel::usize totalCols = P * C;
    const keel::usize colBytes  = R * es;
    const keel::usize totalBytes = totalCols * colBytes;
    const keel::usize thresh = (totalBytes >= kFlipParallelBytes && totalCols >= 2) ? 2u : (totalCols + 1u);

    numkit::detail::parallel_for(totalCols, thresh,
        [=](keel::usize k0, keel::usize k1) {
            for (keel::usize k = k0; k < k1; ++k) {
                const keel::usize pp = k / C;
                const keel::usize c  = k - pp * C;
                const char *colSrc = src + (pp * R * C + (C - 1 - c) * R) * es;
                char *colDst       = dst + (pp * R * C + c * R) * es;
                keel::mem_copy(colDst, colSrc, colBytes);
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
    return r;
}

Value flipud(const Value &x, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    if (detail::isCellOrString(x.type())) return detail::flipCellStr(x, 0, "flipud", mr);
    if (x.isObject()) return detail::flipNDAlongAxis(x, 0, "flipud", mr); // flip dim 1
    if (dd.ndim() >= 4) return detail::flipNDAlongAxis(x, 0, "flipud", mr);

    // POD types copy raw bytes — type-preserving (cell/string handled above).
    const ValueType t = x.type();
    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    auto r = dd.is3D() ? Value::matrix3dUninit(R, C, P, t, mr)
                       : Value::matrixUninit(R, C, t, mr);
    if (x.numel() == 0) return r;

    const keel::usize es = elementSize(t);
    const char *src = static_cast<const char *>(x.rawData());
    char *dst = static_cast<char *>(r.rawDataMut());
    if (R == 1) {
        keel::mem_copy(dst, src, R * C * P * es);
        return r;
    }

    const keel::usize totalCols  = P * C;
    const keel::usize colBytes   = R * es;
    const keel::usize totalBytes = totalCols * colBytes;
    const keel::usize thresh = (totalBytes >= kFlipParallelBytes && totalCols >= 2) ? 2u : (totalCols + 1u);

    numkit::detail::parallel_for(totalCols, thresh,
        [=](keel::usize k0, keel::usize k1) {
            for (keel::usize k = k0; k < k1; ++k) {
                const char *colSrc = src + k * colBytes;
                char *colDst       = dst + k * colBytes;
                switch (es) {
                case 8:
                    reverseColTyped(reinterpret_cast<const keel::u64 *>(colSrc),
                                    reinterpret_cast<keel::u64 *>(colDst), R);
                    break;
                case 4:
                    reverseColTyped(reinterpret_cast<const keel::u32 *>(colSrc),
                                    reinterpret_cast<keel::u32 *>(colDst), R);
                    break;
                case 2:
                    reverseColTyped(reinterpret_cast<const keel::u16 *>(colSrc),
                                    reinterpret_cast<keel::u16 *>(colDst), R);
                    break;
                case 1:
                    reverseColTyped(reinterpret_cast<const keel::u8 *>(colSrc),
                                    reinterpret_cast<keel::u8 *>(colDst), R);
                    break;
                case 16:
                    reverseColTyped(reinterpret_cast<const keel::c64 *>(colSrc),
                                    reinterpret_cast<keel::c64 *>(colDst), R);
                    break;
                default:
                    for (keel::usize rr = 0; rr < R; ++rr)
                        keel::mem_copy(colDst + rr * es, colSrc + (R - 1 - rr) * es, es);
                    break;
                }
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
    return r;
}

// ────────────────────────────────────────────────────────────────────
// rot90
// ────────────────────────────────────────────────────────────────────
//
// rot90(A) rotates 90° counter-clockwise. For 2D matrix R×C, output
// is C×R with element (rNew, cNew) = A(cNew, C-1-rNew). The k-arg
// generalisation: k mod 4 selects 0/90/180/270° rotation. Negative k
// is clockwise.

Value rot90(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    keel::i32 kMod = k % 4;
    if (kMod < 0) kMod += 4;

    if (detail::isCellOrString(x.type())) return rot90CellStr(x, kMod, mr);

    const auto &dd = x.dims();
    const keel::i32 nd = dd.ndim();
    const keel::usize R = dd.rows(), C = dd.cols();

    // OBJECT (2-D): rotate via the same index map as rot90CellStr (each
    // assignment is result[outIdx] = src[srcIdx]) → objectGather.
    if (x.isObject() && nd < 4) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> map(R * C, scratch.allocator());
        Dims outD = (kMod == 1 || kMod == 3) ? Dims(C, R) : Dims(R, C);
        for (keel::usize c = 0; c < C; ++c)
            for (keel::usize rr = 0; rr < R; ++rr) {
                if (kMod == 0)
                    map[c * R + rr] = c * R + rr;
                else if (kMod == 2)
                    map[c * R + rr] = (C - 1 - c) * R + (R - 1 - rr);
                else if (kMod == 1)
                    map[(C - 1 - c) + rr * C] = c * R + rr;
                else
                    map[c + (R - 1 - rr) * C] = c * R + rr;
            }
        return x.objectGather(map.data(), outD, mr);
    }

    // ND fallback (rank ≥ 4): rotate every (R×C) slice indexed by axes
    // 2..N-1. Output rank matches input; axes 0 and 1 swap for kMod 1/3.
    // Type-agnostic via byte-copy.
    if (nd >= 4) {
        const ValueType t = x.type();
        if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
            || t == ValueType::FUNC_HANDLE)
            throw Error(keel::format("rot90: ND fallback does not support type '{}'", mtypeName(t)),
                         0, 0, "rot90", "", "numkit:rot90:typeND");
        constexpr keel::i32 kMaxNd = Dims::kMaxRank;
        if (nd > kMaxNd)
            throw Error("rot90: rank exceeds 32",
                         0, 0, "rot90", "", "numkit:rot90:tooManyDims");
        keel::usize outDims[kMaxNd];
        outDims[0] = (kMod == 1 || kMod == 3) ? C : R;
        outDims[1] = (kMod == 1 || kMod == 3) ? R : C;
        for (keel::i32 i = 2; i < nd; ++i) outDims[i] = dd.dim(i);
        auto r = Value::matrixND(outDims, nd, t, mr);
        if (x.numel() == 0) return r;
        const keel::usize es = elementSize(t);
        const char *src = static_cast<const char *>(x.rawData());
        char *dst = static_cast<char *>(r.rawDataMut());
        const keel::usize pageElems = R * C;
        if (kMod == 0) {
            keel::mem_copy(dst, src, x.numel() * es);
        } else {
            auto pageFn = (kMod == 1) ? rot90OncePageBytes
                        : (kMod == 2) ? rot180PageBytes
                                      : rot270PageBytes;
            forEachOuterPage(dd, [&](keel::usize pp, const keel::usize *) {
                pageFn(src + pp * pageElems * es,
                       dst + pp * pageElems * es, R, C, es);
            });
        }
        return r;
    }

    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    const bool is3D = dd.is3D();

    // Non-DOUBLE 2-D/3-D POD types (char/logical/complex/single/int): rot90 is
    // a pure rearrangement, so reuse the byte-copy kernels (cell/string were
    // handled above by rot90CellStr). Output preserves x's type.
    if (x.type() != ValueType::DOUBLE) {
        const ValueType t = x.type();
        const keel::usize es = elementSize(t);
        const char *src = static_cast<const char *>(x.rawData());
        if (kMod == 0) {
            auto r = is3D ? Value::matrix3d(R, C, P, t, mr) : Value::matrix(R, C, t, mr);
            if (x.numel() > 0) keel::mem_copy(r.rawDataMut(), src, x.numel() * es);
            return r;
        }
        if (kMod == 2) {
            auto r = is3D ? Value::matrix3d(R, C, P, t, mr) : Value::matrix(R, C, t, mr);
            if (x.numel() == 0) return r;
            char *dst = static_cast<char *>(r.rawDataMut());
            for (keel::usize pp = 0; pp < P; ++pp)
                rot180PageBytes(src + pp * R * C * es, dst + pp * R * C * es, R, C, es);
            return r;
        }
        // kMod 1 (90° CCW) / 3 (270°): output shape (C, R, P).
        auto r = is3D ? Value::matrix3d(C, R, P, t, mr) : Value::matrix(C, R, t, mr);
        if (x.numel() == 0) return r;
        char *dst = static_cast<char *>(r.rawDataMut());
        const auto kern = (kMod == 1) ? rot90OncePageBytes : rot270PageBytes;
        for (keel::usize pp = 0; pp < P; ++pp)
            kern(src + pp * R * C * es, dst + pp * C * R * es, R, C, es);
        return r;
    }

    // k mod 4 == 0 → identity (just copy). Same shape as input.
    if (kMod == 0) {
        auto r = is3D ? Value::matrix3d(R, C, P, ValueType::DOUBLE, mr)
                      : Value::matrix(R, C, ValueType::DOUBLE, mr);
        if (x.numel() > 0)
            keel::copy_n(x.doubleData(), x.numel(), r.doubleDataMut());
        return r;
    }

    // k mod 4 == 2 → same shape (R, C) but elements reflected.
    if (kMod == 2) {
        auto r = is3D ? Value::matrix3d(R, C, P, ValueType::DOUBLE, mr)
                      : Value::matrix(R, C, ValueType::DOUBLE, mr);
        if (x.numel() == 0) return r;
        const keel::f64 *src = x.doubleData();
        keel::f64 *dst = r.doubleDataMut();
        for (keel::usize pp = 0; pp < P; ++pp)
            rot180Page(src + pp * R * C, dst + pp * R * C, R, C);
        return r;
    }

    // k mod 4 == 1 (90° CCW) or == 3 (90° CW = 270°): output shape is
    // (C, R, P) — the per-page rows and cols swap.
    auto r = is3D ? Value::matrix3d(C, R, P, ValueType::DOUBLE, mr)
                  : Value::matrix(C, R, ValueType::DOUBLE, mr);
    if (x.numel() == 0) return r;
    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = r.doubleDataMut();
    if (kMod == 1) {
        for (keel::usize pp = 0; pp < P; ++pp)
            rot90OncePage(src + pp * R * C, dst + pp * C * R, R, C);
    } else { // kMod == 3
        for (keel::usize pp = 0; pp < P; ++pp)
            rot270Page(src + pp * R * C, dst + pp * C * R, R, C);
    }
    return r;
}

// ────────────────────────────────────────────────────────────────────
// circshift
// ────────────────────────────────────────────────────────────────────
//
// reference engine:
//   circshift(V, k)        — vector: rotate by k (positive = right/down).
//   circshift(M, k)        — matrix: shift along first non-singleton dim.

} // namespace numkit::builtin
