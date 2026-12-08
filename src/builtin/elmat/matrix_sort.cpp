// toolboxes/builtin/src/lang/arrays/matrix.cpp

#include <keel/core.h>
#include <keel/tuple.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/math.h>
#include <keel/radix_sort.h>
#include <keel/string.h>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/builtin/elmat.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <numkit/ops/helpers.hpp>
#include <numkit/ops/reductions.hpp>
#include <numkit/ops/rows_helpers.hpp>
#include <numkit/ops/binary_ops.hpp>
#include <numkit/ops/blas1.hpp>
#include <numkit/ops/blas2.hpp>
#include <numkit/ops/blas3.hpp>
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/la_solve.hpp>
#include <numkit/builtin/detail/ops/transpose_kernels.hpp>
#include <numkit/builtin/ops.hpp>  // transposeNC()

namespace numkit::builtin {

namespace {

inline bool cxRowLess(keel::c64 a, keel::c64 b) noexcept
{
    const bool an = keel::is_nan(a.real()) || keel::is_nan(a.imag());
    const bool bn = keel::is_nan(b.real()) || keel::is_nan(b.imag());
    if (an || bn) {
        if (an && bn) return false;
        return bn;
    }
    return ops::complexMagAngleLess(a, b);
}

keel::Tuple<Value, Value>
sortRowsComplex(const Value &x, const keel::i32 *cols, keel::usize nCols,
                keel::Allocator *mr)
{
    if (x.dims().is3D() || x.dims().ndim() > 2)
        throw Error("sortrows: input must be 2D",
                    0, 0, "sortrows", "", "numkit:sortrows:bad2D");
    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    if (R == 0)
        return keel::make_tuple(x, Value::matrix(0, 1, ValueType::DOUBLE, mr));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> sortKeys(scratch.allocator());
    if (nCols == 0) {
        sortKeys.reserve(C);
        for (keel::usize c = 1; c <= C; ++c) sortKeys.push_back(keel::as<keel::i32>(c));
    } else {
        sortKeys.assign(keel::ArrayRef<keel::i32>(cols, nCols));
        for (keel::i32 rawCol : sortKeys) {
            const keel::i32 absC = (rawCol < 0) ? -rawCol : rawCol;
            if (rawCol == 0 || keel::as<keel::usize>(absC) > C)
                throw Error("sortrows: column index out of range",
                            0, 0, "sortrows", "", "numkit:sortrows:badCol");
        }
    }

    const keel::c64 *src = x.complexData();
    auto perm = keel::Array<keel::usize>(R, scratch.allocator());
    for (keel::usize i = 0; i < R; ++i) perm[i] = i;
    keel::stable_sort(perm.begin(), perm.end(),
        [&](keel::usize a, keel::usize b) {
            for (keel::i32 key : sortKeys) {
                const bool desc = key < 0;
                const keel::usize c = keel::as<keel::usize>((desc ? -key : key) - 1);
                const keel::c64 va = src[c * R + a], vb = src[c * R + b];
                if (cxRowLess(va, vb)) return !desc;
                if (cxRowLess(vb, va)) return desc;
            }
            return false;
        });

    auto out = Value::matrix(R, C, ValueType::COMPLEX, mr);
    keel::c64 *dst = out.complexDataMut();
    for (keel::usize i = 0; i < R; ++i)
        for (keel::usize c = 0; c < C; ++c)
            dst[c * R + i] = src[c * R + perm[i]];
    auto idx = Value::matrix(R, 1, ValueType::DOUBLE, mr);
    keel::f64 *idxP = idx.doubleDataMut();
    for (keel::usize i = 0; i < R; ++i)
        idxP[i] = keel::as<keel::f64>(perm[i] + 1);
    return keel::make_tuple(keel::move(out), keel::move(idx));
}

keel::Tuple<Value, Value>
sortRowsImpl(const Value &x, const keel::i32 *cols, keel::usize nCols, keel::Allocator *mr)
{
    if (x.type() == ValueType::COMPLEX)
        return sortRowsComplex(x, cols, nCols, mr);
    if (x.dims().is3D() || x.dims().ndim() > 2)
        throw Error("sortrows: input must be 2D",
                    0, 0, "sortrows", "", "numkit:sortrows:bad2D");
    Value m = ops::toDoubleArray(x, mr);
    const keel::usize R = m.dims().rows();
    const keel::usize C = m.dims().cols();

    if (R == 0) {
        auto idx = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        return keel::make_tuple(keel::move(m), keel::move(idx));
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);

    keel::Array<keel::i32> sortKeys(scratch.allocator());
    if (nCols == 0) {
        sortKeys.reserve(C);
        for (keel::usize c = 1; c <= C; ++c)
            sortKeys.push_back(keel::as<keel::i32>(c));
    } else {
        sortKeys.assign(keel::ArrayRef<keel::i32>(cols, nCols));
        for (keel::i32 rawCol : sortKeys) {
            const keel::i32 absC = (rawCol < 0) ? -rawCol : rawCol;
            if (rawCol == 0 || keel::as<keel::usize>(absC) > C)
                throw Error("sortrows: column index out of range",
                            0, 0, "sortrows", "", "numkit:sortrows:badCol");
        }
    }

    auto perm = keel::Array<keel::usize>(R, scratch.allocator());
    for (keel::usize i = 0; i < R; ++i) perm[i] = i;

    const keel::f64 *src = m.doubleData();
    keel::stable_sort(perm.begin(), perm.end(),
        [&](keel::usize a, keel::usize b) {
            return numkit::ops::rowLexCmpByCols(src, C, R, a, b,
                                                sortKeys.data(), sortKeys.size()) < 0;
        });

    auto sorted = numkit::ops::collectRowsByIndex(m, perm.data(), perm.size(), mr);
    auto idx = Value::matrix(R, 1, ValueType::DOUBLE, mr);
    keel::f64 *idxP = idx.doubleDataMut();
    for (keel::usize i = 0; i < R; ++i)
        idxP[i] = keel::as<keel::f64>(perm[i] + 1);
    return keel::make_tuple(keel::move(sorted), keel::move(idx));
}

} // namespace

Value peaks(keel::usize n, keel::Allocator *mr)
{
    if (n == 0) return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    auto Z = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::f64 *zd = Z.doubleDataMut();

    // x, y = linspace(-3, 3, n) on a meshgrid: X varies along columns,
    // Y along rows (so row i → y, col j → x — matches reference engine peaks).
    const keel::f64 step = (n > 1) ? 6.0 / keel::as<keel::f64>(n - 1) : 0.0;
    for (keel::usize j = 0; j < n; ++j) {  // column index → x axis
        const keel::f64 x = (n > 1) ? -3.0 + step * keel::as<keel::f64>(j) : 0.0;
        for (keel::usize i = 0; i < n; ++i) {  // row index → y axis
            const keel::f64 y = (n > 1) ? -3.0 + step * keel::as<keel::f64>(i) : 0.0;
            // reference engine peaks formula (Press et al., adapted from reference engine source).
            const keel::f64 xm1   = 1.0 - x;
            const keel::f64 yp1   = y + 1.0;
            const keel::f64 term1 = 3.0 * xm1 * xm1
                                  * keel::exp(-(x * x) - yp1 * yp1);
            const keel::f64 term2 = -10.0 * (x / 5.0 - x * x * x - y * y * y * y * y)
                                  * keel::exp(-(x * x) - (y * y));
            const keel::f64 xp1   = x + 1.0;
            const keel::f64 term3 = -keel::exp(-(xp1 * xp1) - (y * y)) / 3.0;
            zd[j * n + i] = term1 + term2 + term3;
        }
    }
    return Z;
}

Value diag(const Value &x, keel::Allocator *mr)
{
    return diag(x, 0, mr);
}

Value diag(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    const ValueType t = x.type();
    // reference engine: "Inputs must be numeric, char, or logical." Cells / strings
    // / structs / function handles are unsupported.
    if (t == ValueType::CELL || t == ValueType::STRING ||
        t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE)
        throw Error("diag: inputs must be numeric, char, or logical",
                     0, 0, "diag", "", "numkit:diag:badType");

    const keel::usize es = elementSize(t);
    const keel::usize ak = keel::as<keel::usize>(k < 0 ? -k : k);

    if (x.dims().isVector()) {
        // Build a square matrix with x on the k-th diagonal. The output
        // matrix is zero-filled (= 0 / char(0) / false / 0+0i), so only
        // the diagonal entries need to be written.
        const keel::usize n = x.numel();
        const keel::usize m = n + ak;
        auto r = Value::matrix(m, m, t, mr);
        const char *src = static_cast<const char *>(x.rawData());
        char *dst = static_cast<char *>(r.rawDataMut());
        for (keel::usize i = 0; i < n; ++i) {
            const keel::usize row = (k >= 0) ? i : i + ak;
            const keel::usize col = (k >= 0) ? i + ak : i;
            keel::mem_copy(dst + (col * m + row) * es, src + i * es, es);  // col-major
        }
        return r;
    }

    // Matrix input: extract the k-th diagonal as a column vector.
    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::usize row0 = (k >= 0) ? 0 : ak;
    const keel::usize col0 = (k >= 0) ? ak : 0;
    keel::usize len = 0;
    if (row0 < R && col0 < C)
        len = keel::min(R - row0, C - col0);
    auto r = Value::matrix(len, 1, t, mr);
    const char *src = static_cast<const char *>(x.rawData());
    char *dst = static_cast<char *>(r.rawDataMut());
    for (keel::usize i = 0; i < len; ++i) {
        const keel::usize row = row0 + i, col = col0 + i;
        keel::mem_copy(dst + i * es, src + (col * R + row) * es, es);  // x col-major
    }
    return r;
}

// ── Sort / find ──────────────────────────────────────────────────────
// Complex sort (reference engine rule): order by magnitude |z| ascending; ties broken
// by phase angle arg(z) in (-pi, pi] ascending. A NaN component (|z| = NaN)
// sorts LAST for ascending, FIRST for descending. 'descend' fully reverses
// both keys. Unlike min/max there is NO all-real fast path — a COMPLEX-typed
// all-real input still sorts by |z|+angle (so sort([2 -2]+0i) = [2 -2]).
keel::Tuple<Value, Value> sortComplex(const Value &x, keel::i32 dim, bool descend,
                                     NanPlace nanPlace,
                                     keel::Allocator *mr)
{
    // NaN side: Auto = first for descending / last for ascending; First/Last
    // force the side regardless of direction (reference engine 'MissingPlacement').
    const bool nanFirst = (nanPlace == NanPlace::Auto) ? descend
                                                       : (nanPlace == NanPlace::First);
    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1;
    const keel::i32 sortDim = (dim >= 1) ? keel::min(dim - 1, 2)
                                   : ((R > 1) ? 0 : (C > 1) ? 1 : 2);
    const keel::usize N = (sortDim == 0) ? R : (sortDim == 1) ? C : P;

    auto r = x.dims().is3D() ? Value::matrix3d(R, C, P, ValueType::COMPLEX, mr)
                             : Value::matrix(R, C, ValueType::COMPLEX, mr);
    auto idx = x.dims().is3D() ? Value::matrix3d(R, C, P, ValueType::DOUBLE, mr)
                               : Value::matrix(R, C, ValueType::DOUBLE, mr);

    const keel::usize slice0 = (sortDim == 0) ? 1 : R;
    const keel::usize slice1 = (sortDim == 1) ? 1 : C;
    const keel::usize slice2 = (sortDim == 2) ? 1 : P;
    const keel::c64 *src = x.complexData();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::Pair<keel::c64, keel::usize>> buf(N, scratch.allocator());

    for (keel::usize pp = 0; pp < slice2; ++pp)
        for (keel::usize c = 0; c < slice1; ++c)
            for (keel::usize rr = 0; rr < slice0; ++rr) {
                for (keel::usize k = 0; k < N; ++k) {
                    const keel::usize rIdx = (sortDim == 0) ? k : rr;
                    const keel::usize cIdx = (sortDim == 1) ? k : c;
                    const keel::usize pIdx = (sortDim == 2) ? k : pp;
                    buf[k] = {src[pIdx * R * C + cIdx * R + rIdx], k};
                }
                keel::stable_sort(buf.begin(), buf.end(),
                          [descend, nanFirst](const auto &a, const auto &b) {
                              const bool an = keel::is_nan(a.first.real()) || keel::is_nan(a.first.imag());
                              const bool bn = keel::is_nan(b.first.real()) || keel::is_nan(b.first.imag());
                              if (an || bn) {
                                  if (an && bn) return false;
                                  return nanFirst ? an : bn;
                              }
                              return descend ? ops::complexMagAngleLess(b.first, a.first)
                                             : ops::complexMagAngleLess(a.first, b.first);
                          });
                for (keel::usize k = 0; k < N; ++k) {
                    const keel::usize rIdx = (sortDim == 0) ? k : rr;
                    const keel::usize cIdx = (sortDim == 1) ? k : c;
                    const keel::usize pIdx = (sortDim == 2) ? k : pp;
                    const keel::usize lin = pIdx * R * C + cIdx * R + rIdx;
                    r.complexDataMut()[lin] = buf[k].first;
                    idx.doubleDataMut()[lin] = keel::as<keel::f64>(buf[k].second + 1);
                }
            }
    return keel::make_tuple(keel::move(r), keel::move(idx));
}

namespace {

inline keel::RadixNanOrder toRadixNanOrder(NanPlace nanPlace) noexcept
{
    switch (nanPlace) {
    case NanPlace::First: return keel::RadixNanOrder::First;
    case NanPlace::Last:  return keel::RadixNanOrder::Last;
    case NanPlace::Auto:  return keel::RadixNanOrder::Auto;
    }
    return keel::RadixNanOrder::Auto;
}

template <typename T>
void sortValuesTyped(const T *src, T *dst,
                     keel::usize R, keel::usize C, keel::usize P,
                     keel::i32 sortDim, bool descend, keel::RadixNanOrder nanOrd,
                     keel::Allocator *mr)
{
    const keel::usize total = R * C * P;
    if (total == 0) return;

    if (sortDim == 0) {
        const keel::usize totalCols = P * C;
        const keel::usize totalBytes = total * sizeof(T);
        if (totalCols == 1u) {
            // Parallel page-faulting copy + parallel_team radix_sort!
            numkit::detail::parallel_for(R, 65536u,
                [=](keel::usize s, keel::usize e) {
                    keel::mem_copy(dst + s, src + s, (e - s) * sizeof(T));
                },
                numkit::detail::kElementwiseMaxWorkers);
            keel::radix_sort(dst, R, descend, nanOrd, mr);
            return;
        }
        const keel::usize thresh = (totalBytes >= 256u * 1024u && totalCols >= 2u) ? 2u : (totalCols + 1u);
        numkit::detail::parallel_for(totalCols, thresh,
            [=](keel::usize k0, keel::usize k1) {
                for (keel::usize k = k0; k < k1; ++k) {
                    T *colDst = dst + k * R;
                    keel::mem_copy(colDst, src + k * R, R * sizeof(T));
                    keel::radix_sort(colDst, R, descend, nanOrd);
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return;
    }

    const keel::usize N = (sortDim == 1) ? C : P;
    const keel::usize slice0 = R;
    const keel::usize slice1 = (sortDim == 1) ? 1u : C;
    const keel::usize slice2 = (sortDim == 2) ? 1u : P;
    const keel::usize totalSlices = slice2 * slice1 * slice0;
    const keel::usize totalBytes = total * sizeof(T);
    const keel::usize thresh = (totalBytes >= 256u * 1024u && totalSlices >= 2u) ? 2u : (totalSlices + 1u);

    numkit::detail::parallel_for(totalSlices, thresh,
        [=](keel::usize s0, keel::usize s1) {
            keel::ArenaTemp scratch = keel::get_scratch();
            auto buf = scratch.alloc_slice<T>(N);
            T *tmp = buf.data();
            for (keel::usize s = s0; s < s1; ++s) {
                const keel::usize rr = s % slice0;
                const keel::usize rem = s / slice0;
                const keel::usize c  = rem % slice1;
                const keel::usize pp = rem / slice1;
                const keel::usize base = pp * R * C + c * R + rr;
                const keel::usize stride = (sortDim == 1) ? R : (R * C);
                for (keel::usize k = 0; k < N; ++k)
                    tmp[k] = src[base + k * stride];
                keel::radix_sort(tmp, N, descend, nanOrd);
                for (keel::usize k = 0; k < N; ++k)
                    dst[base + k * stride] = tmp[k];
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

} // namespace

Value sortValues(const Value &x, keel::i32 dim, bool descend,
                 NanPlace nanPlace, keel::Allocator *mr)
{
    if (x.isScalar())
        return x;
    if (x.type() == ValueType::COMPLEX) {
        auto [sortedC, idxUnused] = sortComplex(x, dim, descend, nanPlace, mr);
        (void)idxUnused;
        return sortedC;
    }

    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const keel::i32 sortDim = (dim >= 1) ? keel::min(dim - 1, 2)
                                         : ((R > 1u) ? 0 : (C > 1u) ? 1 : 2);
    const keel::usize N = (sortDim == 0) ? R : (sortDim == 1) ? C : P;

    const ValueType vt = x.type();
    auto r = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, vt, mr)
                             : Value::matrixUninit(R, C, vt, mr);
    if (x.numel() == 0)
        return r;
    if (N <= 1u) {
        keel::mem_copy(r.rawDataMut(), x.rawData(), x.numel() * elementSize(vt));
        return r;
    }

    const keel::RadixNanOrder nanOrd = toRadixNanOrder(nanPlace);
    switch (vt) {
    case ValueType::DOUBLE:
        sortValuesTyped(x.doubleData(), r.doubleDataMut(), R, C, P, sortDim, descend, nanOrd, mr);
        return r;
    case ValueType::SINGLE:
        sortValuesTyped(x.singleData(), r.singleDataMut(), R, C, P, sortDim, descend, nanOrd, mr);
        return r;
    case ValueType::INT8:
        sortValuesTyped(x.int8Data(), r.int8DataMut(), R, C, P, sortDim, descend, nanOrd, mr);
        return r;
    case ValueType::INT16:
        sortValuesTyped(x.int16Data(), r.int16DataMut(), R, C, P, sortDim, descend, nanOrd, mr);
        return r;
    case ValueType::INT32:
        sortValuesTyped(x.int32Data(), r.int32DataMut(), R, C, P, sortDim, descend, nanOrd, mr);
        return r;
    case ValueType::INT64:
        sortValuesTyped(x.int64Data(), r.int64DataMut(), R, C, P, sortDim, descend, nanOrd, mr);
        return r;
    case ValueType::UINT8:
        sortValuesTyped(x.uint8Data(), r.uint8DataMut(), R, C, P, sortDim, descend, nanOrd, mr);
        return r;
    case ValueType::UINT16:
        sortValuesTyped(x.uint16Data(), r.uint16DataMut(), R, C, P, sortDim, descend, nanOrd, mr);
        return r;
    case ValueType::UINT32:
        sortValuesTyped(x.uint32Data(), r.uint32DataMut(), R, C, P, sortDim, descend, nanOrd, mr);
        return r;
    case ValueType::UINT64:
        sortValuesTyped(x.uint64Data(), r.uint64DataMut(), R, C, P, sortDim, descend, nanOrd, mr);
        return r;
    case ValueType::LOGICAL:
        sortValuesTyped(x.logicalData(), r.logicalDataMut(), R, C, P, sortDim, descend, nanOrd, mr);
        return r;
    case ValueType::CHAR:
        sortValuesTyped(reinterpret_cast<const keel::u8 *>(x.charData()),
                        reinterpret_cast<keel::u8 *>(r.charDataMut()), R, C, P, sortDim, descend, nanOrd, mr);
        return r;
    default: {
        auto [s, idxUnused] = sort(x, dim, descend, nanPlace, mr);
        (void)idxUnused;
        return s;
    }
    }
}

keel::Tuple<Value, Value> sort(const Value &x, keel::i32 dim, bool descend,
                              NanPlace nanPlace, keel::Allocator *mr)
{
    if (x.isScalar())
        return keel::make_tuple(x, Value::scalar(1.0, mr));
    if (x.type() == ValueType::COMPLEX)
        return sortComplex(x, dim, descend, nanPlace, mr);

    const keel::RadixNanOrder nanOrd = toRadixNanOrder(nanPlace);
    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const keel::i32 sortDim = (dim >= 1) ? keel::min(dim - 1, 2)
                                         : ((R > 1u) ? 0 : (C > 1u) ? 1 : 2);
    const keel::usize N = (sortDim == 0) ? R : (sortDim == 1) ? C : P;

    auto r = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, ValueType::DOUBLE, mr)
                             : Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
    auto idx = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, ValueType::DOUBLE, mr)
                               : Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
    if (x.numel() == 0)
        return keel::make_tuple(keel::move(r), keel::move(idx));

    const keel::f64 *src = x.doubleData();
    keel::f64 *dst       = r.doubleDataMut();
    keel::f64 *idxDst    = idx.doubleDataMut();

    if (sortDim == 0 && P * C == 1u && N <= 0xFFFFFFFFULL) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto perm = scratch.alloc_slice<keel::u32>(N, keel::kCacheLineSize);
        keel::u32 *permPtr = perm.data();
        numkit::detail::parallel_for(N, 65536u,
            [=](keel::usize s, keel::usize e) {
                keel::mem_copy(dst + s, src + s, (e - s) * sizeof(keel::f64));
                for (keel::usize k = s; k < e; ++k)
                    permPtr[k] = keel::as<keel::u32>(k);
            },
            numkit::detail::kElementwiseMaxWorkers);
        keel::radix_sort_by_key(dst, permPtr, N, descend, nanOrd, mr);
        numkit::detail::parallel_for(N, 65536u,
            [=](keel::usize s, keel::usize e) {
                for (keel::usize k = s; k < e; ++k)
                    idxDst[k] = keel::as<keel::f64>(permPtr[k] + 1u);
            },
            numkit::detail::kElementwiseMaxWorkers);
        return keel::make_tuple(keel::move(r), keel::move(idx));
    }

    const keel::usize slice0 = (sortDim == 0) ? 1u : R;
    const keel::usize slice1 = (sortDim == 1) ? 1u : C;
    const keel::usize slice2 = (sortDim == 2) ? 1u : P;
    const keel::usize totalSlices = slice2 * slice1 * slice0;
    const keel::usize totalBytes = x.numel() * sizeof(keel::f64);
    const keel::usize thresh = (totalBytes >= 256u * 1024u && totalSlices >= 2u) ? 2u : (totalSlices + 1u);

    if (N <= 0xFFFFFFFFULL) {
        numkit::detail::parallel_for(totalSlices, thresh,
            [=](keel::usize s0, keel::usize s1) {
                keel::ArenaTemp scratch = keel::get_scratch();
                auto kBuf = scratch.alloc_slice<keel::f64>(N);
                auto pBuf = scratch.alloc_slice<keel::u32>(N);
                keel::f64 *ks = kBuf.data();
                keel::u32 *ps = pBuf.data();
                for (keel::usize s = s0; s < s1; ++s) {
                    const keel::usize rr = s % slice0;
                    const keel::usize rem = s / slice0;
                    const keel::usize c  = rem % slice1;
                    const keel::usize pp = rem / slice1;
                    const keel::usize base = pp * R * C + c * R + rr;
                    if (sortDim == 0) {
                        keel::mem_copy(ks, src + base, N * sizeof(keel::f64));
                        for (keel::usize k = 0; k < N; ++k) ps[k] = keel::as<keel::u32>(k);
                        keel::radix_sort_by_key(ks, ps, N, descend, nanOrd);
                        keel::mem_copy(dst + base, ks, N * sizeof(keel::f64));
                        for (keel::usize k = 0; k < N; ++k)
                            idxDst[base + k] = keel::as<keel::f64>(ps[k] + 1u);
                    } else {
                        const keel::usize stride = (sortDim == 1) ? R : (R * C);
                        for (keel::usize k = 0; k < N; ++k) {
                            ks[k] = src[base + k * stride];
                            ps[k] = keel::as<keel::u32>(k);
                        }
                        keel::radix_sort_by_key(ks, ps, N, descend, nanOrd);
                        for (keel::usize k = 0; k < N; ++k) {
                            const keel::usize lin = base + k * stride;
                            dst[lin]    = ks[k];
                            idxDst[lin] = keel::as<keel::f64>(ps[k] + 1u);
                        }
                    }
                }
            },
            numkit::detail::kElementwiseMaxWorkers);
        return keel::make_tuple(keel::move(r), keel::move(idx));
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto kBuf = scratch.alloc_slice<keel::f64>(N);
    auto pBuf = scratch.alloc_slice<keel::usize>(N);
    for (keel::usize pp = 0; pp < slice2; ++pp)
        for (keel::usize c = 0; c < slice1; ++c)
            for (keel::usize rr = 0; rr < slice0; ++rr) {
                for (keel::usize k = 0; k < N; ++k) {
                    const keel::usize rIdx = (sortDim == 0) ? k : rr;
                    const keel::usize cIdx = (sortDim == 1) ? k : c;
                    const keel::usize pIdx = (sortDim == 2) ? k : pp;
                    kBuf[k] = src[pIdx * R * C + cIdx * R + rIdx];
                    pBuf[k] = k;
                }
                keel::radix_sort_by_key(kBuf.data(), pBuf.data(), N, descend, nanOrd, mr);
                for (keel::usize k = 0; k < N; ++k) {
                    const keel::usize rIdx = (sortDim == 0) ? k : rr;
                    const keel::usize cIdx = (sortDim == 1) ? k : c;
                    const keel::usize pIdx = (sortDim == 2) ? k : pp;
                    const keel::usize lin = pIdx * R * C + cIdx * R + rIdx;
                    dst[lin]    = kBuf[k];
                    idxDst[lin] = keel::as<keel::f64>(pBuf[k] + 1u);
                }
            }
    return keel::make_tuple(keel::move(r), keel::move(idx));
}

// ── sortrows ─────────────────────────────────────────────────────────

keel::Tuple<Value, Value> sortrows(const Value &x, keel::Allocator *mr)
{
    return sortRowsImpl(x, nullptr, 0, mr);
}

keel::Tuple<Value, Value> sortrows(const Value &x, keel::ArrayRef<keel::i32> cols, keel::Allocator *mr)
{
    return sortRowsImpl(x, cols.data(), cols.size(), mr);
}

Value find(const Value &x, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto indices = keel::Array<keel::f64>(scratch.allocator());
    if (x.isLogical()) {
        const keel::u8 *ld = x.logicalData();
        for (keel::usize i = 0; i < x.numel(); ++i)
            if (ld[i])
                indices.push_back(keel::as<keel::f64>(i + 1));
    } else {
        const keel::f64 *dd = x.doubleData();
        for (keel::usize i = 0; i < x.numel(); ++i)
            if (dd[i] != 0.0)
                indices.push_back(keel::as<keel::f64>(i + 1));
    }
    const bool rowResult = !x.dims().is3D() && x.dims().rows() == 1;
    auto r = rowResult ? Value::matrix(1, indices.size(), ValueType::DOUBLE, mr)
                       : Value::matrix(indices.size(), 1, ValueType::DOUBLE, mr);
    if (!indices.empty())
        keel::copy_n(indices.data(), indices.size(), r.doubleDataMut());
    return r;
}


} // namespace numkit::builtin
