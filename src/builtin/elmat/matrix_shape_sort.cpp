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
#include <numkit/ops/la_solve.hpp>
#include "datafun/cumsum.hpp"

#include <numkit/builtin/elmat.hpp>     // flip()
#include <numkit/builtin/ops.hpp>  // transposeNC()


#include "matrix_detail.hpp"

namespace numkit::builtin {


// ── Shape transformations ────────────────────────────────────────────
namespace {
// reshape's compute-side contract — the one violation a size_t-taking
// C++ caller can still make: the element count must not change. First
// line of every reshape entry (bugs/closed/lang/
// reshape-size-arg-validation.md). `dimsDesc` names the requested shape
// ("5x5") so the message carries both element counts.
void validateReshapeArgs(const Value &x, keel::ArrayRef<keel::usize> dims)
{
    keel::usize newNumel = 1;
    keel::String dimsDesc;
    for (keel::usize i = 0; i < dims.size(); ++i) {
        newNumel *= dims[i];
        if (i) dimsDesc.push_back('x');
        keel::format_into(dimsDesc, "{}", dims[i]);
    }
    if (newNumel != x.numel())
        throw Error(keel::format("reshape: cannot reshape {} elements into {} ({} elements): the "
                                 "element count must not change — use [] to infer "
                                 "one dimension.",
                                 x.numel(), dimsDesc, newNumel),
                    0, 0, "reshape", "", "numkit:reshape:elementCountMismatch");
}
} // namespace

Value reshape(const Value &x, keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    const keel::usize shape[3] = {rows, cols, pages};
    validateReshapeArgs(x, keel::ArrayRef<keel::usize>(shape, pages > 0 ? 3 : 2));

    DimsArg d{rows, cols, pages};

    // OBJECT arrays store per-element state, column-major — reshape just
    // changes the shape (element order preserved), like CELL.
    if (x.isObject()) {
        Dims nd = (d.pages > 0) ? Dims(d.rows, d.cols, d.pages) : Dims(d.rows, d.cols);
        return x.objectReshape(nd, mr);
    }

    // CELL and STRING store element-wise, not in the raw buffer — memcpy
    // wouldn't copy Value members.
    if (x.type() == ValueType::CELL || x.type() == ValueType::STRING) {
        const bool is3D = d.pages > 0;
        Value r = (x.type() == ValueType::CELL)
            ? (is3D ? Value::cell3D(d.rows, d.cols, d.pages)
                    : Value::cell(d.rows, d.cols))
            : (is3D ? Value::stringArray3D(d.rows, d.cols, d.pages)
                    : Value::stringArray(d.rows, d.cols));
        auto &src = x.cellDataVec();
        auto &dst = r.cellDataVec();
        for (keel::usize i = 0; i < src.size() && i < dst.size(); ++i)
            dst[i] = src[i];
        return r;
    }

    Dims newDims = (d.pages > 0) ? Dims(d.rows, d.cols, d.pages) : Dims(d.rows, d.cols);
    return x.reshapeDims(newDims, mr);
}

// ND reshape. Same elem-count check, then route to matrixND for nd > 3.
// CELL/STRING ND not supported yet (matches the 2D/3D behaviour: only
// CELL/STRING currently handles 2D and 3D shapes via cell3D/stringArray3D).
Value reshapeND(const Value &x, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr)
{
    const keel::usize nDims = dims.size();
    validateReshapeArgs(x, dims);
    return x.reshapeDims(Dims(dims.data(), keel::as<keel::i32>(nDims)), mr);
}

Value reshape(const Value &x, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr)
{
    return reshapeND(x, dims, mr);
}

// ── pagetranspose / pagectranspose ───────────────────────────────────

Value pagetranspose(const Value &x, keel::Allocator *mr)
{
    return pageTransposeAny(x, /*conjugate=*/false, mr);
}

Value pagectranspose(const Value &x, keel::Allocator *mr)
{
    return pageTransposeAny(x, /*conjugate=*/true, mr);
}

// ── sphere / cylinder / ellipsoid ───────────────────────────────────
Surface3 sphere(keel::usize n, keel::Allocator *mr)
{
    // Match reference engine's parametrisation exactly:
    //   theta = (-n:2:n)/n * pi          → linspace(-π,  π,  n+1)
    //   phi   = (-n:2:n)/n * pi/2        → linspace(-π/2, π/2, n+1)
    //   cosphi(end-points) := 0          (clamp at the poles)
    //   sintheta(end-points) := 0        (clamp θ at ±π)
    //   X = cos(phi) * cos(theta)
    //   Y = cos(phi) * sin(theta)
    //   Z = sin(phi) * ones(1, n+1)
    constexpr keel::f64 kPi = keel::kPi;
    const keel::usize m = n + 1;
    auto X = Value::matrix(m, m, ValueType::DOUBLE, mr);
    auto Y = Value::matrix(m, m, ValueType::DOUBLE, mr);
    auto Z = Value::matrix(m, m, ValueType::DOUBLE, mr);
    keel::f64 *xd = X.doubleDataMut();
    keel::f64 *yd = Y.doubleDataMut();
    keel::f64 *zd = Z.doubleDataMut();

    if (n == 0) return { keel::move(X), keel::move(Y), keel::move(Z) };

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> cosPhi(m, scratch.allocator());
    keel::Array<keel::f64> sinPhi(m, scratch.allocator());
    for (keel::usize i = 0; i < m; ++i) {
        const keel::f64 phi = (2.0 * keel::as<keel::f64>(i) - keel::as<keel::f64>(n))
                              / keel::as<keel::f64>(n) * (kPi / 2.0);
        cosPhi[i] = keel::cos(phi);
        sinPhi[i] = keel::sin(phi);
    }
    cosPhi[0] = 0.0;
    cosPhi[m - 1] = 0.0;

    keel::Array<keel::f64> cosTh(m, scratch.allocator());
    keel::Array<keel::f64> sinTh(m, scratch.allocator());
    for (keel::usize j = 0; j < m; ++j) {
        const keel::f64 theta = (2.0 * keel::as<keel::f64>(j) - keel::as<keel::f64>(n))
                                / keel::as<keel::f64>(n) * kPi;
        cosTh[j] = keel::cos(theta);
        sinTh[j] = keel::sin(theta);
    }
    sinTh[0] = 0.0;
    sinTh[m - 1] = 0.0;

    for (keel::usize j = 0; j < m; ++j) {
        for (keel::usize i = 0; i < m; ++i) {
            const keel::usize k = j * m + i;
            xd[k] = cosPhi[i] * cosTh[j] + 0.0;
            yd[k] = cosPhi[i] * sinTh[j] + 0.0;
            zd[k] = sinPhi[i] + 0.0;
        }
    }
    return { keel::move(X), keel::move(Y), keel::move(Z) };
}

Surface3 cylinder(const Value &R, keel::usize n, keel::Allocator *mr)
{
    // Profile R is a 1-D vector of radii along z. Output is length(R) ×
    // (n+1). z is linspace(0, 1, length(R)) repeated across columns.
    constexpr keel::f64 kPi = keel::kPi;
    const keel::usize rows = R.numel();
    if (rows == 0) {
        auto Z = Value::matrix(0, 0, ValueType::DOUBLE, mr);
        return { Z, Z, Z };
    }

    const keel::usize cols = n + 1;
    auto X = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    auto Y = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    auto Z = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    keel::f64 *xd = X.doubleDataMut();
    keel::f64 *yd = Y.doubleDataMut();
    keel::f64 *zd = Z.doubleDataMut();

    const keel::f64 *Rd = R.doubleData();
    for (keel::usize j = 0; j < cols; ++j) {
        const keel::f64 theta = 2.0 * kPi * keel::as<keel::f64>(j) / keel::as<keel::f64>(n);
        const keel::f64 ct = keel::cos(theta), st = keel::sin(theta);
        for (keel::usize i = 0; i < rows; ++i) {
            const keel::usize k = j * rows + i;
            xd[k] = Rd[i] * ct;
            yd[k] = Rd[i] * st;
            zd[k] = (rows == 1) ? 0.0
                                 : keel::as<keel::f64>(i) / keel::as<keel::f64>(rows - 1);
        }
    }
    return { keel::move(X), keel::move(Y), keel::move(Z) };
}

Surface3 ellipsoid(keel::f64 xc, keel::f64 yc, keel::f64 zc, keel::f64 xr, keel::f64 yr, keel::f64 zr, keel::usize n, keel::Allocator *mr)
{
    // Same parametrisation as sphere, scaled by (xr, yr, zr) and shifted.
    auto sph = sphere(n, mr);
    const keel::usize total = sph.X.numel();
    keel::f64 *xd = sph.X.doubleDataMut();
    keel::f64 *yd = sph.Y.doubleDataMut();
    keel::f64 *zd = sph.Z.doubleDataMut();
    for (keel::usize k = 0; k < total; ++k) {
        xd[k] = xc + xr * xd[k];
        yd[k] = yc + yr * yd[k];
        zd[k] = zc + zr * zd[k];
    }
    return sph;
}

// ── peaks ────────────────────────────────────────────────────────────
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

// ── pagemtimes: page-wise matrix multiply ──────────────────────────────
//
// reference engine R2020b+ batched matmul. Treats axes 1-2 of each operand as the
// matrix (M×K, K×N) and axes ≥3 as a batch index. Output batch shape is
// the NumPy broadcast of the two batch shapes. Supports DOUBLE and
// SINGLE (mixed → SINGLE, matching reference engine's promotion rule).
//
//   Z = pagemtimes(X, Y)                     // tx = ty = None
//   Z = pagemtimes(X, "transpose", Y, "none")
//
// 'transpose' / 'ctranspose' transpose each X (or Y) page before
// multiply. For real input the two flags are identical (no imaginary
// component to conjugate). 2D × 2D collapses to ordinary matmul. One
// operand may be 2D (broadcast across the other's batch dims).


Value pagemtimes(const Value &x, const Value &y, keel::Allocator *mr)
{
    return pagemtimes(x, TranspOp::None, y, TranspOp::None, mr);
}

Value pagemtimes(const Value &x, TranspOp tx, const Value &y, TranspOp ty, keel::Allocator *mr)
{
    // reference engine type promotion: COMPLEX wins over real; SINGLE wins over
    // DOUBLE. Integer/logical/char inputs are rejected — pagemtimes
    // requires floating or complex inputs.
    auto isFloatLike = [](ValueType t) {
        return t == ValueType::DOUBLE || t == ValueType::SINGLE || t == ValueType::COMPLEX;
    };
    if (!isFloatLike(x.type()) || !isFloatLike(y.type()))
        throw Error("pagemtimes: inputs must be 'single', 'double', or complex",
                     0, 0, "pagemtimes", "", "numkit:pagemtimes:type");
    if (x.isComplex() || y.isComplex())
        return pagemtimesImpl<keel::c64>(x, tx, y, ty, mr);
    if (x.type() == ValueType::SINGLE || y.type() == ValueType::SINGLE)
        return pagemtimesImpl<keel::f32  >(x, tx, y, ty, mr);
    return     pagemtimesImpl<keel::f64 >(x, tx, y, ty, mr);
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
                              const keel::f64 am = keel::abs(a.first), bm = keel::abs(b.first);
                              const bool an = keel::is_nan(am), bn = keel::is_nan(bm);
                              if (an || bn) {
                                  if (an && bn) return false;
                                  return nanFirst ? an : bn;
                              }
                              if (am != bm) return descend ? (am > bm) : (am < bm);
                              const keel::f64 aa = keel::arg(a.first), ba = keel::arg(b.first);
                              if (aa != ba) return descend ? (aa > ba) : (aa < ba);
                              return false;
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
