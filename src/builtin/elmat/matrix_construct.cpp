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
#include <numkit/builtin/polyfun.hpp>

#include <numkit/builtin/elmat.hpp>     // flip()
#include <numkit/builtin/ops.hpp>  // transposeNC()


#include "matrix_detail.hpp"

namespace numkit::builtin {

// ════════════════════════════════════════════════════════════════════════
// Public API
// ════════════════════════════════════════════════════════════════════════

// ── Constructors ──────────────────────────────────────────────────────
Value zeros(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    return createMatrix({rows, cols, pages}, ValueType::DOUBLE, mr);
}

Value ones(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    auto m = createMatrix({rows, cols, pages}, ValueType::DOUBLE, mr);
    keel::f64 *p = m.doubleDataMut();
    for (keel::usize i = 0; i < m.numel(); ++i)
        p[i] = 1.0;
    return m;
}

// ND overloads: caller passes a flat dim list. For nd <= 3 these just
// route to the legacy 2D/3D ctors via createMatrixND; nd > 3 hits the
// Value::matrixND ctor and the SBO Dims storage.
Value zerosND(const keel::usize *dims, keel::usize nDims, keel::Allocator *mr)
{
    return createMatrixND(dims, nDims, ValueType::DOUBLE, mr);
}

Value onesND(const keel::usize *dims, keel::usize nDims, keel::Allocator *mr)
{
    auto m = createMatrixND(dims, nDims, ValueType::DOUBLE, mr);
    keel::f64 *p = m.doubleDataMut();
    for (keel::usize i = 0; i < m.numel(); ++i)
        p[i] = 1.0;
    return m;
}

Value eye(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    auto m = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < keel::min(rows, cols); ++i)
        m.elem(i, i) = 1.0;
    return m;
}


// NOTE: inv / linsolve migrated to toolboxes/linalg (properties.cpp, solvers.cpp).
//       pageinv migrated to toolboxes/linalg (page_ops.cpp).
//       The internal helpers laSolveWrap / fillIdentity went with them.

// NOTE: SVD (one-sided Jacobi) migrated to toolboxes/linalg/src/decompositions.cpp.
// Block below kept disabled until removal.

// NOTE: eig family, hess, schur_sym, sylvester_sym, expm, logm_sym,
//       sqrtm_sym migrated to toolboxes/linalg/src/{eig,matrix_functions}.cpp.
//
// poly_of_matrix below is the ONE exception that stays: builtin's
// polynomials::poly_reg dispatches matrix-input to characteristic
// polynomial via this helper, so it has to live in builtin. linalg::
// eig_general_values has its own copy in linalg/src/eig.cpp — a small
// DRY violation tolerated because it's a leaf helper (no other state),
// and the alternative (publishing it from builtin to linalg via a
// public header) trades one tiny duplication for inter-lib include
// surface. TODO: consider promoting to toolboxes/builtin/internal/ later.
Value poly_of_matrix(const Value &A, keel::Allocator *mr)
{
    if (A.dims().ndim() != 2)
        throw Error("poly: input must be a 2D matrix",
                    0, 0, "poly", "", "numkit:poly:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    if (m != n)
        throw Error("poly: matrix must be square (use poly(roots) for vector input)",
                    0, 0, "poly", "", "numkit:poly:notSquare");
    if (n == 0) {
        auto out = Value::matrix(1, 1, ValueType::DOUBLE, mr);
        out.doubleDataMut()[0] = 1.0;
        return out;
    }

    // Souriau-Faddeev-LeVerrier: char poly p(λ) = λ^n + c[1]*λ^{n-1} + ... + c[n].
    //   M = I, c[0] = 1
    //   for k = 1..n:
    //     M = A * M + c[k-1] * I       (NOT this form; see corrected below)
    //
    // Corrected (standard form, e.g. Faddeev 1959):
    //   M_0 = 0  ;  c[0] = 1
    //   for k = 1..n:
    //     M_k = A * (M_{k-1} + c[k-1] * I)
    //          = A * M_{k-1} + c[k-1] * A
    //     c[k] = -trace(M_k) / k
    // After the loop, c[1..n] are the coefficients (after the leading 1).

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> M(n * n, 0.0, scratch.allocator());
    keel::Array<keel::f64> Mnext(n * n, scratch.allocator());

    auto out = Value::matrix(1, n + 1, ValueType::DOUBLE, mr);
    keel::f64 *c = out.doubleDataMut();
    c[0] = 1.0;

    const keel::f64 *Adata = A.doubleData();

    for (keel::usize k = 1; k <= n; ++k) {
        // Mnext = A * (M + c[k-1] * I)
        //       = A * M + c[k-1] * A
        // First: Mnext = A * M
        keel::fill(Mnext.begin(), Mnext.end(), 0.0);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize kk = 0; kk < n; ++kk) {
                const keel::f64 mkj = M[kk + j * n];
                if (mkj == 0.0) continue;
                for (keel::usize i = 0; i < n; ++i)
                    Mnext[i + j * n] += Adata[i + kk * n] * mkj;
            }
        // Add c[k-1] * A
        const keel::f64 cprev = c[k - 1];
        for (keel::usize i = 0; i < n * n; ++i)
            Mnext[i] += cprev * Adata[i];

        // c[k] = -trace(Mnext) / k
        keel::f64 tr = 0.0;
        for (keel::usize i = 0; i < n; ++i) tr += Mnext[i + i * n];
        c[k] = -tr / keel::as<keel::f64>(k);

        keel::swap(M, Mnext);
    }
    return out;
}

// Below: dead code, kept until cleanup. All migrated to toolboxes/linalg.

// NOTE: pinv / orth / null_basis migrated to toolboxes/linalg/src/
// pseudo_subspace.cpp (group 4 of the toolboxes/linalg extraction).
// Block below kept disabled until cleanup pass.

// Extended topkrows. `cols` is the 0-indexed list of columns to sort by
// (priority order — first column is primary key, etc.). If `cols` is
// empty, sort by every column in order. `desc[j]` selects descending
// (true) vs ascending (false) for `cols[j]`. `out_idx` (optional, may
// be nullptr) receives the 0-indexed selected rows for the 2-output
// form. Stable on full ties.
Value topkrows_full(const Value &A, keel::usize k,
                    keel::ArrayRef<keel::usize> colsIn,
                    keel::ArrayRef<keel::u8> descIn,
                    keel::Array<keel::usize> *out_idx,
                    keel::Allocator *mr)
{
    if (A.dims().ndim() != 2)
        throw Error("topkrows: input must be a 2D matrix",
                    0, 0, "topkrows", "", "numkit:topkrows:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const keel::usize kk = keel::min(k, m);

    keel::ArenaTemp scratch = keel::get_scratch(mr);

    // Resolve cols / desc defaults.
    keel::Array<keel::usize> cols(scratch.allocator());
    keel::Array<keel::u8> desc(scratch.allocator());
    if (colsIn.empty()) {
        cols.reserve(n);
        for (keel::usize j = 0; j < n; ++j) cols.push_back(j);
    } else {
        cols.assign(colsIn);
    }
    if (descIn.size() == 1) {
        desc.assign(cols.size(), descIn[0]);
    } else if (descIn.empty()) {
        desc.assign(cols.size(), 1);  // default descend
    } else if (descIn.size() == cols.size()) {
        desc.assign(descIn);
    } else {
        throw Error("topkrows: direction must be a scalar or match the "
                    "length of col",
                    0, 0, "topkrows", "", "numkit:topkrows:dirSize");
    }
    for (keel::usize j : cols)
        if (j >= n)
            throw Error("topkrows: column index out of range",
                        0, 0, "topkrows", "", "numkit:topkrows:badCol");

    keel::Array<keel::usize> idx(m, scratch.allocator());
    for (keel::usize i = 0; i < m; ++i) idx[i] = i;

    // Use elemAsDouble for any-class input.
    auto elem = [&](keel::usize r, keel::usize c) {
        return A.elemAsDouble(r + c * m);
    };
    keel::stable_sort(idx.begin(), idx.end(),
        [&](keel::usize a, keel::usize b) {
            for (keel::usize k2 = 0; k2 < cols.size(); ++k2) {
                const keel::usize j = cols[k2];
                const keel::f64 va = elem(a, j);
                const keel::f64 vb = elem(b, j);
                if (va == vb) continue;
                const bool a_first = desc[k2] ? (va > vb) : (va < vb);
                return a_first;
            }
            return false;  // total tie → stable order
        });

    // Preserve element class.
    auto out = (n == 0) ? Value::matrix(kk, 0, A.type(), mr)
                        : Value::matrix(kk, n, A.type(), mr);
    for (keel::usize i = 0; i < kk; ++i) {
        const keel::usize r = idx[i];
        for (keel::usize j = 0; j < n; ++j) {
            const keel::usize src_lin = r + j * m;
            const keel::usize dst_lin = i + j * kk;
            // Class-preserving copy.
            switch (A.type()) {
                case ValueType::DOUBLE: out.doubleDataMut()[dst_lin] = A.doubleData()[src_lin]; break;
                case ValueType::SINGLE: out.singleDataMut()[dst_lin] = A.singleData()[src_lin]; break;
                case ValueType::UINT8:  out.uint8DataMut()[dst_lin]  = A.uint8Data()[src_lin];  break;
                case ValueType::UINT16: out.uint16DataMut()[dst_lin] = A.uint16Data()[src_lin]; break;
                case ValueType::UINT32: out.uint32DataMut()[dst_lin] = A.uint32Data()[src_lin]; break;
                case ValueType::UINT64: out.uint64DataMut()[dst_lin] = A.uint64Data()[src_lin]; break;
                case ValueType::INT8:   out.int8DataMut()[dst_lin]   = A.int8Data()[src_lin];   break;
                case ValueType::INT16:  out.int16DataMut()[dst_lin]  = A.int16Data()[src_lin];  break;
                case ValueType::INT32:  out.int32DataMut()[dst_lin]  = A.int32Data()[src_lin];  break;
                case ValueType::INT64:  out.int64DataMut()[dst_lin]  = A.int64Data()[src_lin];  break;
                case ValueType::LOGICAL: out.logicalDataMut()[dst_lin] = A.logicalData()[src_lin]; break;
                case ValueType::COMPLEX: out.complexDataMut()[dst_lin] = A.complexData()[src_lin]; break;
                case ValueType::CHAR:    out.charDataMut()[dst_lin]    = A.charData()[src_lin];    break;
                default:
                    out.doubleDataMut()[dst_lin] = elem(r, j);
                    break;
            }
        }
    }
    if (out_idx) {
        out_idx->resize(kk);
        for (keel::usize i = 0; i < kk; ++i) (*out_idx)[i] = idx[i];
    }
    return out;
}

Value topkrows(const Value &A, keel::usize k, keel::Allocator *mr)
{
    return topkrows_full(A, k, keel::ArrayRef<keel::usize>(), keel::ArrayRef<keel::u8>(), nullptr, mr);
}

// ── Toeplitz / Hankel / Vandermonde / Companion ─────────────────────


Value toeplitz(const Value &cV, const Value &rV, keel::Allocator *mr)
{
    const bool single1 = rV.isEmpty();
    const bool anyCplx  = cV.isComplex() || (!single1 && rV.isComplex());
    const bool anySingle = !anyCplx &&
        (cV.type() == ValueType::SINGLE ||
         (!single1 && rV.type() == ValueType::SINGLE));

    const keel::usize m = cV.numel();
    const keel::usize n = single1 ? m : rV.numel();
    if (m == 0 || n == 0)
        throw Error("toeplitz: inputs must be non-empty",
                    0, 0, "toeplitz", "", "numkit:toeplitz:empty");

    // COMPLEX: gather per-element so the imaginary part is preserved.
    // Two-arg form is a plain gather; the single-arg complex form is a
    // Hermitian Toeplitz matrix (MATLAB conjugates the strictly-lower
    // triangle, T(i,j) = conj(c(i-j)) for i>j, c(j-i) otherwise).
    if (anyCplx) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::c64> c(m, scratch.allocator());
        for (keel::usize k = 0; k < m; ++k)
            c[k] = cV.isComplex() ? cV.complexData()[k]
                                  : keel::c64(cV.elemAsDouble(k), 0.0);
        keel::Array<keel::c64> r(n, scratch.allocator());
        if (!single1)
            for (keel::usize k = 0; k < n; ++k)
                r[k] = rV.isComplex() ? rV.complexData()[k]
                                      : keel::c64(rV.elemAsDouble(k), 0.0);
        auto M = Value::matrix(m, n, ValueType::COMPLEX, mr);
        keel::c64 *dst = M.complexDataMut();
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i) {
                keel::c64 v;
                if (single1) v = (i > j) ? keel::conj(c[i - j]) : c[j - i];
                else         v = (i >= j) ? c[i - j] : r[j - i];
                dst[j * m + i] = v;
            }
        return M;
    }

    // Real path (DOUBLE or SINGLE output; class preserved).
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto c = valueToScratchDoubles(cV, scratch);
    keel::Array<keel::f64> r(scratch.allocator());
    if (single1) r.assign(c);
    else         r = valueToScratchDoubles(rV, scratch);

    // T[i,j] = c[i-j] (i>=j) else r[j-i]. MATLAB silently overrides r[0]
    // with c[0] when both are given (r[0] is never read here).
    const ValueType ot = anySingle ? ValueType::SINGLE : ValueType::DOUBLE;
    auto M = Value::matrix(m, n, ot, mr);
    if (ot == ValueType::SINGLE) {
        keel::f32 *dst = static_cast<keel::f32 *>(M.rawDataMut());
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i)
                dst[j * m + i] = keel::as<keel::f32>((i >= j) ? c[i - j] : r[j - i]);
    } else {
        keel::f64 *dst = M.doubleDataMut();
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i)
                dst[j * m + i] = (i >= j) ? c[i - j] : r[j - i];
    }
    return M;
}

Value hankel(const Value &cV, const Value &rV, keel::Allocator *mr)
{
    const bool single1 = rV.isEmpty();
    const bool anyCplx  = cV.isComplex() || (!single1 && rV.isComplex());
    const bool anySingle = !anyCplx &&
        (cV.type() == ValueType::SINGLE ||
         (!single1 && rV.type() == ValueType::SINGLE));

    const keel::usize m = cV.numel();
    const keel::usize n = single1 ? m : rV.numel();
    if (m == 0 || n == 0)
        throw Error("hankel: inputs must be non-empty",
                    0, 0, "hankel", "", "numkit:hankel:empty");

    // H[i,j] = c[i+j] (i+j < m) else r[i+j-m+1]. hankel never conjugates.
    // Single-arg: r is all zeros (anti-triangular Hankel).
    if (anyCplx) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::c64> c(m, scratch.allocator());
        for (keel::usize k = 0; k < m; ++k)
            c[k] = cV.isComplex() ? cV.complexData()[k]
                                  : keel::c64(cV.elemAsDouble(k), 0.0);
        keel::Array<keel::c64> r(n, scratch.allocator());
        for (keel::usize k = 0; k < n; ++k)
            r[k] = (!single1 && rV.isComplex()) ? rV.complexData()[k]
                 : (!single1)                   ? keel::c64(rV.elemAsDouble(k), 0.0)
                                                : keel::c64(0.0, 0.0);
        auto M = Value::matrix(m, n, ValueType::COMPLEX, mr);
        keel::c64 *dst = M.complexDataMut();
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i) {
                const keel::usize s = i + j;
                dst[j * m + i] = (s < m) ? c[s] : r[s - m + 1];
            }
        return M;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto c = valueToScratchDoubles(cV, scratch);
    keel::Array<keel::f64> r(scratch.allocator());
    if (single1) r.assign(m, 0.0);
    else         r = valueToScratchDoubles(rV, scratch);

    const ValueType ot = anySingle ? ValueType::SINGLE : ValueType::DOUBLE;
    auto M = Value::matrix(m, n, ot, mr);
    if (ot == ValueType::SINGLE) {
        keel::f32 *dst = static_cast<keel::f32 *>(M.rawDataMut());
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i) {
                const keel::usize s = i + j;
                dst[j * m + i] = keel::as<keel::f32>((s < m) ? c[s] : r[s - m + 1]);
            }
    } else {
        keel::f64 *dst = M.doubleDataMut();
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i) {
                const keel::usize s = i + j;
                dst[j * m + i] = (s < m) ? c[s] : r[s - m + 1];
            }
    }
    return M;
}

Value vander(const Value &vV, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto v = valueToScratchDoubles(vV, scratch);
    const keel::usize n = v.size();
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto M = Value::matrix(n, n, ValueType::DOUBLE, mr);
    // V[i, j] = v[i] ^ (n - 1 - j) -- highest power on the LEFT.
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 x = v[i];
        M.elem(i, n - 1) = 1.0;
        for (keel::usize k = 1; k < n; ++k)
            M.elem(i, n - 1 - k) = M.elem(i, n - k) * x;
    }
    return M;
}

Value compan(const Value &pV, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto p = valueToScratchDoubles(pV, scratch);
    const keel::usize pn = p.size();
    if (pn < 2)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    if (p[0] == 0.0)
        throw Error("compan: leading coefficient must be non-zero",
                    0, 0, "compan", "", "numkit:compan:zeroLead");

    const keel::usize n = pn - 1;
    auto M = Value::matrix(n, n, ValueType::DOUBLE, mr);
    const keel::f64 inv = 1.0 / p[0];
    for (keel::usize j = 0; j < n; ++j)
        M.elem(0, j) = -p[j + 1] * inv;
    for (keel::usize i = 1; i < n; ++i)
        M.elem(i, i - 1) = 1.0;
    return M;
}

// ── Pascal / Hilbert / Wilkinson / Hadamard / Rosser ────────────────

Value pascal(keel::usize n, keel::Allocator *mr)
{
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto M = Value::matrix(n, n, ValueType::DOUBLE, mr);
    // Default symmetric form: P[i, j] = C(i+j, i). Build via the
    // recurrence P[i,j] = P[i-1,j] + P[i,j-1] with P[0,*]=P[*,0]=1.
    for (keel::usize i = 0; i < n; ++i) {
        M.elem(i, 0) = 1.0;
        M.elem(0, i) = 1.0;
    }
    for (keel::usize i = 1; i < n; ++i)
        for (keel::usize j = 1; j < n; ++j)
            M.elem(i, j) = M.elem(i - 1, j) + M.elem(i, j - 1);
    return M;
}

Value hilb(keel::usize n, keel::Allocator *mr)
{
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto M = Value::matrix(n, n, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < n; ++i)
        for (keel::usize j = 0; j < n; ++j)
            M.elem(i, j) = 1.0 / keel::as<keel::f64>(i + j + 1);
    return M;
}

Value invhilb(keel::usize n, keel::Allocator *mr)
{
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto M = Value::matrix(n, n, ValueType::DOUBLE, mr);
    // Closed-form (1-indexed): H⁻¹[i,j] =
    //   (-1)^(i+j) * (i+j-1) * C(n+i-1, n-j) * C(n+j-1, n-i) * C(i+j-2, i-1)²
    // Computed via long-double to delay overflow on n ≈ 13.
    auto binom = [](keel::i64 n_, keel::i64 k_) -> long double { // keel-lint: ignore
        if (k_ < 0 || k_ > n_) return 0.0L;
        if (k_ > n_ - k_) k_ = n_ - k_;
        long double r = 1.0L; // keel-lint: ignore
        for (keel::i64 t = 1; t <= k_; ++t)
            r = r * keel::as<long double>(n_ - t + 1) / keel::as<long double>(t); // keel-lint: ignore
        return r;
    };
    for (keel::usize i0 = 0; i0 < n; ++i0)
        for (keel::usize j0 = 0; j0 < n; ++j0) {
            const keel::i64 i = keel::as<keel::i64>(i0 + 1);
            const keel::i64 j = keel::as<keel::i64>(j0 + 1);
            const keel::i64 N = keel::as<keel::i64>(n);
            const keel::i64 sgn = ((i + j) % 2 == 0) ? 1 : -1;
            const long double v = // keel-lint: ignore
                keel::as<long double>(sgn) * // keel-lint: ignore
                keel::as<long double>(i + j - 1) * // keel-lint: ignore
                binom(N + i - 1, N - j) *
                binom(N + j - 1, N - i) *
                binom(i + j - 2, i - 1) *
                binom(i + j - 2, i - 1);
            M.elem(i0, j0) = keel::as<keel::f64>(v);
        }
    return M;
}

Value wilkinson(keel::usize n, keel::Allocator *mr)
{
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    auto M = Value::matrix(n, n, ValueType::DOUBLE, mr);
    // Diagonal: |(1:n) - (n+1)/2|; subdiagonal/superdiagonal: ones.
    const keel::f64 mid = (keel::as<keel::f64>(n) + 1.0) / 2.0;
    for (keel::usize i = 0; i < n; ++i) {
        M.elem(i, i) = keel::abs(keel::as<keel::f64>(i + 1) - mid);
        if (i > 0) {
            M.elem(i, i - 1) = 1.0;
            M.elem(i - 1, i) = 1.0;
        }
    }
    return M;
}

Value hadamard(keel::usize n, keel::Allocator *mr)
{
    if (n == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    if (n == 1) {
        auto M = Value::matrix(1, 1, ValueType::DOUBLE, mr);
        M.elem(0, 0) = 1.0;
        return M;
    }
    keel::usize base = 0;
    if ((n & (n - 1)) == 0) {
        base = 1;
    } else if (n % 12 == 0 && ((n / 12) & ((n / 12) - 1)) == 0) {
        base = 12;
    } else if (n % 20 == 0 && ((n / 20) & ((n / 20) - 1)) == 0) {
        base = 20;
    } else {
        throw Error("hadamard: n, n/12, or n/20 must be a power of 2",
                    0, 0, "hadamard", "", "numkit:hadamard:badN");
    }

    auto M = Value::matrix(n, n, ValueType::DOUBLE, mr);
    if (base == 1) {
        M.elem(0, 0) = 1.0;
    } else if (base == 12) {
        static const keel::f64 r12[11] = {-1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1};
        for (keel::usize i = 0; i < 12; ++i) {
            M.elem(0, i) = 1.0;
            M.elem(i, 0) = 1.0;
        }
        for (keel::usize i = 0; i < 11; ++i)
            for (keel::usize j = 0; j < 11; ++j)
                M.elem(i + 1, j + 1) = r12[(j + 11 - i) % 11];
    } else {
        static const keel::f64 v20[19] = {-1, -1, 1, 1, -1, -1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1, -1, -1, 1};
        for (keel::usize i = 0; i < 20; ++i) {
            M.elem(0, i) = 1.0;
            M.elem(i, 0) = 1.0;
        }
        for (keel::usize i = 0; i < 19; ++i)
            for (keel::usize j = 0; j < 19; ++j)
                M.elem(i + 1, j + 1) = v20[(i + j) % 19];
    }

    // Sylvester recursion: H_{2k} = [Hk Hk; Hk -Hk].
    for (keel::usize k = base; k < n; k <<= 1) {
        // Quadrant copies for size doubling from k → 2k.
        for (keel::usize i = 0; i < k; ++i)
            for (keel::usize j = 0; j < k; ++j) {
                const keel::f64 v = M.elem(i, j);
                M.elem(i,     j + k) =  v;
                M.elem(i + k, j)     =  v;
                M.elem(i + k, j + k) = -v;
            }
    }
    return M;
}

Value rosser(keel::Allocator *mr)
{
    // Hardcoded 8×8 Rosser test matrix (MATLAB R2025b: rosser()).
    static constexpr keel::f64 R[64] = {
         611,   196, -192,  407,   -8,  -52,  -49,   29,
         196,   899,  113, -192,  -71,  -43,   -8,  -44,
        -192,   113,  899,  196,   61,   49,    8,   52,
         407,  -192,  196,  611,    8,   44,   59,  -23,
          -8,   -71,   61,    8,  411, -599,  208,  208,
         -52,   -43,   49,   44, -599,  411,  208,  208,
         -49,    -8,    8,   59,  208,  208,   99, -911,
          29,   -44,   52,  -23,  208,  208, -911,   99
    };
    auto M = Value::matrix(8, 8, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < 8; ++i)
        for (keel::usize j = 0; j < 8; ++j)
            M.elem(i, j) = R[i * 8 + j];
    return M;
}

Value magic(keel::usize N, keel::Allocator *mr)
{
    if (N == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    if (N == 1) {
        auto m = Value::matrix(1, 1, ValueType::DOUBLE, mr);
        m.doubleDataMut()[0] = 1.0;
        return m;
    }
    if (N == 2) {
        // MATLAB's magic(2) is conventional [1 3; 4 2] (not strictly magic).
        auto m = Value::matrix(2, 2, ValueType::DOUBLE, mr);
        keel::f64 *p = m.doubleDataMut();
        // column-major layout: column 0 = {1, 4}, column 1 = {3, 2}
        p[0] = 1.0; p[1] = 4.0; p[2] = 3.0; p[3] = 2.0;
        return m;
    }

    auto m = Value::matrix(N, N, ValueType::DOUBLE, mr);
    // Build into a row-major scratch then transpose into column-major
    // storage. Algorithms above are written in row-major for clarity.
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> buf(N * N, 0.0, scratch.allocator());
    if (N % 2 == 1) {
        magicOdd(buf.data(), N);
    } else if (N % 4 == 0) {
        magicDoublyEven(buf.data(), N);
    } else {
        magicSinglyEven(buf.data(), N);
    }
    // Row-major buf[i*N + j] → column-major out[j*N + i]
    keel::f64 *out = m.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i)
        for (keel::usize j = 0; j < N; ++j)
            out[j * N + i] = buf[i * N + j];
    return m;
}

// ── Shape queries ────────────────────────────────────────────────────
Value size(const Value &x, keel::Allocator *mr)
{
    const auto &dims = x.dims();
    // Output ndim: at least 2 (MATLAB convention — a row vector reports
    // [1, n], not [n]). Otherwise the actual rank, including any extra
    // dims past 3.
    const keel::i32 n = keel::max(2, dims.ndim());
    auto sv = Value::matrix(1, n, ValueType::DOUBLE, mr);
    keel::f64 *out = sv.doubleDataMut();
    for (keel::i32 i = 0; i < n; ++i)
        out[i] = keel::as<keel::f64>(dims.dim(i));
    return sv;
}

Value size(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return Value::scalar(keel::as<keel::f64>(x.dims().dimSize(dim - 1)), mr);
}

keel::Tuple<Value, Value> sizePair(const Value &x, keel::Allocator *mr)
{
    const auto &dims = x.dims();
    return keel::make_tuple(
        Value::scalar(keel::as<keel::f64>(dims.rows()), mr),
        Value::scalar(keel::as<keel::f64>(dims.cols()), mr));
}

Value length(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty() || x.numel() == 0)
        return Value::scalar(0.0, mr);
    const auto &dims = x.dims();
    const keel::f64 len = keel::as<keel::f64>(keel::max({dims.rows(), dims.cols(), dims.pages()}));
    return Value::scalar(len, mr);
}

Value numel(const Value &x, keel::Allocator *mr)
{
    return Value::scalar(keel::as<keel::f64>(x.numel()), mr);
}

Value ndims(const Value &x, keel::Allocator *mr)
{
    return Value::scalar(keel::as<keel::f64>(x.dims().ndims()), mr);
}


} // namespace numkit::builtin
