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
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/la_solve.hpp>
#include "datafun/cumsum.hpp"

#include <numkit/builtin/ops.hpp>  // transposeNC()


#include "matrix_detail.hpp"

namespace numkit::builtin {

// ── Concatenation ────────────────────────────────────────────────────
Value horzcat(keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    if (values.empty())
        return Value();
    return Value::horzcat(values.data(), values.size(), mr);
}

Value vertcat(keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    if (values.empty())
        return Value();
    return Value::vertcat(values.data(), values.size(), mr);
}

// ── Grids ────────────────────────────────────────────────────────────
keel::Tuple<Value, Value> meshgrid(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel();
    auto X = Value::matrix(ny, nx, ValueType::DOUBLE, mr);
    auto Y = Value::matrix(ny, nx, ValueType::DOUBLE, mr);
    for (keel::usize r = 0; r < ny; ++r)
        for (keel::usize c = 0; c < nx; ++c) {
            X.elem(r, c) = x.doubleData()[c];
            Y.elem(r, c) = y.doubleData()[r];
        }
    return keel::make_tuple(keel::move(X), keel::move(Y));
}

// 3-arg meshgrid: returns three [ny, nx, nz] 3-D arrays. See BUGS.md #23.
keel::Tuple<Value, Value, Value>
meshgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel(), nz = z.numel();
    auto X = Value::matrix3d(ny, nx, nz, ValueType::DOUBLE, mr);
    auto Y = Value::matrix3d(ny, nx, nz, ValueType::DOUBLE, mr);
    auto Z = Value::matrix3d(ny, nx, nz, ValueType::DOUBLE, mr);
    keel::f64 *xd = X.doubleDataMut();
    keel::f64 *yd = Y.doubleDataMut();
    keel::f64 *zd = Z.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> yv = y.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> zv = z.viewDouble(scratch);
    for (keel::usize p = 0; p < nz; ++p) {
        const keel::f64 zp = zv[p];
        for (keel::usize c = 0; c < nx; ++c) {
            const keel::f64 xc = xv[c];
            for (keel::usize r = 0; r < ny; ++r) {
                const keel::usize idx = r + c * ny + p * (nx * ny);
                xd[idx] = xc;
                yd[idx] = yv[r];
                zd[idx] = zp;
            }
        }
    }
    return keel::make_tuple(keel::move(X), keel::move(Y), keel::move(Z));
}

// ── ndgrid ──────────────────────────────────────────────────────────
keel::Tuple<Value, Value>
ndgrid(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel();
    // Output shape: [nx, ny] — first arg is row dim (axes-major).
    auto X = Value::matrix(nx, ny, ValueType::DOUBLE, mr);
    auto Y = Value::matrix(nx, ny, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> yv = y.viewDouble(scratch);
    for (keel::usize r = 0; r < nx; ++r)
        for (keel::usize c = 0; c < ny; ++c) {
            X.elem(r, c) = xv[r];
            Y.elem(r, c) = yv[c];
        }
    return keel::make_tuple(keel::move(X), keel::move(Y));
}

keel::Tuple<Value, Value, Value>
ndgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel(), nz = z.numel();
    auto X = Value::matrix3d(nx, ny, nz, ValueType::DOUBLE, mr);
    auto Y = Value::matrix3d(nx, ny, nz, ValueType::DOUBLE, mr);
    auto Z = Value::matrix3d(nx, ny, nz, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> yv = y.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> zv = z.viewDouble(scratch);
    for (keel::usize p = 0; p < nz; ++p)
        for (keel::usize c = 0; c < ny; ++c)
            for (keel::usize r = 0; r < nx; ++r) {
                X.elem(r, c, p) = xv[r];
                Y.elem(r, c, p) = yv[c];
                Z.elem(r, c, p) = zv[p];
            }
    return keel::make_tuple(keel::move(X), keel::move(Y), keel::move(Z));
}


} // namespace numkit::builtin
