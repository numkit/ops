// toolboxes/ode/src/ode_detail.hpp
//
// Private (src-only) helpers shared by the explicit Runge-Kutta integrators
// ode45 (Dormand-Prince 5(4)) and ode23 (Bogacki-Shampine 3(2)): the options
// struct, its parser, and the FnHandle <-> keel::ode adapter.
#pragma once

#include <keel/array.h>
#include <keel/algo.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ode.h>
#include <keel/ref.h>
#include <keel/static_array.h>
#include <numkit/value/error.hpp>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/value.hpp>

#include <keel/tuple.h>

namespace numkit::ode {

// Solver options shared by ode45 / ode23. All defaults are common EXCEPT
// `refine` (ode45 -> 4, ode23 -> 1), which the caller supplies to read_opts.
struct OdeOpts {
    keel::f64              rel_tol      = 1e-3;
    keel::Array<keel::f64> abs_tol      = keel::Array<keel::f64>(1, 1e-6, nullptr);
    keel::f64              max_step     = keel::Limits<keel::f64>::infinity();
    keel::f64              initial_step = 0.0;
    keel::i32                 refine       = 4;
    bool                norm_control = false;
    bool                stats        = false;
};

// Parse the options struct. `refine_default` is the solver's default Refine
// (ode45 -> 4, ode23 -> 1); an explicit opts.Refine field overrides it.
inline OdeOpts read_opts(const Value &opts, keel::i32 refine_default)
{
    OdeOpts o;
    o.refine = refine_default;
    if (opts.isEmpty() || !opts.isStruct()) return o;
    auto get_double = [&](const char *name, keel::f64 def) -> keel::f64 {
        if (opts.hasField(name)) {
            const Value &v = opts.field(name);
            if (!v.isEmpty()) return v.toScalar();
        }
        return def;
    };
    o.rel_tol      = get_double("RelTol", 1e-3);
    o.max_step     = get_double("MaxStep", keel::Limits<keel::f64>::infinity());
    o.initial_step = get_double("InitialStep", 0.0);
    if (opts.hasField("Refine")) {
        const Value &v = opts.field("Refine");
        if (!v.isEmpty()) {
            const keel::f64 r = v.toScalar();
            o.refine = (r >= 1.0) ? keel::as<keel::i32>(r) : 1;
        }
    }
    if (opts.hasField("NormControl")) {
        const Value &v = opts.field("NormControl");
        if (!v.isEmpty()) {
            const auto s = v.toString();
            o.norm_control = (!s.empty() && (s[0] == 'o' || s[0] == 'O'));
        }
    }
    if (opts.hasField("AbsTol")) {
        const Value &v = opts.field("AbsTol");
        if (!v.isEmpty()) {
            const keel::usize n = v.numel();
            o.abs_tol.resize(n);
            for (keel::usize i = 0; i < n; ++i) o.abs_tol[i] = v.elemAsDouble(i);
        }
    }
    if (opts.hasField("Stats")) {
        const Value &v = opts.field("Stats");
        if (!v.isEmpty()) {
            const auto s = v.toString();
            o.stats = (!s.empty() && (s[0] == 'o' || s[0] == 'O'));
        }
    }
    return o;
}

using KeelOdeSolverFn = keel::Result<keel::ode::Solution> (*)(
    keel::ode::RhsFn, keel::ArrayRef<keel::f64>,
    keel::ArrayRef<keel::f64>, const keel::ode::Options &,
    keel::Allocator *);

inline keel::Tuple<Value, Value>
runKeelOde(KeelOdeSolverFn solver_fn, const char *solver, keel::i32 refine_default,
           FnHandle rhs, const Value &tspan, const Value &y0,
           const Value &opts, keel::Allocator *mr)
{
    const keel::usize nspan = tspan.numel();
    if (nspan < 2)
        throw Error(keel::format("{}: tspan must have at least 2 elements", solver),
                    0, 0, solver, "", keel::format("numkit:{}:tspanShort", solver));

    keel::Array<keel::f64> ts(nspan, mr);
    for (keel::usize i = 0; i < nspan; ++i) {
        ts[i] = tspan.elemAsDouble(i);
        if (!keel::is_finite(ts[i]))
            throw Error(keel::format("{}: tspan elements must be finite", solver),
                        0, 0, solver, "", keel::format("numkit:{}:tspanShort", solver));
    }
    if (ts[nspan - 1] == ts[0])
        throw Error(keel::format("{}: tspan(end) must differ from tspan(1)", solver),
                    0, 0, solver, "", keel::format("numkit:{}:tspanDegenerate", solver));
    const keel::f64 dir = (ts[nspan - 1] > ts[0]) ? 1.0 : -1.0;
    for (keel::usize i = 1; i < nspan; ++i) {
        if (!(dir * (ts[i] - ts[i - 1]) > 0.0))
            throw Error(keel::format("{}: tspan must be strictly monotonic", solver),
                        0, 0, solver, "", keel::format("numkit:{}:tspanMono", solver));
    }

    const keel::usize d = y0.numel();
    keel::Array<keel::f64> y_init(d, mr);
    for (keel::usize i = 0; i < d; ++i) y_init[i] = y0.elemAsDouble(i);

    OdeOpts O = read_opts(opts, refine_default);
    if (!O.abs_tol.empty() && O.abs_tol.size() != 1 && O.abs_tol.size() != d)
        throw Error(keel::format("{}: AbsTol must be scalar or match length(y0)", solver),
                    0, 0, solver, "", keel::format("numkit:{}:absTolSize", solver));

    keel::ode::Options kopts;
    kopts.rel_tol = O.rel_tol;
    kopts.abs_tol = keel::ArrayRef<keel::f64>(O.abs_tol.data(), O.abs_tol.size());
    kopts.max_step = O.max_step;
    kopts.initial_step = O.initial_step;
    kopts.refine = O.refine;
    kopts.max_steps = 100000;
    kopts.max_consecutive_failures = 10;

    auto rhs_bridge = [&](keel::f64 t, keel::ArrayRef<keel::f64> y,
                          keel::MutArrayRef<keel::f64> dydt) -> bool {
        const keel::usize dim = y.size();
        Value tv = Value::scalar(t, mr);
        Value yv = Value::matrix(dim, 1, ValueType::DOUBLE, mr);
        if (dim > 0) keel::copy_n(y.data(), dim, yv.doubleDataMut());
        keel::StaticArray<Value, 2> args_buf{tv, yv};
        Value out_buf;
        rhs(keel::ArrayRef<Value>(args_buf.data(), 2), keel::MutArrayRef<Value>(&out_buf, 1), mr);
        if (out_buf.numel() != dim)
            throw Error(keel::format("{}: RHS returned {} values but expected {}",
                                     solver, out_buf.numel(), dim),
                        0, 0, solver, "", keel::format("numkit:{}:badRhsSize", solver));
        for (keel::usize i = 0; i < dim; ++i) dydt[i] = out_buf.elemAsDouble(i);
        return true;
    };

    auto solRes = solver_fn(
        rhs_bridge,
        keel::ArrayRef<keel::f64>(ts.data(), ts.size()),
        keel::ArrayRef<keel::f64>(y_init.data(), y_init.size()),
        kopts, mr);

    if (!solRes.is_ok()) {
        switch (solRes.error().code) {
        case keel::ErrorCode::OutOfRange:
            throw Error(keel::format("{}: exceeded {} integration steps", solver, kopts.max_steps),
                        0, 0, solver, "", keel::format("numkit:{}:tooManySteps", solver));
        case keel::ErrorCode::NotConverged:
            throw Error(keel::format("{}: integration failed to meet tolerances (step size underflow or stiff RHS)",
                                     solver),
                        0, 0, solver, "", keel::format("numkit:{}:tooManyFailures", solver));
        default:
            throw Error(keel::format("{}: integration failed", solver),
                        0, 0, solver, "", keel::format("numkit:{}:failed", solver));
        }
    }

    const keel::ode::Solution &sol = *solRes;
    const keel::usize m = sol.num_points();
    Value t_val = Value::matrix(m, 1, ValueType::DOUBLE, mr);
    if (m > 0) keel::copy_n(sol.t.data(), m, t_val.doubleDataMut());
    Value y_val = Value::matrix(m, d, ValueType::DOUBLE, mr);
    if (m * d > 0) keel::copy_n(sol.y_colmajor.data(), m * d, y_val.doubleDataMut());
    return {keel::move(t_val), keel::move(y_val)};
}

} // namespace numkit::ode
