// ops/include/numkit/ops/rng.hpp
//
// Value-producing random generators (rand / randn / randi / randperm). Every
// one draws from a caller-provided RngContext — the seedable session stream the
// Engine owns (engine.rng()); there is NO process-global RNG and NO mutex. A
// single session shares one reproducible stream (reference engine `rng(seed)` semantics);
// two Engines are independent. RngContext models UniformRandomBitGenerator, so
// the std distributions here draw from it directly (`dist(rng)`).
//
// An L0.5 ops primitive (Value + RngContext, no Engine). The user-facing
// rand/randn/randi/randperm/rng *builtins* (the CallContext wrappers that parse
// shape/type args) live in bundle and call these with engine.rng().

#pragma once

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include <numkit/ops/helpers.hpp>
#include <numkit/ops/rng_context.hpp>
#include <numkit/ops/transform.hpp>


namespace numkit::ops {

// ── Real-valued random (uniform / standard-normal) ───────────────────
// `pages == 0` → 2-D matrix. Output is DOUBLE.
Value rand(RngContext &rng, keel::usize rows, keel::usize cols = 1,
           keel::usize pages = 0, keel::Allocator *mr = nullptr);
Value randn(RngContext &rng, keel::usize rows, keel::usize cols = 1,
            keel::usize pages = 0, keel::Allocator *mr = nullptr);
Value randND(RngContext &rng, keel::ArrayRef<keel::usize> dims,
             keel::Allocator *mr = nullptr);
Value randnND(RngContext &rng, keel::ArrayRef<keel::usize> dims,
              keel::Allocator *mr = nullptr);

// ── Integer random ───────────────────────────────────────────────────
Value randi(RngContext &rng, keel::i64 imax, keel::Allocator *mr = nullptr);
Value randi(RngContext &rng, keel::i64 imax, keel::usize rows, keel::usize cols,
            keel::usize pages = 0, keel::Allocator *mr = nullptr);
Value randi(RngContext &rng, keel::i64 imin, keel::i64 imax, keel::usize rows, keel::usize cols,
            keel::usize pages = 0, keel::Allocator *mr = nullptr);

// ── Permutations ─────────────────────────────────────────────────────
Value randperm(RngContext &rng, keel::usize n, keel::Allocator *mr = nullptr);
Value randperm(RngContext &rng, keel::usize n, keel::usize k,
               keel::Allocator *mr = nullptr);

// rng() control (seed / shuffle / state save+restore) lives on RngContext
// itself — see rng_context.hpp.

/// Parse distribution-style RNG size arguments into canonical N-D dims (>= 2 axes,
/// trailing ones stripped): `()`, `(n)` -> `n x n`, `([m n ...])` (rejects extra
/// args with `numkit:<fn>:maxnargin`), or `(m, n, ...)` (empty arg -> 0).
[[nodiscard]] inline keel::Array<keel::usize> parseRngDims(keel::ArrayRef<Value> sizeArgs,
                                                           keel::StringRef fn,
                                                           keel::Allocator *mr = nullptr)
{
    keel::Array<keel::usize> dims(mr);
    if (sizeArgs.empty()) {
        dims.push_back(1u);
        dims.push_back(1u);
        return dims;
    }
    const Value &a0 = sizeArgs[0];
    if (a0.numel() > 1u) {
        if (sizeArgs.size() > 1u) {
            throw Error(keel::format("{}: too many input arguments — a size vector "
                                     "cannot be followed by additional size inputs.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:maxnargin", fn));
        }
        argcheck::arrayDimReal(a0, fn);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto sv = a0.viewDouble(scratch);
        dims.reserve(sv.size());
        for (keel::f64 x : sv)
            dims.push_back(argcheck::arrayDim(x, fn));
    } else if (sizeArgs.size() == 1u) {
        const keel::usize n = a0.isEmpty() ? 0u : argcheck::arrayDim(a0, fn);
        dims.push_back(n);
        dims.push_back(n);
    } else {
        dims.reserve(sizeArgs.size());
        for (const Value &arg : sizeArgs) {
            if (arg.isEmpty()) dims.push_back(0u);
            else dims.push_back(argcheck::arrayDim(arg, fn));
        }
    }
    stripTrailingOnes(dims);
    return dims;
}

namespace detail_rng {

template <keel::usize K, typename SampleFn, keel::usize... Is>
inline void fillRngSampleTuple(RngContext &rng, SampleFn sampleScalar,
                               const keel::f64 *const (&ptrs)[K],
                               const keel::usize (&numels)[K],
                               keel::f64 *dst, keel::usize total,
                               detail_transform::IdxSeq<Is...>)
{
    for (keel::usize i = 0u; i < total; ++i)
        dst[i] = sampleScalar(rng, ptrs[Is][numels[Is] == 1u ? 0u : i]...);
}

} // namespace detail_rng

/// Sample scalar or parameter-broadcasted N-D DOUBLE random variates from `RngContext`.
template <typename SampleFn, typename... Params>
    requires (sizeof...(Params) >= 1u)
[[nodiscard]] inline Value sampleRngSameNumel(RngContext &rng, SampleFn sampleScalar,
                                              keel::ArrayRef<Value> sizeArgs,
                                              keel::Allocator *mr,
                                              keel::StringRef fn,
                                              const Params &... params)
{
    const Value *pv[sizeof...(Params)] = {&params...};
    const keel::usize numels[sizeof...(Params)] = {params.numel()...};
    bool allScalar = true;
    keel::usize nMax = 0u;
    const Value *ref = pv[0];
    for (keel::usize k = 0u; k < sizeof...(Params); ++k) {
        if (!pv[k]->isNumeric() && !pv[k]->isLogical()) {
            throw Error(keel::format("{}: parameters must be numeric", fn),
                        0, 0, fn, "", keel::format("numkit:{}:type", fn));
        }
        if (numels[k] != 1u) allScalar = false;
        if (numels[k] > nMax) {
            nMax = numels[k];
            ref = pv[k];
        }
    }
    if (allScalar && sizeArgs.empty())
        return Value::scalar(sampleScalar(rng, params.toScalar()...), mr);

    if (sizeArgs.empty()) {
        for (keel::usize k = 0u; k < sizeof...(Params); ++k) {
            if (numels[k] == 0u)
                return Value::forDims(pv[k]->dims(), ValueType::DOUBLE, mr);
        }
    }

    Dims targetDims = ref->dims();
    if (!sizeArgs.empty()) {
        const auto parsed = parseRngDims(sizeArgs, fn, mr);
        targetDims = Dims(parsed.data(), keel::as<keel::i32>(parsed.size()));
    }
    const keel::usize total = targetDims.numel();
    for (keel::usize k = 0u; k < sizeof...(Params); ++k) {
        if (numels[k] != 1u && numels[k] != total) {
            throw Error(keel::format("{}: Non-scalar arguments must match in size.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:size", fn));
        }
    }

    Value out = Value::forDimsUninit(targetDims, ValueType::DOUBLE, mr);
    if (total == 0u) return out;
    keel::f64 *od = out.doubleDataMut();
    if (allScalar) {
        auto packAndFill = [&](auto... scalars) {
            for (keel::usize i = 0u; i < total; ++i)
                od[i] = sampleScalar(rng, scalars...);
        };
        packAndFill(params.toScalar()...);
        return out;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *ptrs[sizeof...(Params)] = {params.viewDouble(scratch).data()...};
    detail_rng::fillRngSampleTuple<sizeof...(Params)>(
        rng, sampleScalar, ptrs, numels, od, total, detail_transform::MakeIdxSeq<sizeof...(Params)>{});
    return out;
}

} // namespace numkit::ops
