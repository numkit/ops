// toolboxes/builtin/src/math/elementary/backends/abs_highway.cpp
//
// Highway dynamic-dispatch version of abs(). This file is re-included
// by <hwy/foreach_target.h> once per SIMD target; the per-target copy
// lives inside numkit::builtin::HWY_NAMESPACE, and the final
// HWY_ONCE pass at the bottom publishes the single external abs().
// See abs_portable.cpp for the scalar reference.

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/math.h>
#include <numkit/builtin/elfun.hpp>

#include <numkit/value/value.hpp>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/value/error.hpp>

#include <numkit/ops/helpers.hpp>


#include <hwy/cache_control.h>

// â”€â”€ Highway dynamic-dispatch boilerplate â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "builtin/elfun/abs_highway.cpp"
#include <hwy/foreach_target.h>   // includes this file once per target
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace numkit::builtin {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Per-target hot loop. Only operates on raw double buffers; the Value
// plumbing (complex / scalar / shape preservation) lives outside the
// target namespace because it doesn't benefit from vectorisation.
//
// Uses the same head/body/tail NT-store pattern as the binary ops in
// binary_ops_highway.cpp â€” see the comment block there for the
// rationale. abs is also a write-once-discard-rest pattern at large N
// so the cache-bypass payoff is similar.
void AbsLoop(const keel::f64 *HWY_RESTRICT in, keel::f64 *HWY_RESTRICT out, keel::usize n)
{
    const hn::ScalableTag<keel::f64> d;
    const keel::usize N           = hn::Lanes(d);
    const keel::usize align_bytes = N * sizeof(keel::f64);

    keel::usize i = 0;
    const auto addr = reinterpret_cast<keel::usize>(out);
    const auto rem  = addr % align_bytes;
    const keel::usize head = (rem == 0) ? 0
                                        : keel::min<keel::usize>((align_bytes - rem) / sizeof(keel::f64), n);
    for (keel::usize k = 0; k < head; ++k, ++i)
        out[i] = keel::abs(in[i]);

    // 4Ã— unrolled body â€” independent loads + ops + Stream stores.
    const keel::usize step4 = 4 * N;
    for (; i + step4 <= n; i += step4) {
        hn::Stream(hn::Abs(hn::LoadU(d, in + i + 0 * N)), d, out + i + 0 * N);
        hn::Stream(hn::Abs(hn::LoadU(d, in + i + 1 * N)), d, out + i + 1 * N);
        hn::Stream(hn::Abs(hn::LoadU(d, in + i + 2 * N)), d, out + i + 2 * N);
        hn::Stream(hn::Abs(hn::LoadU(d, in + i + 3 * N)), d, out + i + 3 * N);
    }
    for (; i + N <= n; i += N)
        hn::Stream(hn::Abs(hn::LoadU(d, in + i)), d, out + i);
    for (; i < n; ++i)
        out[i] = keel::abs(in[i]);
    // FlushStream issued once at the dispatcher level (see abs() below).
}

} // namespace HWY_NAMESPACE
} // namespace numkit::builtin
HWY_AFTER_NAMESPACE();

// â”€â”€ Single external definition (only compiled on the final pass) â”€â”€â”€â”€â”€â”€â”€â”€
#if HWY_ONCE

namespace numkit::builtin {

HWY_EXPORT(AbsLoop);

Value abs(const Value &x, Value *hint, keel::Allocator *mr)
{
    // Integer types keep their class and saturate (abs(int8(-128))=127 int8).
    if (isIntegerType(x.type()))
        return absIntegerSaturate(x, mr);
    // Complex goes through scalar std::abs(Complex) â€” SIMD double-lane
    // implementations don't help here (sqrt of sum-of-squares with
    // cancellation pitfalls). Keep the reference path for correctness.
    if (x.isComplex()) {
        if (x.isSingleComplex()) {
            auto r = createLikeUninit(x, ValueType::SINGLE, mr);
            keel::f32 *dst = r.singleDataMut();
            for (keel::usize i = 0; i < x.numel(); ++i)
                dst[i] = keel::as<keel::f32>(keel::abs(x.complexData()[i]));
            return r;
        }
        if (x.isScalar())
            return Value::scalar(keel::abs(x.toComplex()), mr);
        auto r = createLikeUninit(x, ValueType::DOUBLE, mr);
        const keel::c64 *src = x.complexData();
        keel::f64 *dst = r.doubleDataMut();
        const keel::usize n = x.numel();
        for (keel::usize i = 0; i < n; ++i)
            dst[i] = keel::abs(src[i]);
        return r;
    }

    // Single stays single (scalar and matrix â€” the matrix path used to
    // throw "Not a double array"; bugs/opened â†’ closed
    // runtime/abs-single-matrix.md). Memory-bound loop; no SIMD payoff.
    if (x.type() == ValueType::SINGLE) {
        Value r = createLike(x, ValueType::SINGLE, mr);
        const keel::f32 *in = x.singleData();
        keel::f32 *out = r.singleDataMut();
        for (keel::usize i = 0; i < x.numel(); ++i)
            out[i] = keel::abs(in[i]);
        return r;
    }
    // Logical / char widen to double (char codes), like the reference.
    if (x.type() == ValueType::LOGICAL || x.type() == ValueType::CHAR) {
        Value r = createLike(x, ValueType::DOUBLE, mr);
        keel::f64 *out = r.doubleDataMut();
        if (x.type() == ValueType::LOGICAL) {
            const auto *in = x.logicalData();
            for (keel::usize i = 0; i < x.numel(); ++i)
                out[i] = in[i] ? 1.0 : 0.0;
        } else {
            const auto *in = x.charData();
            for (keel::usize i = 0; i < x.numel(); ++i)
                out[i] = keel::as<keel::f64>(
                    keel::as<keel::u8>(in[i]));
        }
        return r;
    }

    if (x.isScalar())
        return Value::scalar(keel::abs(x.toScalar()), mr);

    // Output-reuse fast path: caller-provided hint is a heap double of
    // matching shape with unique ownership â€” steal its buffer instead
    // of allocating fresh. Skips the per-call N-element mr that
    // dominates at large N (1.8 ms at N=1M vs 0.5 ms for the kernel).
    Value r;
    if (hint && hint->isHeapDouble() && hint->heapRefCount() == 1
        && hint->dims() == x.dims()) {
        r = keel::move(*hint);
    } else {
        r = createLikeUninit(x, ValueType::DOUBLE, mr);
    }
    const keel::f64 *in  = x.doubleData();
    keel::f64       *out = r.doubleDataMut();
    numkit::detail::parallel_for(x.numel(), numkit::detail::kCheapElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            HWY_DYNAMIC_DISPATCH(AbsLoop)(in + s, out + s, e - s);
        }, numkit::detail::kElementwiseMaxWorkers);
    hwy::FlushStream();   // single sfence after all NT-store chunks
    return r;
}

} // namespace numkit::builtin

#endif // HWY_ONCE
