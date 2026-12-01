// ops/src/kernels/compare_highway.cpp
//
// Highway dynamic-dispatch SIMD relational comparisons (`==`, `~=`, `<`, `>`,
// `<=`, `>=`) for 1D..ND contiguous arrays and scalar broadcasts across
// `DOUBLE`, `SINGLE`, `UINT8`, `LOGICAL`, and `INT32`.
//
// Outputs 1 LOGICAL byte (0 or 1) per element directly via SIMD mask
// demotion/packing without stack-spilled bit extraction, allocating the
// uninitialized output buffer from the caller's `keel::Allocator *mr`.

#include <keel/algo.h>
#include <keel/core.h>
#include <keel/math.h>
#include <numkit/ops/compare.hpp>
#include <numkit/ops/value_factory.hpp>
#include <numkit/value/value.hpp>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "compare_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace numkit::ops {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// IEEE-correct `!=` for floating-point SIMD: `Eq` is ordered (false when
// either lane is NaN), so `Not(Eq(a, b))` yields true for NaN-vs-anything.
#define NUMKIT_FP_EQ(a, b) hn::Eq((a), (b))
#define NUMKIT_FP_NE(a, b) hn::Not(hn::Eq((a), (b)))
#define NUMKIT_FP_LT(a, b) hn::Lt((a), (b))
#define NUMKIT_FP_GT(a, b) hn::Gt((a), (b))
#define NUMKIT_FP_LE(a, b) hn::Le((a), (b))
#define NUMKIT_FP_GE(a, b) hn::Ge((a), (b))

// Exact integer comparisons built from Eq / Lt / Gt / Not.
#define NUMKIT_INT_EQ(a, b) hn::Eq((a), (b))
#define NUMKIT_INT_NE(a, b) hn::Not(hn::Eq((a), (b)))
#define NUMKIT_INT_LT(a, b) hn::Lt((a), (b))
#define NUMKIT_INT_GT(a, b) hn::Gt((a), (b))
#define NUMKIT_INT_LE(a, b) hn::Not(hn::Gt((a), (b)))
#define NUMKIT_INT_GE(a, b) hn::Not(hn::Lt((a), (b)))

#if HWY_TARGET != HWY_SCALAR
template <class D64>
HWY_INLINE void storeMask4xF64(D64 d, hn::Mask<D64> m0, hn::Mask<D64> m1,
                               hn::Mask<D64> m2, hn::Mask<D64> m3,
                               keel::u8 *HWY_RESTRICT out)
{
    const hn::Repartition<keel::i32, D64> di32;
    const hn::Repartition<keel::i16, decltype(di32)> di16;
    const hn::Rebind<keel::u8, decltype(di16)> du8;
    const auto b0 = hn::BitCast(di32, hn::VecFromMask(d, m0));
    const auto b1 = hn::BitCast(di32, hn::VecFromMask(d, m1));
    const auto b2 = hn::BitCast(di32, hn::VecFromMask(d, m2));
    const auto b3 = hn::BitCast(di32, hn::VecFromMask(d, m3));
    const auto v32_0 = hn::ConcatEven(di32, b1, b0);
    const auto v32_1 = hn::ConcatEven(di32, b3, b2);
    const auto v16 = hn::And(hn::OrderedDemote2To(di16, v32_0, v32_1),
                             hn::Set(di16, keel::i16{1}));
    hn::StoreU(hn::DemoteTo(du8, v16), du8, out);
}

template <class D32>
HWY_INLINE void storeMask4x32(D32 /*d*/, hn::Mask<D32> m0, hn::Mask<D32> m1,
                              hn::Mask<D32> m2, hn::Mask<D32> m3,
                              keel::u8 *HWY_RESTRICT out)
{
    const hn::Rebind<keel::i32, D32> di32;
    const hn::Repartition<keel::i16, decltype(di32)> di16;
    const hn::Repartition<keel::u8, decltype(di16)> du8;
    const auto one32 = hn::Set(di32, keel::i32{1});
    const auto v0 = hn::IfThenElseZero(hn::RebindMask(di32, m0), one32);
    const auto v1 = hn::IfThenElseZero(hn::RebindMask(di32, m1), one32);
    const auto v2 = hn::IfThenElseZero(hn::RebindMask(di32, m2), one32);
    const auto v3 = hn::IfThenElseZero(hn::RebindMask(di32, m3), one32);
    const auto p01 = hn::OrderedDemote2To(di16, v0, v1);
    const auto p23 = hn::OrderedDemote2To(di16, v2, v3);
    hn::StoreU(hn::OrderedDemote2To(du8, p01, p23), du8, out);
}
#endif

// ── f64 kernels (SV normalized to VS via flipCmp) ────────────────────────

#if HWY_TARGET != HWY_SCALAR
#define NUMKIT_F64_VEC_BODY_VV(CMP_EXPR)                                        \
    for (; i + 4 * N <= n; i += 4 * N) {                                        \
        const auto m0 = CMP_EXPR(hn::LoadU(d, a + i),         hn::LoadU(d, b + i));         \
        const auto m1 = CMP_EXPR(hn::LoadU(d, a + i + N),     hn::LoadU(d, b + i + N));     \
        const auto m2 = CMP_EXPR(hn::LoadU(d, a + i + 2 * N), hn::LoadU(d, b + i + 2 * N)); \
        const auto m3 = CMP_EXPR(hn::LoadU(d, a + i + 3 * N), hn::LoadU(d, b + i + 3 * N)); \
        storeMask4xF64(d, m0, m1, m2, m3, out + i);                             \
    }
#define NUMKIT_F64_VEC_BODY_VS(CMP_EXPR)                                        \
    for (; i + 4 * N <= n; i += 4 * N) {                                        \
        const auto m0 = CMP_EXPR(hn::LoadU(d, a + i),         sv);              \
        const auto m1 = CMP_EXPR(hn::LoadU(d, a + i + N),     sv);              \
        const auto m2 = CMP_EXPR(hn::LoadU(d, a + i + 2 * N), sv);              \
        const auto m3 = CMP_EXPR(hn::LoadU(d, a + i + 3 * N), sv);              \
        storeMask4xF64(d, m0, m1, m2, m3, out + i);                             \
    }
#else
#define NUMKIT_F64_VEC_BODY_VV(CMP_EXPR) (void)d; (void)N;
#define NUMKIT_F64_VEC_BODY_VS(CMP_EXPR) (void)d; (void)N; (void)sv;
#endif

#define NUMKIT_CMP_F64_LOOP(NAME, CMP_EXPR, SCALAR_OP)                          \
    void NAME##F64VV(const keel::f64 *HWY_RESTRICT a,                           \
                     const keel::f64 *HWY_RESTRICT b,                           \
                     keel::u8 *HWY_RESTRICT out, keel::usize n)                 \
    {                                                                           \
        const hn::ScalableTag<keel::f64> d;                                     \
        const keel::usize N = hn::Lanes(d);                                     \
        keel::usize i = 0;                                                      \
        NUMKIT_F64_VEC_BODY_VV(CMP_EXPR)                                        \
        for (; i < n; ++i)                                                      \
            out[i] = (a[i] SCALAR_OP b[i]) ? 1 : 0;                             \
    }                                                                           \
    void NAME##F64VS(const keel::f64 *HWY_RESTRICT a, keel::f64 s,              \
                     keel::u8 *HWY_RESTRICT out, keel::usize n)                 \
    {                                                                           \
        const hn::ScalableTag<keel::f64> d;                                     \
        const keel::usize N = hn::Lanes(d);                                     \
        const auto sv = hn::Set(d, s);                                          \
        keel::usize i = 0;                                                      \
        NUMKIT_F64_VEC_BODY_VS(CMP_EXPR)                                        \
        for (; i < n; ++i)                                                      \
            out[i] = (a[i] SCALAR_OP s) ? 1 : 0;                                \
    }

NUMKIT_CMP_F64_LOOP(Eq, NUMKIT_FP_EQ, ==)
NUMKIT_CMP_F64_LOOP(Ne, NUMKIT_FP_NE, !=)
NUMKIT_CMP_F64_LOOP(Lt, NUMKIT_FP_LT, < )
NUMKIT_CMP_F64_LOOP(Gt, NUMKIT_FP_GT, > )
NUMKIT_CMP_F64_LOOP(Le, NUMKIT_FP_LE, <=)
NUMKIT_CMP_F64_LOOP(Ge, NUMKIT_FP_GE, >=)

// ── 32-bit lane kernels (f32 and i32) ────────────────────────────────────

#if HWY_TARGET != HWY_SCALAR
#define NUMKIT_32_VEC_BODY_VV(CMP_EXPR)                                         \
    for (; i + 4 * N <= n; i += 4 * N) {                                        \
        const auto m0 = CMP_EXPR(hn::LoadU(d, a + i),         hn::LoadU(d, b + i));         \
        const auto m1 = CMP_EXPR(hn::LoadU(d, a + i + N),     hn::LoadU(d, b + i + N));     \
        const auto m2 = CMP_EXPR(hn::LoadU(d, a + i + 2 * N), hn::LoadU(d, b + i + 2 * N)); \
        const auto m3 = CMP_EXPR(hn::LoadU(d, a + i + 3 * N), hn::LoadU(d, b + i + 3 * N)); \
        storeMask4x32(d, m0, m1, m2, m3, out + i);                              \
    }
#define NUMKIT_32_VEC_BODY_VS(CMP_EXPR)                                         \
    for (; i + 4 * N <= n; i += 4 * N) {                                        \
        const auto m0 = CMP_EXPR(hn::LoadU(d, a + i),         sv);              \
        const auto m1 = CMP_EXPR(hn::LoadU(d, a + i + N),     sv);              \
        const auto m2 = CMP_EXPR(hn::LoadU(d, a + i + 2 * N), sv);              \
        const auto m3 = CMP_EXPR(hn::LoadU(d, a + i + 3 * N), sv);              \
        storeMask4x32(d, m0, m1, m2, m3, out + i);                              \
    }
#else
#define NUMKIT_32_VEC_BODY_VV(CMP_EXPR)
#define NUMKIT_32_VEC_BODY_VS(CMP_EXPR)
#endif

#define NUMKIT_CMP_32_LOOP(NAME, SUFFIX, CTYPE, CMP_EXPR, SCALAR_OP)            \
    void NAME##SUFFIX##VV(const CTYPE *HWY_RESTRICT a,                          \
                          const CTYPE *HWY_RESTRICT b,                          \
                          keel::u8 *HWY_RESTRICT out, keel::usize n)            \
    {                                                                           \
        const hn::ScalableTag<CTYPE> d;                                         \
        const hn::Rebind<keel::i32, decltype(d)> di32;                          \
        const hn::Rebind<keel::u8, decltype(d)> du8;                            \
        const auto one32 = hn::Set(di32, keel::i32{1});                         \
        const keel::usize N = hn::Lanes(d);                                     \
        keel::usize i = 0;                                                      \
        NUMKIT_32_VEC_BODY_VV(CMP_EXPR)                                         \
        for (; i + N <= n; i += N) {                                            \
            const auto m = CMP_EXPR(hn::LoadU(d, a + i), hn::LoadU(d, b + i));  \
            const auto v = hn::IfThenElseZero(hn::RebindMask(di32, m), one32);  \
            hn::StoreU(hn::DemoteTo(du8, v), du8, out + i);                     \
        }                                                                       \
        for (; i < n; ++i)                                                      \
            out[i] = (a[i] SCALAR_OP b[i]) ? 1 : 0;                             \
    }                                                                           \
    void NAME##SUFFIX##VS(const CTYPE *HWY_RESTRICT a, CTYPE s,                 \
                          keel::u8 *HWY_RESTRICT out, keel::usize n)            \
    {                                                                           \
        const hn::ScalableTag<CTYPE> d;                                         \
        const hn::Rebind<keel::i32, decltype(d)> di32;                          \
        const hn::Rebind<keel::u8, decltype(d)> du8;                            \
        const auto one32 = hn::Set(di32, keel::i32{1});                         \
        const keel::usize N = hn::Lanes(d);                                     \
        const auto sv = hn::Set(d, s);                                          \
        keel::usize i = 0;                                                      \
        NUMKIT_32_VEC_BODY_VS(CMP_EXPR)                                         \
        for (; i + N <= n; i += N) {                                            \
            const auto m = CMP_EXPR(hn::LoadU(d, a + i), sv);                   \
            const auto v = hn::IfThenElseZero(hn::RebindMask(di32, m), one32);  \
            hn::StoreU(hn::DemoteTo(du8, v), du8, out + i);                     \
        }                                                                       \
        for (; i < n; ++i)                                                      \
            out[i] = (a[i] SCALAR_OP s) ? 1 : 0;                                \
    }

NUMKIT_CMP_32_LOOP(Eq, F32, keel::f32, NUMKIT_FP_EQ, ==)
NUMKIT_CMP_32_LOOP(Ne, F32, keel::f32, NUMKIT_FP_NE, !=)
NUMKIT_CMP_32_LOOP(Lt, F32, keel::f32, NUMKIT_FP_LT, < )
NUMKIT_CMP_32_LOOP(Gt, F32, keel::f32, NUMKIT_FP_GT, > )
NUMKIT_CMP_32_LOOP(Le, F32, keel::f32, NUMKIT_FP_LE, <=)
NUMKIT_CMP_32_LOOP(Ge, F32, keel::f32, NUMKIT_FP_GE, >=)

NUMKIT_CMP_32_LOOP(Eq, I32, keel::i32, NUMKIT_INT_EQ, ==)
NUMKIT_CMP_32_LOOP(Ne, I32, keel::i32, NUMKIT_INT_NE, !=)
NUMKIT_CMP_32_LOOP(Lt, I32, keel::i32, NUMKIT_INT_LT, < )
NUMKIT_CMP_32_LOOP(Gt, I32, keel::i32, NUMKIT_INT_GT, > )
NUMKIT_CMP_32_LOOP(Le, I32, keel::i32, NUMKIT_INT_LE, <=)
NUMKIT_CMP_32_LOOP(Ge, I32, keel::i32, NUMKIT_INT_GE, >=)

// ── u8 kernels (UINT8 and LOGICAL) ───────────────────────────────────────

#define NUMKIT_CMP_U8_LOOP(NAME, CMP_EXPR, SCALAR_OP)                           \
    void NAME##U8VV(const keel::u8 *HWY_RESTRICT a,                             \
                    const keel::u8 *HWY_RESTRICT b,                             \
                    keel::u8 *HWY_RESTRICT out, keel::usize n)                  \
    {                                                                           \
        const hn::ScalableTag<keel::u8> d;                                      \
        const auto one = hn::Set(d, keel::u8{1});                               \
        const keel::usize N = hn::Lanes(d);                                     \
        keel::usize i = 0;                                                      \
        for (; i + N <= n; i += N) {                                            \
            const auto m = CMP_EXPR(hn::LoadU(d, a + i), hn::LoadU(d, b + i));  \
            hn::StoreU(hn::IfThenElseZero(m, one), d, out + i);                 \
        }                                                                       \
        for (; i < n; ++i)                                                      \
            out[i] = (a[i] SCALAR_OP b[i]) ? 1 : 0;                             \
    }                                                                           \
    void NAME##U8VS(const keel::u8 *HWY_RESTRICT a, keel::u8 s,                 \
                    keel::u8 *HWY_RESTRICT out, keel::usize n)                  \
    {                                                                           \
        const hn::ScalableTag<keel::u8> d;                                      \
        const auto one = hn::Set(d, keel::u8{1});                               \
        const auto sv = hn::Set(d, s);                                          \
        const keel::usize N = hn::Lanes(d);                                     \
        keel::usize i = 0;                                                      \
        for (; i + N <= n; i += N) {                                            \
            const auto m = CMP_EXPR(hn::LoadU(d, a + i), sv);                   \
            hn::StoreU(hn::IfThenElseZero(m, one), d, out + i);                 \
        }                                                                       \
        for (; i < n; ++i)                                                      \
            out[i] = (a[i] SCALAR_OP s) ? 1 : 0;                                \
    }

NUMKIT_CMP_U8_LOOP(Eq, NUMKIT_INT_EQ, ==)
NUMKIT_CMP_U8_LOOP(Ne, NUMKIT_INT_NE, !=)
NUMKIT_CMP_U8_LOOP(Lt, NUMKIT_INT_LT, < )
NUMKIT_CMP_U8_LOOP(Gt, NUMKIT_INT_GT, > )
NUMKIT_CMP_U8_LOOP(Le, NUMKIT_INT_LE, <=)
NUMKIT_CMP_U8_LOOP(Ge, NUMKIT_INT_GE, >=)

#undef NUMKIT_CMP_U8_LOOP
#undef NUMKIT_CMP_32_LOOP
#undef NUMKIT_32_VEC_BODY_VV
#undef NUMKIT_32_VEC_BODY_VS
#undef NUMKIT_CMP_F64_LOOP
#undef NUMKIT_F64_VEC_BODY_VV
#undef NUMKIT_F64_VEC_BODY_VS
#undef NUMKIT_INT_GE
#undef NUMKIT_INT_LE
#undef NUMKIT_INT_GT
#undef NUMKIT_INT_LT
#undef NUMKIT_INT_NE
#undef NUMKIT_INT_EQ
#undef NUMKIT_FP_GE
#undef NUMKIT_FP_LE
#undef NUMKIT_FP_GT
#undef NUMKIT_FP_LT
#undef NUMKIT_FP_NE
#undef NUMKIT_FP_EQ

} // namespace HWY_NAMESPACE
} // namespace numkit::ops
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace numkit::ops {

#define NUMKIT_EXPORT_TYPE(SUFFIX) \
    HWY_EXPORT(Eq##SUFFIX##VV);    \
    HWY_EXPORT(Eq##SUFFIX##VS);    \
    HWY_EXPORT(Ne##SUFFIX##VV);    \
    HWY_EXPORT(Ne##SUFFIX##VS);    \
    HWY_EXPORT(Lt##SUFFIX##VV);    \
    HWY_EXPORT(Lt##SUFFIX##VS);    \
    HWY_EXPORT(Gt##SUFFIX##VV);    \
    HWY_EXPORT(Gt##SUFFIX##VS);    \
    HWY_EXPORT(Le##SUFFIX##VV);    \
    HWY_EXPORT(Le##SUFFIX##VS);    \
    HWY_EXPORT(Ge##SUFFIX##VV);    \
    HWY_EXPORT(Ge##SUFFIX##VS);

NUMKIT_EXPORT_TYPE(F64)
NUMKIT_EXPORT_TYPE(F32)
NUMKIT_EXPORT_TYPE(I32)
NUMKIT_EXPORT_TYPE(U8)

#undef NUMKIT_EXPORT_TYPE

namespace {

using detail::CmpKind;
using detail::compatibleShape;
using detail::flipCmp;
using detail::isRealComparable;
using detail::isSupportedScalar;
using detail::isU8Like;
using detail::u8LikeData;

#define NUMKIT_DEFINE_RUN_DISPATCH(SUFFIX, CTYPE)                               \
    void run##SUFFIX##VV(CmpKind op, const CTYPE *a, const CTYPE *b,            \
                         keel::u8 *out, keel::usize n)                          \
    {                                                                           \
        switch (op) {                                                           \
        case CmpKind::Eq: HWY_DYNAMIC_DISPATCH(Eq##SUFFIX##VV)(a, b, out, n); break; \
        case CmpKind::Ne: HWY_DYNAMIC_DISPATCH(Ne##SUFFIX##VV)(a, b, out, n); break; \
        case CmpKind::Lt: HWY_DYNAMIC_DISPATCH(Lt##SUFFIX##VV)(a, b, out, n); break; \
        case CmpKind::Gt: HWY_DYNAMIC_DISPATCH(Gt##SUFFIX##VV)(a, b, out, n); break; \
        case CmpKind::Le: HWY_DYNAMIC_DISPATCH(Le##SUFFIX##VV)(a, b, out, n); break; \
        case CmpKind::Ge: HWY_DYNAMIC_DISPATCH(Ge##SUFFIX##VV)(a, b, out, n); break; \
        }                                                                       \
    }                                                                           \
    void run##SUFFIX##VS(CmpKind op, const CTYPE *a, CTYPE s,                   \
                         keel::u8 *out, keel::usize n)                          \
    {                                                                           \
        switch (op) {                                                           \
        case CmpKind::Eq: HWY_DYNAMIC_DISPATCH(Eq##SUFFIX##VS)(a, s, out, n); break; \
        case CmpKind::Ne: HWY_DYNAMIC_DISPATCH(Ne##SUFFIX##VS)(a, s, out, n); break; \
        case CmpKind::Lt: HWY_DYNAMIC_DISPATCH(Lt##SUFFIX##VS)(a, s, out, n); break; \
        case CmpKind::Gt: HWY_DYNAMIC_DISPATCH(Gt##SUFFIX##VS)(a, s, out, n); break; \
        case CmpKind::Le: HWY_DYNAMIC_DISPATCH(Le##SUFFIX##VS)(a, s, out, n); break; \
        case CmpKind::Ge: HWY_DYNAMIC_DISPATCH(Ge##SUFFIX##VS)(a, s, out, n); break; \
        }                                                                       \
    }

NUMKIT_DEFINE_RUN_DISPATCH(F64, keel::f64)
NUMKIT_DEFINE_RUN_DISPATCH(F32, keel::f32)
NUMKIT_DEFINE_RUN_DISPATCH(U8,  keel::u8)
NUMKIT_DEFINE_RUN_DISPATCH(I32, keel::i32)

#undef NUMKIT_DEFINE_RUN_DISPATCH

// Exact comparison of an integer array `x` in [T::kMin, T::kMax] against an
// IEEE-754 f64 scalar `s` (handles NaN, +/-Inf, out-of-range, and fractional s).
template <typename IntT, typename RunVS>
void runIntVsDoubleScalar(CmpKind op, const IntT *a, keel::f64 s,
                          keel::u8 *out, keel::usize n, RunVS runVS)
{
    if (keel::is_nan(s)) {
        keel::fill_n(out, n, (op == CmpKind::Ne) ? keel::u8{1} : keel::u8{0});
        return;
    }
    constexpr keel::f64 kMinD = keel::as<keel::f64>(keel::Limits<IntT>::kMin);
    constexpr keel::f64 kMaxD = keel::as<keel::f64>(keel::Limits<IntT>::kMax);

    switch (op) {
    case CmpKind::Eq:
    case CmpKind::Ne:
        if (s < kMinD || s > kMaxD || keel::floor(s) != s) {
            keel::fill_n(out, n, (op == CmpKind::Ne) ? keel::u8{1} : keel::u8{0});
            return;
        }
        runVS(op, a, static_cast<IntT>(s), out, n);
        return;
    case CmpKind::Lt:
    case CmpKind::Ge: {
        // x < s  <=>  x <= ceil(s) - 1  for integer x.
        const bool isLt = (op == CmpKind::Lt);
        if (s <= kMinD) {
            keel::fill_n(out, n, isLt ? keel::u8{0} : keel::u8{1});
            return;
        }
        if (s > kMaxD) {
            keel::fill_n(out, n, isLt ? keel::u8{1} : keel::u8{0});
            return;
        }
        const IntT thresh = static_cast<IntT>(keel::ceil(s) - 1.0);
        runVS(isLt ? CmpKind::Le : CmpKind::Gt, a, thresh, out, n);
        return;
    }
    case CmpKind::Le:
    case CmpKind::Gt: {
        // x <= s  <=>  x <= floor(s)  for integer x.
        const bool isLe = (op == CmpKind::Le);
        if (s < kMinD) {
            keel::fill_n(out, n, isLe ? keel::u8{0} : keel::u8{1});
            return;
        }
        if (s >= kMaxD) {
            keel::fill_n(out, n, isLe ? keel::u8{1} : keel::u8{0});
            return;
        }
        const IntT thresh = static_cast<IntT>(keel::floor(s));
        runVS(isLe ? CmpKind::Le : CmpKind::Gt, a, thresh, out, n);
        return;
    }
    }
}

Value runArrayVsScalar(CmpKind op, const Value &arr, const Value &scl, keel::Allocator *mr)
{
    keel::f64 s = 0.0;
    if (!isSupportedScalar(scl, s))
        return Value{};

    const keel::usize n = arr.numel();
    const ValueType at = arr.type();

    if (at == ValueType::DOUBLE) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        if (n > 0)
            runF64VS(op, arr.doubleData(), s, r.logicalDataMut(), n);
        return r;
    }
    if (at == ValueType::SINGLE) {
        if (scl.type() == ValueType::SINGLE) {
            auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
            if (n > 0)
                runF32VS(op, arr.singleData(), scl.singleData()[0], r.logicalDataMut(), n);
            return r;
        }
        const keel::f32 sf = keel::as<keel::f32>(s);
        if (keel::is_nan(s) || keel::as<keel::f64>(sf) == s) {
            auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
            if (n > 0)
                runF32VS(op, arr.singleData(), sf, r.logicalDataMut(), n);
            return r;
        }
        return Value{};
    }
    if (isU8Like(arr)) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        if (n > 0)
            runIntVsDoubleScalar(op, u8LikeData(arr), s, r.logicalDataMut(), n, runU8VS);
        return r;
    }
    if (at == ValueType::INT32) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        if (n > 0)
            runIntVsDoubleScalar(op, arr.int32Data(), s, r.logicalDataMut(), n, runI32VS);
        return r;
    }
    return Value{};
}

Value dispatchFast(CmpKind op, const Value &a, const Value &b, keel::Allocator *mr)
{
    if (!isRealComparable(a) || !isRealComparable(b))
        return Value{};
    if (!compatibleShape(a, b))
        return Value{};
    if (a.isScalar() && b.isScalar())
        return Value{};

    if (b.isScalar())
        return runArrayVsScalar(op, a, b, mr);
    if (a.isScalar())
        return runArrayVsScalar(flipCmp(op), b, a, mr);

    const keel::usize n = a.numel();
    const ValueType at = a.type();
    const ValueType bt = b.type();

    if (at == ValueType::DOUBLE && bt == ValueType::DOUBLE) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        if (n > 0)
            runF64VV(op, a.doubleData(), b.doubleData(), r.logicalDataMut(), n);
        return r;
    }
    if (at == ValueType::SINGLE && bt == ValueType::SINGLE) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        if (n > 0)
            runF32VV(op, a.singleData(), b.singleData(), r.logicalDataMut(), n);
        return r;
    }
    if (isU8Like(a) && isU8Like(b)) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        if (n > 0)
            runU8VV(op, u8LikeData(a), u8LikeData(b), r.logicalDataMut(), n);
        return r;
    }
    if (at == ValueType::INT32 && bt == ValueType::INT32) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        if (n > 0)
            runI32VV(op, a.int32Data(), b.int32Data(), r.logicalDataMut(), n);
        return r;
    }
    return Value{};
}

} // namespace

Value eqFast(const Value &a, const Value &b, keel::Allocator *mr) { return dispatchFast(CmpKind::Eq, a, b, mr); }
Value neFast(const Value &a, const Value &b, keel::Allocator *mr) { return dispatchFast(CmpKind::Ne, a, b, mr); }
Value ltFast(const Value &a, const Value &b, keel::Allocator *mr) { return dispatchFast(CmpKind::Lt, a, b, mr); }
Value gtFast(const Value &a, const Value &b, keel::Allocator *mr) { return dispatchFast(CmpKind::Gt, a, b, mr); }
Value leFast(const Value &a, const Value &b, keel::Allocator *mr) { return dispatchFast(CmpKind::Le, a, b, mr); }
Value geFast(const Value &a, const Value &b, keel::Allocator *mr) { return dispatchFast(CmpKind::Ge, a, b, mr); }

} // namespace numkit::ops
#endif // HWY_ONCE
