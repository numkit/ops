// ops/src/kernels/compare_portable.cpp
//
// Scalar reference implementation of the relational comparison fast path,
// compiled when `NUMKIT_WITH_SIMD=OFF`. Shares the dispatch contract of
// `compare_highway.cpp` via `numkit/ops/compare.hpp`.

#include <keel/core.h>
#include <numkit/ops/compare.hpp>
#include <numkit/ops/value_factory.hpp>
#include <numkit/value/value.hpp>

namespace numkit::ops {
namespace {

using detail::CmpKind;
using detail::compatibleShape;
using detail::flipCmp;
using detail::isRealComparable;
using detail::isSupportedScalar;
using detail::isU8Like;
using detail::u8LikeData;

template <typename T>
bool evalCmp(CmpKind op, T x, T y) noexcept
{
    switch (op) {
    case CmpKind::Eq: return x == y;
    case CmpKind::Ne: return x != y;
    case CmpKind::Lt: return x <  y;
    case CmpKind::Gt: return x >  y;
    case CmpKind::Le: return x <= y;
    case CmpKind::Ge: return x >= y;
    }
    return false;
}

Value runArrayVsScalar(CmpKind op, const Value &arr, const Value &scl, keel::Allocator *mr)
{
    keel::f64 s = 0.0;
    if (!isSupportedScalar(scl, s))
        return Value{};

    const keel::usize n = arr.numel();
    if (arr.type() == ValueType::DOUBLE) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        const keel::f64 *pa = arr.doubleData();
        keel::u8 *out = r.logicalDataMut();
        for (keel::usize i = 0; i < n; ++i) out[i] = evalCmp(op, pa[i], s) ? 1 : 0;
        return r;
    }
    if (arr.type() == ValueType::SINGLE) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        const keel::f32 *pa = arr.singleData();
        keel::u8 *out = r.logicalDataMut();
        for (keel::usize i = 0; i < n; ++i) out[i] = evalCmp(op, keel::as<keel::f64>(pa[i]), s) ? 1 : 0;
        return r;
    }
    if (isU8Like(arr)) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        const keel::u8 *pa = u8LikeData(arr);
        keel::u8 *out = r.logicalDataMut();
        for (keel::usize i = 0; i < n; ++i) out[i] = evalCmp(op, keel::as<keel::f64>(pa[i]), s) ? 1 : 0;
        return r;
    }
    if (arr.type() == ValueType::INT32) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        const keel::i32 *pa = arr.int32Data();
        keel::u8 *out = r.logicalDataMut();
        for (keel::usize i = 0; i < n; ++i) out[i] = evalCmp(op, keel::as<keel::f64>(pa[i]), s) ? 1 : 0;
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
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        const keel::f64 *pa = a.doubleData();
        const keel::f64 *pb = b.doubleData();
        keel::u8 *out = r.logicalDataMut();
        for (keel::usize i = 0; i < n; ++i) out[i] = evalCmp(op, pa[i], pb[i]) ? 1 : 0;
        return r;
    }
    if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        const keel::f32 *pa = a.singleData();
        const keel::f32 *pb = b.singleData();
        keel::u8 *out = r.logicalDataMut();
        for (keel::usize i = 0; i < n; ++i) out[i] = evalCmp(op, pa[i], pb[i]) ? 1 : 0;
        return r;
    }
    if (isU8Like(a) && isU8Like(b)) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        const keel::u8 *pa = u8LikeData(a);
        const keel::u8 *pb = u8LikeData(b);
        keel::u8 *out = r.logicalDataMut();
        for (keel::usize i = 0; i < n; ++i) out[i] = evalCmp(op, pa[i], pb[i]) ? 1 : 0;
        return r;
    }
    if (a.type() == ValueType::INT32 && b.type() == ValueType::INT32) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        const keel::i32 *pa = a.int32Data();
        const keel::i32 *pb = b.int32Data();
        keel::u8 *out = r.logicalDataMut();
        for (keel::usize i = 0; i < n; ++i) out[i] = evalCmp(op, pa[i], pb[i]) ? 1 : 0;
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
