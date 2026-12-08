#include <keel/arena.h>
#include <keel/bits.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <numkit/builtin/ops.hpp>
#include <numkit/builtin/specfun.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/ops/helpers.hpp>

namespace numkit::builtin {

namespace {

inline keel::i64 toInt64(keel::f64 x) noexcept
{
    if (!keel::is_finite(x)) return 0;
    return keel::as<keel::i64>(keel::trunc(x));
}

template <typename T>
inline keel::u64 absToU64(T x) noexcept
{
    if constexpr (keel::IsUnsigned<T>) {
        return keel::as<keel::u64>(x);
    } else {
        const keel::i64 v = keel::as<keel::i64>(x);
        return (v < 0) ? (0ULL - keel::as<keel::u64>(v)) : keel::as<keel::u64>(v);
    }
}

inline keel::i32 clampIndexI32(keel::f64 v) noexcept
{
    if (!keel::is_finite(v)) return 0;
    const keel::f64 t = keel::trunc(v);
    if (t >= 65.0) return 65;
    if (t <= -65.0) return -65;
    return keel::as<keel::i32>(t);
}

ValueType pickIntMathType(const Value &a, const Value &b, const char *fn)
{
    const ValueType t0 = a.type(), t1 = b.type();
    const bool int0 = isIntegerType(t0), int1 = isIntegerType(t1);
    if (!int0 && !int1) return ValueType::DOUBLE;
    if (int0 && int1) {
        if (t0 != t1)
            throw Error(keel::format("{}: integer inputs must be the same class", fn),
                        0, 0, fn, "", keel::format("numkit:{}:mixedInt", fn));
        return t0;
    }
    if (int0) {
        if (t1 != ValueType::DOUBLE || !b.isScalar())
            throw Error(keel::format("{}: integer + non-scalar-double mix", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badMix", fn));
        return t0;
    }
    if (t0 != ValueType::DOUBLE || !a.isScalar())
        throw Error(keel::format("{}: integer + non-scalar-double mix", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badMix", fn));
    return t1;
}

template <typename Fn>
auto dispatchIntType(ValueType vt, Fn &&fn)
{
    switch (vt) {
    case ValueType::INT8:   return fn(keel::i8{});
    case ValueType::INT16:  return fn(keel::i16{});
    case ValueType::INT32:  return fn(keel::i32{});
    case ValueType::INT64:  return fn(keel::i64{});
    case ValueType::UINT8:  return fn(keel::u8{});
    case ValueType::UINT16: return fn(keel::u16{});
    case ValueType::UINT32: return fn(keel::u32{});
    case ValueType::UINT64: return fn(keel::u64{});
    default: throw Error("internal: expected integer ValueType");
    }
}

template <typename T>
Value makeTypedScalar(ValueType vt, T val, keel::Allocator *mr)
{
    if constexpr (keel::IsSame<T, keel::f64>) {
        return Value::scalar(val, mr);
    } else {
        auto r = Value::matrixUninit(1u, 1u, vt, mr);
        static_cast<T *>(r.rawDataMut())[0] = val;
        return r;
    }
}

template <typename T, typename Op>
Value applyValueAndIndex(const Value &a, const Value &idx, ValueType targetType,
                         const char *ctx, Op op, keel::Allocator *mr)
{
    if (a.isEmpty() || idx.isEmpty())
        return emptyResultForBinary(a, idx, targetType, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> av = keel::IsSame<T, keel::f64> ? a.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    const keel::ArrayRef<keel::f64> idxv = idx.viewDouble(scratch);
    auto readA = [&](keel::usize i) -> T {
        if constexpr (keel::IsSame<T, keel::f64>)
            return av[i];
        else
            return static_cast<const T *>(a.rawData())[i];
    };
    auto readIdx = [&](keel::usize i) -> keel::i32 {
        return clampIndexI32(idxv[i]);
    };

    if (a.isScalar() && idx.isScalar())
        return makeTypedScalar<T>(targetType, op(readA(0), readIdx(0)), mr);

    if (a.isScalar()) {
        auto r = createLikeUninit(idx, targetType, mr);
        T *dst = static_cast<T *>(r.rawDataMut());
        const T sa = readA(0);
        for (keel::usize i = 0; i < idx.numel(); ++i)
            dst[i] = op(sa, readIdx(i));
        return r;
    }
    if (idx.isScalar()) {
        auto r = createLikeUninit(a, targetType, mr);
        T *dst = static_cast<T *>(r.rawDataMut());
        const keel::i32 si = readIdx(0);
        for (keel::usize i = 0; i < a.numel(); ++i)
            dst[i] = op(readA(i), si);
        return r;
    }

    Dims outD;
    validateBroadcastDimsOrThrow(a, idx, outD, ctx);
    auto r = createForDimsUninit(outD, targetType, mr);
    T *dst = static_cast<T *>(r.rawDataMut());
    forEachNDPair(a.dims(), idx.dims(), outD, [&](keel::usize outIdx, keel::usize aOff, keel::usize bOff) {
        dst[outIdx] = op(readA(aOff), readIdx(bOff));
    });
    return r;
}

template <typename T>
inline T clampSigned(keel::i64 v) noexcept
{
    if constexpr (keel::IsSame<T, keel::f64>) {
        return keel::as<keel::f64>(v);
    } else {
        if (v > keel::Limits<T>::kMax) return keel::Limits<T>::kMax;
        if (v < keel::Limits<T>::kMin) return keel::Limits<T>::kMin;
        return static_cast<T>(v);
    }
}

template <typename T>
void computeExtGcdOutputs(const Value &a, const Value &b, ValueType targetType,
                          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool sameT = (!keel::IsSame<T, keel::f64>);
    const keel::ArrayRef<keel::f64> av = (sameT && a.type() == targetType) ? keel::ArrayRef<keel::f64>{} : a.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> bv = (sameT && b.type() == targetType) ? keel::ArrayRef<keel::f64>{} : b.viewDouble(scratch);
    auto readI64 = [](const Value &src, ValueType tgt, const keel::ArrayRef<keel::f64> &dv, keel::usize i) -> keel::i64 {
        if constexpr (!keel::IsSame<T, keel::f64>) {
            if (src.type() == tgt)
                return keel::as<keel::i64>(static_cast<const T *>(src.rawData())[i]);
        } else {
            (void)src;
            (void)tgt;
        }
        return toInt64(dv[i]);
    };

    const bool wantV = outs.size() >= 3;
    if (a.isScalar() && b.isScalar()) {
        const keel::ExtGcd r = keel::ext_gcd(readI64(a, targetType, av, 0), readI64(b, targetType, bv, 0));
        outs[0] = makeTypedScalar<T>(targetType, clampSigned<T>(r.g), mr);
        outs[1] = makeTypedScalar<T>(targetType, clampSigned<T>(r.u), mr);
        if (wantV) outs[2] = makeTypedScalar<T>(targetType, clampSigned<T>(r.v), mr);
        return;
    }

    Dims outD;
    if (a.isScalar()) outD = b.dims();
    else if (b.isScalar()) outD = a.dims();
    else validateBroadcastDimsOrThrow(a, b, outD, "gcd");

    Value gOut = createForDimsUninit(outD, targetType, mr);
    Value uOut = createForDimsUninit(outD, targetType, mr);
    Value vOut = wantV ? createForDimsUninit(outD, targetType, mr) : Value();
    T *pg = static_cast<T *>(gOut.rawDataMut());
    T *pu = static_cast<T *>(uOut.rawDataMut());
    T *vp = wantV ? static_cast<T *>(vOut.rawDataMut()) : nullptr;

    auto writeAt = [&](keel::usize outIdx, keel::i64 avScalar, keel::i64 bvScalar) {
        const keel::ExtGcd r = keel::ext_gcd(avScalar, bvScalar);
        pg[outIdx] = clampSigned<T>(r.g);
        pu[outIdx] = clampSigned<T>(r.u);
        if (vp) vp[outIdx] = clampSigned<T>(r.v);
    };

    if (a.isScalar()) {
        const keel::i64 avScalar = readI64(a, targetType, av, 0);
        for (keel::usize i = 0; i < b.numel(); ++i) writeAt(i, avScalar, readI64(b, targetType, bv, i));
    } else if (b.isScalar()) {
        const keel::i64 bvScalar = readI64(b, targetType, bv, 0);
        for (keel::usize i = 0; i < a.numel(); ++i) writeAt(i, readI64(a, targetType, av, i), bvScalar);
    } else {
        forEachNDPair(a.dims(), b.dims(), outD, [&](keel::usize outIdx, keel::usize aOff, keel::usize bOff) {
            writeAt(outIdx, readI64(a, targetType, av, aOff), readI64(b, targetType, bv, bOff));
        });
    }
    outs[0] = keel::move(gOut);
    outs[1] = keel::move(uOut);
    if (wantV) outs[2] = keel::move(vOut);
}

template <typename IntOp, typename DblOp>
Value runBinaryIntOrDouble(const Value &a, const Value &b, const char *fn,
                           IntOp intOp, DblOp dblOp, keel::Allocator *mr)
{
    const ValueType rt = pickIntMathType(a, b, fn);
    if (rt == ValueType::DOUBLE)
        return elementwiseDouble(a, b, dblOp, mr);
    return dispatchIntType(rt, [&](auto tag) {
        using T = decltype(tag);
        return elementwiseTyped<T>(a, b, rt, [&](T x, T y) -> T { return intOp(x, y); }, mr);
    });
}

} // namespace

// ────────────────────────────────────────────────────────────────────
// gcd / lcm
// ────────────────────────────────────────────────────────────────────

Value gcd(const Value &a, const Value &b, keel::Allocator *mr)
{
    return runBinaryIntOrDouble(
        a, b, "gcd",
        []<typename T>(T x, T y) -> T {
            const keel::u64 g = keel::gcd(absToU64(x), absToU64(y));
            const keel::u64 cap = keel::as<keel::u64>(keel::Limits<T>::kMax);
            return static_cast<T>(g > cap ? cap : g);
        },
        [](keel::f64 xv, keel::f64 yv) {
            return keel::as<keel::f64>(keel::gcd(absToU64(toInt64(xv)), absToU64(toInt64(yv))));
        },
        mr);
}

void gcd(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (outs.size() == 1) {
        outs[0] = gcd(a, b, mr);
        return;
    }
    const ValueType rt = pickIntMathType(a, b, "gcd");
    if (rt == ValueType::UINT8 || rt == ValueType::UINT16 ||
        rt == ValueType::UINT32 || rt == ValueType::UINT64) {
        throw Error("gcd: multi-output Bezout coefficients require signed integer or double inputs",
                    0, 0, "gcd", "", "numkit:gcd:unsupportedType");
    }
    if (a.isEmpty() || b.isEmpty()) {
        for (keel::usize k = 0; k < outs.size(); ++k)
            outs[k] = emptyResultForBinary(a, b, rt, mr);
        return;
    }
    switch (rt) {
    case ValueType::INT8:   computeExtGcdOutputs<keel::i8>(a, b, rt, outs, mr);  break;
    case ValueType::INT16:  computeExtGcdOutputs<keel::i16>(a, b, rt, outs, mr); break;
    case ValueType::INT32:  computeExtGcdOutputs<keel::i32>(a, b, rt, outs, mr); break;
    case ValueType::INT64:  computeExtGcdOutputs<keel::i64>(a, b, rt, outs, mr); break;
    default:                computeExtGcdOutputs<keel::f64>(a, b, ValueType::DOUBLE, outs, mr); break;
    }
}

Value lcm(const Value &a, const Value &b, keel::Allocator *mr)
{
    return runBinaryIntOrDouble(
        a, b, "lcm",
        []<typename T>(T x, T y) -> T {
            const auto opt = keel::checked_lcm(absToU64(x), absToU64(y));
            const keel::u64 cap = keel::as<keel::u64>(keel::Limits<T>::kMax);
            if (!opt.has_value() || *opt > cap) return keel::Limits<T>::kMax;
            return static_cast<T>(*opt);
        },
        [](keel::f64 xv, keel::f64 yv) {
            const keel::u64 ax = absToU64(toInt64(xv));
            const keel::u64 ay = absToU64(toInt64(yv));
            const auto opt = keel::checked_lcm(ax, ay);
            if (opt.has_value()) return keel::as<keel::f64>(*opt);
            const keel::u64 g = keel::gcd(ax, ay);
            return keel::as<keel::f64>(ax / g) * keel::as<keel::f64>(ay);
        },
        mr);
}

// ────────────────────────────────────────────────────────────────────
// bitwise
// ────────────────────────────────────────────────────────────────────

Value bitand_(const Value &a, const Value &b, keel::Allocator *mr)
{
    return runBinaryIntOrDouble(
        a, b, "bitand",
        []<typename T>(T x, T y) -> T { return static_cast<T>(x & y); },
        [](keel::f64 xv, keel::f64 yv) { return keel::as<keel::f64>(toInt64(xv) & toInt64(yv)); },
        mr);
}

Value bitor_(const Value &a, const Value &b, keel::Allocator *mr)
{
    return runBinaryIntOrDouble(
        a, b, "bitor",
        []<typename T>(T x, T y) -> T { return static_cast<T>(x | y); },
        [](keel::f64 xv, keel::f64 yv) { return keel::as<keel::f64>(toInt64(xv) | toInt64(yv)); },
        mr);
}

Value bitxor_(const Value &a, const Value &b, keel::Allocator *mr)
{
    return runBinaryIntOrDouble(
        a, b, "bitxor",
        []<typename T>(T x, T y) -> T { return static_cast<T>(x ^ y); },
        [](keel::f64 xv, keel::f64 yv) { return keel::as<keel::f64>(toInt64(xv) ^ toInt64(yv)); },
        mr);
}

Value bitshift(const Value &a, const Value &k, keel::Allocator *mr)
{
    const ValueType rt = isIntegerType(a.type()) ? a.type() : ValueType::DOUBLE;
    if (rt == ValueType::DOUBLE) {
        return applyValueAndIndex<keel::f64>(a, k, rt, "bitshift", [](keel::f64 xv, keel::i32 shift) {
            return keel::as<keel::f64>(keel::bit_shift<keel::i64>(toInt64(xv), shift));
        }, mr);
    }
    return dispatchIntType(rt, [&](auto tag) {
        using T = decltype(tag);
        return applyValueAndIndex<T>(a, k, rt, "bitshift", [](T x, keel::i32 shift) -> T {
            return keel::bit_shift<T>(x, shift);
        }, mr);
    });
}

Value bitcmp(const Value &a, keel::i32 width, keel::Allocator *mr)
{
    if (width < 1 || width > 64)
        throw Error("bitcmp: width must be between 1 and 64",
                    0, 0, "bitcmp", "", "numkit:bitcmp:badWidth");
    const keel::u64 mask = keel::low_bits_mask<keel::u64>(keel::as<keel::u32>(width));
    if (isIntegerType(a.type())) {
        return dispatchIntType(a.type(), [&](auto tag) {
            using T = decltype(tag);
            return unaryTyped<T>(a, a.type(), [mask](T v) -> T {
                return static_cast<T>((~keel::as<keel::u64>(v)) & mask);
            }, mr);
        });
    }
    return unaryDouble(a, [mask](keel::f64 xv) {
        return keel::as<keel::f64>((~keel::as<keel::u64>(toInt64(xv))) & mask);
    }, mr);
}

Value bitcmp(const Value &a, const Value &assumedTypeOrWidth, keel::Allocator *mr)
{
    if (assumedTypeOrWidth.isEmpty()) {
        if (!isIntegerType(a.type()))
            throw Error("bitcmp: 1-arg form requires an integer input "
                        "(use bitcmp(A, 'uintN') for double inputs).",
                        0, 0, "bitcmp", "", "numkit:bitcmp:doubleNeedsClass");
        return dispatchIntType(a.type(), [&](auto tag) {
            using T = decltype(tag);
            return unaryTyped<T>(a, a.type(), [](T v) -> T { return static_cast<T>(~v); }, mr);
        });
    }
    if (assumedTypeOrWidth.isText()) {
        const auto t = assumedTypeOrWidth.toString();
        keel::i32 width = 0;
        if      (t == "uint8"  || t == "int8")  width = 8;
        else if (t == "uint16" || t == "int16") width = 16;
        else if (t == "uint32" || t == "int32") width = 32;
        else if (t == "uint64" || t == "int64") width = 64;
        else
            throw Error("bitcmp: unknown type name", 0, 0, "bitcmp", "", "numkit:bitcmp:badType");
        return bitcmp(a, width, mr);
    }
    const keel::f64 wv = argcheck::expectedReal(assumedTypeOrWidth, 2, "width", "bitcmp");
    argcheck::expectedInteger(wv, 2, "width", "bitcmp");
    argcheck::expectedBetween(wv, 1, 64, 2, "width", "bitcmp");
    return bitcmp(a, keel::as<keel::i32>(wv), mr);
}

Value bitset(const Value &a, const Value &n, const Value &val, keel::Allocator *mr)
{
    const keel::i32 v = val.isEmpty() ? 1 : keel::as<keel::i32>(val.toScalar());
    if (v != 0 && v != 1)
        throw Error("bitset: third argument must be 0 or 1",
                    0, 0, "bitset", "", "numkit:bitset:badVal");
    const ValueType rt = isIntegerType(a.type()) ? a.type() : ValueType::DOUBLE;
    if (rt == ValueType::DOUBLE) {
        return applyValueAndIndex<keel::f64>(a, n, rt, "bitset", [v](keel::f64 xv, keel::i32 bit) {
            if (bit < 1 || bit > 64) return xv;
            const keel::u64 mask = keel::u64{1} << (bit - 1);
            const keel::u64 ux = keel::as<keel::u64>(toInt64(xv));
            const keel::u64 r = (v == 1) ? (ux | mask) : (ux & ~mask);
            return keel::as<keel::f64>(keel::as<keel::i64>(r));
        }, mr);
    }
    return dispatchIntType(rt, [&](auto tag) {
        using T = decltype(tag);
        return applyValueAndIndex<T>(a, n, rt, "bitset", [v](T x, keel::i32 bit) -> T {
            if (bit < 1 || bit > keel::Limits<T>::kBits) return x;
            const keel::u64 mask = keel::u64{1} << (bit - 1);
            const keel::u64 ux = keel::as<keel::u64>(x);
            return static_cast<T>((v == 1) ? (ux | mask) : (ux & ~mask));
        }, mr);
    });
}

Value bitget(const Value &a, const Value &n, keel::Allocator *mr)
{
    const ValueType rt = isIntegerType(a.type()) ? a.type() : ValueType::DOUBLE;
    if (rt == ValueType::DOUBLE) {
        return applyValueAndIndex<keel::f64>(a, n, rt, "bitget", [](keel::f64 xv, keel::i32 bit) {
            if (bit < 1 || bit > 64) return 0.0;
            const keel::u64 ux = keel::as<keel::u64>(toInt64(xv));
            return keel::as<keel::f64>((ux >> (bit - 1)) & 1ULL);
        }, mr);
    }
    return dispatchIntType(rt, [&](auto tag) {
        using T = decltype(tag);
        return applyValueAndIndex<T>(a, n, rt, "bitget", [](T x, keel::i32 bit) -> T {
            if (bit < 1 || bit > keel::Limits<T>::kBits) return static_cast<T>(0);
            return static_cast<T>((keel::as<keel::u64>(x) >> (bit - 1)) & 1ULL);
        }, mr);
    });
}

} // namespace numkit::builtin
