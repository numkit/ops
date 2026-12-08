// src/builtin/src/specfun/combinatorics.cpp

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/linalg.h>
#include <keel/format.h>
#include <stem/specfun.h>
#include <numkit/builtin/specfun.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/ops/helpers.hpp>

namespace numkit::builtin {

namespace {

inline bool isExactNonnegInt(keel::f64 v, keel::u64 &outU) noexcept
{
    if (!keel::is_finite(v) || v < 0) return false;
    if (v != keel::floor(v))         return false;
    if (v > keel::as<keel::f64>(keel::Limits<keel::u64>::kMax))
        return false;
    outU = keel::as<keel::u64>(v);
    return true;
}

// 11! = 39 916 800 rows of doubles ~ 3.5 GB if we let n=12 through.
// Capping at n=11 is exactly reference engine's documented hard limit on perms.
constexpr keel::i32 kPermMaxN = 11;

inline keel::u64 permFactorial(keel::i32 n) noexcept
{
    keel::u64 f = 1;
    for (keel::i32 i = 2; i <= n; ++i) f *= keel::as<keel::u64>(i);
    return f;
}

inline keel::f64 factorialDouble(keel::f64 v, const char *fn)
{
    if (!keel::is_finite(v) || v < 0 || v != keel::floor(v))
        throw Error(keel::format("{}: entries must be non-negative integers", fn),
                     0, 0, fn, "", keel::format("numkit:{}:badArg", fn));
    if (v > 170.0)
        return keel::kInf;
    keel::f64 r = 1.0;
    const keel::i32 n = keel::as<keel::i32>(v);
    for (keel::i32 i = 2; i <= n; ++i) r *= keel::as<keel::f64>(i);
    return r;
}

} // namespace

// ════════════════════════════════════════════════════════════════════════
// Number theory
// ════════════════════════════════════════════════════════════════════════


Value primes(keel::f64 n, keel::Allocator *mr)
{
    if (!keel::is_finite(n) || n < 2)
        return Value::matrix(1, 0, ValueType::DOUBLE, mr);
    const keel::u64 N = keel::as<keel::u64>(keel::floor(n));
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u64> ps = stem::specfun::primes_up_to(N, scratch.allocator());

    auto out = Value::matrix(1, ps.size(), ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize i = 0; i < ps.size(); ++i)
        dst[i] = keel::as<keel::f64>(ps[i]);
    return out;
}

Value isprime(const Value &x, keel::Allocator *mr)
{
    if (x.type() == ValueType::COMPLEX)
        throw Error("isprime: complex inputs are not supported",
                     0, 0, "isprime", "", "numkit:isprime:complex");
    auto out = createLike(x, ValueType::LOGICAL, mr);
    keel::u8 *dst = out.logicalDataMut();
    const keel::usize N = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    for (keel::usize i = 0; i < N; ++i) {
        keel::u64 u = 0;
        dst[i] = (isExactNonnegInt(xv[i], u) && stem::specfun::is_prime_u64(u)) ? 1 : 0;
    }
    return out;
}

Value factor(keel::f64 n, keel::Allocator *mr)
{
    keel::u64 u;
    if (!isExactNonnegInt(n, u))
        throw Error("factor: argument must be a non-negative integer scalar",
                     0, 0, "factor", "", "numkit:factor:badArg");
    if (u == 0)
        return Value::scalar(0.0, mr);
    if (u == 1)
        return Value::scalar(1.0, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto factorsRes = stem::specfun::factor_u64(u, scratch.allocator());
    const auto &factors = *factorsRes;

    auto out = Value::matrix(1, factors.size(), ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize i = 0; i < factors.size(); ++i)
        dst[i] = keel::as<keel::f64>(factors[i]);
    return out;
}

// ════════════════════════════════════════════════════════════════════════
// Combinatorics
// ════════════════════════════════════════════════════════════════════════


Value perms(const Value &v, keel::Allocator *mr)
{
    if (v.type() == ValueType::COMPLEX)
        throw Error("perms: complex inputs are not supported",
                     0, 0, "perms", "", "numkit:perms:complex");
    if (v.isEmpty()) {
        return Value::matrix(1, 0, ValueType::DOUBLE, mr);
    }
    if (!v.dims().isVector())
        throw Error("perms: argument must be a vector",
                     0, 0, "perms", "", "numkit:perms:notVector");

    const keel::usize n = v.numel();
    if (n > keel::as<keel::usize>(kPermMaxN))
        throw Error("perms: numel(v) > 11 is not supported (n! is too large)",
                     0, 0, "perms", "", "numkit:perms:tooLarge");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> vals = v.viewDouble(scratch);
    keel::Array<keel::f64> cur(vals, scratch.allocator());
    keel::sort(cur.begin(), cur.end(), [](keel::f64 a, keel::f64 b) { return a > b; });

    const keel::usize totalRows = keel::as<keel::usize>(permFactorial(keel::as<keel::i32>(n)));
    auto out = Value::matrix(totalRows, n, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();

    keel::usize row = 0;
    do {
        for (keel::usize c = 0; c < n; ++c)
            dst[c * totalRows + row] = cur[c];
        ++row;
    } while (keel::prev_permutation(cur.begin(), cur.end()));

    return out;
}

Value factorial(const Value &n, keel::Allocator *mr)
{
    if (n.type() == ValueType::COMPLEX)
        throw Error("factorial: complex inputs are not supported",
                     0, 0, "factorial", "", "numkit:factorial:complex");
    auto out = createLike(n, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    const keel::usize N = n.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> nv = n.viewDouble(scratch);
    for (keel::usize i = 0; i < N; ++i)
        dst[i] = factorialDouble(nv[i], "factorial");
    return out;
}

Value nchoosek(keel::f64 n, keel::f64 k, keel::Allocator *mr)
{
    if (!keel::is_finite(n) || !keel::is_finite(k))
        throw Error("nchoosek: arguments must be finite",
                     0, 0, "nchoosek", "", "numkit:nchoosek:badArg");
    if (n < 0 || k < 0 || n != keel::floor(n) || k != keel::floor(k))
        throw Error("nchoosek: arguments must be non-negative integers",
                     0, 0, "nchoosek", "", "numkit:nchoosek:badArg");
    if (k > n)
        throw Error("nchoosek: k must satisfy 0 ≤ k ≤ n",
                     0, 0, "nchoosek", "", "numkit:nchoosek:kTooLarge");

    return Value::scalar(stem::specfun::nchoosek(keel::as<keel::u64>(n), keel::as<keel::u64>(k)), mr);
}

// nchoosek(v, k) where v is a vector: all k-combinations of the elements of v,
// one per ROW, in lexicographic order of element indices (reference engine R2025b):
// nchoosek([1 2 3 4],2) = [1 2;1 3;1 4;2 3;2 4;3 4]. k==0 -> 1x0; k==numel ->
// a single row of all elements. Result is DOUBLE (numeric input flattened).
Value nchoosekCombinations(const Value &v, keel::f64 kd, keel::Allocator *mr)
{
    const keel::usize n = v.numel();
    if (!keel::is_finite(kd) || kd < 0 || kd != keel::floor(kd))
        throw Error("nchoosek: K must be a non-negative integer",
                     0, 0, "nchoosek", "", "numkit:nchoosek:badArg");
    const keel::usize k = keel::as<keel::usize>(kd);
    if (k > n)
        throw Error("nchoosek: K must satisfy 0 <= K <= numel(V)",
                     0, 0, "nchoosek", "", "numkit:nchoosek:kTooLarge");
    if (k == 0)
        return Value::matrix(1, 0, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> vd = v.viewDouble(scratch);

    // Row count R = C(n,k) (computed with the symmetric product to limit error).
    const keel::usize kk = (k > n - k) ? n - k : k;
    keel::f64 rd = 1.0;
    for (keel::usize i = 0; i < kk; ++i)
        rd = rd * keel::as<keel::f64>(n - i) / keel::as<keel::f64>(i + 1);
    const keel::usize R = keel::as<keel::usize>(keel::round(rd));

    auto out = Value::matrix(R, k, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    auto idx = keel::Array<keel::usize>(k, scratch.allocator());
    for (keel::usize i = 0; i < k; ++i) idx[i] = i;
    keel::usize row = 0;
    while (true) {
        for (keel::usize j = 0; j < k; ++j) od[j * R + row] = vd[idx[j]];
        ++row;
        // Advance to the next lexicographic combination of indices.
        keel::usize i = k;
        while (i-- > 0) {
            if (idx[i] != n - k + i) {
                ++idx[i];
                for (keel::usize j = i + 1; j < k; ++j) idx[j] = idx[j - 1] + 1;
                break;
            }
            if (i == 0) { row = R; }   // exhausted (sentinel: stop outer loop)
        }
        if (row >= R) break;
    }
    return out;
}


Value colperm(const Value &s, keel::Allocator *mr)
{
    const auto &d = s.dims();
    if (d.ndim() > 2)
        throw Error("colperm: input must be 2-D", 0, 0, "colperm", "", "numkit:colperm:rank");
    const keel::usize rows = d.rows();
    const keel::usize cols = d.cols();
    if (cols == 0)
        return Value::matrix(1, 0, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    struct ColCount {
        keel::usize colIndex;
        keel::usize nnz;
    };
    auto counts = keel::Array<ColCount>(scratch.allocator());
    counts.reserve(cols);

    const keel::ArrayRef<keel::f64> sv = (s.type() == ValueType::COMPLEX) ? keel::ArrayRef<keel::f64>{} : s.viewDouble(scratch);
    for (keel::usize c = 0; c < cols; ++c) {
        keel::usize nonzeros = 0;
        for (keel::usize r = 0; r < rows; ++r) {
            const keel::usize idx = c * rows + r;
            if (s.type() == ValueType::COMPLEX) {
                const auto val = s.complexData()[idx];
                if (val.real() != 0.0 || val.imag() != 0.0) ++nonzeros;
            } else {
                if (sv[idx] != 0.0) ++nonzeros;
            }
        }
        counts.push_back({ c + 1, nonzeros });
    }

    keel::stable_sort(counts.begin(), counts.end(), [](const ColCount &a, const ColCount &b) {
        return a.nnz < b.nnz;
    });

    auto out = Value::matrix(1, cols, ValueType::DOUBLE, mr);
    keel::f64 *p = out.doubleDataMut();
    for (keel::usize i = 0; i < cols; ++i)
        p[i] = keel::as<keel::f64>(counts[i].colIndex);
    return out;
}

Value symrcm(const Value &s, keel::Allocator *mr)
{
    const auto &d = s.dims();
    if (d.ndim() != 2 || d.rows() != d.cols())
        throw Error("symrcm: S must be a square 2-D matrix", 0, 0, "symrcm", "", "numkit:symrcm:notSquare");
    const keel::usize n = d.rows();
    if (n == 0)
        return Value::matrix(1, 0, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> mask(n * n, 0u, scratch.allocator());
    if (s.type() == ValueType::COMPLEX) {
        const keel::c64 *cd = s.complexData();
        for (keel::usize k = 0; k < n * n; ++k)
            mask[k] = (cd[k].real() != 0.0 || cd[k].imag() != 0.0) ? 1u : 0u;
    } else {
        const keel::ArrayRef<keel::f64> sd = s.viewDouble(scratch);
        for (keel::usize k = 0; k < n * n; ++k)
            mask[k] = (sd[k] != 0.0) ? 1u : 0u;
    }

    keel::Array<keel::usize> order(n, scratch.allocator());
    (void)keel::linalg::symrcm_order(
        keel::MatRef<keel::u8>(mask.as_ref(), n, n),
        keel::MutArrayRef<keel::usize>(order.data(), n),
        scratch.allocator());

    return Value::fromIndices0Based(order.as_ref(), /*asCol=*/false, mr);
}

} // namespace numkit::builtin
