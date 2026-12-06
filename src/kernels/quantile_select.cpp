// ops/src/kernels/quantile_select.cpp
//
// nth_element-based linear-interpolation quantile + read-only parallel
// 16-bit radix-selection median over raw double buffers.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/atomic.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/thread_pool.h>
#include <numkit/ops/quantile_select.hpp>

namespace numkit::ops {

keel::f64 sliceQuantile(keel::f64 *s, keel::usize n, keel::f64 p)
{
    if (n == 0) return keel::Limits<keel::f64>::quiet_nan();
    if (n == 1) return s[0];
    const keel::f64 q = p * keel::as<keel::f64>(n) + 0.5;
    if (q <= 1.0) return *keel::min_element(s, s + n);
    if (q >= keel::as<keel::f64>(n)) return *keel::max_element(s, s + n);
    const keel::usize lo = keel::as<keel::usize>(keel::floor(q)) - 1;
    const keel::f64 frac = q - keel::floor(q);
    keel::nth_element(s, s + lo, s + n);
    const keel::f64 a = s[lo];
    const keel::f64 b = *keel::min_element(s + lo + 1, s + n);
    return a + frac * (b - a);
}

namespace {

inline constexpr keel::u64 encodeOrdF64(keel::f64 v) noexcept
{
    const keel::u64 u = keel::bit_cast<keel::u64>(v);
    const keel::u64 mask = ((u >> 63u) != 0ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
    return u ^ mask;
}

inline constexpr keel::f64 decodeOrdF64(keel::u64 k) noexcept
{
    const keel::u64 mask = ((k >> 63u) != 0ULL) ? 0x8000000000000000ULL : 0xFFFFFFFFFFFFFFFFULL;
    return keel::bit_cast<keel::f64>(k ^ mask);
}

struct alignas(keel::kCacheLineSize) SelectThreadHist {
    keel::usize h[65536];
    keel::u64 min_k;
    keel::u64 max_k;
};

// Resolve exact 0-based order statistic `rank` (given top-16-bit histogram `hist0`).
// Also supports resolving an adjacent pair `(rank, rank + 1)` when `wantNext == true`
// and both fall into the same bucket!
void selectRankPairFromHist0(const keel::f64 *src, keel::usize n,
                             const keel::usize *hist0,
                             keel::usize rank, bool wantNext,
                             SelectThreadHist *work, keel::u32 reqThreads,
                             keel::ArenaTemp &scratch,
                             keel::f64 &outLo, keel::f64 &outHi, bool &gotBoth) noexcept
{
    gotBoth = false;
    keel::usize cum = 0;
    keel::usize b0 = 0;
    for (; b0 < 65536u; ++b0) {
        if (cum + hist0[b0] > rank)
            break;
        cum += hist0[b0];
    }
    keel::usize rem = rank - cum;
    keel::usize cnt = hist0[b0];
    keel::u64 prefixVal = keel::as<keel::u64>(b0) << 48u;
    keel::u32 shift = 48u;

    constexpr keel::usize kGatherCutoff = 32768u;

    while (true) {
        if (cnt <= kGatherCutoff) {
            // Gather matching keys into a compact buffer and finish with nth_element.
            keel::usize tCounts[16]{};
            keel::usize tOffs[16]{};
            auto sub = scratch.alloc_slice<keel::u64>(cnt, keel::kCacheLineSize);
            const keel::u64 targetPrefix = prefixVal >> shift;

            keel::parallel_team(reqThreads, [&](keel::u32 tid, keel::u32 nt, keel::TeamBarrier &barrier) noexcept {
                keel::u32 sense = 0u;
                const keel::usize chunk = (n + keel::as<keel::usize>(nt) - 1u) / keel::as<keel::usize>(nt);
                const keel::usize c0 = keel::min(n, keel::as<keel::usize>(tid) * chunk);
                const keel::usize c1 = keel::min(n, c0 + chunk);

                keel::usize myCnt = 0;
                for (keel::usize i = c0; i < c1; ++i) {
                    const keel::u64 k = encodeOrdF64(src[i]);
                    if ((k >> shift) == targetPrefix)
                        ++myCnt;
                }
                tCounts[tid] = myCnt;
                barrier.wait(sense);
                if (tid == 0u) {
                    keel::usize s = 0;
                    for (keel::u32 t = 0; t < nt; ++t) {
                        tOffs[t] = s;
                        s += tCounts[t];
                    }
                }
                barrier.wait(sense);
                if (myCnt > 0) {
                    keel::u64 *dst = sub.data() + tOffs[tid];
                    keel::usize pos = 0;
                    for (keel::usize i = c0; i < c1; ++i) {
                        const keel::u64 k = encodeOrdF64(src[i]);
                        if ((k >> shift) == targetPrefix)
                            dst[pos++] = k;
                    }
                }
            });

            keel::nth_element(sub.data(), sub.data() + rem, sub.data() + cnt);
            outLo = decodeOrdF64(sub[rem]);
            if (wantNext && rem + 1u < cnt) {
                const keel::u64 nextK = *keel::min_element(sub.data() + rem + 1u, sub.data() + cnt);
                outHi = decodeOrdF64(nextK);
                gotBoth = true;
            }
            return;
        }

        if (shift == 0u) {
            outLo = decodeOrdF64(prefixVal);
            if (wantNext && rem + 1u < cnt) {
                outHi = outLo;
                gotBoth = true;
            }
            return;
        }

        const keel::u32 nextShift = shift - 16u;
        const keel::u64 targetPrefix = prefixVal >> shift;
        keel::u64 globalMin = 0xFFFFFFFFFFFFFFFFULL;
        keel::u64 globalMax = 0ULL;

        keel::parallel_team(reqThreads, [&](keel::u32 tid, keel::u32 nt, keel::TeamBarrier &barrier) noexcept {
            keel::u32 sense = 0u;
            const keel::usize chunk = (n + keel::as<keel::usize>(nt) - 1u) / keel::as<keel::usize>(nt);
            const keel::usize c0 = keel::min(n, keel::as<keel::usize>(tid) * chunk);
            const keel::usize c1 = keel::min(n, c0 + chunk);

            SelectThreadHist &my = work[tid];
            keel::mem_zero(my.h, sizeof(my.h));
            keel::u64 lmin = 0xFFFFFFFFFFFFFFFFULL;
            keel::u64 lmax = 0ULL;

            for (keel::usize i = c0; i < c1; ++i) {
                const keel::u64 k = encodeOrdF64(src[i]);
                if ((k >> shift) == targetPrefix) {
                    my.h[keel::as<keel::usize>((k >> nextShift) & 0xFFFFULL)] += 1u;
                    if (k < lmin) lmin = k;
                    if (k > lmax) lmax = k;
                }
            }
            my.min_k = lmin;
            my.max_k = lmax;
            barrier.wait(sense);
            if (tid == 0u) {
                for (keel::u32 t = 0; t < nt; ++t) {
                    if (work[t].min_k < globalMin) globalMin = work[t].min_k;
                    if (work[t].max_k > globalMax) globalMax = work[t].max_k;
                    if (t > 0u) {
                        for (keel::usize b = 0; b < 65536u; ++b)
                            work[0].h[b] += work[t].h[b];
                    }
                }
            }
        });

        // If every element in the narrowed bucket has the exact same 64-bit key, stop immediately!
        if (globalMin == globalMax) {
            outLo = decodeOrdF64(globalMin);
            if (wantNext && rem + 1u < cnt) {
                outHi = outLo;
                gotBoth = true;
            }
            return;
        }

        keel::usize subCum = 0;
        keel::usize bNext = 0;
        for (; bNext < 65536u; ++bNext) {
            if (subCum + work[0].h[bNext] > rem)
                break;
            subCum += work[0].h[bNext];
        }
        rem -= subCum;
        cnt = work[0].h[bNext];
        prefixVal |= (keel::as<keel::u64>(bNext) << nextShift);
        shift = nextShift;
    }
}

} // namespace

keel::f64 sliceMedianReadOnly(const keel::f64 *src, keel::usize n)
{
    if (n == 0) return keel::Limits<keel::f64>::quiet_nan();
    if (n == 1) return src[0];

    const keel::u32 hw = keel::hardware_concurrency();
    if (n < 65536u || hw <= 1u || keel::in_parallel_region()) {
        for (keel::usize i = 0; i < n; ++i)
            if (keel::is_nan(src[i]))
                return keel::Limits<keel::f64>::quiet_nan();
        keel::ArenaTemp scratch = keel::get_scratch();
        auto buf = scratch.copy_slice(keel::ArrayRef<keel::f64>(src, n));
        keel::f64 *data = buf.data();
        const keel::usize mid = n / 2u;
        keel::nth_element(data, data + mid, data + n);
        if ((n & 1u) != 0u)
            return data[mid];
        const keel::f64 upper = data[mid];
        const keel::f64 lower = *keel::max_element(data, data + mid);
        return 0.5 * (lower + upper);
    }

    const keel::u32 reqThreads = keel::min<keel::u32>(hw, 8u);
    keel::ArenaTemp scratch = keel::get_scratch();
    auto workSlice = scratch.alloc_slice<SelectThreadHist>(keel::as<keel::usize>(reqThreads), keel::kCacheLineSize);
    auto hist0Slice = scratch.alloc_slice<keel::usize>(65536u, keel::kCacheLineSize);
    SelectThreadHist *work = workSlice.data();
    keel::usize *hist0 = hist0Slice.data();

    keel::Atomic<keel::u32> hasNan{0u};

    // Pass 0: parallel NaN check + top-16-bit radix histogram.
    keel::parallel_team(reqThreads, [&](keel::u32 tid, keel::u32 nt, keel::TeamBarrier &barrier) noexcept {
        keel::u32 sense = 0u;
        const keel::usize chunk = (n + keel::as<keel::usize>(nt) - 1u) / keel::as<keel::usize>(nt);
        const keel::usize c0 = keel::min(n, keel::as<keel::usize>(tid) * chunk);
        const keel::usize c1 = keel::min(n, c0 + chunk);

        SelectThreadHist &my = work[tid];
        keel::mem_zero(my.h, sizeof(my.h));
        bool localNan = false;

        for (keel::usize i = c0; i < c1; ++i) {
            const keel::u64 u = keel::bit_cast<keel::u64>(src[i]);
            if ((u << 1u) > 0xFFE0000000000000ULL) {
                localNan = true;
                break;
            }
            const keel::u64 k = encodeOrdF64(src[i]);
            my.h[keel::as<keel::usize>(k >> 48u)] += 1u;
        }
        if (localNan)
            hasNan.store(1u, keel::MemoryOrder::Relaxed);
        barrier.wait(sense);
        if (hasNan.load(keel::MemoryOrder::Relaxed) != 0u)
            return;

        // Parallel reduction of 65536 bins across workers into hist0.
        const keel::usize bChunk = (65536u + keel::as<keel::usize>(nt) - 1u) / keel::as<keel::usize>(nt);
        const keel::usize b0 = keel::min<keel::usize>(65536u, keel::as<keel::usize>(tid) * bChunk);
        const keel::usize b1 = keel::min<keel::usize>(65536u, b0 + bChunk);
        for (keel::usize b = b0; b < b1; ++b) {
            keel::usize s = 0;
            for (keel::u32 t = 0; t < nt; ++t)
                s += work[t].h[b];
            hist0[b] = s;
        }
    });

    if (hasNan.load(keel::MemoryOrder::Relaxed) != 0u)
        return keel::Limits<keel::f64>::quiet_nan();

    if ((n & 1u) != 0u) {
        keel::f64 lo = 0.0, hi = 0.0;
        bool both = false;
        selectRankPairFromHist0(src, n, hist0, n / 2u, false, work, reqThreads, scratch, lo, hi, both);
        return lo;
    }

    const keel::usize rankLo = n / 2u - 1u;
    keel::f64 lo = 0.0, hi = 0.0;
    bool both = false;
    selectRankPairFromHist0(src, n, hist0, rankLo, true, work, reqThreads, scratch, lo, hi, both);
    if (both)
        return 0.5 * (lo + hi);

    keel::f64 dummy = 0.0;
    bool dummyBoth = false;
    selectRankPairFromHist0(src, n, hist0, rankLo + 1u, false, work, reqThreads, scratch, hi, dummy, dummyBoth);
    return 0.5 * (lo + hi);
}

} // namespace numkit::ops
