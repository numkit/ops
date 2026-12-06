// ops/src/fused/fused_complex.cpp
//
// Complex-input fused kernels. Unlike the real kernels these are plain scalar
// std::complex<double> loops — Highway has no complex transcendentals, and
// nk's own per-op complex path is scalar std::complex too, so there is no
// SIMD form to mirror. Each kernel reproduces nk's per-op composition with
// the SAME std::complex operators / std:: functions on the SAME compiler, so the
// fused result is bit-identical to the unfused one by construction (the parity
// harness checks it via isequaln). The win here is temporary elimination (fewer
// passes over memory), not SIMD. Complex arithmetic / transcendentals are total
// (no real-domain promotion), so no kernel needs a domain guard.
//
// One file (not split per kernel like the Highway TUs): scalar loops carry no
// per-TU inliner-budget cost. Lives in the always-on ops sources so it is in
// both the SIMD and portable builds.

#include <keel/core.h>
#include <keel/math.h>
#include <keel/vmath.h>
#include <numkit/ops/fused/fused_kernels.hpp>
#include <numkit/ops/parallel_for.hpp>


namespace numkit::ops {

namespace {

constexpr keel::usize kCxTile = 256u;

// The inner of a complex f(inner): affine (genuine complex multiply, for the
// product-coefficient kinds) or a pure shift/neg (scale is exactly ±1 → add or
// negate, NOT a complex mul by (±1+0i), which would make 0*Inf=NaN and diverge
// from the per-op bare add/sub on a non-finite z).
inline keel::c64 cxInner(const keel::c64 &z, const keel::c64 &scale, const keel::c64 &offset,
                         bool affine) noexcept {
    if (affine) return scale * z + offset;
    return (scale.real() > 0.0 ? z : -z) + offset;
}

inline void applyTransCxTile(TransAffineFn fn, const keel::c64 *in, keel::c64 *out, keel::usize blk) noexcept {
    switch (fn) {
        case TransAffineFn::Exp:   keel::vmath::exp<keel::c64>(in, out, blk);   return;
        case TransAffineFn::Expm1: keel::vmath::expm1<keel::c64>(in, out, blk); return;
        case TransAffineFn::Log:   keel::vmath::log<keel::c64>(in, out, blk);   return;
        case TransAffineFn::Log2:  keel::vmath::log2<keel::c64>(in, out, blk);  return;
        case TransAffineFn::Log10: keel::vmath::log10<keel::c64>(in, out, blk); return;
        case TransAffineFn::Log1p: keel::vmath::log1p<keel::c64>(in, out, blk); return;
        case TransAffineFn::Sin:   keel::vmath::sin<keel::c64>(in, out, blk);   return;
        case TransAffineFn::Cos:   keel::vmath::cos<keel::c64>(in, out, blk);   return;
        case TransAffineFn::Tan:   keel::vmath::tan<keel::c64>(in, out, blk);   return;
        case TransAffineFn::Tanh:  keel::vmath::tanh<keel::c64>(in, out, blk);  return;
        case TransAffineFn::Sinh:  keel::vmath::sinh<keel::c64>(in, out, blk);  return;
        case TransAffineFn::Cosh:  keel::vmath::cosh<keel::c64>(in, out, blk);  return;
        case TransAffineFn::Atan:  keel::vmath::atan<keel::c64>(in, out, blk);  return;
        case TransAffineFn::Asinh: keel::vmath::asinh<keel::c64>(in, out, blk); return;
        case TransAffineFn::Asin:  keel::vmath::asin<keel::c64>(in, out, blk);  return;
        case TransAffineFn::Acos:  keel::vmath::acos<keel::c64>(in, out, blk);  return;
        case TransAffineFn::Acosh: keel::vmath::acosh<keel::c64>(in, out, blk); return;
        case TransAffineFn::Atanh: keel::vmath::atanh<keel::c64>(in, out, blk); return;
    }
}

inline keel::f64 roundLikeCxScalar(UnaryAffineFn fn, keel::f64 d) noexcept {
    switch (fn) {
        case UnaryAffineFn::Floor: return keel::floor(d);
        case UnaryAffineFn::Ceil:  return keel::ceil(d);
        case UnaryAffineFn::Fix:   return keel::trunc(d);
        case UnaryAffineFn::Round: return keel::round(d);   // half-away (std::round)
        case UnaryAffineFn::Sqrt:  break;                  // not a roundLike fn
    }
    return d;
}

} // namespace

void fusedAffineCx(const keel::c64 *x, keel::c64 scale, keel::c64 offset, keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) out[i] = scale * x[i] + offset;
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedAxpbyCx(const keel::c64 *x, keel::c64 a, const keel::c64 *y, keel::c64 b, keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            keel::vmath::linear_comb<keel::c64>(a, x + s, b, y + s, out + s, e - s);
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedShiftScaleMulCx(const keel::c64 *x, keel::c64 sub, keel::c64 mul, keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) out[i] = (x[i] - sub) * mul;
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedShiftScaleDivCx(const keel::c64 *x, keel::c64 sub, keel::c64 div, keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) out[i] = (x[i] - sub) / div;
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedSqAffineCx(const keel::c64 *x, keel::c64 scale, keel::c64 offset, bool affine,
                     keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) {
                const keel::c64 v = cxInner(x[i], scale, offset, affine);
                out[i] = v * v;
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedSqDiffCx(const keel::c64 *x, const keel::c64 *y, keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) {
                const keel::c64 v = x[i] - y[i];
                out[i] = v * v;
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedSqDiffScalarCx(const keel::c64 *z, keel::c64 c, bool rev, keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) {
                const keel::c64 v = rev ? (c - z[i]) : (z[i] - c);
                out[i] = v * v;
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedSqrtSumSqCx(const keel::c64 *x, const keel::c64 *y, keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kTranscendentalThreshold,
        [=](keel::usize s, keel::usize e) {
            keel::c64 tile[kCxTile];
            for (keel::usize base = s; base < e; base += kCxTile) {
                const keel::usize blk = keel::min<keel::usize>(kCxTile, e - base);
                for (keel::usize k = 0u; k < blk; ++k) {
                    const keel::c64 vx = x[base + k];
                    const keel::c64 vy = y[base + k];
                    tile[k] = vx * vx + vy * vy;
                }
                keel::vmath::sqrt<keel::c64>(tile, out + base, blk);
            }
        });
}

void fusedSqShiftDivCx(const keel::c64 *x, keel::c64 sub, keel::c64 div, keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) {
                const keel::c64 v = (x[i] - sub) / div;
                out[i] = v * v;
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedSqrtAffineCx(const keel::c64 *x, keel::c64 scale, keel::c64 offset, bool affine,
                       keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kTranscendentalThreshold,
        [=](keel::usize s, keel::usize e) {
            keel::c64 tile[kCxTile];
            for (keel::usize base = s; base < e; base += kCxTile) {
                const keel::usize blk = keel::min<keel::usize>(kCxTile, e - base);
                for (keel::usize k = 0u; k < blk; ++k)
                    tile[k] = cxInner(x[base + k], scale, offset, affine);
                keel::vmath::sqrt<keel::c64>(tile, out + base, blk);
            }
        });
}

void fusedSqrtShiftDivCx(const keel::c64 *x, keel::c64 sub, keel::c64 div, keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kTranscendentalThreshold,
        [=](keel::usize s, keel::usize e) {
            keel::c64 tile[kCxTile];
            for (keel::usize base = s; base < e; base += kCxTile) {
                const keel::usize blk = keel::min<keel::usize>(kCxTile, e - base);
                for (keel::usize k = 0u; k < blk; ++k)
                    tile[k] = (x[base + k] - sub) / div;
                keel::vmath::sqrt<keel::c64>(tile, out + base, blk);
            }
        });
}

void fusedRoundLikeAffineCx(const keel::c64 *x, keel::c64 scale, keel::c64 offset, bool affine,
                            UnaryAffineFn fn, keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) {
                const keel::c64 v = cxInner(x[i], scale, offset, affine);
                out[i] = keel::c64(roundLikeCxScalar(fn, v.real()), roundLikeCxScalar(fn, v.imag()));
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedRoundLikeShiftDivCx(const keel::c64 *x, keel::c64 sub, keel::c64 div, UnaryAffineFn fn,
                              keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) {
                const keel::c64 v = (x[i] - sub) / div;
                out[i] = keel::c64(roundLikeCxScalar(fn, v.real()), roundLikeCxScalar(fn, v.imag()));
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedTransAffineCx(const keel::c64 *x, keel::c64 scale, keel::c64 offset, bool affine,
                        TransAffineFn fn, keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kTranscendentalThreshold,
        [=](keel::usize s, keel::usize e) {
            keel::c64 tile[kCxTile];
            for (keel::usize base = s; base < e; base += kCxTile) {
                const keel::usize blk = keel::min<keel::usize>(kCxTile, e - base);
                for (keel::usize k = 0u; k < blk; ++k)
                    tile[k] = cxInner(x[base + k], scale, offset, affine);
                applyTransCxTile(fn, tile, out + base, blk);
            }
        });
}

void fusedTransShiftDivCx(const keel::c64 *x, keel::c64 sub, keel::c64 div, TransAffineFn fn,
                          keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kTranscendentalThreshold,
        [=](keel::usize s, keel::usize e) {
            keel::c64 tile[kCxTile];
            for (keel::usize base = s; base < e; base += kCxTile) {
                const keel::usize blk = keel::min<keel::usize>(kCxTile, e - base);
                for (keel::usize k = 0u; k < blk; ++k)
                    tile[k] = (x[base + k] - sub) / div;
                applyTransCxTile(fn, tile, out + base, blk);
            }
        });
}

void fusedAbsAffineCx(const keel::c64 *x, keel::c64 scale, keel::c64 offset, bool affine,
                      keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            keel::c64 tile[kCxTile];
            for (keel::usize base = s; base < e; base += kCxTile) {
                const keel::usize blk = keel::min<keel::usize>(kCxTile, e - base);
                for (keel::usize k = 0u; k < blk; ++k)
                    tile[k] = cxInner(x[base + k], scale, offset, affine);
                keel::vmath::abs<keel::c64>(tile, out + base, blk);
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedAbsShiftDivCx(const keel::c64 *x, keel::c64 sub, keel::c64 div, keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            keel::c64 tile[kCxTile];
            for (keel::usize base = s; base < e; base += kCxTile) {
                const keel::usize blk = keel::min<keel::usize>(kCxTile, e - base);
                for (keel::usize k = 0u; k < blk; ++k)
                    tile[k] = (x[base + k] - sub) / div;
                keel::vmath::abs<keel::c64>(tile, out + base, blk);
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedAbsDiffCx(const keel::c64 *x, const keel::c64 *y, keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            keel::c64 tile[kCxTile];
            for (keel::usize base = s; base < e; base += kCxTile) {
                const keel::usize blk = keel::min<keel::usize>(kCxTile, e - base);
                for (keel::usize k = 0u; k < blk; ++k)
                    tile[k] = x[base + k] - y[base + k];
                keel::vmath::abs<keel::c64>(tile, out + base, blk);
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedAbsDiffScalarCx(const keel::c64 *z, keel::c64 c, keel::f64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            keel::c64 tile[kCxTile];
            for (keel::usize base = s; base < e; base += kCxTile) {
                const keel::usize blk = keel::min<keel::usize>(kCxTile, e - base);
                for (keel::usize k = 0u; k < blk; ++k)
                    tile[k] = z[base + k] - c;
                keel::vmath::abs<keel::c64>(tile, out + base, blk);
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

void fusedSoftThresholdCx(const keel::c64 *x, keel::f64 t, keel::c64 *out, keel::usize n) {
    numkit::detail::parallel_for(n, numkit::detail::kElementwiseThreshold,
        [=](keel::usize s, keel::usize e) {
            for (keel::usize i = s; i < e; ++i) {
                const keel::c64 z = x[i];
                const keel::f64 m = keel::abs(z);
                const keel::c64 sg = (m == 0.0) ? keel::c64(0.0, 0.0) : z / m;
                out[i] = sg * keel::c64(keel::fmax(0.0, m - t), 0.0);
            }
        },
        numkit::detail::kElementwiseMaxWorkers);
}

} // namespace numkit::ops
