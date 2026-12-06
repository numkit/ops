// ops/src/signal/transforms/fft.cpp
//
// Public C++ API for 1-D / 2-D / N-D FFT, IFFT, CZT, and interpft, plus
// PRIVATE kernel-dispatch bridges onto standalone keel::fft.

#include <keel/core.h>
#include <keel/atomic.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/math.h>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/signal/transforms/fft.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include "../dsp_helpers.hpp"
#include "../signal_detail.hpp"

#include "keel/fft.h"
#include "stem/signal.h"

namespace numkit::signal {

namespace {

Value downgradeComplexIfAllReal(Value &&result, keel::Allocator *mr)
{
    const keel::usize total = result.numel();
    const keel::c64 *srcCx  = result.complexData();
    bool allReal            = true;
    if (total >= 65536u) {
        keel::Atomic<keel::u32> hasImag{0u};
        numkit::detail::parallel_for(total, 65536u,
            [&](keel::usize beg, keel::usize end) {
                if (hasImag.load(keel::MemoryOrder::Relaxed) != 0u) return;
                for (keel::usize i = beg; i < end; ++i) {
                    if (keel::abs(srcCx[i].imag()) > 1e-10) {
                        hasImag.store(1u, keel::MemoryOrder::Relaxed);
                        return;
                    }
                }
            }, numkit::detail::kElementwiseMaxWorkers);
        allReal = (hasImag.load(keel::MemoryOrder::Relaxed) == 0u);
    } else {
        for (keel::usize i = 0u; i < total; ++i) {
            if (keel::abs(srcCx[i].imag()) > 1e-10) {
                allReal = false;
                break;
            }
        }
    }
    if (!allReal) return keel::move(result);

    Value realOut    = ops::createLikeUninit(result, ValueType::DOUBLE, mr);
    keel::f64 *dstRe = realOut.doubleDataMut();
    numkit::detail::parallel_for(total, 65536u,
        [=](keel::usize beg, keel::usize end) {
            for (keel::usize i = beg; i < end; ++i)
                dstRe[i] = srcCx[i].real();
        }, numkit::detail::kElementwiseMaxWorkers);
    return realOut;
}

void fftAlongDimInPlaceComplex(Value &y, keel::i32 dim, keel::i32 dir, keel::Allocator *mr)
{
    const Dims &d        = y.dims();
    const keel::i32 rank = keel::max<keel::i32>(dim, d.ndim());
    keel::usize dimsArr[Dims::kMaxRank];
    for (keel::i32 k = 0; k < rank; ++k)
        dimsArr[k] = (k < d.ndim()) ? d.dim(k) : 1u;
    const keel::usize axisLen = dimsArr[dim - 1];
    if (axisLen <= 1u || y.numel() == 0u) return;

    const auto layoutRes = keel::fft::FftBatchLayout::from_col_major(
        keel::ArrayRef<keel::usize>(dimsArr, keel::as<keel::usize>(rank)),
        keel::as<keel::usize>(dim - 1),
        axisLen,
        axisLen);
    if (!layoutRes.is_ok()) {
        throw Error("fft: invalid batch layout",
                    0, 0, "fft", "", "numkit:fft:invalidLayout");
    }
    keel::c64 *buf       = y.complexDataMut();
    const keel::usize n  = y.numel();
    const auto kdir      = (dir == +1) ? keel::fft::FftDirection::Forward
                                       : keel::fft::FftDirection::Inverse;
    const keel::Error err = keel::fft::fft_batch(
        keel::ArrayRef<keel::c64>(buf, n),
        *layoutRes,
        kdir,
        keel::fft::FftNormalization::Backward,
        keel::MutArrayRef<keel::c64>(buf, n),
        mr);
    if (!err.is_ok()) {
        throw Error("fft: batch transform failed",
                    0, 0, "fft", "", "numkit:fft:failed");
    }
}

} // namespace

// ── Shared algorithm core (delegated to keel::fft) ─────────────────────
static Value fftAlongDim(const Value &x_in, keel::usize N_req, keel::i32 dim, keel::i32 dir,
                         keel::Allocator *mr, bool downgradeReal = true) {
    Value xPromoted;
    const bool needsPromote = (x_in.type() != ValueType::DOUBLE && !x_in.isComplex());
    if (needsPromote) {
        xPromoted           = ops::createLikeUninit(x_in, ValueType::DOUBLE, mr);
        keel::f64 *pd       = xPromoted.doubleDataMut();
        const keel::usize n = x_in.numel();
        if (x_in.type() == ValueType::SINGLE) {
            const keel::f32 *ps = x_in.singleData();
            numkit::detail::parallel_for(n, 65536u,
                [=](keel::usize beg, keel::usize end) {
                    for (keel::usize i = beg; i < end; ++i)
                        pd[i] = keel::as<keel::f64>(ps[i]);
                }, numkit::detail::kElementwiseMaxWorkers);
        } else {
            for (keel::usize i = 0u; i < n; ++i)
                pd[i] = x_in.elemAsDouble(i);
        }
    }
    const Value &x       = needsPromote ? xPromoted : x_in;
    const auto &d        = x.dims();
    const keel::i32 rank = keel::max<keel::i32>(dim, d.ndim());

    keel::usize inDims[Dims::kMaxRank];
    keel::usize outDims[Dims::kMaxRank];
    for (keel::i32 k = 0; k < rank; ++k) {
        inDims[k]  = (k < d.ndim()) ? d.dim(k) : 1u;
        outDims[k] = inDims[k];
    }

    const keel::usize axisLen    = inDims[dim - 1];
    const keel::usize outAxisLen = (N_req > 0u) ? N_req : axisLen;

    if (axisLen <= 1u && outAxisLen > 1u) {
        throw Error("fft: extending dimension beyond ndims is not supported "
                    "when the axis length is 1",
                    0, 0, "fft", "", "numkit:fft:extendDim");
    }
    outDims[dim - 1] = outAxisLen;
    const Dims outShape(outDims, rank);

    bool anyZero = (x.numel() == 0u);
    for (keel::i32 k = 0; k < rank; ++k) {
        if (outDims[k] == 0u) anyZero = true;
    }
    if (anyZero) {
        return ops::createForDims(
            outShape, (dir == -1) ? ValueType::DOUBLE : ValueType::COMPLEX, mr);
    }

    Value result = ops::createForDimsUninit(outShape, ValueType::COMPLEX, mr);

    const auto layoutRes = keel::fft::FftBatchLayout::from_col_major(
        keel::ArrayRef<keel::usize>(inDims, keel::as<keel::usize>(rank)),
        keel::as<keel::usize>(dim - 1),
        outAxisLen,
        outAxisLen);
    if (!layoutRes.is_ok()) {
        throw Error("fft: invalid batch layout",
                    0, 0, "fft", "", "numkit:fft:invalidLayout");
    }
    const auto &layout = *layoutRes;

    keel::MutArrayRef<keel::c64> dstRef(result.complexDataMut(), result.numel());

    keel::Error fftErr;
    if (x.isComplex()) {
        const auto kdir = (dir == +1) ? keel::fft::FftDirection::Forward
                                      : keel::fft::FftDirection::Inverse;
        fftErr = keel::fft::fft_batch(
            keel::ArrayRef<keel::c64>(x.complexData(), x.numel()),
            layout,
            kdir,
            keel::fft::FftNormalization::Backward,
            dstRef,
            mr);
    } else if (dir == +1) {
        fftErr = keel::fft::fft_batch_real(
            keel::ArrayRef<keel::f64>(x.doubleData(), x.numel()),
            layout,
            keel::fft::FftNormalization::Backward,
            dstRef,
            mr);
    } else {
        // Real-input IFFT: IFFT(x) = conj(FFT(x)) / N since x is real.
        fftErr = keel::fft::fft_batch_real(
            keel::ArrayRef<keel::f64>(x.doubleData(), x.numel()),
            layout,
            keel::fft::FftNormalization::None,
            dstRef,
            mr);
        if (fftErr.is_ok()) {
            const keel::f64 invN    = 1.0 / keel::as<keel::f64>(outAxisLen);
            keel::c64 *out          = result.complexDataMut();
            const keel::usize total = result.numel();
            numkit::detail::parallel_for(total, 65536u,
                [=](keel::usize beg, keel::usize end) {
                    for (keel::usize i = beg; i < end; ++i)
                        out[i] = keel::c64(out[i].real() * invN, -out[i].imag() * invN);
                }, numkit::detail::kElementwiseMaxWorkers);
        }
    }
    if (!fftErr.is_ok()) {
        throw Error("fft: batch transform failed",
                    0, 0, "fft", "", "numkit:fft:failed");
    }

    // ifft: downgrade to real when every imaginary part is within tolerance.
    if (dir == -1 && downgradeReal)
        return downgradeComplexIfAllReal(keel::move(result), mr);

    return result;
}

// ── Public API ─────────────────────────────────────────────────────────

static keel::i32 resolveDefaultDim(const Value &x)
{
    const auto &d = x.dims();
    for (keel::i32 k = 0; k < d.ndim(); ++k) {
        if (d.dim(k) > 1u) return k + 1;
    }
    return 1;
}

Value fft(const Value &x, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    const keel::i32 maxDim = keel::max<keel::i32>(3, x.dims().ndim());
    if (dim < 0 || dim > maxDim || dim > Dims::kMaxRank)
        throw Error("fft: dim out of supported range",
                     0, 0, "fft", "", "numkit:fft:invalidDim");
    if (dim == 0) dim = resolveDefaultDim(x);

    const keel::usize N = (n < 0) ? 0u : keel::as<keel::usize>(n);
    return fftAlongDim(x, N, dim, /*dir=*/1, mr);
}

Value ifft(const Value &X, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    const keel::i32 maxDim = keel::max<keel::i32>(3, X.dims().ndim());
    if (dim < 0 || dim > maxDim || dim > Dims::kMaxRank)
        throw Error("ifft: dim out of supported range",
                     0, 0, "ifft", "", "numkit:ifft:invalidDim");
    if (dim == 0) dim = resolveDefaultDim(X);

    const keel::usize N = (n < 0) ? 0u : keel::as<keel::usize>(n);
    return fftAlongDim(X, N, dim, /*dir=*/-1, mr);
}

Value ifftSymmetric(const Value &X, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    detail::requireNumericOrLogicalInput(X, "ifft", "X", 1);
    const auto &d = X.dims();
    if (d.ndim() > 2)
        throw Error("ifft: the 'symmetric' option supports vectors and matrices only",
                     0, 0, "ifft", "", "numkit:ifft:symmetricNdims");
    keel::i32 useDim = (dim == 0) ? resolveDefaultDim(X) : dim;
    if (useDim != 1 && useDim != 2)
        throw Error("ifft: the 'symmetric' option supports dim 1 or 2",
                     0, 0, "ifft", "", "numkit:ifft:symmetricDim");

    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize origLen = (useDim == 1) ? R : C;
    const keel::usize L       = (n > 0) ? keel::as<keel::usize>(n) : origLen;

    auto getC = [&](keel::usize idx) -> keel::c64 {
        return X.isComplex() ? X.complexData()[idx]
                             : keel::c64(X.elemAsDouble(idx), 0.0);
    };

    const keel::usize outR = (useDim == 1) ? L : R;
    const keel::usize outC = (useDim == 1) ? C : L;
    Value Xh = Value::matrix(outR, outC, ValueType::COMPLEX, mr);
    if (Xh.numel() == 0) return ifft(Xh, keel::as<keel::i32>(L), useDim, mr);
    keel::c64 *h = Xh.complexDataMut();
    for (keel::usize i = 0; i < Xh.numel(); ++i) h[i] = keel::c64(0.0, 0.0);

    const keel::usize nslices = (useDim == 1) ? C : R;
    for (keel::usize s = 0; s < nslices; ++s) {
        auto inIdx  = [&](keel::usize j) { return (useDim == 1) ? (s * R + j) : (s + j * R); };
        auto outIdx = [&](keel::usize j) { return (useDim == 1) ? (s * outR + j) : (s + j * outR); };
        for (keel::usize j = 0; j < L; ++j)
            h[outIdx(j)] = (j < origLen) ? getC(inIdx(j)) : keel::c64(0.0, 0.0);
        h[outIdx(0)] = keel::c64(h[outIdx(0)].real(), 0.0);
        for (keel::usize k = 1; k <= (L - 1) / 2; ++k)
            h[outIdx(L - k)] = keel::conj(h[outIdx(k)]);
        if (L >= 2 && (L % 2) == 0)
            h[outIdx(L / 2)] = keel::c64(h[outIdx(L / 2)].real(), 0.0);
    }

    Value Y = ifft(Xh, keel::as<keel::i32>(L), useDim, mr);
    if (!Y.isComplex()) return Y;
    Value re = Value::matrix(Y.dims().rows(), Y.dims().cols(), ValueType::DOUBLE, mr);
    const keel::c64 *yc = Y.complexData();
    keel::f64 *rd = re.doubleDataMut();
    for (keel::usize i = 0; i < Y.numel(); ++i) rd[i] = yc[i].real();
    return re;
}

Value ifft2Symmetric(const Value &X, keel::Allocator *mr)
{
    const auto &d = X.dims();
    if (d.ndim() > 2)
        throw Error("ifft2: the 'symmetric' option supports 2-D inputs only",
                     0, 0, "ifft2", "", "numkit:ifft2:symmetricNdims");
    const keel::usize R = d.rows(), C = d.cols();
    Value y = X;
    if (C > 1) y = ifftSymmetric(y, -1, 2, mr);
    if (R > 1) y = ifftSymmetric(y, -1, 1, mr);
    if (R <= 1 && C <= 1) {
        const keel::c64 z = X.isComplex() ? X.complexData()[0]
                                        : keel::c64(X.elemAsDouble(0), 0.0);
        return Value::scalar(z.real(), mr);
    }
    return y;
}

Value fft2(const Value &X, keel::i32 m, keel::i32 n, keel::Allocator *mr)
{
    const keel::usize M = (m < 0) ? 0u : keel::as<keel::usize>(m);
    const keel::usize N = (n < 0) ? 0u : keel::as<keel::usize>(n);
    Value Y = fftAlongDim(X, M, 1, /*dir=*/1, mr, /*downgradeReal=*/false);
    if (Y.isEmpty() || Y.numel() == 0u) return Y;
    const keel::usize curCols = (Y.dims().ndim() >= 2) ? Y.dims().dim(1) : 1u;
    if (Y.isComplex() && (N == 0u || N == curCols)) {
        fftAlongDimInPlaceComplex(Y, 2, /*dir=*/1, mr);
        return Y;
    }
    return fftAlongDim(Y, N, 2, /*dir=*/1, mr, /*downgradeReal=*/false);
}

Value ifft2(const Value &X, keel::i32 m, keel::i32 n, keel::Allocator *mr)
{
    const keel::usize M = (m < 0) ? 0u : keel::as<keel::usize>(m);
    const keel::usize N = (n < 0) ? 0u : keel::as<keel::usize>(n);
    Value Y = fftAlongDim(X, M, 1, /*dir=*/-1, mr, /*downgradeReal=*/false);
    if (Y.isEmpty() || Y.numel() == 0u) return Y;
    const keel::usize curCols = (Y.dims().ndim() >= 2) ? Y.dims().dim(1) : 1u;
    if (Y.isComplex() && (N == 0u || N == curCols)) {
        fftAlongDimInPlaceComplex(Y, 2, /*dir=*/-1, mr);
        return downgradeComplexIfAllReal(keel::move(Y), mr);
    }
    return fftAlongDim(Y, N, 2, /*dir=*/-1, mr, /*downgradeReal=*/true);
}

namespace {

inline keel::i32 effectiveNdim(const Value &X)
{
    return keel::max<keel::i32>(2, X.dims().ndim());
}

Value fftnImpl(const Value &X, keel::ArrayRef<keel::usize> sz, keel::i32 dir,
               keel::Allocator *mr)
{
    if (X.isEmpty()) return X;
    const keel::i32 ndim = keel::max<keel::i32>(effectiveNdim(X), keel::as<keel::i32>(sz.size()));
    if (ndim > Dims::kMaxRank || sz.size() > keel::as<keel::usize>(effectiveNdim(X)))
        throw Error("fftn: size vector length exceeds ndims(X)",
                     0, 0, "fftn", "", "numkit:fftn:badSize");

    const keel::usize n0 = (sz.size() >= 1u) ? sz[0] : 0u;
    Value Y = fftAlongDim(X, n0, 1, dir, mr, /*downgradeReal=*/false);
    for (keel::i32 d = 2; d <= ndim; ++d) {
        if (Y.numel() == 0u) break;
        const keel::usize reqN = (keel::as<keel::usize>(d) <= sz.size()) ? sz[keel::as<keel::usize>(d - 1)] : 0u;
        const keel::usize curN = (d <= Y.dims().ndim()) ? Y.dims().dim(d - 1) : 1u;
        if (Y.isComplex() && (reqN == 0u || reqN == curN)) {
            fftAlongDimInPlaceComplex(Y, d, dir, mr);
        } else {
            Y = fftAlongDim(Y, reqN, d, dir, mr, /*downgradeReal=*/false);
        }
    }
    if (dir == -1 && Y.isComplex())
        return downgradeComplexIfAllReal(keel::move(Y), mr);
    return Y;
}

} // anonymous namespace

Value fftn(const Value &X, keel::ArrayRef<keel::usize> sz,
           keel::Allocator *mr)
{
    return fftnImpl(X, sz, /*dir=*/1, mr);
}

Value ifftn(const Value &X, keel::ArrayRef<keel::usize> sz,
            keel::Allocator *mr)
{
    return fftnImpl(X, sz, /*dir=*/-1, mr);
}

static Value cztVector(const keel::c64 *xData, keel::usize N, keel::i32 m, keel::c64 w, keel::c64 a, keel::Allocator *mr)
{
    if (m <= 0 || N == 0) return Value::complexMatrix(0, 0, mr);
    const keel::usize M = keel::as<keel::usize>(m);
    Value Y = Value::complexMatrix(1, M, mr);
    (void)stem::signal::czt(keel::ArrayRef<keel::c64>(xData, N), M, w, a,
                            keel::MutArrayRef<keel::c64>(Y.complexDataMut(), M), mr);
    return Y;
}

Value czt(const Value &x, keel::i32 m, keel::c64 w, keel::c64 a, keel::Allocator *mr)
{
detail::requireFloatInput(x, "czt");
    if (x.isEmpty()) return Value::complexMatrix(0, 0, mr);

    const auto &d = x.dims();
    const keel::usize R = d.rows();
    const keel::usize C = d.cols();

    const bool isVector = (R == 1 || C == 1) && !d.is3D();
    if (isVector) {
        const keel::usize N = x.numel();
        keel::ArenaTemp arena = keel::get_scratch(mr);
        keel::Array<keel::c64> buf(N, arena.allocator());
        if (x.isComplex()) {
            const keel::c64 *xc = x.complexData();
            for (keel::usize i = 0; i < N; ++i) buf[i] = xc[i];
        } else {
            for (keel::usize i = 0; i < N; ++i) buf[i] = keel::c64(x.elemAsDouble(i), 0.0);
        }
        Value y = cztVector(buf.data(), N, m, w, a, mr);
        if (R == 1) return y;
        Value yCol = Value::complexMatrix(keel::as<keel::usize>(m), 1, mr);
        keel::c64 *col = yCol.complexDataMut();
        const keel::c64 *row = y.complexData();
        for (keel::i32 k = 0; k < m; ++k) col[k] = row[k];
        return yCol;
    }

    const keel::i32 nd = d.ndim();
    keel::Array<keel::usize> outDims(nd, mr);
    outDims[0] = keel::as<keel::usize>(m);
    for (keel::i32 i = 1; i < nd; ++i)
        outDims[keel::as<keel::usize>(i)] = d.dim(i);
    Value out = (nd <= 2)
        ? Value::complexMatrix(keel::as<keel::usize>(m), C, mr)
        : Value::matrixND(outDims.data(), nd, ValueType::COMPLEX, mr);
    keel::c64 *od = out.complexDataMut();
    const keel::usize nCols = (R > 0) ? (x.numel() / R) : 0;
    keel::ArenaTemp arena = keel::get_scratch(mr);
    keel::Array<keel::c64> col(R, arena.allocator());
    for (keel::usize c = 0; c < nCols; ++c) {
        if (x.isComplex()) {
            const keel::c64 *xc = x.complexData();
            for (keel::usize r = 0; r < R; ++r) col[r] = xc[c * R + r];
        } else {
            for (keel::usize r = 0; r < R; ++r) col[r] = keel::c64(x.elemAsDouble(c * R + r), 0.0);
        }
        Value y = cztVector(col.data(), R, m, w, a, mr);
        const keel::c64 *yd = y.complexData();
        for (keel::i32 k = 0; k < m; ++k) od[c * m + k] = yd[k];
    }
    return out;
}

Value interpft(const Value &x, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    if (n <= 0)
        throw Error("interpft: output length n must be positive",
                     0, 0, "interpft", "", "numkit:interpft:badN");
    if (dim < 0 || dim > 3)
        throw Error("interpft: dim must be 0 (auto), 1, 2, or 3",
                     0, 0, "interpft", "", "numkit:interpft:badDim");

    keel::i32 useDim = dim;
    if (useDim == 0) {
        const auto &d = x.dims();
        if (d.rows() > 1)                   useDim = 1;
        else if (d.cols() > 1)              useDim = 2;
        else if (d.is3D() && d.pages() > 1) useDim = 3;
        else                                useDim = 1;
    }

    const auto &d = x.dims();
    keel::usize mLen = 1;
    if      (useDim == 1) mLen = d.rows();
    else if (useDim == 2) mLen = d.cols();
    else if (useDim == 3) mLen = d.pages();
    if (mLen == 0)
        return x;
    if (keel::as<keel::usize>(n) == mLen)
        return x;

    Value X = fft(x, /*n=*/-1, useDim, mr);

    const keel::usize nOut = keel::as<keel::usize>(n);
    const keel::usize half = mLen / 2;

    auto pickN = [&](keel::usize r, keel::usize c) -> Value {
        Value Y = Value::complexMatrix(r, c, mr);
        auto *dst = Y.complexDataMut();
        for (keel::usize i = 0; i < r * c; ++i) dst[i] = {0.0, 0.0};
        return Y;
    };

    auto scaleVal = [&](Value v) -> Value {
        const keel::f64 s = keel::as<keel::f64>(nOut) / keel::as<keel::f64>(mLen);
        const keel::usize total = v.numel();
        if (v.type() == ValueType::COMPLEX) {
            auto *p = v.complexDataMut();
            for (keel::usize i = 0; i < total; ++i) p[i] *= s;
        } else if (v.type() == ValueType::DOUBLE) {
            auto *p = v.doubleDataMut();
            for (keel::usize i = 0; i < total; ++i) p[i] *= s;
        }
        return v;
    };

    if (useDim == 1 && (d.ndim() <= 2)) {
        const keel::usize cols = d.cols();
        Value Y = pickN(nOut, cols);
        const auto *src = X.complexData();
        auto *dst       = Y.complexDataMut();
        for (keel::usize c = 0; c < cols; ++c) {
            const keel::usize srcCol = c * mLen;
            const keel::usize dstCol = c * nOut;
            for (keel::usize i = 0; i <= half && i < nOut; ++i)
                dst[dstCol + i] = src[srcCol + i];
            const keel::usize backLen = mLen - half - 1;
            for (keel::usize i = 0; i < backLen; ++i) {
                if (nOut - backLen + i < nOut)
                    dst[dstCol + nOut - backLen + i] =
                        src[srcCol + half + 1 + i];
            }
            if ((mLen & 1u) == 0u && nOut > mLen) {
                const keel::usize mid = half;
                dst[dstCol + mid] = src[srcCol + mid] * 0.5;
                if (nOut - mid < nOut)
                    dst[dstCol + nOut - mid] = src[srcCol + mid] * 0.5;
            }
        }
        return scaleVal(ifft(Y, /*n=*/-1, 1, mr));
    }

    if (useDim == 2 && (d.ndim() <= 2)) {
        const keel::usize rows = d.rows();
        Value Y = pickN(rows, nOut);
        const auto *src = X.complexData();
        auto *dst       = Y.complexDataMut();
        const keel::usize backLen = mLen - half - 1;
        for (keel::usize r = 0; r < rows; ++r) {
            for (keel::usize i = 0; i <= half && i < nOut; ++i)
                dst[i * rows + r] = src[i * rows + r];
            for (keel::usize i = 0; i < backLen; ++i) {
                if (nOut - backLen + i < nOut)
                    dst[(nOut - backLen + i) * rows + r] =
                        src[(half + 1 + i) * rows + r];
            }
            if ((mLen & 1u) == 0u && nOut > mLen) {
                const keel::usize mid = half;
                dst[mid * rows + r] = src[mid * rows + r] * 0.5;
                if (nOut - mid < nOut)
                    dst[(nOut - mid) * rows + r] = src[mid * rows + r] * 0.5;
            }
        }
        return scaleVal(ifft(Y, /*n=*/-1, 2, mr));
    }

    throw Error("interpft: dim 3 / N-D inputs not yet supported",
                 0, 0, "interpft", "", "numkit:interpft:dimUnsupported");
}

} // namespace numkit::signal
