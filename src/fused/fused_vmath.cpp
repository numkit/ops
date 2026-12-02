// ops/src/fused/fused_vmath.cpp
//
// Unified fused unary & transcendental affine / shift-divide kernels backed by
// keel::vmath. Compiled unconditionally for both NUMKIT_WITH_SIMD=ON and OFF so
// fused expressions stay bit-identical to unfused numkit::builtin::elfun ops.

#include <keel/core.h>
#include <keel/vmath.h>
#include <numkit/ops/fused/fused_kernels.hpp>

namespace numkit::ops {

namespace {

inline keel::vmath::UnaryOp toVmathOp(UnaryAffineFn fn) noexcept
{
    switch (fn) {
    case UnaryAffineFn::Sqrt:  return keel::vmath::UnaryOp::Sqrt;
    case UnaryAffineFn::Floor: return keel::vmath::UnaryOp::Floor;
    case UnaryAffineFn::Ceil:  return keel::vmath::UnaryOp::Ceil;
    case UnaryAffineFn::Fix:   return keel::vmath::UnaryOp::Trunc;
    case UnaryAffineFn::Round: return keel::vmath::UnaryOp::Round;
    }
    return keel::vmath::UnaryOp::Sqrt;
}

inline keel::vmath::UnaryOp toVmathOp(TransAffineFn fn) noexcept
{
    switch (fn) {
    case TransAffineFn::Exp:   return keel::vmath::UnaryOp::Exp;
    case TransAffineFn::Expm1: return keel::vmath::UnaryOp::Expm1;
    case TransAffineFn::Log:   return keel::vmath::UnaryOp::Log;
    case TransAffineFn::Log2:  return keel::vmath::UnaryOp::Log2;
    case TransAffineFn::Log10: return keel::vmath::UnaryOp::Log10;
    case TransAffineFn::Sin:   return keel::vmath::UnaryOp::Sin;
    case TransAffineFn::Cos:   return keel::vmath::UnaryOp::Cos;
    case TransAffineFn::Tanh:  return keel::vmath::UnaryOp::Tanh;
    case TransAffineFn::Sinh:  return keel::vmath::UnaryOp::Sinh;
    case TransAffineFn::Atan:  return keel::vmath::UnaryOp::Atan;
    case TransAffineFn::Asinh: return keel::vmath::UnaryOp::Asinh;
    case TransAffineFn::Asin:  return keel::vmath::UnaryOp::Asin;
    case TransAffineFn::Acos:  return keel::vmath::UnaryOp::Acos;
    case TransAffineFn::Acosh: return keel::vmath::UnaryOp::Acosh;
    case TransAffineFn::Atanh: return keel::vmath::UnaryOp::Atanh;
    case TransAffineFn::Log1p: return keel::vmath::UnaryOp::Log1p;
    case TransAffineFn::Cosh:  return keel::vmath::UnaryOp::Cosh;
    case TransAffineFn::Tan:   return keel::vmath::UnaryOp::Tan;
    }
    return keel::vmath::UnaryOp::Sin;
}

} // namespace

void fusedUnaryAffine(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                      UnaryAffineFn fn, keel::f64 *out, keel::usize n)
{
    keel::vmath::unary_affine(toVmathOp(fn), x, scale, offset, out, n);
}

void fusedUnaryAffine(const keel::f32 *x, keel::f32 scale, keel::f32 offset,
                      UnaryAffineFn fn, keel::f32 *out, keel::usize n)
{
    keel::vmath::unary_affine(toVmathOp(fn), x, scale, offset, out, n);
}

bool tryFusedUnaryAffine(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                         UnaryAffineFn fn, keel::f64 *out, keel::usize n)
{
    return keel::vmath::try_unary_affine(toVmathOp(fn), x, scale, offset, out, n);
}

bool tryFusedUnaryAffine(const keel::f32 *x, keel::f32 scale, keel::f32 offset,
                         UnaryAffineFn fn, keel::f32 *out, keel::usize n)
{
    return keel::vmath::try_unary_affine(toVmathOp(fn), x, scale, offset, out, n);
}

void fusedUnaryShiftDiv(const keel::f64 *x, keel::f64 sub, keel::f64 div,
                        UnaryAffineFn fn, keel::f64 *out, keel::usize n)
{
    keel::vmath::unary_shift_div(toVmathOp(fn), x, sub, div, out, n);
}

void fusedUnaryShiftDiv(const keel::f32 *x, keel::f32 sub, keel::f32 div,
                        UnaryAffineFn fn, keel::f32 *out, keel::usize n)
{
    keel::vmath::unary_shift_div(toVmathOp(fn), x, sub, div, out, n);
}

bool tryFusedUnaryShiftDiv(const keel::f64 *x, keel::f64 sub, keel::f64 div,
                           UnaryAffineFn fn, keel::f64 *out, keel::usize n)
{
    return keel::vmath::try_unary_shift_div(toVmathOp(fn), x, sub, div, out, n);
}

bool tryFusedUnaryShiftDiv(const keel::f32 *x, keel::f32 sub, keel::f32 div,
                           UnaryAffineFn fn, keel::f32 *out, keel::usize n)
{
    return keel::vmath::try_unary_shift_div(toVmathOp(fn), x, sub, div, out, n);
}

void fusedTransAffine(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                      TransAffineFn fn, keel::f64 *out, keel::usize n)
{
    keel::vmath::unary_affine(toVmathOp(fn), x, scale, offset, out, n);
}

void fusedTransAffine(const keel::f32 *x, keel::f32 scale, keel::f32 offset,
                      TransAffineFn fn, keel::f32 *out, keel::usize n)
{
    keel::vmath::unary_affine(toVmathOp(fn), x, scale, offset, out, n);
}

bool tryFusedTransAffine(const keel::f64 *x, keel::f64 scale, keel::f64 offset,
                         TransAffineFn fn, keel::f64 *out, keel::usize n)
{
    return keel::vmath::try_unary_affine(toVmathOp(fn), x, scale, offset, out, n);
}

bool tryFusedTransAffine(const keel::f32 *x, keel::f32 scale, keel::f32 offset,
                         TransAffineFn fn, keel::f32 *out, keel::usize n)
{
    return keel::vmath::try_unary_affine(toVmathOp(fn), x, scale, offset, out, n);
}

void fusedTransShiftDiv(const keel::f64 *x, keel::f64 sub, keel::f64 div,
                        TransAffineFn fn, keel::f64 *out, keel::usize n)
{
    keel::vmath::unary_shift_div(toVmathOp(fn), x, sub, div, out, n);
}

void fusedTransShiftDiv(const keel::f32 *x, keel::f32 sub, keel::f32 div,
                        TransAffineFn fn, keel::f32 *out, keel::usize n)
{
    keel::vmath::unary_shift_div(toVmathOp(fn), x, sub, div, out, n);
}

bool tryFusedTransShiftDiv(const keel::f64 *x, keel::f64 sub, keel::f64 div,
                           TransAffineFn fn, keel::f64 *out, keel::usize n)
{
    return keel::vmath::try_unary_shift_div(toVmathOp(fn), x, sub, div, out, n);
}

bool tryFusedTransShiftDiv(const keel::f32 *x, keel::f32 sub, keel::f32 div,
                           TransAffineFn fn, keel::f32 *out, keel::usize n)
{
    return keel::vmath::try_unary_shift_div(toVmathOp(fn), x, sub, div, out, n);
}

} // namespace numkit::ops
