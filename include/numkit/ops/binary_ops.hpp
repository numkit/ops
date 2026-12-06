// toolboxes/builtin/src/lang/operators/backends/binary_ops_loops.hpp
//
// Private declarations for the backend-split binary-op inner loops.
// Implemented by exactly one of backends/MStdBinaryOps_{portable,simd}.cpp
// depending on NUMKIT_WITH_SIMD. Callers (binary_ops.cpp) use these
// only for the 2D same-shape DOUBLE fast path — every other shape
// (broadcasting, 3D, type mismatch) goes through the general
// elementwiseDouble() helper in helpers.hpp unchanged.

#pragma once

#include <keel/core.h>
#include <keel/complex.h>

namespace numkit::ops::detail {

void plusLoop   (const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n);
void minusLoop  (const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n);
void timesLoop  (const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n);
void rdivideLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n);

enum class DoubleBinOp : keel::u8 { Plus = 0, Minus = 1, Times = 2, Rdivide = 3 };
enum class ComplexBinOp : keel::u8 { Plus = 0, Minus = 1, Times = 2, Rdivide = 3 };
enum class ComplexOperandTag : keel::u8 { Complex = 0, Double = 1, Single = 2 };

// SIMD + parallel_for 2D column/row/scalar broadcast for real double arrays
// (column-major: ar/ac and br/bc already validated against outR/outC).
void broadcastDoubleLoop(DoubleBinOp op,
                         const keel::f64 *a, keel::usize ar, keel::usize ac,
                         const keel::f64 *b, keel::usize br, keel::usize bc,
                         keel::f64 *out, keel::usize outR, keel::usize outC);

// Highway SIMD + parallel_for complex & mixed real-complex elementwise ops.
// The complex-output loops return `true` iff any output element has imag != 0.0
// (including NaN), letting callers skip the second-pass narrowComplex scan.
bool complexPlusLoop   (const keel::c64 *a, const keel::c64 *b, keel::c64 *out, keel::usize n);
bool complexMinusLoop  (const keel::c64 *a, const keel::c64 *b, keel::c64 *out, keel::usize n);
bool complexTimesLoop  (const keel::c64 *a, const keel::c64 *b, keel::c64 *out, keel::usize n);
bool complexRdivideLoop(const keel::c64 *a, const keel::c64 *b, keel::c64 *out, keel::usize n);
bool complexConjLoop   (const keel::c64 *x, keel::c64 *out, keel::usize n);
void complexRealLoop   (const keel::c64 *x, keel::f64 *out, keel::usize n);
void complexImagLoop   (const keel::c64 *x, keel::f64 *out, keel::usize n);
void complexRealToSingleLoop(const keel::c64 *x, keel::f32 *out, keel::usize n);

// Serial SIMD 1D span kernel (safe inside outer parallel_for) for complex and
// mixed real-complex (Complex / Double / Single) operands with unit or 0 stride.
bool complexSpanLoop(ComplexBinOp op,
                     const void *a, ComplexOperandTag ta, keel::usize strideA,
                     const void *b, ComplexOperandTag tb, keel::usize strideB,
                     keel::c64 *out, keel::usize n);

// SIMD + parallel_for 1D/2D/coalesced-ND broadcast for complex and mixed
// real-complex (Complex / Double / Single) arrays without promoteToComplex copy.
bool broadcastComplexLoop(ComplexBinOp op,
                          const void *a, ComplexOperandTag ta, keel::usize ar, keel::usize ac,
                          const void *b, ComplexOperandTag tb, keel::usize br, keel::usize bc,
                          keel::c64 *out, keel::usize outR, keel::usize outC);

// Shared scalar bodies for the small-N gate ↔ portable fallback. The *Loop
// entry points above forward here (portable) or call it from their small-N gate
// (Highway), so the gate and the fallback are one definition and the loop lives
// in a lambda-free TU (binary_scalar.cpp) that auto-vectorizes regardless of the
// dispatcher's parallel_for capture. See bugs/ops/cheap-elementwise-simd-small-n.
void plusScalar   (const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n);
void minusScalar  (const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n);
void timesScalar  (const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n);
void rdivideScalar(const keel::f64 *a, const keel::f64 *b, keel::f64 *out, keel::usize n);

// Matrix multiply over column-major real doubles.
//  A: M×K at memory layout a[k*M + i]
//  B: K×N at memory layout b[j*K + k]
//  C: M×N written as c[j*M + i]; caller allocates, this function zeros
// and then accumulates. Loop order is (j, k, i) — SAXPY down columns of
// A with the (k,j) element of B as the scalar — cache-friendly and
// directly vectorisable with MulAdd.
void matmulDoubleLoop(const keel::f64 *a, const keel::f64 *b, keel::f64 *c,
                      keel::usize M, keel::usize N, keel::usize K);
void matmulDoubleLoopSerial(const keel::f64 *a, const keel::f64 *b, keel::f64 *c,
                            keel::usize M, keel::usize N, keel::usize K);

} // namespace numkit::ops::detail
