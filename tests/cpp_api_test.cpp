// Engine-free direct C++ API tests for numkit::ops & numkit::builtin (<numkit/ops.hpp>).

#include <gtest/gtest.h>

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <numkit/ops.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include <initializer_list>

namespace nb = numkit::builtin;
namespace no = numkit::ops;
using numkit::Value;
using numkit::ValueType;

namespace {

Value makeRowVec(std::initializer_list<double> vals)
{
    Value v = Value::matrix(1u, vals.size(), ValueType::DOUBLE);
    double *dst = v.doubleDataMut();
    keel::usize i = 0u;
    for (double x : vals) dst[i++] = x;
    return v;
}

Value makeColVec(std::initializer_list<double> vals)
{
    Value v = Value::matrix(vals.size(), 1u, ValueType::DOUBLE);
    double *dst = v.doubleDataMut();
    keel::usize i = 0u;
    for (double x : vals) dst[i++] = x;
    return v;
}

} // namespace

TEST(OpsCppApiTest, ArithmeticAndInnerProduct)
{
    const Value a = makeRowVec({1.0, 2.0, 3.0});
    const Value b = makeRowVec({4.0, 5.0, 6.0});
    const Value s = nb::plus(a, b);
    EXPECT_EQ(s.dims().rows(), 1u);
    EXPECT_EQ(s.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(s(0), 5.0);
    EXPECT_DOUBLE_EQ(s(2), 9.0);

    const Value p = nb::times(a, Value::scalar(2.0));
    EXPECT_DOUBLE_EQ(p(1), 4.0);

    // 1x3 * 3x1 exercises the shared dotMatScalar real fast path.
    const Value bCol = makeColVec({4.0, 5.0, 6.0});
    const Value dotVal = nb::mtimes(a, bCol);
    EXPECT_TRUE(dotVal.isScalar());
    EXPECT_DOUBLE_EQ(dotVal.toScalar(), 32.0);

    // Complex 1x2 * 2x1 exercises the complex dotMatScalar fast path.
    Value ca = Value::matrix(1u, 2u, ValueType::COMPLEX);
    ca.complexDataMut()[0] = keel::c64(1.0, 2.0);
    ca.complexDataMut()[1] = keel::c64(3.0, -1.0);
    Value cb = Value::matrix(2u, 1u, ValueType::COMPLEX);
    cb.complexDataMut()[0] = keel::c64(2.0, 1.0);
    cb.complexDataMut()[1] = keel::c64(0.0, 4.0);
    const Value cdot = nb::mtimes(ca, cb);
    EXPECT_TRUE(cdot.isComplex());
    EXPECT_DOUBLE_EQ(cdot.toComplexScalar().real(), 4.0);
    EXPECT_DOUBLE_EQ(cdot.toComplexScalar().imag(), 17.0);
}

TEST(OpsCppApiTest, ElementaryMathAndComplexPromotion)
{
    const Value x = makeRowVec({0.0, keel::kPi / 2.0});
    const Value y = nb::sin(x);
    EXPECT_NEAR(y(0), 0.0, 1e-12);
    EXPECT_NEAR(y(1), 1.0, 1e-12);

    const Value r = nb::round(makeRowVec({-2.5, 2.5}));
    EXPECT_DOUBLE_EQ(r(0), -3.0);
    EXPECT_DOUBLE_EQ(r(1), 3.0);

    const Value cx = nb::complex(makeRowVec({1.0, 2.0}), makeRowVec({3.0, -4.0}));
    EXPECT_TRUE(cx.isComplex());
    EXPECT_DOUBLE_EQ(cx.complexData()[1].real(), 2.0);
    EXPECT_DOUBLE_EQ(cx.complexData()[1].imag(), -4.0);

    const Value a1 = nb::asecd(Value::scalar(2.0));
    EXPECT_NEAR(a1.toScalar(), 60.0, 1e-11);

    const Value a2 = nb::asecd(Value::scalar(0.5));
    EXPECT_TRUE(a2.isComplex());
    EXPECT_NE(a2.toComplexScalar().imag(), 0.0);
}

TEST(OpsCppApiTest, ArrayManipulationGridsAndSort)
{
    const Value l = nb::linspace(0.0, 10.0, 6);
    EXPECT_EQ(l.numel(), 6u);
    EXPECT_DOUBLE_EQ(l(0), 0.0);
    EXPECT_DOUBLE_EQ(l(5), 10.0);

    const Value mat = nb::reshape(l, 2u, 3u);
    EXPECT_EQ(mat.dims().rows(), 2u);
    EXPECT_EQ(mat.dims().cols(), 3u);

    const auto [gx, gy] = nb::meshgrid(makeRowVec({1.0, 2.0}), makeRowVec({10.0, 20.0, 30.0}));
    EXPECT_EQ(gx.dims().rows(), 3u);
    EXPECT_EQ(gx.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(gx(2, 1), 2.0);
    EXPECT_DOUBLE_EQ(gy(2, 1), 30.0);

    const auto [nx, ny] = nb::ndgrid(makeRowVec({1.0, 2.0}), makeRowVec({10.0, 20.0, 30.0}));
    EXPECT_EQ(nx.dims().rows(), 2u);
    EXPECT_EQ(nx.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(nx(1, 2), 2.0);
    EXPECT_DOUBLE_EQ(ny(1, 2), 30.0);

    const auto [sv, idx] = nb::sort(makeRowVec({3.0, 1.0, 2.0}));
    EXPECT_DOUBLE_EQ(sv(0), 1.0);
    EXPECT_DOUBLE_EQ(sv(2), 3.0);
    EXPECT_DOUBLE_EQ(idx(0), 2.0);
}

TEST(OpsCppApiTest, ReductionsSetsAndLogical)
{
    const Value v = makeRowVec({1.0, 2.0, 3.0, 2.0});
    EXPECT_DOUBLE_EQ(nb::sum(v).toScalar(), 8.0);
    EXPECT_DOUBLE_EQ(nb::mean(v).toScalar(), 2.0);
    EXPECT_TRUE(nb::anyOf(v).toBool());
    EXPECT_TRUE(nb::allOf(v).toBool());

    const Value u = nb::unique(v);
    EXPECT_EQ(u.numel(), 3u);
    EXPECT_DOUBLE_EQ(u(0), 1.0);
    EXPECT_DOUBLE_EQ(u(2), 3.0);

    Value ca = Value::matrix(1u, 2u, ValueType::COMPLEX);
    ca.complexDataMut()[0] = keel::c64(1.0, 1.0);
    ca.complexDataMut()[1] = keel::c64(9.0, 0.0);
    Value cb = Value::matrix(1u, 2u, ValueType::COMPLEX);
    cb.complexDataMut()[0] = keel::c64(5.0, 2.0);
    cb.complexDataMut()[1] = keel::c64(1.0, 1.0);
    const auto [tf, loc] = nb::ismemberComplex(ca, cb, true);
    EXPECT_EQ(tf.logicalData()[0], 1u);
    EXPECT_EQ(tf.logicalData()[1], 0u);
    EXPECT_DOUBLE_EQ(loc(0), 2.0);
    EXPECT_DOUBLE_EQ(loc(1), 0.0);

    // Type-preserving & orientation-preserving C++ unique / setops
    Value i8Col = Value::matrix(4u, 1u, ValueType::INT8);
    i8Col.int8DataMut()[0] = 3;
    i8Col.int8DataMut()[1] = 1;
    i8Col.int8DataMut()[2] = 3;
    i8Col.int8DataMut()[3] = 2;
    const Value u8 = nb::unique(i8Col);
    EXPECT_EQ(u8.type(), ValueType::INT8);
    EXPECT_EQ(u8.dims().rows(), 3u);
    EXPECT_EQ(u8.dims().cols(), 1u);
    EXPECT_EQ(u8.int8Data()[0], 1);
    EXPECT_EQ(u8.int8Data()[2], 3);

    Value f32Row = Value::matrix(1u, 3u, ValueType::SINGLE);
    f32Row.singleDataMut()[0] = 5.0f;
    f32Row.singleDataMut()[1] = 2.0f;
    f32Row.singleDataMut()[2] = 5.0f;
    const Value uf = nb::unique(f32Row);
    EXPECT_EQ(uf.type(), ValueType::SINGLE);
    EXPECT_EQ(uf.dims().rows(), 1u);
    EXPECT_EQ(uf.dims().cols(), 2u);
    EXPECT_FLOAT_EQ(uf.singleData()[0], 2.0f);

    Value cQ = Value::fromString("ba");
    Value cS = Value::fromString("abc");
    const auto [tfChar, locChar] = nb::ismemberWithLoc(cQ, cS);
    EXPECT_EQ(tfChar.logicalData()[0], 1u);
    EXPECT_DOUBLE_EQ(locChar(0), 2.0);
    EXPECT_DOUBLE_EQ(locChar(1), 1.0);

    Value s1 = Value::matrix(1u, 3u, ValueType::INT16);
    s1.int16DataMut()[0] = 3;
    s1.int16DataMut()[1] = 1;
    s1.int16DataMut()[2] = 2;
    Value s2 = Value::matrix(1u, 3u, ValueType::INT16);
    s2.int16DataMut()[0] = 2;
    s2.int16DataMut()[1] = 4;
    s2.int16DataMut()[2] = 1;
    const Value si = nb::setIntersect(s1, s2);
    EXPECT_EQ(si.type(), ValueType::INT16);
    EXPECT_EQ(si.numel(), 2u);
    EXPECT_EQ(si.int16Data()[0], 1);
    EXPECT_EQ(si.int16Data()[1], 2);
}

TEST(OpsCppApiTest, DatatypesTextPolynomialsAndSpecialFunctions)
{
    const Value ch = nb::toChar(makeRowVec({65.0, 66.0, 67.0}));
    EXPECT_TRUE(ch.isChar());
    EXPECT_EQ(ch.toString(), "ABC");

    const Value st = nb::toString(makeRowVec({1.0, 2.5}));
    EXPECT_TRUE(st.isString());
    EXPECT_EQ(st.stringElemRef(1), "2.5");

    const Value lg = nb::logical(makeRowVec({0.0, -3.0, 2.0}));
    EXPECT_TRUE(lg.isLogical());
    EXPECT_EQ(lg.logicalData()[0], 0u);
    EXPECT_EQ(lg.logicalData()[1], 1u);

    const Value nanVec = makeRowVec({1.0, keel::Limits<double>::quiet_nan()});
    const Value miss = nb::ismissing(nanVec);
    EXPECT_EQ(miss.logicalData()[0], 0u);
    EXPECT_EQ(miss.logicalData()[1], 1u);

    // Polynomial p(x) = 2x^2 + 3x + 1 evaluated at x = 2 -> 15.
    EXPECT_DOUBLE_EQ(nb::polyval(makeRowVec({2.0, 3.0, 1.0}), Value::scalar(2.0)).toScalar(), 15.0);

    const Value yq = nb::interp1(makeRowVec({0.0, 2.0}), makeRowVec({0.0, 4.0}), Value::scalar(1.0));
    EXPECT_NEAR(yq.toScalar(), 2.0, 1e-12);

    EXPECT_NEAR(nb::trapz(makeRowVec({0.0, 1.0, 2.0}), makeRowVec({0.0, 2.0, 4.0})).toScalar(), 4.0, 1e-12);

    // Structured-binding ValueOut<3> companion for gcd.
    const auto [g, u, v] = nb::gcd<3>(Value::scalar(12.0), Value::scalar(18.0));
    EXPECT_DOUBLE_EQ(g.toScalar(), 6.0);
    EXPECT_DOUBLE_EQ(12.0 * u.toScalar() + 18.0 * v.toScalar(), 6.0);

    EXPECT_NEAR(nb::gamma(Value::scalar(5.0)).toScalar(), 24.0, 1e-11);
    EXPECT_NEAR(nb::marcumq(Value::scalar(0.0), Value::scalar(1.0), 1).toScalar(),
                keel::exp(-0.5), 1e-12);

    no::RngContext rng;
    rng.seed(42u);
    const Value rn = no::rand(rng, 2u, 3u);
    EXPECT_EQ(rn.dims().rows(), 2u);
    EXPECT_EQ(rn.dims().cols(), 3u);
    const Value ri = no::randi(rng, 10, 1u, 4u);
    EXPECT_EQ(ri.numel(), 4u);
}
