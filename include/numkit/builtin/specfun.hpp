// src/builtin/include/numkit/builtin/specfun.hpp
//
// Pure C++ Special mathematical functions (gamma, beta, bessel, erf, combinatorics).
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

/// @addtogroup group_ops
/// @{


/// @file
/// @ingroup group_ops
/// @brief Special mathematical functions (gamma, beta, erf, Bessel, Airy, combinatorics).
///
/// Provides a clean, engine-free C++ API for special functions across analysis,
/// number theory, combinatorics, and mathematical physics.

// ── Gamma & Beta Functions ──────────────────────────────────────────────────

/// @brief Complete gamma function (`Γ(x)`).
/// @param x Input value or array.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Array containing gamma function values.
/// @see gammaln, gammainc, psi
[[nodiscard]] Value gamma(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Logarithm of the absolute value of the gamma function (`ln|Γ(x)|`).
/// @param x Input value or array.
/// @param mr Memory resource.
/// @return Array containing log-gamma values.
/// @see gamma, psi
[[nodiscard]] Value gammaln(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Incomplete gamma function (`P(a, x)`).
/// @param x Upper limit of integration.
/// @param a Scaling parameter.
/// @param mr Memory resource.
/// @return Regularized lower incomplete gamma values.
/// @see gamma, gammaincinv
[[nodiscard]] Value gammainc(const Value &x, const Value &a, keel::Allocator *mr = nullptr);

/// @brief Inverse incomplete gamma function.
/// @param y Function value in [0, 1].
/// @param a Scaling parameter.
/// @param mr Memory resource.
/// @return Value `x` such that `gammainc(x, a) == y`.
/// @see gammainc
[[nodiscard]] Value gammaincinv(const Value &y, const Value &a, keel::Allocator *mr = nullptr);

/// @brief Digamma / polygamma function (`ψ(x) = d/dx ln Γ(x)`).
/// @param x Input value or array.
/// @param mr Memory resource.
/// @return Logarithmic derivative of gamma function.
/// @see gamma, gammaln
[[nodiscard]] Value psi(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Beta function (`B(z, w) = Γ(z)Γ(w) / Γ(z+w)`).
/// @param z First parameter.
/// @param w Second parameter.
/// @param mr Memory resource.
/// @return Beta function values.
/// @see betaln, betainc
[[nodiscard]] Value beta(const Value &z, const Value &w, keel::Allocator *mr = nullptr);

/// @brief Natural logarithm of the beta function (`ln B(z, w)`).
/// @param z First parameter.
/// @param w Second parameter.
/// @param mr Memory resource.
/// @return Log-beta values.
/// @see beta
[[nodiscard]] Value betaln(const Value &z, const Value &w, keel::Allocator *mr = nullptr);

/// @brief Incomplete beta function (`I_x(z, w)`).
/// @param x Upper limit in [0, 1].
/// @param z First parameter.
/// @param w Second parameter.
/// @param mr Memory resource.
/// @return Regularized incomplete beta values.
/// @see beta, betaincinv
[[nodiscard]] Value betainc(const Value &x, const Value &z, const Value &w, keel::Allocator *mr = nullptr);

/// @brief Inverse incomplete beta function.
/// @param y Value in [0, 1].
/// @param z First parameter.
/// @param w Second parameter.
/// @param mr Memory resource.
/// @return Value `x` such that `betainc(x, z, w) == y`.
/// @see betainc
[[nodiscard]] Value betaincinv(const Value &y, const Value &z, const Value &w, keel::Allocator *mr = nullptr);

// ── Error Functions ─────────────────────────────────────────────────────────

/// @brief Error function (`erf(x) = 2/√π ∫_0^x e^(-t^2) dt`).
/// @param x Input value or array.
/// @param mr Memory resource.
/// @return Error function values.
/// @see erfc, erfinv
[[nodiscard]] Value erf(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Complementary error function (`erfc(x) = 1 - erf(x)`).
/// @param x Input value or array.
/// @param mr Memory resource.
/// @return Complementary error function values.
/// @see erf, erfcx
[[nodiscard]] Value erfc(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Scaled complementary error function (`erfcx(x) = exp(x^2) * erfc(x)`).
/// @param x Input value or array.
/// @param mr Memory resource.
/// @return Scaled complementary error values.
/// @see erfc
[[nodiscard]] Value erfcx(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Inverse error function (`erfinv(y)`).
/// @param x Value in (-1, 1).
/// @param mr Memory resource.
/// @return Value `y` such that `erf(y) == x`.
/// @see erf, erfcinv
[[nodiscard]] Value erfinv(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Inverse complementary error function (`erfcinv(y)`).
/// @param x Value in (0, 2).
/// @param mr Memory resource.
/// @return Value `y` such that `erfc(y) == x`.
/// @see erfc, erfinv
[[nodiscard]] Value erfcinv(const Value &x, keel::Allocator *mr = nullptr);

// ── Bessel & Airy Functions ─────────────────────────────────────────────────

/// @brief Bessel function of the first kind (`J_ν(z)`).
/// @param nu Order of the Bessel function.
/// @param z Argument.
/// @param mr Memory resource.
/// @return Bessel function values.
/// @see bessely, besseli, besselk
[[nodiscard]] Value besselj(const Value &nu, const Value &z, keel::Allocator *mr = nullptr);

/// @brief Bessel function of the second kind (Neumann function `Y_ν(z)`).
/// @param nu Order of the Bessel function.
/// @param z Argument.
/// @param mr Memory resource.
/// @return Bessel function values.
/// @see besselj
[[nodiscard]] Value bessely(const Value &nu, const Value &z, keel::Allocator *mr = nullptr);

/// @brief Modified Bessel function of the first kind (`I_ν(z)`).
/// @param nu Order.
/// @param z Argument.
/// @param mr Memory resource.
/// @return Modified Bessel function values.
/// @see besselk
[[nodiscard]] Value besseli(const Value &nu, const Value &z, keel::Allocator *mr = nullptr);

/// @brief Modified Bessel function of the second kind (`K_ν(z)`).
/// @param nu Order.
/// @param z Argument.
/// @param mr Memory resource.
/// @return Modified Bessel function values.
/// @see besseli
[[nodiscard]] Value besselk(const Value &nu, const Value &z, keel::Allocator *mr = nullptr);

/// @brief Bessel function of the third kind (Hankel function `H_ν^(k)(z)`).
/// @param nu Order.
/// @param k Kind index (1 or 2).
/// @param z Argument.
/// @param mr Memory resource.
/// @return Hankel function values.
/// @see besselj, bessely
[[nodiscard]] Value besselh(const Value &nu, keel::i32 k, const Value &z, keel::Allocator *mr = nullptr);

/// @brief Complete elliptic integrals of the first and second kinds (`[K, E] = ellipke(M)`).
struct EllipKE {
    Value K; ///< Complete elliptic integral of the first kind.
    Value E; ///< Complete elliptic integral of the second kind.
};

/// @brief Jacobi elliptic functions (`[sn, cn, dn] = ellipj(u, M)`).
struct EllipJ {
    Value sn; ///< Jacobi elliptic sine function `sn(u|M)`.
    Value cn; ///< Jacobi elliptic cosine function `cn(u|M)`.
    Value dn; ///< Jacobi delta amplitude function `dn(u|M)`.
};

/// @brief Airy function (`Ai(z)` or `k`-th derivative / `Bi`).
/// @param k Function kind / derivative index (0: Ai, 1: Ai', 2: Bi, 3: Bi').
/// @param z Argument.
/// @param mr Memory resource.
/// @return Airy function values.
[[nodiscard]] Value airy(keel::i32 k, const Value &z, keel::Allocator *mr = nullptr);

/// @brief Airy function of the first kind (`Ai(z)`).
/// @param z Argument.
/// @param mr Memory resource.
/// @return Airy function values.
[[nodiscard]] Value airy(const Value &z, keel::Allocator *mr = nullptr);

/// @brief Exponential integral function (`E_1(x)`).
/// @param x Argument.
/// @param mr Memory resource.
/// @return Exponential integral values.
[[nodiscard]] Value expint(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Complete elliptic integrals of the first and second kind (`[K, E] = ellipke(m)`).
/// @param m Parameter `m = k^2`.
/// @param mr Memory resource.
/// @return Complete elliptic integral values.
EllipKE ellipke(const Value &m, keel::Allocator *mr = nullptr);

/// @brief Jacobi elliptic functions (`[sn, cn, dn] = ellipj(u, m)`).
/// @param u Argument.
/// @param m Parameter.
/// @param mr Memory resource.
/// @return Jacobi elliptic function values.
EllipJ ellipj(const Value &u, const Value &m, keel::Allocator *mr = nullptr);

/// @brief Associated Legendre functions (`P_n^m(x)`).
/// @param n Degree of the Legendre function.
/// @param x Argument.
/// @param mr Memory resource.
/// @return Associated Legendre values.
[[nodiscard]] Value legendre(keel::i32 n, const Value &x, keel::Allocator *mr = nullptr);

// ── Combinatorics & Number Theory ───────────────────────────────────────────

/// @brief Factorial of non-negative integer elements (`n!`).
/// @param n Non-negative integers.
/// @param mr Memory resource.
/// @return Factorials.
/// @see gamma, nchoosek
[[nodiscard]] Value factorial(const Value &n, keel::Allocator *mr = nullptr);

/// @brief Generates row vector of all prime numbers less than or equal to n (`primes(n)`).
/// @param n Upper limit.
/// @param mr Memory resource.
/// @return Row vector of prime numbers.
/// @see isprime, factor
[[nodiscard]] Value primes(keel::f64 n, keel::Allocator *mr = nullptr);

/// @brief Generates row vector of all prime numbers less than or equal to n (`primes(n)`).
/// @param n Upper limit value.
/// @param mr Memory resource.
/// @return Row vector of prime numbers.
/// @see isprime, factor
[[nodiscard]] Value primes(const Value &n, keel::Allocator *mr = nullptr);

/// @brief Tests if array elements are prime numbers (`isprime(x)`).
/// @param x Input array of integers.
/// @param mr Memory resource.
/// @return Logical array where true indicates prime numbers.
/// @see primes, factor
[[nodiscard]] Value isprime(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Computes prime factors of positive integer (`factor(n)`).
/// @param n Positive integer.
/// @param mr Memory resource.
/// @return Row vector containing prime factors in ascending order.
/// @see primes, isprime
[[nodiscard]] Value factor(keel::f64 n, keel::Allocator *mr = nullptr);

/// @brief Computes prime factors of positive integer value (`factor(n)`).
/// @param n Positive integer value.
/// @param mr Memory resource.
/// @return Row vector containing prime factors.
[[nodiscard]] Value factor(const Value &n, keel::Allocator *mr = nullptr);

/// @brief Computes binomial coefficient n choose k (`nchoosek(n, k)`).
/// @param n Total number of items.
/// @param k Items chosen.
/// @param mr Memory resource.
/// @return Binomial coefficient value.
/// @see perms, factorial
[[nodiscard]] Value nchoosek(keel::f64 n, keel::f64 k, keel::Allocator *mr = nullptr);

/// @brief Generates all combinations of vector elements taken k at a time (`nchoosek(v, k)`).
/// @param v Input vector.
/// @param kd Number of elements to pick.
/// @param mr Memory resource.
/// @return Matrix with `nchoosek(length(v), k)` rows and `k` columns.
[[nodiscard]] Value nchoosekCombinations(const Value &v, keel::f64 kd, keel::Allocator *mr = nullptr);

/// @brief Binomial coefficient or all combinations (`nchoosek(v, k)`).
/// @param v Input vector or scalar `n`.
/// @param k Subset size.
/// @param mr Memory resource.
/// @return Binomial coefficient or combinations matrix.
[[nodiscard]] Value nchoosek(const Value &v, keel::i32 k, keel::Allocator *mr = nullptr);

/// @brief Binomial coefficient or all combinations (`nchoosek(v, k)`).
/// @param v Input vector or scalar `n`.
/// @param k Subset size value.
/// @param mr Memory resource.
/// @return Binomial coefficient or combinations matrix.
[[nodiscard]] Value nchoosek(const Value &v, const Value &k, keel::Allocator *mr = nullptr);

/// @brief All permutations of a vector elements.
/// @param v Input vector.
/// @param mr Memory resource.
/// @return Matrix of all `n!` permutations.
/// @see nchoosek, randperm
[[nodiscard]] Value perms(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Greatest common divisor of two integers or arrays (`gcd(a, b)`).
/// @param a First operand.
/// @param b Second operand.
/// @param mr Memory resource.
/// @return Greatest common divisor.
/// @see lcm
[[nodiscard]] Value gcd(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Greatest common divisor and Bezout coefficients (`[g, u, v] = gcd(a, b)`).
/// @param a First operand.
/// @param b Second operand.
/// @param outs Output slots (`1` for `g`, `2` for `[g, u]`, `3` for `[g, u, v]`).
/// @param mr Memory resource.
/// @see lcm
void gcd(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Structured-binding companion for `gcd` (`auto [g, u, v] = gcd<3>(a, b)`).
/// @tparam N Number of requested outputs (`1`..`3`).
/// @param a First operand.
/// @param b Second operand.
/// @param mr Memory resource.
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> gcd(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    gcd(a, b, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @brief Least common multiple of two integers or arrays (`lcm(a, b)`).
/// @param a First operand.
/// @param b Second operand.
/// @param mr Memory resource.
/// @return Least common multiple.
/// @see gcd
[[nodiscard]] Value lcm(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Column permutation vector for sparse matrix bandwidth/fill-in reduction (`colperm(s)`).
/// @param s Sparse or dense matrix.
/// @param mr Memory resource.
/// @return Column permutation vector.
/// @see symrcm
[[nodiscard]] Value colperm(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Symmetric reverse Cuthill-McKee ordering permutation vector (`symrcm(s)`).
/// @param s Symmetric sparse or dense adjacency matrix.
/// @param mr Memory resource.
/// @return Permutation vector that reduces matrix bandwidth.
/// @see colperm
[[nodiscard]] Value symrcm(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Generalized Marcum Q-function (`q = marcumq(a, b, m)`).
/// @param a Noncentrality parameter array or scalar.
/// @param b Threshold array or scalar.
/// @param m Positive integer order (default `1`).
/// @param mr Memory resource for allocations (`nullptr` for default).
/// @return Array of complementary CDF values `Q_m(a, b)`.
[[nodiscard]] Value marcumq(const Value &a, const Value &b, keel::i32 m = 1,
              keel::Allocator *mr = nullptr);

/// @}
} // namespace numkit::builtin
