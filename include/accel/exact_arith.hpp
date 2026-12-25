#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace accel {

// Arbitrary-precision signed integer in base 2^64 (little-endian limbs).
// Zero-float, zero-external-dependency, using hardware unsigned __int128.
class BigInt {
public:
    BigInt() = default;
    BigInt(int64_t v);
    static BigInt from_u64(uint64_t v);
    static BigInt from_i128(__int128 v);
    static BigInt from_dec_string(std::string_view s);

    bool is_zero() const noexcept { return limbs_.empty(); }
    bool is_negative() const noexcept { return neg_ && !limbs_.empty(); }
    bool is_positive() const noexcept { return !neg_ && !limbs_.empty(); }
    int sign() const noexcept { return limbs_.empty() ? 0 : (neg_ ? -1 : 1); }

    const std::vector<uint64_t>& limbs() const noexcept { return limbs_; }
    size_t bit_length() const noexcept;
    bool is_even() const noexcept { return limbs_.empty() || ((limbs_[0] & 1ULL) == 0); }

    BigInt abs() const;
    BigInt operator-() const;

    static int abs_cmp(const BigInt& a, const BigInt& b) noexcept;
    static int cmp(const BigInt& a, const BigInt& b) noexcept;

    bool operator==(const BigInt& o) const noexcept { return cmp(*this, o) == 0; }
    bool operator!=(const BigInt& o) const noexcept { return cmp(*this, o) != 0; }
    bool operator<(const BigInt& o) const noexcept { return cmp(*this, o) < 0; }
    bool operator<=(const BigInt& o) const noexcept { return cmp(*this, o) <= 0; }
    bool operator>(const BigInt& o) const noexcept { return cmp(*this, o) > 0; }
    bool operator>=(const BigInt& o) const noexcept { return cmp(*this, o) >= 0; }

    BigInt operator+(const BigInt& o) const;
    BigInt operator-(const BigInt& o) const;
    BigInt operator*(const BigInt& o) const;
    BigInt operator/(const BigInt& o) const;
    BigInt operator%(const BigInt& o) const;

    BigInt& operator+=(const BigInt& o);
    BigInt& operator-=(const BigInt& o);
    BigInt& operator*=(const BigInt& o);

    BigInt mul_u64(uint64_t m) const;
    BigInt add_u64(uint64_t a) const;
    uint64_t mod_u64(uint64_t m) const; // returns value in [0, m-1] (Euclidean non-negative)
    BigInt shift_left(size_t bits) const;
    BigInt shift_right(size_t bits) const; // arithmetic floor shift for >= 0 (magnitude shift)

    static std::pair<BigInt, BigInt> divmod(const BigInt& a, const BigInt& b); // truncated toward zero
    static BigInt gcd(BigInt a, BigInt b);
    static BigInt lcm(const BigInt& a, const BigInt& b);
    static BigInt isqrt(const BigInt& a);

    std::string to_dec_string() const;
    double to_double_approx() const; // diagnostic display ONLY; never use in proofs

private:
    bool neg_ = false;
    std::vector<uint64_t> limbs_;

    void trim() noexcept;
    static std::vector<uint64_t> add_mag(std::span<const uint64_t> a, std::span<const uint64_t> b);
    static std::vector<uint64_t> sub_mag(std::span<const uint64_t> a, std::span<const uint64_t> b); // assumes |a| >= |b|
    static std::vector<uint64_t> mul_mag(std::span<const uint64_t> a, std::span<const uint64_t> b);
    static std::vector<uint64_t> mul_schoolbook(std::span<const uint64_t> a, std::span<const uint64_t> b);
    static std::vector<uint64_t> mul_karatsuba(std::span<const uint64_t> a, std::span<const uint64_t> b);
    static std::pair<std::vector<uint64_t>, std::vector<uint64_t>> divmod_mag(
        std::span<const uint64_t> u, std::span<const uint64_t> v);
};

// Exact canonical rational num / den with den > 0, gcd(|num|, den) == 1.
class BigRat {
public:
    BigRat() : num_(0), den_(1) {}
    BigRat(int64_t n) : num_(n), den_(1) {}
    BigRat(int64_t n, int64_t d);
    BigRat(BigInt n, BigInt d = BigInt(1));

    // Strict zero-float parser: accepts "p" or "p/q" (q > 0), rejects '.', 'e', 'E'.
    static BigRat parse_strict_zero_float(std::string_view s);

    const BigInt& num() const noexcept { return num_; }
    const BigInt& den() const noexcept { return den_; }
    bool is_zero() const noexcept { return num_.is_zero(); }
    int sign() const noexcept { return num_.sign(); }

    BigRat abs() const { return BigRat(num_.abs(), den_, RawTag{}); }
    BigRat operator-() const { return BigRat(-num_, den_, RawTag{}); }

    bool operator==(const BigRat& o) const noexcept { return num_ == o.num_ && den_ == o.den_; }
    bool operator!=(const BigRat& o) const noexcept { return !(*this == o); }
    bool operator<(const BigRat& o) const { return (num_ * o.den_) < (o.num_ * den_); }
    bool operator<=(const BigRat& o) const { return (num_ * o.den_) <= (o.num_ * den_); }
    bool operator>(const BigRat& o) const { return o < *this; }
    bool operator>=(const BigRat& o) const { return o <= *this; }

    BigRat operator+(const BigRat& o) const;
    BigRat operator-(const BigRat& o) const;
    BigRat operator*(const BigRat& o) const;
    BigRat operator/(const BigRat& o) const;

    BigRat& operator+=(const BigRat& o) { *this = *this + o; return *this; }
    BigRat& operator-=(const BigRat& o) { *this = *this - o; return *this; }
    BigRat& operator*=(const BigRat& o) { *this = *this * o; return *this; }
    BigRat& operator/=(const BigRat& o) { *this = *this / o; return *this; }

    std::string to_string() const;
    double to_double_approx() const; // diagnostic display ONLY

private:
    struct RawTag {};
    BigRat(BigInt n, BigInt d, RawTag) : num_(std::move(n)), den_(std::move(d)) {}
    void normalize();

    BigInt num_;
    BigInt den_;
};

// FLINT-style 61-bit Multi-Modular CRT + Number-Theoretic Transform (NTT) Engine.
// Primes satisfy p = c * 2^20 + 1 < 2^61, allowing overflow-free 32-term accumulation
// in unsigned __int128 and radix-2 NTT up to length N = 2^20.
struct NttPrime {
    uint64_t p;
    uint64_t g; // primitive root mod p
};

class CrtEngine {
public:
    static uint64_t mulmod64(uint64_t a, uint64_t b, uint64_t p) noexcept {
        return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % p);
    }
    static uint64_t powmod64(uint64_t base, uint64_t exp, uint64_t p) noexcept;
    static uint64_t invmod64(uint64_t a, uint64_t p) noexcept;
    static bool is_prime_u64(uint64_t n) noexcept;

    // Deterministically generated & verified bank of 61-bit NTT primes.
    static const std::vector<NttPrime>& prime_bank(size_t min_count = 32);

    // Mixed-radix Garner reconstruction into symmetric signed interval (-P/2, P/2].
    static BigInt garner_reconstruct_signed(
        std::span<const uint64_t> residues,
        std::span<const uint64_t> primes);

    // Wang-Guy-Davenport rational reconstruction: recover a/b == r (mod M)
    // with |a| <= N_bound, 1 <= b <= D_bound, gcd(|a|, b) == 1.
    static std::optional<BigRat> rational_reconstruct(
        const BigInt& r,
        const BigInt& M,
        const BigInt& N_bound,
        const BigInt& D_bound);

    // Exact multi-modular matrix product C = A * B (m x k times k x n) using cache-tiled
    // OpenMP 61-bit modular GEMM + Garner CRT reconstruction.
    static std::vector<BigInt> matmul_exact_crt(
        const std::vector<BigInt>& A,
        const std::vector<BigInt>& B,
        int m, int k, int n);

    // Exact multi-modular rational linear system solver A * x = b (n x n row-major).
    // Solves modulo increasing prime counts, reconstructs via Garner + Wang rational
    // reconstruction, and verifies A*x == b in 100% exact BigRat arithmetic.
    static std::optional<std::vector<BigRat>> solve_rational_system_crt(
        const std::vector<BigRat>& A,
        const std::vector<BigRat>& b,
        int n);

    // Direct exact BigRat Gaussian elimination fallback.
    static std::optional<std::vector<BigRat>> solve_rational_system_direct(
        const std::vector<BigRat>& A,
        const std::vector<BigRat>& b,
        int n);

    // Exact integer polynomial autocorrelation C_h = sum_{j=0}^{K-h} Q[j] * Q[j+h]
    // for h = 0..K using 3-prime 61-bit NTT + Garner CRT (replaces Kronecker byte-packing).
    static std::vector<BigInt> autocorrelation_exact_ntt(std::span<const int64_t> Q);

    // Exact BigInt autocorrelation using dynamic prime count for arbitrarily large entries.
    static std::vector<BigInt> autocorrelation_exact_ntt_bigint(std::span<const BigInt> Q);

    // In-place radix-2 NTT mod p (len must be power of 2 <= 2^20).
    static void ntt_inplace(std::vector<uint64_t>& a, bool invert, const NttPrime& pr);
};

} // namespace accel
