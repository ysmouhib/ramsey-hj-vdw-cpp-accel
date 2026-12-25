#include "accel/exact_arith.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace accel {

// ============================================================================
// BigInt Implementation
// ============================================================================

BigInt::BigInt(int64_t v) {
    if (v == 0) return;
    if (v < 0) {
        neg_ = true;
        uint64_t mag = static_cast<uint64_t>(-(v + 1)) + 1ULL;
        limbs_.push_back(mag);
    } else {
        limbs_.push_back(static_cast<uint64_t>(v));
    }
}

BigInt BigInt::from_u64(uint64_t v) {
    BigInt r;
    if (v != 0) r.limbs_.push_back(v);
    return r;
}

BigInt BigInt::from_i128(__int128 v) {
    BigInt r;
    if (v == 0) return r;
    unsigned __int128 mag;
    if (v < 0) {
        r.neg_ = true;
        mag = static_cast<unsigned __int128>(-(v + 1)) + 1;
    } else {
        mag = static_cast<unsigned __int128>(v);
    }
    uint64_t lo = static_cast<uint64_t>(mag);
    uint64_t hi = static_cast<uint64_t>(mag >> 64);
    r.limbs_.push_back(lo);
    if (hi != 0) r.limbs_.push_back(hi);
    return r;
}

BigInt BigInt::from_dec_string(std::string_view s) {
    size_t i = 0;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    size_t end = s.size();
    while (end > i && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    if (i == end) throw std::invalid_argument("Empty BigInt decimal string");

    bool neg = false;
    if (s[i] == '-') {
        neg = true;
        ++i;
    } else if (s[i] == '+') {
        ++i;
    }
    if (i == end) throw std::invalid_argument("Sign-only BigInt decimal string");

    BigInt acc(0);
    // Process in chunks of up to 18 decimal digits (10^18 < 2^60).
    constexpr uint64_t CHUNK_POW[19] = {
        1ULL, 10ULL, 100ULL, 1000ULL, 10000ULL, 100000ULL, 1000000ULL,
        10000000ULL, 100000000ULL, 1000000000ULL, 10000000000ULL,
        100000000000ULL, 1000000000000ULL, 10000000000000ULL,
        100000000000000ULL, 1000000000000000ULL, 10000000000000000ULL,
        100000000000000000ULL, 1000000000000000000ULL
    };
    while (i < end) {
        size_t take = std::min<size_t>(18, end - i);
        uint64_t chunk = 0;
        for (size_t k = 0; k < take; ++k) {
            char c = s[i + k];
            if (c < '0' || c > '9') {
                throw std::invalid_argument("Invalid digit in BigInt decimal string");
            }
            chunk = chunk * 10ULL + static_cast<uint64_t>(c - '0');
        }
        acc = acc.mul_u64(CHUNK_POW[take]).add_u64(chunk);
        i += take;
    }
    if (!acc.is_zero()) acc.neg_ = neg;
    return acc;
}

void BigInt::trim() noexcept {
    while (!limbs_.empty() && limbs_.back() == 0) limbs_.pop_back();
    if (limbs_.empty()) neg_ = false;
}

size_t BigInt::bit_length() const noexcept {
    if (limbs_.empty()) return 0;
    return (limbs_.size() - 1) * 64 + static_cast<size_t>(64 - std::countl_zero(limbs_.back()));
}

BigInt BigInt::abs() const {
    BigInt r = *this;
    r.neg_ = false;
    return r;
}

BigInt BigInt::operator-() const {
    BigInt r = *this;
    if (!r.limbs_.empty()) r.neg_ = !r.neg_;
    return r;
}

int BigInt::abs_cmp(const BigInt& a, const BigInt& b) noexcept {
    if (a.limbs_.size() != b.limbs_.size()) {
        return a.limbs_.size() < b.limbs_.size() ? -1 : 1;
    }
    for (size_t i = a.limbs_.size(); i-- > 0;) {
        if (a.limbs_[i] != b.limbs_[i]) {
            return a.limbs_[i] < b.limbs_[i] ? -1 : 1;
        }
    }
    return 0;
}

int BigInt::cmp(const BigInt& a, const BigInt& b) noexcept {
    if (a.limbs_.empty() && b.limbs_.empty()) return 0;
    if (a.neg_ != b.neg_) return a.neg_ ? -1 : 1;
    int c = abs_cmp(a, b);
    return a.neg_ ? -c : c;
}

std::vector<uint64_t> BigInt::add_mag(std::span<const uint64_t> a, std::span<const uint64_t> b) {
    size_t n = std::max(a.size(), b.size());
    std::vector<uint64_t> out(n, 0);
    unsigned __int128 carry = 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned __int128 sum = carry;
        if (i < a.size()) sum += a[i];
        if (i < b.size()) sum += b[i];
        out[i] = static_cast<uint64_t>(sum);
        carry = sum >> 64;
    }
    if (carry) out.push_back(static_cast<uint64_t>(carry));
    return out;
}

std::vector<uint64_t> BigInt::sub_mag(std::span<const uint64_t> a, std::span<const uint64_t> b) {
    std::vector<uint64_t> out(a.size(), 0);
    unsigned __int128 borrow = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned __int128 ai = a[i];
        unsigned __int128 bi = (i < b.size()) ? b[i] : 0;
        unsigned __int128 sub = bi + borrow;
        if (ai >= sub) {
            out[i] = static_cast<uint64_t>(ai - sub);
            borrow = 0;
        } else {
            out[i] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) + ai - sub);
            borrow = 1;
        }
    }
    while (!out.empty() && out.back() == 0) out.pop_back();
    return out;
}

std::vector<uint64_t> BigInt::mul_schoolbook(std::span<const uint64_t> a, std::span<const uint64_t> b) {
    if (a.empty() || b.empty()) return {};
    std::vector<uint64_t> out(a.size() + b.size(), 0);
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned __int128 carry = 0;
        unsigned __int128 ai = a[i];
        for (size_t j = 0; j < b.size(); ++j) {
            unsigned __int128 cur = ai * b[j] + out[i + j] + carry;
            out[i + j] = static_cast<uint64_t>(cur);
            carry = cur >> 64;
        }
        size_t k = i + b.size();
        while (carry) {
            unsigned __int128 cur = out[k] + carry;
            out[k] = static_cast<uint64_t>(cur);
            carry = cur >> 64;
            ++k;
        }
    }
    while (!out.empty() && out.back() == 0) out.pop_back();
    return out;
}

std::vector<uint64_t> BigInt::mul_karatsuba(std::span<const uint64_t> a, std::span<const uint64_t> b) {
    size_t n = a.size(), m = b.size();
    if (std::min(n, m) < 32) return mul_schoolbook(a, b);
    size_t half = std::max(n, m) / 2;

    auto a_lo = a.subspan(0, std::min(half, n));
    auto a_hi = (n > half) ? a.subspan(half) : std::span<const uint64_t>{};
    auto b_lo = b.subspan(0, std::min(half, m));
    auto b_hi = (m > half) ? b.subspan(half) : std::span<const uint64_t>{};

    auto z0 = mul_mag(a_lo, b_lo);
    auto z2 = mul_mag(a_hi, b_hi);
    auto a_sum = add_mag(a_lo, a_hi);
    auto b_sum = add_mag(b_lo, b_hi);
    auto z1 = mul_mag(a_sum, b_sum);
    auto z02 = add_mag(z0, z2);
    z1 = sub_mag(z1, z02);

    std::vector<uint64_t> out(n + m, 0);
    auto add_shifted = [&](const std::vector<uint64_t>& v, size_t shift) {
        unsigned __int128 carry = 0;
        for (size_t i = 0; i < v.size() || carry; ++i) {
            if (shift + i >= out.size()) out.push_back(0);
            unsigned __int128 s = static_cast<unsigned __int128>(out[shift + i]) +
                                  (i < v.size() ? v[i] : 0) + carry;
            out[shift + i] = static_cast<uint64_t>(s);
            carry = s >> 64;
        }
    };
    add_shifted(z0, 0);
    add_shifted(z1, half);
    add_shifted(z2, 2 * half);
    while (!out.empty() && out.back() == 0) out.pop_back();
    return out;
}

std::vector<uint64_t> BigInt::mul_mag(std::span<const uint64_t> a, std::span<const uint64_t> b) {
    if (a.empty() || b.empty()) return {};
    if (std::min(a.size(), b.size()) < 32) return mul_schoolbook(a, b);
    return mul_karatsuba(a, b);
}

BigInt BigInt::operator+(const BigInt& o) const {
    if (is_zero()) return o;
    if (o.is_zero()) return *this;
    BigInt r;
    if (neg_ == o.neg_) {
        r.limbs_ = add_mag(limbs_, o.limbs_);
        r.neg_ = neg_;
    } else {
        int c = abs_cmp(*this, o);
        if (c == 0) return BigInt(0);
        if (c > 0) {
            r.limbs_ = sub_mag(limbs_, o.limbs_);
            r.neg_ = neg_;
        } else {
            r.limbs_ = sub_mag(o.limbs_, limbs_);
            r.neg_ = o.neg_;
        }
    }
    r.trim();
    return r;
}

BigInt BigInt::operator-(const BigInt& o) const {
    return *this + (-o);
}

BigInt BigInt::operator*(const BigInt& o) const {
    if (is_zero() || o.is_zero()) return BigInt(0);
    BigInt r;
    r.limbs_ = mul_mag(limbs_, o.limbs_);
    r.neg_ = (neg_ != o.neg_);
    r.trim();
    return r;
}

BigInt& BigInt::operator+=(const BigInt& o) { *this = *this + o; return *this; }
BigInt& BigInt::operator-=(const BigInt& o) { *this = *this - o; return *this; }
BigInt& BigInt::operator*=(const BigInt& o) { *this = *this * o; return *this; }

BigInt BigInt::mul_u64(uint64_t m) const {
    if (is_zero() || m == 0) return BigInt(0);
    BigInt r;
    r.neg_ = neg_;
    r.limbs_.resize(limbs_.size());
    unsigned __int128 carry = 0;
    for (size_t i = 0; i < limbs_.size(); ++i) {
        unsigned __int128 cur = static_cast<unsigned __int128>(limbs_[i]) * m + carry;
        r.limbs_[i] = static_cast<uint64_t>(cur);
        carry = cur >> 64;
    }
    if (carry) r.limbs_.push_back(static_cast<uint64_t>(carry));
    return r;
}

BigInt BigInt::add_u64(uint64_t a) const {
    if (a == 0) return *this;
    if (neg_) return *this + BigInt::from_u64(a);
    BigInt r = *this;
    unsigned __int128 carry = a;
    for (size_t i = 0; i < r.limbs_.size() && carry; ++i) {
        unsigned __int128 cur = static_cast<unsigned __int128>(r.limbs_[i]) + carry;
        r.limbs_[i] = static_cast<uint64_t>(cur);
        carry = cur >> 64;
    }
    if (carry) r.limbs_.push_back(static_cast<uint64_t>(carry));
    return r;
}

uint64_t BigInt::mod_u64(uint64_t m) const {
    if (m == 0) throw std::invalid_argument("mod_u64 by zero");
    if (limbs_.empty()) return 0;
    unsigned __int128 rem = 0;
    for (size_t i = limbs_.size(); i-- > 0;) {
        rem = ((rem << 64) | limbs_[i]) % m;
    }
    uint64_t r = static_cast<uint64_t>(rem);
    if (neg_ && r != 0) r = m - r;
    return r;
}

BigInt BigInt::shift_left(size_t bits) const {
    if (is_zero() || bits == 0) return *this;
    size_t word_shift = bits / 64;
    unsigned bit_shift = static_cast<unsigned>(bits % 64);
    BigInt r;
    r.neg_ = neg_;
    r.limbs_.assign(word_shift + limbs_.size() + (bit_shift ? 1 : 0), 0);
    if (bit_shift == 0) {
        std::copy(limbs_.begin(), limbs_.end(), r.limbs_.begin() + word_shift);
    } else {
        uint64_t carry = 0;
        for (size_t i = 0; i < limbs_.size(); ++i) {
            r.limbs_[word_shift + i] = (limbs_[i] << bit_shift) | carry;
            carry = limbs_[i] >> (64 - bit_shift);
        }
        r.limbs_[word_shift + limbs_.size()] = carry;
    }
    r.trim();
    return r;
}

BigInt BigInt::shift_right(size_t bits) const {
    if (is_zero() || bits == 0) return *this;
    size_t word_shift = bits / 64;
    unsigned bit_shift = static_cast<unsigned>(bits % 64);
    if (word_shift >= limbs_.size()) return BigInt(0);
    BigInt r;
    r.neg_ = neg_;
    size_t new_n = limbs_.size() - word_shift;
    r.limbs_.resize(new_n);
    if (bit_shift == 0) {
        std::copy(limbs_.begin() + word_shift, limbs_.end(), r.limbs_.begin());
    } else {
        for (size_t i = 0; i < new_n; ++i) {
            uint64_t lo = limbs_[word_shift + i] >> bit_shift;
            uint64_t hi = (word_shift + i + 1 < limbs_.size())
                              ? (limbs_[word_shift + i + 1] << (64 - bit_shift))
                              : 0ULL;
            r.limbs_[i] = lo | hi;
        }
    }
    r.trim();
    return r;
}

// Knuth Algorithm D (base 2^64).
std::pair<std::vector<uint64_t>, std::vector<uint64_t>> BigInt::divmod_mag(
    std::span<const uint64_t> u_in, std::span<const uint64_t> v_in) {
    if (v_in.empty()) throw std::domain_error("BigInt division by zero");
    if (u_in.size() < v_in.size()) {
        return {{}, std::vector<uint64_t>(u_in.begin(), u_in.end())};
    }
    // Single-limb fast path.
    if (v_in.size() == 1) {
        uint64_t d = v_in[0];
        std::vector<uint64_t> q(u_in.size(), 0);
        unsigned __int128 rem = 0;
        for (size_t i = u_in.size(); i-- > 0;) {
            unsigned __int128 cur = (rem << 64) | u_in[i];
            q[i] = static_cast<uint64_t>(cur / d);
            rem = cur % d;
        }
        while (!q.empty() && q.back() == 0) q.pop_back();
        std::vector<uint64_t> r;
        if (rem != 0) r.push_back(static_cast<uint64_t>(rem));
        return {std::move(q), std::move(r)};
    }

    const size_t n = v_in.size();
    const size_t m = u_in.size() - n;
    const unsigned shift = static_cast<unsigned>(std::countl_zero(v_in.back()));

    std::vector<uint64_t> vn(n, 0);
    std::vector<uint64_t> un(u_in.size() + 1, 0);
    if (shift == 0) {
        std::copy(v_in.begin(), v_in.end(), vn.begin());
        std::copy(u_in.begin(), u_in.end(), un.begin());
    } else {
        for (size_t i = n; i-- > 1;) {
            vn[i] = (v_in[i] << shift) | (v_in[i - 1] >> (64 - shift));
        }
        vn[0] = v_in[0] << shift;

        un[u_in.size()] = u_in.back() >> (64 - shift);
        for (size_t i = u_in.size(); i-- > 1;) {
            un[i] = (u_in[i] << shift) | (u_in[i - 1] >> (64 - shift));
        }
        un[0] = u_in[0] << shift;
    }

    std::vector<uint64_t> q(m + 1, 0);
    constexpr unsigned __int128 BASE = static_cast<unsigned __int128>(1) << 64;
    const uint64_t vn1 = vn[n - 1];
    const uint64_t vn2 = vn[n - 2];

    for (size_t j = m + 1; j-- > 0;) {
        unsigned __int128 num = (static_cast<unsigned __int128>(un[j + n]) << 64) | un[j + n - 1];
        unsigned __int128 qhat = num / vn1;
        unsigned __int128 rhat = num % vn1;
        while (qhat >= BASE || (qhat * vn2 > (rhat << 64) + un[j + n - 2])) {
            --qhat;
            rhat += vn1;
            if (rhat >= BASE) break;
        }

        // Multiply and subtract: un[j .. j+n] -= qhat * vn[0 .. n-1]
        unsigned __int128 carry = 0;
        __int128 borrow = 0;
        for (size_t i = 0; i < n; ++i) {
            unsigned __int128 p = qhat * vn[i];
            unsigned __int128 p_lo = static_cast<uint64_t>(p);
            unsigned __int128 p_hi = p >> 64;
            __int128 diff = static_cast<__int128>(un[j + i]) - static_cast<__int128>(p_lo) - borrow;
            if (diff < 0) {
                un[j + i] = static_cast<uint64_t>(diff + static_cast<__int128>(BASE));
                borrow = static_cast<__int128>(p_hi) + 1;
            } else {
                un[j + i] = static_cast<uint64_t>(diff);
                borrow = static_cast<__int128>(p_hi);
            }
            (void)carry;
        }
        __int128 top_diff = static_cast<__int128>(un[j + n]) - borrow;
        q[j] = static_cast<uint64_t>(qhat);
        if (top_diff < 0) {
            // Overestimated by 1; add back vn
            --q[j];
            unsigned __int128 add_c = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned __int128 s = static_cast<unsigned __int128>(un[j + i]) + vn[i] + add_c;
                un[j + i] = static_cast<uint64_t>(s);
                add_c = s >> 64;
            }
            un[j + n] = static_cast<uint64_t>(top_diff + static_cast<__int128>(BASE) + static_cast<__int128>(add_c));
        } else {
            un[j + n] = static_cast<uint64_t>(top_diff);
        }
    }

    // Denormalize remainder un[0..n-1]
    std::vector<uint64_t> r(n, 0);
    if (shift == 0) {
        std::copy(un.begin(), un.begin() + n, r.begin());
    } else {
        for (size_t i = 0; i + 1 < n; ++i) {
            r[i] = (un[i] >> shift) | (un[i + 1] << (64 - shift));
        }
        r[n - 1] = un[n - 1] >> shift;
    }
    while (!q.empty() && q.back() == 0) q.pop_back();
    while (!r.empty() && r.back() == 0) r.pop_back();
    return {std::move(q), std::move(r)};
}

std::pair<BigInt, BigInt> BigInt::divmod(const BigInt& a, const BigInt& b) {
    if (b.is_zero()) throw std::domain_error("BigInt division by zero");
    if (a.is_zero()) return {BigInt(0), BigInt(0)};
    auto [qm, rm] = divmod_mag(a.limbs_, b.limbs_);
    BigInt q, r;
    q.limbs_ = std::move(qm);
    q.neg_ = (a.neg_ != b.neg_);
    q.trim();
    r.limbs_ = std::move(rm);
    r.neg_ = a.neg_;
    r.trim();
    return {std::move(q), std::move(r)};
}

BigInt BigInt::operator/(const BigInt& o) const { return divmod(*this, o).first; }
BigInt BigInt::operator%(const BigInt& o) const { return divmod(*this, o).second; }

BigInt BigInt::gcd(BigInt a, BigInt b) {
    a.neg_ = false;
    b.neg_ = false;
    if (a.is_zero()) return b;
    if (b.is_zero()) return a;
    // Fast Euclidean with Stein binary shift when close in size
    while (!b.is_zero()) {
        if (a.limbs_.size() == 1 && b.limbs_.size() == 1) {
            uint64_t x = a.limbs_[0], y = b.limbs_[0];
            while (y) {
                uint64_t t = x % y;
                x = y;
                y = t;
            }
            return BigInt::from_u64(x);
        }
        if (b.limbs_.size() == 1) {
            uint64_t r = a.mod_u64(b.limbs_[0]);
            a = std::move(b);
            b = BigInt::from_u64(r);
            continue;
        }
        BigInt r = a % b;
        a = std::move(b);
        b = std::move(r);
    }
    return a;
}

BigInt BigInt::lcm(const BigInt& a, const BigInt& b) {
    if (a.is_zero() || b.is_zero()) return BigInt(0);
    return (a.abs() / gcd(a, b)) * b.abs();
}

BigInt BigInt::isqrt(const BigInt& a) {
    if (a.is_negative()) throw std::domain_error("isqrt of negative BigInt");
    if (a.is_zero()) return BigInt(0);
    size_t bits = a.bit_length();
    BigInt x = BigInt(1).shift_left((bits + 1) / 2);
    while (true) {
        BigInt y = (x + a / x).shift_right(1);
        if (y >= x) return x;
        x = std::move(y);
    }
}

std::string BigInt::to_dec_string() const {
    if (limbs_.empty()) return "0";
    constexpr uint64_t BASE18 = 1000000000000000000ULL;
    std::vector<uint64_t> cur = limbs_;
    std::vector<uint64_t> chunks;
    while (!cur.empty()) {
        unsigned __int128 rem = 0;
        for (size_t i = cur.size(); i-- > 0;) {
            unsigned __int128 v = (rem << 64) | cur[i];
            cur[i] = static_cast<uint64_t>(v / BASE18);
            rem = v % BASE18;
        }
        while (!cur.empty() && cur.back() == 0) cur.pop_back();
        chunks.push_back(static_cast<uint64_t>(rem));
    }
    std::string out;
    if (neg_) out.push_back('-');
    out += std::to_string(chunks.back());
    for (size_t i = chunks.size() - 1; i-- > 0;) {
        std::string part = std::to_string(chunks[i]);
        if (part.size() < 18) out.append(18 - part.size(), '0');
        out += part;
    }
    return out;
}

double BigInt::to_double_approx() const {
    if (limbs_.empty()) return 0.0;
    size_t n = limbs_.size();
    double v = static_cast<double>(limbs_[n - 1]);
    if (n >= 2) {
        v = std::ldexp(v, 64) + static_cast<double>(limbs_[n - 2]);
        if (n >= 3) v = std::ldexp(v, static_cast<int>((n - 2) * 64));
    }
    return neg_ ? -v : v;
}

// ============================================================================
// BigRat Implementation
// ============================================================================

BigRat::BigRat(int64_t n, int64_t d) : num_(n), den_(d) {
    normalize();
}

BigRat::BigRat(BigInt n, BigInt d) : num_(std::move(n)), den_(std::move(d)) {
    normalize();
}

void BigRat::normalize() {
    if (den_.is_zero()) throw std::domain_error("BigRat denominator is zero");
    if (num_.is_zero()) {
        den_ = BigInt(1);
        return;
    }
    if (den_.is_negative()) {
        num_ = -num_;
        den_ = -den_;
    }
    if (den_.limbs().size() == 1 && den_.limbs()[0] == 1ULL) return;
    BigInt g = BigInt::gcd(num_, den_);
    if (!(g.limbs().size() == 1 && g.limbs()[0] == 1ULL)) {
        num_ = num_ / g;
        den_ = den_ / g;
    }
}

BigRat BigRat::parse_strict_zero_float(std::string_view s) {
    for (char c : s) {
        if (c == '.' || c == 'e' || c == 'E') {
            throw std::invalid_argument("Forbidden floating-point token in strict BigRat parser");
        }
    }
    size_t slash = s.find('/');
    if (slash == std::string_view::npos) {
        return BigRat(BigInt::from_dec_string(s), BigInt(1));
    }
    if (s.find('/', slash + 1) != std::string_view::npos) {
        throw std::invalid_argument("Multiple '/' in BigRat string");
    }
    BigInt n = BigInt::from_dec_string(s.substr(0, slash));
    BigInt d = BigInt::from_dec_string(s.substr(slash + 1));
    if (!d.is_positive()) {
        throw std::invalid_argument("Non-positive denominator in BigRat string");
    }
    return BigRat(std::move(n), std::move(d));
}

BigRat BigRat::operator+(const BigRat& o) const {
    if (num_.is_zero()) return o;
    if (o.num_.is_zero()) return *this;
    if (den_ == o.den_) return BigRat(num_ + o.num_, den_);
    BigInt g = BigInt::gcd(den_, o.den_);
    if (g.limbs().size() == 1 && g.limbs()[0] == 1ULL) {
        return BigRat(num_ * o.den_ + o.num_ * den_, den_ * o.den_);
    }
    BigInt d1 = den_ / g;
    BigInt d2 = o.den_ / g;
    return BigRat(num_ * d2 + o.num_ * d1, d1 * o.den_);
}

BigRat BigRat::operator-(const BigRat& o) const {
    return *this + (-o);
}

BigRat BigRat::operator*(const BigRat& o) const {
    if (num_.is_zero() || o.num_.is_zero()) return BigRat(0);
    BigInt g1 = BigInt::gcd(num_, o.den_);
    BigInt g2 = BigInt::gcd(o.num_, den_);
    return BigRat((num_ / g1) * (o.num_ / g2), (den_ / g2) * (o.den_ / g1), RawTag{});
}

BigRat BigRat::operator/(const BigRat& o) const {
    if (o.num_.is_zero()) throw std::domain_error("BigRat division by zero");
    if (num_.is_zero()) return BigRat(0);
    BigInt n = o.den_;
    BigInt d = o.num_;
    if (d.is_negative()) {
        n = -n;
        d = -d;
    }
    return (*this) * BigRat(std::move(n), std::move(d), RawTag{});
}

std::string BigRat::to_string() const {
    if (den_.limbs().size() == 1 && den_.limbs()[0] == 1ULL) {
        return num_.to_dec_string();
    }
    return num_.to_dec_string() + "/" + den_.to_dec_string();
}

double BigRat::to_double_approx() const {
    if (num_.is_zero()) return 0.0;
    size_t nb = num_.bit_length();
    size_t db = den_.bit_length();
    // Scale both to ~53-bit top window to avoid overflow in double conversion.
    size_t shift = (std::max(nb, db) > 500) ? (std::max(nb, db) - 500) : 0;
    BigInt ns = (shift > 0 && nb > shift + 64) ? num_.shift_right(shift) : num_;
    BigInt ds = (shift > 0 && db > shift + 64) ? den_.shift_right(shift) : den_;
    int exp_adj = static_cast<int>(nb) - static_cast<int>(ns.bit_length())
                  - (static_cast<int>(db) - static_cast<int>(ds.bit_length()));
    return std::ldexp(ns.to_double_approx() / ds.to_double_approx(), exp_adj);
}

// ============================================================================
// CrtEngine Implementation (61-bit NTT/CRT Prime Bank, Garner, Wang, GEMM, LU)
// ============================================================================

uint64_t CrtEngine::powmod64(uint64_t base, uint64_t exp, uint64_t p) noexcept {
    uint64_t res = 1;
    base %= p;
    while (exp) {
        if (exp & 1ULL) res = mulmod64(res, base, p);
        base = mulmod64(base, base, p);
        exp >>= 1;
    }
    return res;
}

uint64_t CrtEngine::invmod64(uint64_t a, uint64_t p) noexcept {
    // Extended Euclidean algorithm for uint64_t mod prime p
    int64_t t = 0, newt = 1;
    int64_t r = static_cast<int64_t>(p), newr = static_cast<int64_t>(a % p);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt; t = newt; newt = tmp_t;
        int64_t tmp_r = r - q * newr; r = newr; newr = tmp_r;
    }
    if (t < 0) t += static_cast<int64_t>(p);
    return static_cast<uint64_t>(t);
}

bool CrtEngine::is_prime_u64(uint64_t n) noexcept {
    if (n < 2) return false;
    static constexpr uint64_t small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : small) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    int s = std::countr_zero(d);
    d >>= s;
    // Deterministic bases for all 64-bit integers.
    static constexpr uint64_t bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (uint64_t a : bases) {
        if (a % n == 0) continue;
        uint64_t x = powmod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mulmod64(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

static uint64_t find_primitive_root_ntt(uint64_t p) {
    // Factor p - 1 cleanly (p = c * 2^20 + 1; factor c by trial + Pollard-rho)
    uint64_t m = p - 1;
    std::vector<uint64_t> factors;
    auto push_factor = [&](uint64_t f) {
        if (std::find(factors.begin(), factors.end(), f) == factors.end()) {
            factors.push_back(f);
        }
    };
    while ((m & 1ULL) == 0) {
        push_factor(2);
        m >>= 1;
    }
    for (uint64_t d = 3; d * d <= m && d <= 200000; d += 2) {
        if (m % d == 0) {
            push_factor(d);
            while (m % d == 0) m /= d;
        }
    }
    // Pollard-rho for any remaining composite cofactor
    auto factor_rec = [&](auto&& self, uint64_t n) -> void {
        if (n <= 1) return;
        if (CrtEngine::is_prime_u64(n)) {
            push_factor(n);
            return;
        }
        for (uint64_t c = 1; c < 100; ++c) {
            uint64_t x = 2, y = 2, d = 1;
            auto f = [&](uint64_t v) { return (CrtEngine::mulmod64(v, v, n) + c) % n; };
            while (d == 1) {
                x = f(x);
                y = f(f(y));
                uint64_t diff = x > y ? x - y : y - x;
                // gcd
                uint64_t a = diff, b = n;
                while (b) { uint64_t t = a % b; a = b; b = t; }
                d = a;
            }
            if (d != n) {
                self(self, d);
                self(self, n / d);
                return;
            }
        }
    };
    factor_rec(factor_rec, m);

    for (uint64_t g = 2; g < 10000; ++g) {
        bool ok = true;
        for (uint64_t q : factors) {
            if (CrtEngine::powmod64(g, (p - 1) / q, p) == 1) {
                ok = false;
                break;
            }
        }
        if (ok) return g;
    }
    throw std::runtime_error("Failed to find primitive root for NTT prime");
}

const std::vector<NttPrime>& CrtEngine::prime_bank(size_t min_count) {
    static std::mutex mu;
    static std::vector<NttPrime> bank;
    static uint64_t next_c = (1ULL << 41) - 1ULL; // p = c * 2^20 + 1 < 2^61

    std::lock_guard<std::mutex> lock(mu);
    while (bank.size() < min_count) {
        uint64_t p = (next_c << 20) + 1ULL;
        --next_c;
        if (is_prime_u64(p)) {
            uint64_t g = find_primitive_root_ntt(p);
            bank.push_back(NttPrime{p, g});
        }
    }
    return bank;
}

BigInt CrtEngine::garner_reconstruct_signed(
    std::span<const uint64_t> residues,
    std::span<const uint64_t> primes) {
    const size_t k = primes.size();
    if (k == 0 || residues.size() != k) {
        throw std::invalid_argument("Garner CRT size mismatch");
    }
    BigInt x = BigInt::from_u64(residues[0] % primes[0]);
    BigInt prod = BigInt::from_u64(primes[0]);
    for (size_t i = 1; i < k; ++i) {
        uint64_t pi = primes[i];
        uint64_t xi = x.mod_u64(pi);
        uint64_t prod_i = prod.mod_u64(pi);
        uint64_t diff = (residues[i] >= xi) ? (residues[i] - xi) : (pi - xi + residues[i]);
        uint64_t inv = invmod64(prod_i, pi);
        uint64_t coeff = mulmod64(diff, inv, pi);
        if (coeff != 0) {
            x += prod.mul_u64(coeff);
        }
        prod = prod.mul_u64(pi);
    }
    // Symmetric signed lift into (-prod/2, prod/2]
    if (x.shift_left(1) > prod) {
        x -= prod;
    }
    return x;
}

std::optional<BigRat> CrtEngine::rational_reconstruct(
    const BigInt& r_in,
    const BigInt& M,
    const BigInt& N_bound,
    const BigInt& D_bound) {
    BigInt r0 = M;
    BigInt r1 = r_in % M;
    if (r1.is_negative()) r1 += M;
    BigInt t0(0);
    BigInt t1(1);

    while (r1 > N_bound) {
        auto [q, r2] = BigInt::divmod(r0, r1);
        BigInt t2 = t0 - q * t1;
        r0 = std::move(r1);
        r1 = std::move(r2);
        t0 = std::move(t1);
        t1 = std::move(t2);
    }
    if (t1.is_zero() || t1.abs() > D_bound) {
        return std::nullopt;
    }
    if (BigInt::gcd(r1, t1) != BigInt(1)) {
        return std::nullopt;
    }
    if (t1.is_negative()) {
        r1 = -r1;
        t1 = -t1;
    }
    return BigRat(std::move(r1), std::move(t1));
}

std::vector<BigInt> CrtEngine::matmul_exact_crt(
    const std::vector<BigInt>& A,
    const std::vector<BigInt>& B,
    int m, int k, int n) {
    if (static_cast<int>(A.size()) != m * k || static_cast<int>(B.size()) != k * n) {
        throw std::invalid_argument("matmul_exact_crt dimension mismatch");
    }
    size_t max_bits_A = 1, max_bits_B = 1;
    for (const auto& v : A) max_bits_A = std::max(max_bits_A, v.bit_length());
    for (const auto& v : B) max_bits_B = std::max(max_bits_B, v.bit_length());
    size_t k_bits = static_cast<size_t>(64 - std::countl_zero(static_cast<uint64_t>(std::max(1, k))));
    // Need product of primes P > 2 * k * 2^(max_bits_A + max_bits_B)
    size_t req_bits = max_bits_A + max_bits_B + k_bits + 4;
    // Each prime is > 2^60.9
    size_t num_primes = std::max<size_t>(1, (req_bits + 59) / 60);
    const auto& bank = prime_bank(num_primes);

    std::vector<uint64_t> primes(num_primes);
    for (size_t s = 0; s < num_primes; ++s) primes[s] = bank[s].p;

    // Residues layout: res[s][i * n + j]
    std::vector<std::vector<uint64_t>> res(num_primes, std::vector<uint64_t>(static_cast<size_t>(m) * n, 0));

    #pragma omp parallel for schedule(dynamic) if(num_primes >= 2)
    for (int s = 0; s < static_cast<int>(num_primes); ++s) {
        const uint64_t p = primes[s];
        std::vector<uint64_t> Ap(static_cast<size_t>(m) * k);
        std::vector<uint64_t> BpT(static_cast<size_t>(n) * k); // transposed for cache locality
        for (int idx = 0; idx < m * k; ++idx) Ap[idx] = A[idx].mod_u64(p);
        for (int r = 0; r < k; ++r) {
            for (int c = 0; c < n; ++c) {
                BpT[static_cast<size_t>(c) * k + r] = B[static_cast<size_t>(r) * n + c].mod_u64(p);
            }
        }
        auto& Cp = res[s];
        for (int i = 0; i < m; ++i) {
            const uint64_t* arow = &Ap[static_cast<size_t>(i) * k];
            for (int j = 0; j < n; ++j) {
                const uint64_t* bcol = &BpT[static_cast<size_t>(j) * k];
                unsigned __int128 acc = 0;
                int t = 0;
                // Because p < 2^61, 32 * p^2 < 2^127 < 2^128 -> zero overflow!
                for (; t + 16 <= k; t += 16) {
                    for (int u = 0; u < 16; ++u) {
                        acc += static_cast<unsigned __int128>(arow[t + u]) * bcol[t + u];
                    }
                    acc %= p;
                }
                for (; t < k; ++t) {
                    acc += static_cast<unsigned __int128>(arow[t]) * bcol[t];
                }
                Cp[static_cast<size_t>(i) * n + j] = static_cast<uint64_t>(acc % p);
            }
        }
    }

    std::vector<BigInt> C(static_cast<size_t>(m) * n);
    #pragma omp parallel for schedule(static) if(m * n >= 256)
    for (int idx = 0; idx < m * n; ++idx) {
        std::vector<uint64_t> rvec(num_primes);
        for (size_t s = 0; s < num_primes; ++s) rvec[s] = res[s][idx];
        C[idx] = garner_reconstruct_signed(rvec, primes);
    }
    return C;
}

static bool solve_mod_p_gaussian(
    const std::vector<BigInt>& A_int,
    const std::vector<BigInt>& b_int,
    int n,
    uint64_t p,
    std::vector<uint64_t>& x_out) {
    const int cols = n + 1;
    std::vector<uint64_t> M(static_cast<size_t>(n) * cols);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            M[static_cast<size_t>(i) * cols + j] = A_int[static_cast<size_t>(i) * n + j].mod_u64(p);
        }
        M[static_cast<size_t>(i) * cols + n] = b_int[i].mod_u64(p);
    }

    for (int col = 0; col < n; ++col) {
        int piv = -1;
        for (int r = col; r < n; ++r) {
            if (M[static_cast<size_t>(r) * cols + col] != 0) {
                piv = r;
                break;
            }
        }
        if (piv < 0) return false;
        if (piv != col) {
            for (int j = col; j < cols; ++j) {
                std::swap(M[static_cast<size_t>(col) * cols + j], M[static_cast<size_t>(piv) * cols + j]);
            }
        }
        uint64_t inv = CrtEngine::invmod64(M[static_cast<size_t>(col) * cols + col], p);
        uint64_t* prow = &M[static_cast<size_t>(col) * cols];
        for (int j = col; j < cols; ++j) {
            prow[j] = CrtEngine::mulmod64(prow[j], inv, p);
        }
        for (int r = col + 1; r < n; ++r) {
            uint64_t* rrow = &M[static_cast<size_t>(r) * cols];
            uint64_t fac = rrow[col];
            if (fac == 0) continue;
            uint64_t neg_fac = p - fac;
            rrow[col] = 0;
            for (int j = col + 1; j < cols; ++j) {
                unsigned __int128 v = rrow[j] + static_cast<unsigned __int128>(neg_fac) * prow[j];
                rrow[j] = static_cast<uint64_t>(v % p);
            }
        }
    }

    x_out.assign(n, 0);
    for (int i = n; i-- > 0;) {
        unsigned __int128 acc = M[static_cast<size_t>(i) * cols + n];
        const uint64_t* row = &M[static_cast<size_t>(i) * cols];
        for (int j = i + 1; j < n; ++j) {
            uint64_t term = CrtEngine::mulmod64(row[j], x_out[j], p);
            acc += (p - term);
        }
        x_out[i] = static_cast<uint64_t>(acc % p);
    }
    return true;
}

std::optional<std::vector<BigRat>> CrtEngine::solve_rational_system_direct(
    const std::vector<BigRat>& A,
    const std::vector<BigRat>& b,
    int n) {
    std::vector<std::vector<BigRat>> aug(n, std::vector<BigRat>(n + 1));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) aug[i][j] = A[static_cast<size_t>(i) * n + j];
        aug[i][n] = b[i];
    }
    for (int col = 0; col < n; ++col) {
        int piv = -1;
        for (int r = col; r < n; ++r) {
            if (!aug[r][col].is_zero()) {
                piv = r;
                break;
            }
        }
        if (piv < 0) return std::nullopt;
        if (piv != col) std::swap(aug[col], aug[piv]);
        BigRat inv = BigRat(1) / aug[col][col];
        for (int j = col; j <= n; ++j) aug[col][j] *= inv;
        for (int r = 0; r < n; ++r) {
            if (r != col && !aug[r][col].is_zero()) {
                BigRat fac = aug[r][col];
                for (int j = col; j <= n; ++j) aug[r][j] -= fac * aug[col][j];
            }
        }
    }
    std::vector<BigRat> x(n);
    for (int i = 0; i < n; ++i) x[i] = aug[i][n];
    return x;
}

std::optional<std::vector<BigRat>> CrtEngine::solve_rational_system_crt(
    const std::vector<BigRat>& A,
    const std::vector<BigRat>& b,
    int n) {
    if (n <= 0) return std::vector<BigRat>{};
    if (static_cast<int>(A.size()) != n * n || static_cast<int>(b.size()) != n) {
        throw std::invalid_argument("solve_rational_system_crt dimension mismatch");
    }
    if (n <= 4) {
        return solve_rational_system_direct(A, b, n);
    }

    // Clear denominators row-by-row to integer system A_int * x = b_int.
    std::vector<BigInt> A_int(static_cast<size_t>(n) * n);
    std::vector<BigInt> b_int(n);
    for (int i = 0; i < n; ++i) {
        BigInt row_lcm(1);
        for (int j = 0; j < n; ++j) {
            row_lcm = BigInt::lcm(row_lcm, A[static_cast<size_t>(i) * n + j].den());
        }
        row_lcm = BigInt::lcm(row_lcm, b[i].den());
        for (int j = 0; j < n; ++j) {
            const auto& entry = A[static_cast<size_t>(i) * n + j];
            A_int[static_cast<size_t>(i) * n + j] = entry.num() * (row_lcm / entry.den());
        }
        b_int[i] = b[i].num() * (row_lcm / b[i].den());
    }

    // Adaptive multi-modular solve: double prime count until exact rational solution verifies.
    std::vector<uint64_t> used_primes;
    std::vector<std::vector<uint64_t>> mod_sols;
    BigInt M(1);
    size_t bank_cursor = 0;
    int consecutive_singular = 0;

    for (size_t target_primes : {2UL, 4UL, 8UL, 16UL, 32UL, 64UL, 128UL}) {
        const auto& bank = prime_bank(bank_cursor + target_primes * 2 + 8);
        size_t need = (target_primes > used_primes.size()) ? (target_primes - used_primes.size()) : 0;

        // Batch-solve candidate primes in parallel
        std::vector<uint64_t> cand_p;
        for (size_t k = 0; k < need; ++k) {
            cand_p.push_back(bank[bank_cursor++].p);
        }
        std::vector<std::vector<uint64_t>> batch_sols(cand_p.size());
        std::vector<uint8_t> batch_ok(cand_p.size(), 0);

        #pragma omp parallel for schedule(dynamic) if(cand_p.size() >= 2)
        for (int k = 0; k < static_cast<int>(cand_p.size()); ++k) {
            if (solve_mod_p_gaussian(A_int, b_int, n, cand_p[k], batch_sols[k])) {
                batch_ok[k] = 1;
            }
        }

        for (size_t k = 0; k < cand_p.size(); ++k) {
            if (batch_ok[k]) {
                consecutive_singular = 0;
                used_primes.push_back(cand_p[k]);
                mod_sols.push_back(std::move(batch_sols[k]));
                M = M.mul_u64(cand_p[k]);
            } else {
                ++consecutive_singular;
            }
        }
        if (consecutive_singular >= 3 && used_primes.empty()) {
            // Truly singular (or rank-deficient) matrix.
            return std::nullopt;
        }
        if (used_primes.empty()) continue;

        // Wang rational reconstruction with balanced bound floor(sqrt(M / 2))
        BigInt bound = BigInt::isqrt(M.shift_right(1));
        std::vector<BigRat> x_cand(n);
        bool all_reconstructed = true;
        #pragma omp parallel for schedule(static) if(n >= 32)
        for (int i = 0; i < n; ++i) {
            std::vector<uint64_t> rvec(used_primes.size());
            for (size_t s = 0; s < used_primes.size(); ++s) rvec[s] = mod_sols[s][i];
            // Non-negative Garner residue mod M
            BigInt x_mod = garner_reconstruct_signed(rvec, used_primes);
            if (x_mod.is_negative()) x_mod += M;
            auto q = rational_reconstruct(x_mod, M, bound, bound);
            if (q.has_value()) {
                x_cand[i] = std::move(*q);
            } else {
                #pragma omp atomic write
                all_reconstructed = false;
            }
        }
        if (!all_reconstructed) continue;

        // 100% Exact verification: clear common denominator D of x_cand and verify A_int * x_num == D * b_int
        BigInt common_den(1);
        for (int i = 0; i < n; ++i) common_den = BigInt::lcm(common_den, x_cand[i].den());
        std::vector<BigInt> x_num(n);
        for (int i = 0; i < n; ++i) x_num[i] = x_cand[i].num() * (common_den / x_cand[i].den());

        // Verify via exact CRT matmul (or direct for small n) AND spot-check exact BigInt rows!
        bool exact_ok = true;
        #pragma omp parallel for schedule(static) if(n >= 16)
        for (int i = 0; i < n; ++i) {
            BigInt lhs(0);
            for (int j = 0; j < n; ++j) {
                const auto& aij = A_int[static_cast<size_t>(i) * n + j];
                if (!aij.is_zero() && !x_num[j].is_zero()) {
                    lhs += aij * x_num[j];
                }
            }
            if (lhs != b_int[i] * common_den) {
                #pragma omp atomic write
                exact_ok = false;
            }
        }
        if (exact_ok) {
            return x_cand;
        }
    }

    return solve_rational_system_direct(A, b, n);
}

void CrtEngine::ntt_inplace(std::vector<uint64_t>& a, bool invert, const NttPrime& pr) {
    const size_t n = a.size();
    const uint64_t p = pr.p;
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        uint64_t wlen = powmod64(pr.g, (p - 1) / len, p);
        if (invert) wlen = invmod64(wlen, p);
        for (size_t i = 0; i < n; i += len) {
            uint64_t w = 1;
            size_t half = len >> 1;
            for (size_t j = 0; j < half; ++j) {
                uint64_t u = a[i + j];
                uint64_t v = mulmod64(a[i + j + half], w, p);
                uint64_t s = u + v;
                if (s >= p) s -= p;
                uint64_t d = (u >= v) ? (u - v) : (u + p - v);
                a[i + j] = s;
                a[i + j + half] = d;
                w = mulmod64(w, wlen, p);
            }
        }
    }
    if (invert) {
        uint64_t inv_n = invmod64(n, p);
        for (uint64_t& x : a) x = mulmod64(x, inv_n, p);
    }
}

std::vector<BigInt> CrtEngine::autocorrelation_exact_ntt(std::span<const int64_t> Q) {
    if (Q.empty()) return {};
    const size_t n = Q.size();
    const size_t K = n - 1;
    size_t sz = 1;
    while (sz < 2 * n) sz <<= 1;
    if (sz > (1ULL << 20)) {
        throw std::invalid_argument("autocorrelation_exact_ntt length exceeds 2^20");
    }

    // 3 primes > 2^60 -> P > 2^180 > 2 * (2^19) * (2^63)^2 = 2^146 -> 100% exact for all int64_t!
    constexpr size_t NP = 3;
    const auto& bank = prime_bank(NP);
    uint64_t primes[NP] = {bank[0].p, bank[1].p, bank[2].p};
    std::vector<uint64_t> conv_mod[NP];

    #pragma omp parallel for schedule(static)
    for (int s = 0; s < static_cast<int>(NP); ++s) {
        const uint64_t p = primes[s];
        std::vector<uint64_t> fa(sz, 0), fb(sz, 0);
        for (size_t i = 0; i < n; ++i) {
            int64_t v = Q[i];
            uint64_t vm = (v >= 0) ? (static_cast<uint64_t>(v) % p)
                                   : ((p - (static_cast<uint64_t>(-(v + 1)) + 1ULL) % p) % p);
            fa[i] = vm;
            fb[K - i] = vm;
        }
        ntt_inplace(fa, false, bank[s]);
        ntt_inplace(fb, false, bank[s]);
        for (size_t i = 0; i < sz; ++i) fa[i] = mulmod64(fa[i], fb[i], p);
        ntt_inplace(fa, true, bank[s]);
        conv_mod[s] = std::move(fa);
    }

    // Note: (fa * fb)[K - h] = sum_{j=0}^{K-h} Q[j] * Q[j + h]
    std::vector<BigInt> out(n);
    #pragma omp parallel for schedule(static) if(n >= 512)
    for (int h = 0; h < static_cast<int>(n); ++h) {
        uint64_t rvec[NP] = {conv_mod[0][K - h], conv_mod[1][K - h], conv_mod[2][K - h]};
        out[h] = garner_reconstruct_signed(rvec, primes);
    }
    return out;
}

std::vector<BigInt> CrtEngine::autocorrelation_exact_ntt_bigint(std::span<const BigInt> Q) {
    if (Q.empty()) return {};
    const size_t n = Q.size();
    const size_t K = n - 1;
    size_t sz = 1;
    while (sz < 2 * n) sz <<= 1;
    size_t max_bits = 1;
    for (const auto& q : Q) max_bits = std::max(max_bits, q.bit_length());
    size_t req_bits = 2 * max_bits + 24;
    size_t np = std::max<size_t>(3, (req_bits + 59) / 60);
    const auto& bank = prime_bank(np);
    std::vector<uint64_t> primes(np);
    for (size_t s = 0; s < np; ++s) primes[s] = bank[s].p;

    std::vector<std::vector<uint64_t>> conv_mod(np);
    #pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < static_cast<int>(np); ++s) {
        const uint64_t p = primes[s];
        std::vector<uint64_t> fa(sz, 0), fb(sz, 0);
        for (size_t i = 0; i < n; ++i) {
            uint64_t vm = Q[i].mod_u64(p);
            fa[i] = vm;
            fb[K - i] = vm;
        }
        ntt_inplace(fa, false, bank[s]);
        ntt_inplace(fb, false, bank[s]);
        for (size_t i = 0; i < sz; ++i) fa[i] = mulmod64(fa[i], fb[i], p);
        ntt_inplace(fa, true, bank[s]);
        conv_mod[s] = std::move(fa);
    }

    std::vector<BigInt> out(n);
    #pragma omp parallel for schedule(static) if(n >= 512)
    for (int h = 0; h < static_cast<int>(n); ++h) {
        std::vector<uint64_t> rvec(np);
        for (size_t s = 0; s < np; ++s) rvec[s] = conv_mod[s][K - h];
        out[h] = garner_reconstruct_signed(rvec, primes);
    }
    return out;
}

} // namespace accel
