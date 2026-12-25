#include "accel/sos_farkas_cert.hpp"

#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace accel {

FarkasResult verify_farkas_exact(
    const std::vector<std::vector<BigRat>>& A_ub,
    const std::vector<BigRat>& b_ub,
    const std::vector<std::vector<BigRat>>& A_eq,
    const std::vector<BigRat>& b_eq,
    const std::vector<BigRat>& y_ub,
    const std::vector<BigRat>& y_eq) {
    const size_t m_ub = b_ub.size();
    const size_t m_eq = b_eq.size();
    if (y_ub.size() != m_ub || y_eq.size() != m_eq ||
        A_ub.size() != m_ub || A_eq.size() != m_eq) {
        return {false, BigRat(0)};
    }
    for (size_t i = 0; i < m_ub; ++i) {
        if (y_ub[i].sign() < 0) return {false, BigRat(0)};
    }
    const size_t n_cols = (m_ub > 0) ? A_ub[0].size() : (m_eq > 0 ? A_eq[0].size() : 0);

    bool cols_ok = true;
    #pragma omp parallel for schedule(static) if(n_cols >= 32)
    for (int j = 0; j < static_cast<int>(n_cols); ++j) {
        BigRat col_sum(0);
        for (size_t i = 0; i < m_ub; ++i) {
            if (!y_ub[i].is_zero() && !A_ub[i][j].is_zero()) {
                col_sum += y_ub[i] * A_ub[i][j];
            }
        }
        for (size_t i = 0; i < m_eq; ++i) {
            if (!y_eq[i].is_zero() && !A_eq[i][j].is_zero()) {
                col_sum += y_eq[i] * A_eq[i][j];
            }
        }
        if (col_sum.sign() < 0) {
            #pragma omp atomic write
            cols_ok = false;
        }
    }
    if (!cols_ok) return {false, BigRat(0)};

    BigRat rhs_val(0);
    for (size_t i = 0; i < m_ub; ++i) {
        if (!y_ub[i].is_zero() && !b_ub[i].is_zero()) rhs_val += b_ub[i] * y_ub[i];
    }
    for (size_t i = 0; i < m_eq; ++i) {
        if (!y_eq[i].is_zero() && !b_eq[i].is_zero()) rhs_val += b_eq[i] * y_eq[i];
    }
    return {rhs_val.sign() < 0, rhs_val};
}

CholeskyCertResult verify_cholesky_gershgorin_exact(
    int N,
    const std::vector<BigInt>& Q_num,
    const BigInt& Q_den,
    const std::vector<BigInt>& d_num,
    const BigInt& D_den,
    const std::vector<BigInt>& L_int,
    int L_bits) {
    CholeskyCertResult res;
    if (N <= 0 || !Q_den.is_positive() || !D_den.is_positive() || L_bits < 0 ||
        static_cast<int>(Q_num.size()) != N * N ||
        static_cast<int>(d_num.size()) != N ||
        static_cast<int>(L_int.size()) != N * N) {
        return res;
    }

    // Verify Q_num is symmetric and zero-diagonal.
    for (int i = 0; i < N; ++i) {
        if (!Q_num[static_cast<size_t>(i) * N + i].is_zero()) return res;
        for (int j = i + 1; j < N; ++j) {
            if (Q_num[static_cast<size_t>(i) * N + j] != Q_num[static_cast<size_t>(j) * N + i]) {
                return res;
            }
        }
    }

    // Build L_int^T explicitly and compute exact L_int * L_int^T via Multi-Modular CRT GEMM!
    std::vector<BigInt> L_T(static_cast<size_t>(N) * N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            L_T[static_cast<size_t>(j) * N + i] = L_int[static_cast<size_t>(i) * N + j];
        }
    }
    std::vector<BigInt> LLT = CrtEngine::matmul_exact_crt(L_int, L_T, N, N, N);

    // Common integer denominator: LCM_DEN = D_den * Q_den * 2^(2 * L_bits)
    // Better: compute each row residual directly over common denominator C_DEN = lcm(D_den, Q_den) * L_SQ
    BigInt L_sq = BigInt(1).shift_left(static_cast<size_t>(2 * L_bits));
    BigInt g_dq = BigInt::gcd(D_den, Q_den);
    BigInt common_dq = (D_den / g_dq) * Q_den;
    BigInt scale_d = common_dq / D_den;
    BigInt scale_q = common_dq / Q_den;
    BigInt full_den = common_dq * L_sq;

    res.eps_vec.resize(N);
    res.D_cert.resize(N);

    #pragma omp parallel for schedule(static) if(N >= 16)
    for (int i = 0; i < N; ++i) {
        BigInt row_abs_num(0);
        for (int j = 0; j < N; ++j) {
            // R_ij = LLT[i,j]/L_sq - target_ij
            // Multiply by full_den = common_dq * L_sq:
            // R_ij * full_den = LLT[i,j] * common_dq - target_num_scaled * L_sq
            BigInt lhs = LLT[static_cast<size_t>(i) * N + j] * common_dq;
            BigInt rhs = (i == j)
                             ? (d_num[i] * scale_d).shift_left(static_cast<size_t>(2 * L_bits))
                             : (Q_num[static_cast<size_t>(i) * N + j] * scale_q).shift_left(static_cast<size_t>(2 * L_bits));
            row_abs_num += (lhs - rhs).abs();
        }
        res.eps_vec[i] = BigRat(row_abs_num, full_den);
        res.D_cert[i] = BigRat(d_num[i], D_den) + res.eps_vec[i];
    }

    BigRat tr(0);
    for (int i = 0; i < N; ++i) tr += res.D_cert[i];
    res.tr_D_cert = std::move(tr);
    res.valid = true;
    return res;
}

TrigSosCertResult verify_trig_sos_exact(
    const std::vector<BigRat>& t_target,
    const std::vector<int64_t>& q_num,
    const BigInt& den_q) {
    TrigSosCertResult res;
    if (!den_q.is_positive() || q_num.empty()) return res;
    const size_t K = t_target.size();
    if (q_num.size() != K + 1) return res;

    // Exact integer autocorrelation C[h] = sum_{j=0}^{K-h} q_num[j] * q_num[j+h] via 3-prime 61-bit NTT!
    std::vector<BigInt> C = CrtEngine::autocorrelation_exact_ntt(q_num);
    BigInt den_sq = den_q * den_q;

    // 0 <= 0.5 * |sum q_j e^{ij theta}|^2 = 0.5 * C[0]/den_sq + sum_{k=1}^K (C[k]/den_sq) cos(k theta)
    res.a0_exact = BigRat(C[0], den_sq.shift_left(1));

    BigRat l1(0);
    for (size_t k = 1; k <= K; ++k) {
        BigRat corr_k(C[k], den_sq);
        BigRat diff = (t_target[k - 1] - corr_k).abs();
        l1 += diff;
    }
    res.l1_residual = std::move(l1);
    res.certified_lb = -(res.a0_exact + res.l1_residual);
    res.valid = true;
    return res;
}

static std::pair<BigRat, BigRat> ln2_bounds(int terms) {
    BigRat u2(1, 9);
    BigRat cur(1, 3);
    BigRat s(0);
    for (int j = 0; j < terms; ++j) {
        s += BigRat(2, 2 * j + 1) * cur;
        cur *= u2;
    }
    BigRat rem = (BigRat(2, 2 * terms + 1) * cur) / BigRat(8, 9);
    return {s, s + rem};
}

std::pair<BigRat, BigRat> rat_log_bounds(const BigRat& z, int terms) {
    if (z.sign() <= 0) {
        throw std::domain_error("rat_log_bounds requires z > 0");
    }
    int m = 0;
    BigRat zr = z;
    const BigRat c_hi(4, 3);
    const BigRat c_lo(2, 3);
    const BigRat half(1, 2);
    const BigRat two(2, 1);
    while (zr > c_hi) {
        zr *= half;
        ++m;
    }
    while (zr < c_lo) {
        zr *= two;
        --m;
    }

    BigRat u = (zr - BigRat(1)) / (zr + BigRat(1));
    BigRat lo_r(0), hi_r(0);
    if (!u.is_zero()) {
        BigRat u2 = u * u;
        BigRat cur = u.abs();
        BigRat s(0);
        for (int j = 0; j < terms; ++j) {
            s += BigRat(2, 2 * j + 1) * cur;
            cur *= u2;
        }
        BigRat rem = (BigRat(2, 2 * terms + 1) * cur) / (BigRat(1) - u2);
        if (u.sign() > 0) {
            lo_r = s;
            hi_r = s + rem;
        } else {
            lo_r = -(s + rem);
            hi_r = -s;
        }
    }
    if (m == 0) return {lo_r, hi_r};
    auto [ln2_lo, ln2_hi] = ln2_bounds(terms);
    if (m > 0) {
        return {lo_r + BigRat(m) * ln2_lo, hi_r + BigRat(m) * ln2_hi};
    }
    return {lo_r + BigRat(m) * ln2_hi, hi_r + BigRat(m) * ln2_lo};
}

static std::pair<BigRat, BigRat> exp_small_nonneg(const BigRat& r, int terms) {
    // 0 <= r <= 1/2
    BigRat s(0);
    BigRat term(1);
    for (int j = 0; j < terms; ++j) {
        s += term;
        term = (term * r) / BigRat(j + 1);
    }
    // Remainder: term * (1 + r/(terms+1) + ...) <= term / (1 - r/(terms+1)) <= 2 * term
    BigRat rem = term / (BigRat(1) - r / BigRat(terms + 1));
    return {s, s + rem};
}

std::pair<BigRat, BigRat> rat_exp_bounds(const BigRat& x, int terms) {
    if (x.is_zero()) return {BigRat(1), BigRat(1)};
    if (x.sign() < 0) {
        auto [lo_p, hi_p] = rat_exp_bounds(-x, terms);
        return {BigRat(1) / hi_p, BigRat(1) / lo_p};
    }
    // Argument halving: write x = 2^k * r with 0 < r <= 1/2, then square k times.
    int k = 0;
    BigRat r = x;
    const BigRat half(1, 2);
    while (r > half) {
        r *= half;
        ++k;
    }
    auto [lo, hi] = exp_small_nonneg(r, terms);
    for (int i = 0; i < k; ++i) {
        lo = lo * lo;
        hi = hi * hi;
    }
    return {lo, hi};
}

} // namespace accel
