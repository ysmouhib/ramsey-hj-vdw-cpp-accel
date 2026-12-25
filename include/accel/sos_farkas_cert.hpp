#pragma once

#include "accel/exact_arith.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace accel {

struct FarkasResult {
    bool valid = false;
    BigRat rhs_dot_y{0};
};

// 100% Zero-Float Exact Rational Farkas Dual Verifier matching core_exact.py::verify_farkas_exact.
// Verifies no x >= 0 satisfies A_ub x <= b_ub, A_eq x == b_eq:
//   (1) y_ub >= 0
//   (2) (A_ub^T y_ub + A_eq^T y_eq)_j >= 0 for all columns j
//   (3) b_ub^T y_ub + b_eq^T y_eq < 0
FarkasResult verify_farkas_exact(
    const std::vector<std::vector<BigRat>>& A_ub,
    const std::vector<BigRat>& b_ub,
    const std::vector<std::vector<BigRat>>& A_eq,
    const std::vector<BigRat>& b_eq,
    const std::vector<BigRat>& y_ub,
    const std::vector<BigRat>& y_eq);

struct CholeskyCertResult {
    bool valid = false;
    BigRat tr_D_cert{0};
    std::vector<BigRat> D_cert;
    std::vector<BigRat> eps_vec;
};

// 100% Zero-Float Big-Integer Cholesky-Gershgorin SDP Certifier matching
// core_exact.py::certify_maxcut_sdp_exact, accelerated via Multi-Modular CRT GEMM.
// Given symmetric zero-diagonal Q = Q_num / Q_den, d_num / D_den, and lower-triangular
// L_int scaled by 2^L_bits, computes exact L_int * L_int^T via CRT, computes exact l1 row
// residuals eps_vec[i], and certifies x^T Q x >= -tr(D_cert) for all x in {-1, +1}^N.
CholeskyCertResult verify_cholesky_gershgorin_exact(
    int N,
    const std::vector<BigInt>& Q_num, // N x N row-major symmetric, zero diagonal
    const BigInt& Q_den,
    const std::vector<BigInt>& d_num, // length N
    const BigInt& D_den,
    const std::vector<BigInt>& L_int, // N x N row-major lower triangular
    int L_bits);

struct TrigSosCertResult {
    bool valid = false;
    BigRat a0_exact{0};       // 0.5 * sum(q_j^2)
    BigRat l1_residual{0};    // sum_{k=1}^K |t_k - corr_k|
    BigRat certified_lb{0};   // -(a0_exact + l1_residual) <= sum_{k=1}^K t_k cos(k theta)
};

// 100% Zero-Float Fejer-Riesz Trigonometric SOS Verifier using exact NTT integer autocorrelation.
// Certifies sum_{k=1}^K t_target[k-1] * cos(k * theta) >= certified_lb for all theta in R,
// where q_j = q_num[j] / den_q satisfies:
//   0 <= 0.5 * |sum_{j=0}^K q_j e^{i j theta}|^2 = 0.5 * C_0 + sum_{k=1}^K C_k cos(k theta),
//   with C_k = (sum_j q_num[j] * q_num[j+k]) / den_q^2.
TrigSosCertResult verify_trig_sos_exact(
    const std::vector<BigRat>& t_target,
    const std::vector<int64_t>& q_num,
    const BigInt& den_q);

// Exact Directed Rational Interval Taylor bounds for log(z) (z > 0) and exp(x),
// matching multicolor-overlap-ramsey-bounds/verify_multicolor_simultaneous_overlaps_2026.py.
std::pair<BigRat, BigRat> rat_log_bounds(const BigRat& z, int terms = 20);
std::pair<BigRat, BigRat> rat_exp_bounds(const BigRat& x, int terms = 24);

} // namespace accel
