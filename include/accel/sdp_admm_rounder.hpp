#pragma once

#include "accel/exact_arith.hpp"
#include "accel/sos_farkas_cert.hpp"

#include <complex>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace accel {

// ============================================================================
// 1. Self-Contained Dense Symmetric Linear Algebra & Radix-2 FFT
// ============================================================================
class DenseSymLinAlg {
public:
    // Dense symmetric Cholesky A = L * L^T (n x n row-major). Returns false if not SPD.
    static bool cholesky_lower(const double* A, int n, std::vector<double>& L);

    // Solves (L * L^T) * x = b given lower-triangular Cholesky factor L.
    static void cholesky_solve(const double* L, int n, const double* b, std::vector<double>& x);

    // Dense general linear system A * x = b via Gaussian elimination with partial pivoting.
    static bool solve_lu(std::vector<double> A, std::vector<double> b, int n, std::vector<double>& x);

    // Householder tridiagonalization + implicit QL symmetric eigendecomposition A = V * diag(evals) * V^T.
    // Eigenvalues sorted ascending; column j of evecs (evecs[i*n + j]) is eigenvector j.
    static void eigh_symmetric(
        const double* A, int n,
        std::vector<double>& evals,
        std::vector<double>& evecs);

    // In-place radix-2 Cooley-Tukey FFT (n must be power of 2).
    static void fft_complex(std::vector<std::complex<double>>& a, bool invert);
};

// ============================================================================
// 2. AVX-512 / Cache-Tiled Rank-r Goemans-Williamson Max-Cut SDP Mixing
//    + Exact Multi-Modular CRT Cholesky-Gershgorin Certifier
// ============================================================================
struct GwMixingResult {
    std::vector<double> d_vec;
    double trace_d = 0.0;
    double seconds = 0.0;
};

GwMixingResult solve_maxcut_gw_mixing_fast(
    const double* Q, int N,
    int rank = 16, int iters = 450, uint64_t seed = 7);

struct ExactMaxCutCert {
    bool valid = false;
    int N = 0;
    int L_bits = 30;
    BigInt Q_den{1};
    BigInt D_den{1};
    std::vector<BigInt> d_num;
    std::vector<BigInt> L_int; // N x N lower triangular
    BigRat tr_D_cert{0};
    double seconds = 0.0;
};

ExactMaxCutCert certify_maxcut_sdp_exact_crt(
    int N,
    const std::vector<BigInt>& Q_num,
    const BigInt& Q_den,
    int L_bits = 30,
    int mix_rank = 16,
    int mix_iters = 450);

// ============================================================================
// 3. First-Order Scaled Multi-Block ADMM Conic SDP Solver
//    min  sum_b <C_b, X_b>
//    s.t. sum_b <A_{i,b}, X_b> = b_i  (i = 0..m-1),   X_b >= 0 (PSD)
// ============================================================================
struct BlockSdpProblem {
    std::vector<int> block_dims;                          // p_b for each block b
    std::vector<std::vector<double>> C;                   // C[b] size p_b * p_b (symmetric)
    std::vector<std::vector<std::vector<double>>> A;      // A[i][b] size p_b * p_b (symmetric)
    std::vector<double> rhs;                              // size m
};

struct BlockSdpResult {
    bool converged = false;
    int iters = 0;
    double primal_obj = 0.0;
    double primal_res = 0.0;
    double dual_res = 0.0;
    double seconds = 0.0;
    std::vector<std::vector<double>> X; // PSD blocks
    std::vector<double> y;              // dual multipliers
};

BlockSdpResult solve_block_sdp_admm(
    const BlockSdpProblem& prob,
    int max_iters = 1500,
    double rho_init = 1.0,
    double tol = 1e-6);

// ============================================================================
// 4. Two-Phase Revised Simplex LP + Exact Multi-Modular CRT Farkas Extractor
// ============================================================================
struct LpResult {
    bool success = false;
    std::string status;
    double fun = 0.0;
    std::vector<double> x;
    std::vector<double> y_std;
    std::vector<int> basis;
};

LpResult solve_lp_revised_simplex(
    const std::vector<double>& c,
    const std::vector<std::vector<double>>& A_ub,
    const std::vector<double>& b_ub,
    const std::vector<std::vector<double>>& A_eq,
    const std::vector<double>& b_eq,
    int max_iter = 25000,
    double tol = 1e-9);

struct ExactLpFarkasResult {
    bool feasible = false;
    bool farkas_certified = false;
    std::string method;
    LpResult lp;
    std::vector<BigRat> y_ub;
    std::vector<BigRat> y_eq;
    BigRat rhs_dot_y{0};
};

ExactLpFarkasResult solve_lp_with_exact_farkas(
    const std::vector<double>& c,
    const std::vector<std::vector<BigRat>>& A_ub,
    const std::vector<BigRat>& b_ub,
    const std::vector<std::vector<BigRat>>& A_eq,
    const std::vector<BigRat>& b_eq);

// ============================================================================
// 5. Lidicky-Pfender Blow-Up Flag Algebra SDP Generator & Exact Rational Certifier
// ============================================================================
struct FlagSdpCertResult {
    bool valid = false;
    std::string name;
    int l = 0;
    int num_flags = 0;
    int num_types = 0;
    int ramsey_ub = -1;
    BigRat alpha_exact{0};
    double seconds = 0.0;
};

FlagSdpCertResult solve_and_certify_blowup_flag_sdp(
    const std::string& name,
    const std::vector<std::string>& targets, // e.g. {"K3", "K3"}, {"C4", "C4"}, {"K4-", "K3"}
    int l,
    const std::vector<int>& type_sizes,      // e.g. {2} for l=4, {1} for l=5
    int L_bits = 24,
    bool color_sym = false);

// ============================================================================
// 6. Cepstral FFT Spectral Factorization + Exact NTT Fejer-Riesz SOS Certifier
// ============================================================================
struct ExactTrigSosSolution {
    bool valid = false;
    int64_t den_q = 0;
    std::vector<int64_t> q_num;
    TrigSosCertResult cert;
    double seconds = 0.0;
};

ExactTrigSosSolution solve_and_certify_trig_sos(
    const std::vector<BigRat>& t_target,
    int64_t den_q = 1000000000LL);

} // namespace accel
