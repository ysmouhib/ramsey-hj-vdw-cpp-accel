#include "accel/sdp_admm_rounder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace accel {

// ============================================================================
// 1. DenseSymLinAlg: Cholesky, LU, Householder-QL Eigh, Radix-2 FFT
// ============================================================================

bool DenseSymLinAlg::cholesky_lower(const double* A, int n, std::vector<double>& L) {
    L.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[static_cast<size_t>(i) * n + j];
            const double* li = &L[static_cast<size_t>(i) * n];
            const double* lj = &L[static_cast<size_t>(j) * n];
            for (int k = 0; k < j; ++k) s -= li[k] * lj[k];
            if (i == j) {
                if (!(s > 0.0)) return false;
                L[static_cast<size_t>(i) * n + i] = std::sqrt(s);
            } else {
                L[static_cast<size_t>(i) * n + j] = s / L[static_cast<size_t>(j) * n + j];
            }
        }
    }
    return true;
}

void DenseSymLinAlg::cholesky_solve(const double* L, int n, const double* b, std::vector<double>& x) {
    x.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        const double* li = &L[static_cast<size_t>(i) * n];
        for (int k = 0; k < i; ++k) s -= li[k] * x[k];
        x[i] = s / li[i];
    }
    for (int i = n; i-- > 0;) {
        double s = x[i];
        for (int k = i + 1; k < n; ++k) s -= L[static_cast<size_t>(k) * n + i] * x[k];
        x[i] = s / L[static_cast<size_t>(i) * n + i];
    }
}

bool DenseSymLinAlg::solve_lu(std::vector<double> A, std::vector<double> b, int n, std::vector<double>& x) {
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double mx = std::abs(A[static_cast<size_t>(col) * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double v = std::abs(A[static_cast<size_t>(r) * n + col]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-13) return false;
        if (piv != col) {
            for (int j = col; j < n; ++j) {
                std::swap(A[static_cast<size_t>(col) * n + j], A[static_cast<size_t>(piv) * n + j]);
            }
            std::swap(b[col], b[piv]);
        }
        double inv = 1.0 / A[static_cast<size_t>(col) * n + col];
        for (int r = col + 1; r < n; ++r) {
            double fac = A[static_cast<size_t>(r) * n + col] * inv;
            if (fac == 0.0) continue;
            A[static_cast<size_t>(r) * n + col] = 0.0;
            for (int j = col + 1; j < n; ++j) {
                A[static_cast<size_t>(r) * n + j] -= fac * A[static_cast<size_t>(col) * n + j];
            }
            b[r] -= fac * b[col];
        }
    }
    x.assign(n, 0.0);
    for (int i = n; i-- > 0;) {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= A[static_cast<size_t>(i) * n + j] * x[j];
        x[i] = s / A[static_cast<size_t>(i) * n + i];
    }
    return true;
}

// Householder tridiagonalization + implicit QL algorithm (EISPACK tql2/tred2 standard, exact O(n^3)).
void DenseSymLinAlg::eigh_symmetric(
    const double* A, int n,
    std::vector<double>& d,
    std::vector<double>& z) {
    d.assign(n, 0.0);
    z.assign(static_cast<size_t>(n) * n, 0.0);
    if (n == 0) return;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            z[static_cast<size_t>(i) * n + j] =
                0.5 * (A[static_cast<size_t>(i) * n + j] + A[static_cast<size_t>(j) * n + i]);
        }
    }
    if (n == 1) {
        d[0] = z[0];
        z[0] = 1.0;
        return;
    }

    std::vector<double> e(n, 0.0);
    // 1. Householder reduction to tridiagonal form
    for (int i = n - 1; i > 0; --i) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += std::abs(z[static_cast<size_t>(i) * n + k]);
            if (scale == 0.0) {
                e[i] = z[static_cast<size_t>(i) * n + l];
            } else {
                for (int k = 0; k <= l; ++k) {
                    z[static_cast<size_t>(i) * n + k] /= scale;
                    h += z[static_cast<size_t>(i) * n + k] * z[static_cast<size_t>(i) * n + k];
                }
                double f = z[static_cast<size_t>(i) * n + l];
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[static_cast<size_t>(i) * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; ++j) {
                    z[static_cast<size_t>(j) * n + i] = z[static_cast<size_t>(i) * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; ++k) g += z[static_cast<size_t>(j) * n + k] * z[static_cast<size_t>(i) * n + k];
                    for (int k = j + 1; k <= l; ++k) g += z[static_cast<size_t>(k) * n + j] * z[static_cast<size_t>(i) * n + k];
                    e[j] = g / h;
                    f += e[j] * z[static_cast<size_t>(i) * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; ++j) {
                    f = z[static_cast<size_t>(i) * n + j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; ++k) {
                        z[static_cast<size_t>(j) * n + k] -= (f * e[k] + g * z[static_cast<size_t>(i) * n + k]);
                    }
                }
            }
        } else {
            e[i] = z[static_cast<size_t>(i) * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; ++i) {
        int l = i;
        if (d[i] != 0.0) {
            for (int j = 0; j < l; ++j) {
                double g = 0.0;
                for (int k = 0; k < l; ++k) g += z[static_cast<size_t>(i) * n + k] * z[static_cast<size_t>(k) * n + j];
                for (int k = 0; k < l; ++k) z[static_cast<size_t>(k) * n + j] -= g * z[static_cast<size_t>(k) * n + i];
            }
        }
        d[i] = z[static_cast<size_t>(i) * n + i];
        z[static_cast<size_t>(i) * n + i] = 1.0;
        for (int j = 0; j < l; ++j) {
            z[static_cast<size_t>(j) * n + i] = 0.0;
            z[static_cast<size_t>(i) * n + j] = 0.0;
        }
    }

    // 2. Implicit QL shifts
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; ++l) {
        int iter = 0;
        int m = 0;
        do {
            for (m = l; m < n - 1; ++m) {
                double dd = std::abs(d[m]) + std::abs(d[m + 1]);
                if (std::abs(e[m]) <= 1e-15 * dd) break;
            }
            if (m != l) {
                if (++iter > 120) break;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = std::hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; --i) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = std::hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    for (int k = 0; k < n; ++k) {
                        double zk1 = z[static_cast<size_t>(k) * n + (i + 1)];
                        double zk0 = z[static_cast<size_t>(k) * n + i];
                        z[static_cast<size_t>(k) * n + (i + 1)] = s * zk0 + c * zk1;
                        z[static_cast<size_t>(k) * n + i] = c * zk0 - s * zk1;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }

    // 3. Sort eigenvalues & corresponding eigenvector columns ascending
    for (int i = 0; i < n - 1; ++i) {
        int k = i;
        double p = d[i];
        for (int j = i + 1; j < n; ++j) {
            if (d[j] < p) { k = j; p = d[j]; }
        }
        if (k != i) {
            std::swap(d[i], d[k]);
            for (int r = 0; r < n; ++r) {
                std::swap(z[static_cast<size_t>(r) * n + i], z[static_cast<size_t>(r) * n + k]);
            }
        }
    }
}

void DenseSymLinAlg::fft_complex(std::vector<std::complex<double>>& a, bool invert) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    constexpr double PI = 3.1415926535897932384626433832795;
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = 2.0 * PI / static_cast<double>(len) * (invert ? 1.0 : -1.0);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < half; ++j) {
                std::complex<double> u = a[i + j];
                std::complex<double> v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    if (invert) {
        double inv_n = 1.0 / static_cast<double>(n);
        for (auto& x : a) x *= inv_n;
    }
}

// ============================================================================
// 2. Rank-r Goemans-Williamson Max-Cut SDP Mixing + Exact CRT Certification
// ============================================================================

static inline uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

GwMixingResult solve_maxcut_gw_mixing_fast(
    const double* Q, int N, int rank, int iters, uint64_t seed) {
    auto t0 = std::chrono::steady_clock::now();
    GwMixingResult res;
    if (N <= 0) return res;
    const int k = std::min(N, rank);
    std::vector<double> V(static_cast<size_t>(N) * k, 0.0);

    uint64_t st = seed;
    for (int i = 0; i < N; ++i) {
        double nrm2 = 0.0;
        for (int c = 0; c < k; ++c) {
            double u = (static_cast<double>(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
            V[static_cast<size_t>(i) * k + c] = u;
            nrm2 += u * u;
        }
        double inv = (nrm2 > 0.0) ? (1.0 / std::sqrt(nrm2)) : 1.0;
        for (int c = 0; c < k; ++c) V[static_cast<size_t>(i) * k + c] *= inv;
    }

    std::vector<double> g(k, 0.0);
    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < N; ++i) {
            std::fill(g.begin(), g.end(), 0.0);
            const double* qi = Q + static_cast<size_t>(i) * N;
            for (int j = 0; j < N; ++j) {
                double qij = qi[j];
                if (qij == 0.0) continue;
                const double* vj = &V[static_cast<size_t>(j) * k];
                for (int c = 0; c < k; ++c) g[c] += qij * vj[c];
            }
            double nrm2 = 0.0;
            for (int c = 0; c < k; ++c) nrm2 += g[c] * g[c];
            if (nrm2 > 1e-28) {
                double inv = -1.0 / std::sqrt(nrm2);
                double* vi = &V[static_cast<size_t>(i) * k];
                for (int c = 0; c < k; ++c) vi[c] = g[c] * inv;
            }
        }
    }

    // Dual diagonal: d_i = max(0, -(Q V V^T)_ii)
    res.d_vec.assign(N, 0.0);
    for (int i = 0; i < N; ++i) {
        std::fill(g.begin(), g.end(), 0.0);
        const double* qi = Q + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            double qij = qi[j];
            if (qij == 0.0) continue;
            const double* vj = &V[static_cast<size_t>(j) * k];
            for (int c = 0; c < k; ++c) g[c] += qij * vj[c];
        }
        double dot = 0.0;
        const double* vi = &V[static_cast<size_t>(i) * k];
        for (int c = 0; c < k; ++c) dot += vi[c] * g[c];
        res.d_vec[i] = std::max(0.0, -dot);
    }

    // Ensure PSD shift via exact minimal eigenvalue of Q + diag(d_vec)
    std::vector<double> M(Q, Q + static_cast<size_t>(N) * N);
    for (int i = 0; i < N; ++i) M[static_cast<size_t>(i) * N + i] += res.d_vec[i];
    std::vector<double> evals, evecs;
    DenseSymLinAlg::eigh_symmetric(M.data(), N, evals, evecs);
    if (evals[0] < 1e-7) {
        double shift = 1e-7 - evals[0];
        for (int i = 0; i < N; ++i) res.d_vec[i] += shift;
    }
    double tr = 0.0;
    for (double v : res.d_vec) tr += v;
    res.trace_d = tr;
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

ExactMaxCutCert certify_maxcut_sdp_exact_crt(
    int N,
    const std::vector<BigInt>& Q_num,
    const BigInt& Q_den,
    int L_bits,
    int mix_rank,
    int mix_iters) {
    auto t0 = std::chrono::steady_clock::now();
    ExactMaxCutCert out;
    out.N = N;
    out.L_bits = L_bits;
    out.Q_den = Q_den;

    double q_den_fl = Q_den.to_double_approx();
    std::vector<double> Q_fl(static_cast<size_t>(N) * N, 0.0);
    for (int i = 0; i < N * N; ++i) Q_fl[i] = Q_num[i].to_double_approx() / q_den_fl;

    auto mix = solve_maxcut_gw_mixing_fast(Q_fl.data(), N, mix_rank, mix_iters, 7);

    // D_DEN = Q_den * 2^30
    BigInt D_extra = BigInt(1).shift_left(30);
    BigInt D_den = Q_den * D_extra;
    double d_den_fl = D_den.to_double_approx();
    out.D_den = D_den;

    std::vector<double> d_try(N);
    for (int i = 0; i < N; ++i) {
        double v = std::ceil(mix.d_vec[i] * d_den_fl);
        d_try[i] = std::max(1.0, v) / d_den_fl;
    }

    std::vector<double> P(static_cast<size_t>(N) * N);
    std::vector<double> L_fl;
    bool chol_ok = false;
    for (int bump = 0; bump < 30; ++bump) {
        P = Q_fl;
        for (int i = 0; i < N; ++i) P[static_cast<size_t>(i) * N + i] = d_try[i];
        if (DenseSymLinAlg::cholesky_lower(P.data(), N, L_fl)) {
            chol_ok = true;
            break;
        }
        double scale_bump = 1.0 + 1e-8 * std::ldexp(1.0, bump);
        double add_bump = 1e-9 * std::ldexp(1.0, bump);
        for (int i = 0; i < N; ++i) d_try[i] = d_try[i] * scale_bump + add_bump;
    }
    if (!chol_ok) return out;

    out.d_num.resize(N);
    for (int i = 0; i < N; ++i) {
        int64_t dn = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(d_try[i] * d_den_fl)));
        out.d_num[i] = BigInt(dn);
    }

    double l_scale_fl = std::ldexp(1.0, L_bits);
    out.L_int.assign(static_cast<size_t>(N) * N, BigInt(0));
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            int64_t val = static_cast<int64_t>(std::llround(L_fl[static_cast<size_t>(i) * N + j] * l_scale_fl));
            out.L_int[static_cast<size_t>(i) * N + j] = BigInt(val);
        }
    }

    // 100% Zero-Float Exact BigInt Cholesky-Gershgorin verification via Multi-Modular CRT GEMM!
    auto cert = verify_cholesky_gershgorin_exact(N, Q_num, Q_den, out.d_num, D_den, out.L_int, L_bits);
    out.valid = cert.valid;
    out.tr_D_cert = cert.tr_D_cert;
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

// ============================================================================
// 3. First-Order Scaled Multi-Block ADMM Conic SDP Solver
// ============================================================================

BlockSdpResult solve_block_sdp_admm(
    const BlockSdpProblem& prob,
    int max_iters,
    double rho_init,
    double tol) {
    auto t0 = std::chrono::steady_clock::now();
    BlockSdpResult res;
    const int nb = static_cast<int>(prob.block_dims.size());
    const int m = static_cast<int>(prob.rhs.size());
    if (nb == 0) return res;

    // Build Gram matrix M = A * A^T + eps * I (m x m) and factor via Cholesky once!
    std::vector<double> M(static_cast<size_t>(m) * m, 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = i; j < m; ++j) {
            double s = 0.0;
            for (int b = 0; b < nb; ++b) {
                int sz = prob.block_dims[b] * prob.block_dims[b];
                const double* ai = prob.A[i][b].data();
                const double* aj = prob.A[j][b].data();
                for (int k = 0; k < sz; ++k) s += ai[k] * aj[k];
            }
            M[static_cast<size_t>(i) * m + j] = s;
            M[static_cast<size_t>(j) * m + i] = s;
        }
        M[static_cast<size_t>(i) * m + i] += 1e-10;
    }
    std::vector<double> L_M;
    if (m > 0 && !DenseSymLinAlg::cholesky_lower(M.data(), m, L_M)) {
        for (int i = 0; i < m; ++i) M[static_cast<size_t>(i) * m + i] += 1e-6;
        if (!DenseSymLinAlg::cholesky_lower(M.data(), m, L_M)) return res;
    }

    std::vector<std::vector<double>> X(nb), Z(nb), U(nb), Z_prev(nb);
    for (int b = 0; b < nb; ++b) {
        int sz = prob.block_dims[b] * prob.block_dims[b];
        X[b].assign(sz, 0.0);
        Z[b].assign(sz, 0.0);
        U[b].assign(sz, 0.0);
        Z_prev[b].assign(sz, 0.0);
    }

    double rho = rho_init;
    std::vector<double> r_vec(m, 0.0), lam(m, 0.0);

    for (int it = 1; it <= max_iters; ++it) {
        // 1. Affine projection: X = argmin <C, X> + (rho/2)||X - (Z - U)||^2 s.t. A(X) = b
        //    Unconstrained target: W = Z - U - (1/rho) C
        //    Project: X = W - A^T * M^{-1} (A(W) - b)
        for (int b = 0; b < nb; ++b) {
            int sz = prob.block_dims[b] * prob.block_dims[b];
            for (int k = 0; k < sz; ++k) {
                X[b][k] = Z[b][k] - U[b][k] - prob.C[b][k] / rho;
            }
        }
        if (m > 0) {
            for (int i = 0; i < m; ++i) {
                double s = -prob.rhs[i];
                for (int b = 0; b < nb; ++b) {
                    int sz = prob.block_dims[b] * prob.block_dims[b];
                    const double* ai = prob.A[i][b].data();
                    for (int k = 0; k < sz; ++k) s += ai[k] * X[b][k];
                }
                r_vec[i] = s;
            }
            DenseSymLinAlg::cholesky_solve(L_M.data(), m, r_vec.data(), lam);
            for (int b = 0; b < nb; ++b) {
                int sz = prob.block_dims[b] * prob.block_dims[b];
                for (int i = 0; i < m; ++i) {
                    double li = lam[i];
                    if (li == 0.0) continue;
                    const double* ai = prob.A[i][b].data();
                    for (int k = 0; k < sz; ++k) X[b][k] -= li * ai[k];
                }
            }
        }

        // 2. Parallel PSD cone projection across blocks b: Z_b = Pi_{S+}(X_b + U_b)
        double r_norm2 = 0.0, s_norm2 = 0.0;
        #pragma omp parallel for schedule(dynamic) reduction(+:r_norm2, s_norm2) if(nb >= 2)
        for (int b = 0; b < nb; ++b) {
            int p = prob.block_dims[b];
            int sz = p * p;
            Z_prev[b] = Z[b];
            std::vector<double> S(sz);
            for (int k = 0; k < sz; ++k) S[k] = X[b][k] + U[b][k];
            std::vector<double> evals, evecs;
            DenseSymLinAlg::eigh_symmetric(S.data(), p, evals, evecs);
            std::fill(Z[b].begin(), Z[b].end(), 0.0);
            for (int e = 0; e < p; ++e) {
                if (evals[e] <= 0.0) continue;
                double lam_e = evals[e];
                for (int r = 0; r < p; ++r) {
                    double vr = evecs[static_cast<size_t>(r) * p + e] * lam_e;
                    for (int c = 0; c < p; ++c) {
                        Z[b][static_cast<size_t>(r) * p + c] += vr * evecs[static_cast<size_t>(c) * p + e];
                    }
                }
            }
            // 3. Dual update U_b += X_b - Z_b
            for (int k = 0; k < sz; ++k) {
                double diff = X[b][k] - Z[b][k];
                U[b][k] += diff;
                r_norm2 += diff * diff;
                double dz = Z[b][k] - Z_prev[b][k];
                s_norm2 += dz * dz;
            }
        }

        double r_norm = std::sqrt(r_norm2);
        double s_norm = rho * std::sqrt(s_norm2);
        res.iters = it;
        res.primal_res = r_norm;
        res.dual_res = s_norm;
        if (r_norm < tol && s_norm < tol) {
            res.converged = true;
            break;
        }

        // Adaptive penalty balancing
        if (it % 25 == 0) {
            if (r_norm > 10.0 * s_norm && rho < 1e4) {
                rho *= 2.0;
                for (int b = 0; b < nb; ++b) for (double& u : U[b]) u *= 0.5;
            } else if (s_norm > 10.0 * r_norm && rho > 1e-4) {
                rho *= 0.5;
                for (int b = 0; b < nb; ++b) for (double& u : U[b]) u *= 2.0;
            }
        }
    }

    double obj = 0.0;
    for (int b = 0; b < nb; ++b) {
        int sz = prob.block_dims[b] * prob.block_dims[b];
        for (int k = 0; k < sz; ++k) obj += prob.C[b][k] * Z[b][k];
    }
    res.primal_obj = obj;
    res.X = std::move(Z);
    res.y = std::move(lam);
    for (double& yv : res.y) yv *= rho;
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ============================================================================
// 4. Two-Phase Revised Simplex LP + Exact CRT Farkas Extractor
// ============================================================================

struct SimplexPhaseOut {
    bool ok = false;
    std::string status;
    std::vector<int> basis;
    std::vector<double> x;
    std::vector<double> y;
};

static SimplexPhaseOut run_simplex_phase(
    const std::vector<double>& A, // m x n row-major
    int m, int n,
    const std::vector<double>& b,
    const std::vector<double>& c,
    std::vector<int> basis,
    int max_iter,
    double tol) {
    SimplexPhaseOut out;
    std::vector<uint8_t> in_b(n, 0);
    for (int col : basis) in_b[col] = 1;
    std::vector<int> nonbasis;
    nonbasis.reserve(n - m);
    for (int j = 0; j < n; ++j) if (!in_b[j]) nonbasis.push_back(j);

    std::vector<double> B(static_cast<size_t>(m) * m), BT(static_cast<size_t>(m) * m);
    std::vector<double> cB(m), xB(m), y(m), col_enter(m), d(m);

    for (int it = 0; it < max_iter; ++it) {
        for (int r = 0; r < m; ++r) {
            for (int k = 0; k < m; ++k) {
                double v = A[static_cast<size_t>(r) * n + basis[k]];
                B[static_cast<size_t>(r) * m + k] = v;
                BT[static_cast<size_t>(k) * m + r] = v;
            }
            cB[r] = c[basis[r]];
        }
        if (!DenseSymLinAlg::solve_lu(B, b, m, xB) ||
            !DenseSymLinAlg::solve_lu(BT, cB, m, y)) {
            out.status = "singular_basis";
            out.basis = basis;
            return out;
        }

        int enter_pos = -1;
        double best_rc = -tol;
        bool bland = (it > 1000 && (it & 1) == 1);
        for (int idx = 0; idx < static_cast<int>(nonbasis.size()); ++idx) {
            int j = nonbasis[idx];
            double dot = 0.0;
            for (int r = 0; r < m; ++r) dot += y[r] * A[static_cast<size_t>(r) * n + j];
            double rc = c[j] - dot;
            if (rc < -tol) {
                if (bland) {
                    if (enter_pos < 0 || j < nonbasis[enter_pos]) enter_pos = idx;
                } else if (rc < best_rc) {
                    best_rc = rc;
                    enter_pos = idx;
                }
            }
        }
        if (enter_pos < 0) {
            out.ok = true;
            out.status = "optimal";
            out.basis = std::move(basis);
            out.x.assign(n, 0.0);
            for (int k = 0; k < m; ++k) out.x[out.basis[k]] = std::max(0.0, xB[k]);
            out.y = std::move(y);
            return out;
        }

        int enter = nonbasis[enter_pos];
        for (int r = 0; r < m; ++r) col_enter[r] = A[static_cast<size_t>(r) * n + enter];
        if (!DenseSymLinAlg::solve_lu(B, col_enter, m, d)) {
            out.status = "singular_basis";
            out.basis = basis;
            return out;
        }

        int leave_pos = -1;
        double min_r = std::numeric_limits<double>::infinity();
        for (int k = 0; k < m; ++k) {
            if (d[k] > tol) {
                double ratio = std::max(0.0, xB[k]) / d[k];
                if (ratio < min_r - 1e-12 ||
                    (std::abs(ratio - min_r) <= 1e-12 && (leave_pos < 0 || basis[k] < basis[leave_pos]))) {
                    min_r = ratio;
                    leave_pos = k;
                }
            }
        }
        if (leave_pos < 0) {
            out.status = "unbounded";
            out.basis = basis;
            out.y = std::move(y);
            return out;
        }
        int old_basic = basis[leave_pos];
        basis[leave_pos] = enter;
        nonbasis[enter_pos] = old_basic;
    }

    out.status = "max_iter";
    out.basis = std::move(basis);
    return out;
}

LpResult solve_lp_revised_simplex(
    const std::vector<double>& c,
    const std::vector<std::vector<double>>& A_ub,
    const std::vector<double>& b_ub,
    const std::vector<std::vector<double>>& A_eq,
    const std::vector<double>& b_eq,
    int max_iter,
    double tol) {
    LpResult res;
    const int n_orig = static_cast<int>(c.size());
    const int m_ub = static_cast<int>(b_ub.size());
    const int m_eq = static_cast<int>(b_eq.size());
    const int m = m_ub + m_eq;
    if (m == 0) {
        for (double cv : c) if (cv < -tol) { res.status = "unbounded"; return res; }
        res.success = true;
        res.status = "optimal";
        res.x.assign(n_orig, 0.0);
        return res;
    }

    const int n_std = n_orig + m_ub;
    std::vector<double> A_std(static_cast<size_t>(m) * n_std, 0.0);
    std::vector<double> b_std(m, 0.0);
    std::vector<double> flips(m, 1.0);

    for (int i = 0; i < m_ub; ++i) {
        for (int j = 0; j < n_orig; ++j) A_std[static_cast<size_t>(i) * n_std + j] = A_ub[i][j];
        A_std[static_cast<size_t>(i) * n_std + (n_orig + i)] = 1.0;
        b_std[i] = b_ub[i];
    }
    for (int i = 0; i < m_eq; ++i) {
        for (int j = 0; j < n_orig; ++j) A_std[static_cast<size_t>(m_ub + i) * n_std + j] = A_eq[i][j];
        b_std[m_ub + i] = b_eq[i];
    }
    for (int i = 0; i < m; ++i) {
        if (b_std[i] < 0.0) {
            for (int j = 0; j < n_std; ++j) A_std[static_cast<size_t>(i) * n_std + j] *= -1.0;
            b_std[i] *= -1.0;
            flips[i] = -1.0;
        }
    }

    std::vector<int> art_rows;
    std::vector<int> basis(m, -1);
    for (int i = 0; i < m; ++i) {
        if (i < m_ub && flips[i] > 0.0) {
            basis[i] = n_orig + i;
        } else {
            art_rows.push_back(i);
        }
    }

    const int n_p1 = n_std + static_cast<int>(art_rows.size());
    std::vector<double> A_p1(static_cast<size_t>(m) * n_p1, 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n_std; ++j) A_p1[static_cast<size_t>(i) * n_p1 + j] = A_std[static_cast<size_t>(i) * n_std + j];
    }
    for (int k = 0; k < static_cast<int>(art_rows.size()); ++k) {
        int row = art_rows[k];
        int col = n_std + k;
        A_p1[static_cast<size_t>(row) * n_p1 + col] = 1.0;
        basis[row] = col;
    }

    if (!art_rows.empty()) {
        std::vector<double> c_p1(n_p1, 0.0);
        for (int k = 0; k < static_cast<int>(art_rows.size()); ++k) c_p1[n_std + k] = 1.0;
        auto p1 = run_simplex_phase(A_p1, m, n_p1, b_std, c_p1, basis, max_iter, tol);
        if (!p1.ok) {
            res.status = "phase1_" + p1.status;
            res.basis = std::move(p1.basis);
            return res;
        }
        double art_sum = 0.0;
        for (int k = 0; k < static_cast<int>(art_rows.size()); ++k) art_sum += p1.x[n_std + k];
        if (art_sum > 1e-7) {
            res.status = "infeasible";
            res.basis = std::move(p1.basis);
            res.y_std.resize(m);
            for (int i = 0; i < m; ++i) res.y_std[i] = -flips[i] * p1.y[i];
            return res;
        }
        basis = std::move(p1.basis);

        // Pivot out any remaining zero-valued artificials
        for (int pos = 0; pos < m; ++pos) {
            if (basis[pos] < n_std) continue;
            std::vector<double> B(static_cast<size_t>(m) * m);
            for (int r = 0; r < m; ++r) {
                for (int k = 0; k < m; ++k) B[static_cast<size_t>(r) * m + k] = A_p1[static_cast<size_t>(r) * n_p1 + basis[k]];
            }
            for (int j = 0; j < n_std; ++j) {
                if (std::find(basis.begin(), basis.end(), j) != basis.end()) continue;
                std::vector<double> col_j(m), d(m);
                for (int r = 0; r < m; ++r) col_j[r] = A_p1[static_cast<size_t>(r) * n_p1 + j];
                if (DenseSymLinAlg::solve_lu(B, col_j, m, d) && std::abs(d[pos]) > 1e-9) {
                    basis[pos] = j;
                    break;
                }
            }
        }
    }

    // Phase II
    std::vector<double> c_p2(n_p1, 0.0);
    for (int j = 0; j < n_orig; ++j) c_p2[j] = c[j];
    // Give any surviving degenerate artificial columns a large penalty if not pivoted out
    for (int j = n_std; j < n_p1; ++j) c_p2[j] = 1e6;

    auto p2 = run_simplex_phase(A_p1, m, n_p1, b_std, c_p2, basis, max_iter, tol);
    if (!p2.ok) {
        res.status = "phase2_" + p2.status;
        res.basis = std::move(p2.basis);
        return res;
    }

    res.success = true;
    res.status = "optimal";
    res.x.assign(p2.x.begin(), p2.x.begin() + n_orig);
    res.fun = 0.0;
    for (int j = 0; j < n_orig; ++j) res.fun += c[j] * res.x[j];
    res.y_std.resize(m);
    for (int i = 0; i < m; ++i) res.y_std[i] = flips[i] * p2.y[i];
    res.basis = std::move(p2.basis);
    return res;
}

ExactLpFarkasResult solve_lp_with_exact_farkas(
    const std::vector<double>& c,
    const std::vector<std::vector<BigRat>>& A_ub,
    const std::vector<BigRat>& b_ub,
    const std::vector<std::vector<BigRat>>& A_eq,
    const std::vector<BigRat>& b_eq) {
    ExactLpFarkasResult out;
    const int m_ub = static_cast<int>(b_ub.size());
    const int m_eq = static_cast<int>(b_eq.size());
    const int n_orig = static_cast<int>(c.size());

    std::vector<std::vector<double>> A_ub_f(m_ub, std::vector<double>(n_orig));
    std::vector<double> b_ub_f(m_ub);
    for (int i = 0; i < m_ub; ++i) {
        b_ub_f[i] = b_ub[i].to_double_approx();
        for (int j = 0; j < n_orig; ++j) A_ub_f[i][j] = A_ub[i][j].to_double_approx();
    }
    std::vector<std::vector<double>> A_eq_f(m_eq, std::vector<double>(n_orig));
    std::vector<double> b_eq_f(m_eq);
    for (int i = 0; i < m_eq; ++i) {
        b_eq_f[i] = b_eq[i].to_double_approx();
        for (int j = 0; j < n_orig; ++j) A_eq_f[i][j] = A_eq[i][j].to_double_approx();
    }

    out.lp = solve_lp_revised_simplex(c, A_ub_f, b_ub_f, A_eq_f, b_eq_f);
    if (out.lp.success) {
        out.feasible = true;
        return out;
    }
    if (out.lp.status != "infeasible" || out.lp.y_std.empty()) return out;

    // Candidate 1: direct rational rounding of Phase-I dual
    double scale_max = 1.0;
    for (double yv : out.lp.y_std) scale_max = std::max(scale_max, std::abs(yv));
    for (int64_t den : {1000000000LL, 1000000000000LL}) {
        std::vector<BigRat> y_ub_c(m_ub), y_eq_c(m_eq);
        for (int i = 0; i < m_ub; ++i) {
            int64_t num = std::max<int64_t>(0, static_cast<int64_t>(std::llround((out.lp.y_std[i] / scale_max) * den)));
            y_ub_c[i] = BigRat(num, den);
        }
        for (int i = 0; i < m_eq; ++i) {
            int64_t num = static_cast<int64_t>(std::llround((out.lp.y_std[m_ub + i] / scale_max) * den));
            y_eq_c[i] = BigRat(num, den);
        }
        auto fr = verify_farkas_exact(A_ub, b_ub, A_eq, b_eq, y_ub_c, y_eq_c);
        if (fr.valid) {
            out.farkas_certified = true;
            out.method = "direct_round_" + std::to_string(den);
            out.y_ub = std::move(y_ub_c);
            out.y_eq = std::move(y_eq_c);
            out.rhs_dot_y = std::move(fr.rhs_dot_y);
            return out;
        }
    }

    // Candidate 2: Exact Multi-Modular CRT rational basis solve (no m <= 90 cap!)
    const int m_tot = m_ub + m_eq;
    if (static_cast<int>(out.lp.basis.size()) == m_tot) {
        std::vector<BigRat> b_all;
        b_all.reserve(m_tot);
        for (const auto& v : b_ub) b_all.push_back(v);
        for (const auto& v : b_eq) b_all.push_back(v);

        std::vector<int> flips(m_tot, 1);
        for (int i = 0; i < m_tot; ++i) if (b_all[i].sign() < 0) flips[i] = -1;

        std::vector<std::vector<BigRat>> M_cols;
        for (int j = 0; j < n_orig; ++j) {
            std::vector<BigRat> col(m_tot);
            for (int i = 0; i < m_ub; ++i) col[i] = (flips[i] < 0) ? -A_ub[i][j] : A_ub[i][j];
            for (int i = 0; i < m_eq; ++i) col[m_ub + i] = (flips[m_ub + i] < 0) ? -A_eq[i][j] : A_eq[i][j];
            M_cols.push_back(std::move(col));
        }
        for (int i = 0; i < m_ub; ++i) {
            std::vector<BigRat> col(m_tot, BigRat(0));
            col[i] = BigRat(flips[i]);
            M_cols.push_back(std::move(col));
        }
        const int n_std = n_orig + m_ub;
        for (int i = 0; i < m_tot; ++i) {
            if (i < m_ub && flips[i] > 0) continue;
            std::vector<BigRat> col(m_tot, BigRat(0));
            col[i] = BigRat(1);
            M_cols.push_back(std::move(col));
        }

        bool idx_ok = true;
        for (int bc : out.lp.basis) if (bc < 0 || bc >= static_cast<int>(M_cols.size())) idx_ok = false;
        if (idx_ok) {
            std::vector<BigRat> BT(static_cast<size_t>(m_tot) * m_tot);
            std::vector<BigRat> c_B(m_tot);
            for (int r = 0; r < m_tot; ++r) {
                int bc = out.lp.basis[r];
                c_B[r] = (bc >= n_std) ? BigRat(1) : BigRat(0);
                for (int c_i = 0; c_i < m_tot; ++c_i) {
                    BT[static_cast<size_t>(r) * m_tot + c_i] = M_cols[bc][c_i];
                }
            }
            auto y_ex = CrtEngine::solve_rational_system_crt(BT, c_B, m_tot);
            if (y_ex.has_value()) {
                std::vector<BigRat> y_ub_c(m_ub), y_eq_c(m_eq);
                for (int i = 0; i < m_ub; ++i) y_ub_c[i] = (flips[i] > 0) ? -(*y_ex)[i] : (*y_ex)[i];
                for (int i = 0; i < m_eq; ++i) y_eq_c[i] = (flips[m_ub + i] > 0) ? -(*y_ex)[m_ub + i] : (*y_ex)[m_ub + i];
                auto fr = verify_farkas_exact(A_ub, b_ub, A_eq, b_eq, y_ub_c, y_eq_c);
                if (fr.valid) {
                    out.farkas_certified = true;
                    out.method = "exact_crt_basis_solve";
                    out.y_ub = std::move(y_ub_c);
                    out.y_eq = std::move(y_eq_c);
                    out.rhs_dot_y = std::move(fr.rhs_dot_y);
                    return out;
                }
            }
        }
    }

    return out;
}

// ============================================================================
// 5. Bitmask Lidicky-Pfender Blow-Up Flag Algebra SDP & Exact Rational Certifier
// ============================================================================

using SmallAdj = std::vector<std::vector<uint8_t>>;

static std::vector<std::vector<std::vector<int>>> gen_set_partitions(int n) {
    if (n == 0) return {{}};
    auto prev = gen_set_partitions(n - 1);
    std::vector<std::vector<std::vector<int>>> out;
    for (const auto& p : prev) {
        for (size_t i = 0; i < p.size(); ++i) {
            auto np = p;
            np[i].push_back(n - 1);
            out.push_back(std::move(np));
        }
        auto np = p;
        np.push_back({n - 1});
        out.push_back(std::move(np));
    }
    return out;
}

static bool has_forbidden_subgraph(const SmallAdj& adj, uint8_t color, const std::string& gname) {
    const int p = static_cast<int>(adj.size());
    if (gname == "K3") {
        for (int a = 0; a < p; ++a)
            for (int b = a + 1; b < p; ++b)
                if (adj[a][b] == color)
                    for (int c = b + 1; c < p; ++c)
                        if (adj[a][c] == color && adj[b][c] == color) return true;
        return false;
    }
    if (gname == "C4") {
        for (int a = 0; a < p; ++a)
            for (int b = a + 1; b < p; ++b)
                for (int c = b + 1; c < p; ++c)
                    for (int d = c + 1; d < p; ++d) {
                        if (adj[a][b] == color && adj[b][c] == color && adj[c][d] == color && adj[d][a] == color) return true;
                        if (adj[a][b] == color && adj[b][d] == color && adj[d][c] == color && adj[c][a] == color) return true;
                        if (adj[a][c] == color && adj[c][b] == color && adj[b][d] == color && adj[d][a] == color) return true;
                    }
        return false;
    }
    if (gname == "K4-" || gname == "K4") {
        int need = (gname == "K4-") ? 5 : 6;
        for (int a = 0; a < p; ++a)
            for (int b = a + 1; b < p; ++b)
                for (int c = b + 1; c < p; ++c)
                    for (int d = c + 1; d < p; ++d) {
                        int cnt = (adj[a][b] == color) + (adj[a][c] == color) + (adj[a][d] == color) +
                                  (adj[b][c] == color) + (adj[b][d] == color) + (adj[c][d] == color);
                        if (cnt >= need) return true;
                    }
        return false;
    }
    throw std::invalid_argument("Unknown forbidden subgraph: " + gname);
}

// Packs upper-triangle edge colors (each in 0..7, 3 bits per edge) into uint64_t for l <= 6 (<= 15 edges = 45 bits!).
static uint64_t canon_graph_key_u64(const SmallAdj& adj, const std::vector<std::vector<int>>& perms) {
    const int n = static_cast<int>(adj.size());
    uint64_t best = std::numeric_limits<uint64_t>::max();
    for (const auto& perm : perms) {
        uint64_t key = 0;
        for (int i = 0; i < n; ++i) {
            const auto& row = adj[perm[i]];
            for (int j = i + 1; j < n; ++j) {
                key = (key << 3) | static_cast<uint64_t>(row[perm[j]]);
            }
        }
        if (key < best) best = key;
    }
    return best;
}

static SmallAdj unpack_key_u64(uint64_t key, int n) {
    SmallAdj adj(n, std::vector<uint8_t>(n, 0));
    int total_edges = n * (n - 1) / 2;
    int pos = total_edges - 1;
    for (int i = n - 1; i >= 0; --i) {
        for (int j = n - 1; j > i; --j) {
            uint8_t col = static_cast<uint8_t>(key & 7ULL);
            key >>= 3;
            adj[i][j] = col;
            adj[j][i] = col;
            --pos;
        }
    }
    (void)pos;
    return adj;
}

FlagSdpCertResult solve_and_certify_blowup_flag_sdp(
    const std::string& name,
    const std::vector<std::string>& targets,
    int l,
    const std::vector<int>& type_sizes,
    int L_bits,
    bool color_sym) {
    auto t0 = std::chrono::steady_clock::now();
    FlagSdpCertResult out;
    out.name = name;
    out.l = l;

    const int k = static_cast<int>(targets.size());
    if (k <= 0 || l < 2 || l > 6) return out;
    auto parts_list = gen_set_partitions(l);

    std::vector<std::vector<int>> perms_l;
    std::vector<int> p0(l);
    std::iota(p0.begin(), p0.end(), 0);
    do { perms_l.push_back(p0); } while (std::next_permutation(p0.begin(), p0.end()));

    bool all_same_target = true;
    for (int i = 1; i < k; ++i) if (targets[i] != targets[0]) all_same_target = false;
    std::vector<std::vector<uint8_t>> cperms;
    std::vector<uint8_t> cp0(k);
    for (int i = 0; i < k; ++i) cp0[i] = static_cast<uint8_t>(i + 1);
    if (color_sym && all_same_target) {
        do { cperms.push_back(cp0); } while (std::next_permutation(cp0.begin(), cp0.end()));
    } else {
        cperms.push_back(cp0);
    }

    std::set<uint64_t> seen_flags;
    std::vector<SmallAdj> flags;

    for (const auto& parts : parts_list) {
        int p = static_cast<int>(parts.size());
        int n_pairs = p * (p - 1) / 2;
        if (n_pairs == 0) {
            SmallAdj adj(l, std::vector<uint8_t>(l, 0));
            uint64_t key = canon_graph_key_u64(adj, perms_l);
            if (seen_flags.insert(key).second) flags.push_back(std::move(adj));
            continue;
        }
        std::vector<std::pair<int, int>> pair_list;
        for (int i = 0; i < p; ++i)
            for (int j = i + 1; j < p; ++j) pair_list.push_back({i, j});

        std::vector<int> v_to_part(l, 0);
        for (int pi = 0; pi < p; ++pi)
            for (int v : parts[pi]) v_to_part[v] = pi;

        uint64_t total_col = 1;
        for (int e = 0; e < n_pairs; ++e) total_col *= static_cast<uint64_t>(k);

        SmallAdj adj_red(p, std::vector<uint8_t>(p, 0));
        SmallAdj adj_full(l, std::vector<uint8_t>(l, 0));
        SmallAdj adj_c(l, std::vector<uint8_t>(l, 0));

        for (uint64_t code = 0; code < total_col; ++code) {
            uint64_t tmp = code;
            for (int e = 0; e < n_pairs; ++e) {
                uint8_t col = static_cast<uint8_t>((tmp % k) + 1);
                tmp /= k;
                auto [u, v] = pair_list[e];
                adj_red[u][v] = col;
                adj_red[v][u] = col;
            }
            bool bad = false;
            for (int ci = 0; ci < k; ++ci) {
                if (has_forbidden_subgraph(adj_red, static_cast<uint8_t>(ci + 1), targets[ci])) {
                    bad = true;
                    break;
                }
            }
            if (bad) continue;

            for (int a = 0; a < l; ++a) {
                int pa = v_to_part[a];
                adj_full[a][a] = 0;
                for (int b = a + 1; b < l; ++b) {
                    int pb = v_to_part[b];
                    uint8_t c = (pa == pb) ? 0 : adj_red[pa][pb];
                    adj_full[a][b] = c;
                    adj_full[b][a] = c;
                }
            }
            uint64_t best = std::numeric_limits<uint64_t>::max();
            for (const auto& cp : cperms) {
                for (int i = 0; i < l; ++i)
                    for (int j = 0; j < l; ++j)
                        adj_c[i][j] = (adj_full[i][j] == 0) ? 0 : cp[adj_full[i][j] - 1];
                uint64_t ck = canon_graph_key_u64(adj_c, perms_l);
                if (ck < best) best = ck;
            }
            if (seen_flags.insert(best).second) {
                flags.push_back(unpack_key_u64(best, l));
            }
        }
    }

    const int N = static_cast<int>(flags.size());
    const int comb_l2 = l * (l - 1) / 2;
    out.num_flags = N;

    std::vector<int> d0_num(N, 0);
    std::vector<double> d0_f(N, 0.0);
    for (int fi = 0; fi < N; ++fi) {
        int cnt = 0;
        for (int a = 0; a < l; ++a)
            for (int b = a + 1; b < l; ++b)
                if (flags[fi][a][b] == 0) ++cnt;
        d0_num[fi] = cnt;
        d0_f[fi] = static_cast<double>(cnt) / static_cast<double>(comb_l2);
    }

    struct TypeBlock {
        int s = 0, m = 0, p = 0;
        int64_t denom = 1;
        std::vector<std::vector<int64_t>> mats_int; // [N][p*p]
        std::vector<std::vector<double>> mats_f;    // [N][p*p]
    };
    std::vector<TypeBlock> types_data;

    auto gen_k_perms = [](int n, int k_len) {
        std::vector<std::vector<int>> res;
        std::vector<int> cur(k_len);
        std::vector<uint8_t> used(n, 0);
        auto rec = [&](auto&& self, int dep) -> void {
            if (dep == k_len) { res.push_back(cur); return; }
            for (int v = 0; v < n; ++v) {
                if (used[v]) continue;
                used[v] = 1; cur[dep] = v;
                self(self, dep + 1);
                used[v] = 0;
            }
        };
        rec(rec, 0);
        return res;
    };
    auto gen_k_combs = [](const std::vector<int>& pool, int k_len) {
        std::vector<std::vector<int>> res;
        std::vector<int> cur(k_len);
        auto rec = [&](auto&& self, int start, int dep) -> void {
            if (dep == k_len) { res.push_back(cur); return; }
            for (int i = start; i <= static_cast<int>(pool.size()) - (k_len - dep); ++i) {
                cur[dep] = pool[i];
                self(self, i + 1, dep + 1);
            }
        };
        rec(rec, 0, 0);
        return res;
    };

    for (int s : type_sizes) {
        if ((l + s) % 2 != 0) continue;
        int m = (l + s) / 2;
        std::vector<std::vector<int>> perms_m_root;
        std::vector<int> tail(m - s);
        std::iota(tail.begin(), tail.end(), s);
        do {
            std::vector<int> pm(m);
            for (int i = 0; i < s; ++i) pm[i] = i;
            for (int i = 0; i < m - s; ++i) pm[s + i] = tail[i];
            perms_m_root.push_back(std::move(pm));
        } while (std::next_permutation(tail.begin(), tail.end()));

        auto thetas = gen_k_perms(l, s);
        int64_t perm_ls = 1;
        for (int i = 0; i < s; ++i) perm_ls *= (l - i);
        int64_t comb_rem = 1;
        for (int i = 1; i <= m - s; ++i) comb_rem = comb_rem * (l - s - (m - s) + i) / i;
        int64_t denom = perm_ls * comb_rem;

        std::map<uint64_t, int> type_map;
        std::vector<std::map<uint64_t, int>> ext_map;

        auto pack_sig = [&](const SmallAdj& F, const std::vector<int>& th) -> uint64_t {
            uint64_t key = 0;
            for (int a = 0; a < s; ++a)
                for (int b = a + 1; b < s; ++b)
                    key = (key << 3) | static_cast<uint64_t>(F[th[a]][th[b]]);
            return key;
        };

        for (const auto& F : flags) {
            for (const auto& th : thetas) {
                uint64_t sk = pack_sig(F, th);
                auto it = type_map.find(sk);
                int tid;
                if (it == type_map.end()) {
                    tid = static_cast<int>(type_map.size());
                    type_map[sk] = tid;
                    ext_map.emplace_back();
                } else {
                    tid = it->second;
                }
                std::vector<int> rem;
                for (int v = 0; v < l; ++v) {
                    if (std::find(th.begin(), th.end(), v) == th.end()) rem.push_back(v);
                }
                for (const auto& S1 : gen_k_combs(rem, m - s)) {
                    std::vector<int> v1 = th;
                    v1.insert(v1.end(), S1.begin(), S1.end());
                    SmallAdj adj1(m, std::vector<uint8_t>(m, 0));
                    for (int a = 0; a < m; ++a)
                        for (int b = 0; b < m; ++b) adj1[a][b] = F[v1[a]][v1[b]];
                    uint64_t ck = canon_graph_key_u64(adj1, perms_m_root);
                    if (ext_map[tid].find(ck) == ext_map[tid].end()) {
                        int id = static_cast<int>(ext_map[tid].size());
                        ext_map[tid][ck] = id;
                    }
                }
            }
        }

        for (const auto& [sk, tid] : type_map) {
            int p = static_cast<int>(ext_map[tid].size());
            if (p <= 1) continue;
            TypeBlock tb;
            tb.s = s;
            tb.m = m;
            tb.p = p;
            tb.denom = denom;
            tb.mats_int.assign(N, std::vector<int64_t>(static_cast<size_t>(p) * p, 0));
            tb.mats_f.assign(N, std::vector<double>(static_cast<size_t>(p) * p, 0.0));

            #pragma omp parallel for schedule(dynamic)
            for (int fi = 0; fi < N; ++fi) {
                const auto& F = flags[fi];
                auto& mat = tb.mats_int[fi];
                for (const auto& th : thetas) {
                    if (pack_sig(F, th) != sk) continue;
                    std::vector<int> rem;
                    for (int v = 0; v < l; ++v) {
                        if (std::find(th.begin(), th.end(), v) == th.end()) rem.push_back(v);
                    }
                    for (const auto& S1 : gen_k_combs(rem, m - s)) {
                        std::vector<int> S2;
                        for (int v : rem) {
                            if (std::find(S1.begin(), S1.end(), v) == S1.end()) S2.push_back(v);
                        }
                        std::vector<int> v1 = th, v2 = th;
                        v1.insert(v1.end(), S1.begin(), S1.end());
                        v2.insert(v2.end(), S2.begin(), S2.end());
                        SmallAdj adj1(m, std::vector<uint8_t>(m, 0)), adj2(m, std::vector<uint8_t>(m, 0));
                        for (int a = 0; a < m; ++a) {
                            for (int b = 0; b < m; ++b) {
                                adj1[a][b] = F[v1[a]][v1[b]];
                                adj2[a][b] = F[v2[a]][v2[b]];
                            }
                        }
                        int i1 = ext_map[tid].at(canon_graph_key_u64(adj1, perms_m_root));
                        int i2 = ext_map[tid].at(canon_graph_key_u64(adj2, perms_m_root));
                        mat[static_cast<size_t>(i1) * p + i2] += 1;
                        mat[static_cast<size_t>(i2) * p + i1] += 1;
                    }
                }
                for (int idx = 0; idx < p * p; ++idx) {
                    mat[idx] /= 2;
                    tb.mats_f[fi][idx] = static_cast<double>(mat[idx]) / static_cast<double>(denom);
                }
            }
            types_data.push_back(std::move(tb));
        }
    }

    const int n_types = static_cast<int>(types_data.size());
    out.num_types = n_types;

    auto eval_alpha = [&](const std::vector<std::vector<double>>& Qs_try) -> double {
        double mv = 1e9;
        for (int fi = 0; fi < N; ++fi) {
            double val = d0_f[fi];
            for (int ti = 0; ti < n_types; ++ti) {
                int sz = types_data[ti].p * types_data[ti].p;
                double s = 0.0;
                for (int k_i = 0; k_i < sz; ++k_i) s += Qs_try[ti][k_i] * types_data[ti].mats_f[fi][k_i];
                val -= s;
            }
            if (val < mv) mv = val;
        }
        return mv;
    };

    // Solver 1: Bounded cutting-plane LP for N <= 24
    std::vector<std::vector<double>> Q_lp;
    double alpha_lp = -1e9;
    if (N <= 24 && n_types > 0) {
        struct Cut { int ti; std::vector<double> u; };
        std::vector<Cut> cuts;
        for (int ti = 0; ti < n_types; ++ti) {
            int p = types_data[ti].p;
            for (int i = 0; i < p; ++i) {
                std::vector<double> u(p, 0.0);
                u[i] = 1.0;
                cuts.push_back({ti, std::move(u)});
            }
            cuts.push_back({ti, std::vector<double>(p, 1.0 / std::sqrt(static_cast<double>(p)))});
        }
        std::vector<std::vector<double>> A_eq(1, std::vector<double>(N, 1.0));
        std::vector<double> b_eq = {1.0};
        std::vector<double> last_y;

        for (int rnd = 0; rnd < 18; ++rnd) {
            std::vector<std::vector<double>> A_ub(cuts.size(), std::vector<double>(N, 0.0));
            std::vector<double> b_ub(cuts.size(), 1e-11);
            for (size_t ci = 0; ci < cuts.size(); ++ci) {
                int ti = cuts[ci].ti;
                int p = types_data[ti].p;
                const auto& u = cuts[ci].u;
                for (int fi = 0; fi < N; ++fi) {
                    const auto& mf = types_data[ti].mats_f[fi];
                    double q = 0.0;
                    for (int a = 0; a < p; ++a)
                        for (int b = 0; b < p; ++b) q += u[a] * mf[static_cast<size_t>(a) * p + b] * u[b];
                    A_ub[ci][fi] = -q;
                }
            }
            auto lp = solve_lp_revised_simplex(d0_f, A_ub, b_ub, A_eq, b_eq, 2000, 1e-8);
            if (!lp.success) break;
            double xsum = 0.0;
            for (double& v : lp.x) { v = std::max(0.0, v); xsum += v; }
            for (double& v : lp.x) v /= xsum;
            last_y = lp.y_std;

            int added = 0;
            for (int ti = 0; ti < n_types; ++ti) {
                int p = types_data[ti].p;
                std::vector<double> Mx(static_cast<size_t>(p) * p, 0.0);
                for (int fi = 0; fi < N; ++fi) {
                    double xf = lp.x[fi];
                    if (xf == 0.0) continue;
                    const auto& mf = types_data[ti].mats_f[fi];
                    for (int idx = 0; idx < p * p; ++idx) Mx[idx] += xf * mf[idx];
                }
                std::vector<double> evals, evecs;
                DenseSymLinAlg::eigh_symmetric(Mx.data(), p, evals, evecs);
                for (int j = 0; j < p; ++j) {
                    if (evals[j] < -1e-7) {
                        std::vector<double> ev(p);
                        for (int r = 0; r < p; ++r) ev[r] = evecs[static_cast<size_t>(r) * p + j];
                        cuts.push_back({ti, std::move(ev)});
                        ++added;
                    }
                }
            }
            if (added == 0) break;
        }

        if (last_y.size() >= cuts.size()) {
            for (double sgn : {-1.0, 1.0}) {
                std::vector<std::vector<double>> Qs_try(n_types);
                for (int ti = 0; ti < n_types; ++ti) Qs_try[ti].assign(types_data[ti].p * types_data[ti].p, 0.0);
                for (size_t ci = 0; ci < cuts.size(); ++ci) {
                    double lam = std::max(0.0, sgn * last_y[ci]);
                    if (lam <= 0.0) continue;
                    int ti = cuts[ci].ti;
                    int p = types_data[ti].p;
                    const auto& u = cuts[ci].u;
                    for (int a = 0; a < p; ++a)
                        for (int b = 0; b < p; ++b)
                            Qs_try[ti][static_cast<size_t>(a) * p + b] += lam * u[a] * u[b];
                }
                double av = eval_alpha(Qs_try);
                if (av > alpha_lp) {
                    alpha_lp = av;
                    Q_lp = std::move(Qs_try);
                }
            }
        }
    }

    // Solver 2: Parallel Primal-Dual PSD Saddle-Point (matches flag_blowup_sdp.py)
    std::vector<std::vector<double>> Qs(n_types), Q_sum(n_types);
    for (int ti = 0; ti < n_types; ++ti) {
        int sz = types_data[ti].p * types_data[ti].p;
        Qs[ti].assign(sz, 0.0);
        Q_sum[ti].assign(sz, 0.0);
    }
    std::vector<double> x(N, 1.0 / static_cast<double>(N));
    const int n_iters = 3500;
    const int avg_start = 1200;
    int avg_cnt = 0;
    std::vector<double> v(N);

    for (int it = 1; it <= n_iters; ++it) {
        double inv_s = 1.0 / std::sqrt(static_cast<double>(it));
        double vmin = 1e30, vmax = -1e30;
        for (int fi = 0; fi < N; ++fi) {
            double val = d0_f[fi];
            for (int ti = 0; ti < n_types; ++ti) {
                int sz = types_data[ti].p * types_data[ti].p;
                double s = 0.0;
                const double* qptr = Qs[ti].data();
                const double* mptr = types_data[ti].mats_f[fi].data();
                for (int idx = 0; idx < sz; ++idx) s += qptr[idx] * mptr[idx];
                val -= s;
            }
            v[fi] = val;
            if (val < vmin) vmin = val;
            if (val > vmax) vmax = val;
        }
        double v_span = std::max(1e-9, vmax - vmin);
        double eta_x = 4.0 * inv_s / v_span;
        double xsum = 0.0;
        for (int fi = 0; fi < N; ++fi) {
            x[fi] *= std::exp(-std::min(50.0, eta_x * (v[fi] - vmin)));
            xsum += x[fi];
        }
        for (int fi = 0; fi < N; ++fi) x[fi] /= xsum;

        double eta_Q = 0.8 * inv_s;
        #pragma omp parallel for schedule(dynamic) if(n_types >= 2)
        for (int ti = 0; ti < n_types; ++ti) {
            int p = types_data[ti].p;
            int sz = p * p;
            std::vector<double> St(sz);
            for (int idx = 0; idx < sz; ++idx) St[idx] = Qs[ti][idx];
            for (int fi = 0; fi < N; ++fi) {
                double xf = x[fi];
                if (xf == 0.0) continue;
                const double* mf = types_data[ti].mats_f[fi].data();
                for (int idx = 0; idx < sz; ++idx) St[idx] -= eta_Q * xf * mf[idx];
            }
            std::vector<double> evals, evecs;
            DenseSymLinAlg::eigh_symmetric(St.data(), p, evals, evecs);
            double tr_lam = 0.0;
            for (double& ev : evals) {
                ev = std::max(0.0, ev);
                tr_lam += ev;
            }
            if (tr_lam > 12.0) {
                double sc = 12.0 / tr_lam;
                for (double& ev : evals) ev *= sc;
            }
            std::fill(Qs[ti].begin(), Qs[ti].end(), 0.0);
            for (int e = 0; e < p; ++e) {
                if (evals[e] <= 0.0) continue;
                double lam_e = evals[e];
                for (int r = 0; r < p; ++r) {
                    double vr = evecs[static_cast<size_t>(r) * p + e] * lam_e;
                    for (int c = 0; c < p; ++c) {
                        Qs[ti][static_cast<size_t>(r) * p + c] += vr * evecs[static_cast<size_t>(c) * p + e];
                    }
                }
            }
        }

        if (it > avg_start) {
            for (int ti = 0; ti < n_types; ++ti) {
                for (size_t idx = 0; idx < Qs[ti].size(); ++idx) Q_sum[ti][idx] += Qs[ti][idx];
            }
            ++avg_cnt;
        }
    }

    std::vector<std::vector<double>> Q_sad(n_types);
    for (int ti = 0; ti < n_types; ++ti) {
        Q_sad[ti].resize(Q_sum[ti].size());
        for (size_t idx = 0; idx < Q_sum[ti].size(); ++idx) Q_sad[ti][idx] = Q_sum[ti][idx] / static_cast<double>(avg_cnt);
    }
    double alpha_sad = eval_alpha(Q_sad);
    const auto& Q_best = (!Q_lp.empty() && alpha_lp >= alpha_sad) ? Q_lp : Q_sad;

    // Factor each Q_t = L_int * L_int^T / 2^(2*L_bits) -> unconditionally PSD in exact BigInt arithmetic!
    double scale_fl = std::ldexp(1.0, L_bits);
    BigInt scale_sq = BigInt(1).shift_left(static_cast<size_t>(2 * L_bits));

    std::vector<std::vector<BigInt>> Q_exact_int(n_types);
    for (int ti = 0; ti < n_types; ++ti) {
        int p = types_data[ti].p;
        std::vector<double> evals, evecs;
        DenseSymLinAlg::eigh_symmetric(Q_best[ti].data(), p, evals, evecs);
        std::vector<int> keep;
        for (int e = 0; e < p; ++e) if (evals[e] > 1e-12) keep.push_back(e);
        if (keep.empty()) {
            Q_exact_int[ti].assign(static_cast<size_t>(p) * p, BigInt(0));
            continue;
        }
        int ncols = static_cast<int>(keep.size());
        std::vector<BigInt> L_int(static_cast<size_t>(p) * ncols);
        std::vector<BigInt> LT_int(static_cast<size_t>(ncols) * p);
        for (int r = 0; r < p; ++r) {
            for (int c_idx = 0; c_idx < ncols; ++c_idx) {
                int e = keep[c_idx];
                double v_f = evecs[static_cast<size_t>(r) * p + e] * std::sqrt(evals[e]);
                BigInt vi(static_cast<int64_t>(std::llround(v_f * scale_fl)));
                L_int[static_cast<size_t>(r) * ncols + c_idx] = vi;
                LT_int[static_cast<size_t>(c_idx) * p + r] = vi;
            }
        }
        Q_exact_int[ti] = CrtEngine::matmul_exact_crt(L_int, LT_int, p, ncols, p);
    }

    // 100% Zero-Float Exact BigRat evaluation across ALL valid blow-up flags F_i!
    std::optional<BigRat> alpha_exact;
    for (int fi = 0; fi < N; ++fi) {
        BigRat lhs(d0_num[fi], comb_l2);
        for (int ti = 0; ti < n_types; ++ti) {
            int p = types_data[ti].p;
            BigInt tr_int(0);
            for (int idx = 0; idx < p * p; ++idx) {
                if (types_data[ti].mats_int[fi][idx] != 0) {
                    tr_int += Q_exact_int[ti][idx] * BigInt(types_data[ti].mats_int[fi][idx]);
                }
            }
            lhs -= BigRat(tr_int, scale_sq * BigInt(types_data[ti].denom));
        }
        if (!alpha_exact.has_value() || lhs < *alpha_exact) alpha_exact = lhs;
    }

    if (alpha_exact.has_value()) {
        out.alpha_exact = *alpha_exact;
        out.valid = true;
        if (out.alpha_exact.sign() > 0) {
            BigInt inv_floor = out.alpha_exact.den() / out.alpha_exact.num();
            out.ramsey_ub = static_cast<int>(inv_floor.limbs().empty() ? 0 : inv_floor.limbs()[0]) + 1;
        }
    }
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

// ============================================================================
// 6. Cepstral FFT Spectral Factorization + Exact NTT Fejer-Riesz SOS Certifier
// ============================================================================

ExactTrigSosSolution solve_and_certify_trig_sos(
    const std::vector<BigRat>& t_target,
    int64_t den_q) {
    auto t0 = std::chrono::steady_clock::now();
    ExactTrigSosSolution out;
    out.den_q = den_q;
    const size_t K = t_target.size();
    if (K == 0 || den_q <= 0) return out;

    std::vector<double> t_fl(K);
    double curv_sum = 0.0;
    for (size_t k = 0; k < K; ++k) {
        t_fl[k] = t_target[k].to_double_approx();
        curv_sum += static_cast<double>((k + 1) * (k + 1)) * std::abs(t_fl[k]);
    }

    size_t Nfft = 4096;
    while (Nfft < 16 * (K + 1)) Nfft <<= 1;
    Nfft = std::min<size_t>(Nfft, 1ULL << 16);

    // Evaluate g(theta) = sum_{k=1}^K t_k cos(k theta) on FFT grid
    // Note: Re(DFT(tau)[m]) = tau[0] + sum_{k=1}^K tau[k] cos(2*pi*m*k/Nfft)
    std::vector<std::complex<double>> buf(Nfft, {0.0, 0.0});
    for (size_t k = 1; k <= K; ++k) buf[k] = {t_fl[k - 1], 0.0};
    DenseSymLinAlg::fft_complex(buf, false);
    double min_g = 1e30;
    for (size_t m = 0; m < Nfft; ++m) {
        if (buf[m].real() < min_g) min_g = buf[m].real();
    }

    constexpr double PI = 3.1415926535897932384626433832795;
    double grid_pad = 0.5 * curv_sum * (PI / static_cast<double>(Nfft)) * (PI / static_cast<double>(Nfft));

    // Cepstral Fejer-Riesz factorization of S(theta) = a0_spec + 2 * sum_{k=1}^K t_k cos(k theta) > 0
    // Then S(theta) = |sum_{j=0}^K q_j e^{i j theta}|^2 = sum q_j^2 + 2 sum_{k=1}^K (sum q_j q_{j+k}) cos(k theta)
    for (double pad : {1e-7, 1e-6, 1e-5, 1e-4, 1e-3}) {
        double a0_spec = 2.0 * (std::max(0.0, -min_g) + grid_pad + pad);
        std::vector<std::complex<double>> S_f(Nfft, {0.0, 0.0});
        S_f[0] = {a0_spec, 0.0};
        for (size_t k = 1; k <= K; ++k) {
            S_f[k] = {t_fl[k - 1], 0.0};
            S_f[Nfft - k] = {t_fl[k - 1], 0.0};
        }
        DenseSymLinAlg::fft_complex(S_f, false);
        bool all_pos = true;
        for (size_t m = 0; m < Nfft; ++m) {
            if (S_f[m].real() <= 1e-15) { all_pos = false; break; }
            S_f[m] = {0.5 * std::log(S_f[m].real()), 0.0};
        }
        if (!all_pos) continue;

        // Cepstrum c = IFFT(0.5 * log S)
        DenseSymLinAlg::fft_complex(S_f, true);
        std::vector<std::complex<double>> C_caus(Nfft, {0.0, 0.0});
        C_caus[0] = S_f[0];
        for (size_t m = 1; m < Nfft / 2; ++m) C_caus[m] = 2.0 * S_f[m];
        C_caus[Nfft / 2] = S_f[Nfft / 2];
        DenseSymLinAlg::fft_complex(C_caus, false);
        for (size_t m = 0; m < Nfft; ++m) C_caus[m] = std::exp(C_caus[m]);
        DenseSymLinAlg::fft_complex(C_caus, true);

        std::vector<int64_t> q_num(K + 1);
        for (size_t j = 0; j <= K; ++j) {
            q_num[j] = static_cast<int64_t>(std::llround(C_caus[j].real() * static_cast<double>(den_q)));
        }

        auto cert = verify_trig_sos_exact(t_target, q_num, BigInt(den_q));
        if (cert.valid) {
            out.valid = true;
            out.q_num = std::move(q_num);
            out.cert = std::move(cert);
            out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return out;
        }
    }

    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

} // namespace accel
