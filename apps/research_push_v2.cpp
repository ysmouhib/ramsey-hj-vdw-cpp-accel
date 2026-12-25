#include "accel/exact_arith.hpp"
#include "accel/sat_sym_bdrup.hpp"
#include "accel/sdp_admm_rounder.hpp"
#include "accel/simd_bitsearch.hpp"
#include "accel/sos_farkas_cert.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace accel;
namespace fs = std::filesystem;

namespace {

using Clock = std::chrono::steady_clock;
double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

static const fs::path OUT_DIR = "campaigns/push_v2_results";
static constexpr double PI_VAL = 3.1415926535897932384626433832795;

static bool has_quad_rep(int n, int c) {
    if (n <= 0) return false;
    for (int b = 0; c * b * b <= n; ++b) {
        int rem = n - c * b * b;
        int a = static_cast<int>(std::sqrt(static_cast<double>(rem)));
        while (a * a < rem) ++a;
        while (a * a > rem) --a;
        if (a * a == rem) return true;
    }
    return false;
}

static int64_t zero_jump_squares(int m) {
    // Smallest positive square a^2 divisible by m:
    // If m = prod p^e, a = prod p^ceil(e/2), jump = a^2.
    int tmp = m;
    int64_t a = 1;
    for (int p = 2; p * p <= tmp; ++p) {
        if (tmp % p == 0) {
            int e = 0;
            while (tmp % p == 0) { tmp /= p; ++e; }
            for (int k = 0; k < (e + 1) / 2; ++k) a *= p;
        }
    }
    if (tmp > 1) a *= tmp;
    return a * a;
}

static int64_t zero_jump_quad(int m, int c) {
    // Exact smallest positive d = a^2 + c*b^2 divisible by m (direct check up to m^2!)
    int64_t lim = static_cast<int64_t>(m) * m;
    for (int64_t mult = m; mult <= lim; mult += m) {
        if (has_quad_rep(static_cast<int>(mult), c)) return mult;
    }
    return lim;
}

static std::string col_to_json(const std::vector<uint8_t>& col) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < col.size(); ++i) {
        if (i) ss << ",";
        ss << static_cast<int>(col[i]);
    }
    ss << "]";
    return ss.str();
}

static void save_dimacs_cnf(const fs::path& path, const CnfFormula& cnf) {
    std::ofstream f(path);
    f << "p cnf " << cnf.num_vars << " " << cnf.clauses.size() << "\n";
    for (const auto& cl : cnf.clauses) {
        for (int32_t lit : cl) f << lit << " ";
        f << "0\n";
    }
}

static void save_text_drup(const fs::path& path, const DrupProof& proof) {
    std::ofstream f(path);
    for (const auto& st : proof.steps) {
        if (st.is_delete) f << "d ";
        for (int32_t lit : st.lits) f << lit << " ";
        f << "0\n";
    }
}

// ============================================================================
// Fast Flat-CSR OpenMP Hyperedge Tabu Solver (arbitrary N, r)
// ============================================================================

static VdwTabuResult run_hyperedge_tabu_omp(
    int N, int r,
    const std::vector<std::vector<int>>& edges,
    double max_seconds,
    int64_t max_steps_per_thread = 700000,
    uint64_t base_seed = 2026) {
    auto t0 = Clock::now();
    VdwTabuResult res;
    res.N = N;
    res.r = r;
    const int E = static_cast<int>(edges.size());
    if (E == 0) {
        res.found = true;
        res.coloring.assign(N, 0);
        res.direct_verified = true;
        return res;
    }

    std::vector<int> edge_off(E + 1, 0);
    std::vector<uint8_t> edge_len(E, 0);
    std::vector<int> deg(N, 0);
    for (int e = 0; e < E; ++e) {
        edge_len[e] = static_cast<uint8_t>(edges[e].size());
        edge_off[e + 1] = edge_off[e] + edge_len[e];
        for (int v : edges[e]) ++deg[v];
    }
    std::vector<int> edge_verts(edge_off[E]);
    for (int e = 0; e < E; ++e) std::copy(edges[e].begin(), edges[e].end(), edge_verts.begin() + edge_off[e]);

    std::vector<int> inc_off(N + 1, 0);
    for (int v = 0; v < N; ++v) inc_off[v + 1] = inc_off[v] + deg[v];
    std::vector<int> inc_edge(inc_off[N]);
    std::vector<int> cur_pos = inc_off;
    for (int e = 0; e < E; ++e) for (int v : edges[e]) inc_edge[cur_pos[v]++] = e;

    std::atomic<bool> found{false};
    std::atomic<int64_t> tot_steps{0};
    int global_best_bad = E + 1;
    std::vector<uint8_t> global_best_col(N, 0);

    #pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        uint64_t rng = base_seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1));
        if (rng == 0) rng = 123456789ULL + tid;
        auto xors = [&]() noexcept -> uint64_t {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
        };

        std::vector<uint8_t> col(N);
        for (int i = 0; i < N; ++i) col[i] = static_cast<uint8_t>(xors() % r);
        std::vector<uint8_t> best = col;
        int best_bad = direct_count_mono_hyperedges(edges, best);
        if (best_bad == 0) found.store(true, std::memory_order_release);

        std::vector<uint8_t> cnt(static_cast<size_t>(E) * r, 0);
        std::vector<int> bad_list;
        bad_list.reserve(E);
        std::vector<int> where(E, -1);
        std::vector<int64_t> tabu_until(N, 0);

        auto set_bad = [&](int e, bool yes) {
            if (yes && where[e] < 0) { where[e] = static_cast<int>(bad_list.size()); bad_list.push_back(e); }
            else if (!yes && where[e] >= 0) {
                int j = where[e], z = bad_list.back();
                bad_list[j] = z; where[z] = j; bad_list.pop_back(); where[e] = -1;
            }
        };

        int64_t steps = 0;
        int restarts = 0;
        while (!found.load(std::memory_order_relaxed) && steps < max_steps_per_thread) {
            if (elapsed_s(t0) >= max_seconds) break;
            if (restarts > 0) {
                col = best;
                int pert = std::max(2, N / 22);
                for (int q = 0; q < pert; ++q) col[xors() % N] = static_cast<uint8_t>(xors() % r);
            }
            std::fill(cnt.begin(), cnt.end(), 0);
            bad_list.clear();
            std::fill(where.begin(), where.end(), -1);
            std::fill(tabu_until.begin(), tabu_until.end(), 0);

            for (int e = 0; e < E; ++e) {
                for (int p = edge_off[e]; p < edge_off[e + 1]; ++p) ++cnt[static_cast<size_t>(e) * r + col[edge_verts[p]]];
                for (int c = 0; c < r; ++c) {
                    if (cnt[static_cast<size_t>(e) * r + c] == edge_len[e]) { set_bad(e, true); break; }
                }
            }
            int64_t stale = 0;
            while (!bad_list.empty() && stale < 35000 && steps < max_steps_per_thread) {
                if ((steps & 255) == 0) {
                    if (found.load(std::memory_order_relaxed) || elapsed_s(t0) >= max_seconds) break;
                }
                ++steps; ++stale;
                int e = bad_list[xors() % bad_list.size()];
                int chosen_v = -1, chosen_c = -1, best_gain = std::numeric_limits<int>::max();
                if ((xors() % 100) < 3) {
                    int v = edge_verts[edge_off[e] + (xors() % edge_len[e])];
                    int nc = static_cast<int>(xors() % (r - 1));
                    if (nc >= col[v]) ++nc;
                    chosen_v = v; chosen_c = nc;
                } else {
                    for (int p = edge_off[e]; p < edge_off[e + 1]; ++p) {
                        int v = edge_verts[p];
                        uint8_t old = col[v];
                        bool is_tabu = tabu_until[v] > steps;
                        int lose_mono = 0;
                        for (int idx = inc_off[v]; idx < inc_off[v + 1]; ++idx) {
                            int z = inc_edge[idx];
                            if (cnt[static_cast<size_t>(z) * r + old] == edge_len[z]) ++lose_mono;
                        }
                        for (int nw = 0; nw < r; ++nw) {
                            if (nw == old) continue;
                            int add_mono = 0;
                            for (int idx = inc_off[v]; idx < inc_off[v + 1]; ++idx) {
                                int z = inc_edge[idx];
                                if (cnt[static_cast<size_t>(z) * r + nw] == edge_len[z] - 1) ++add_mono;
                            }
                            int gain = add_mono - lose_mono;
                            if (is_tabu && static_cast<int>(bad_list.size()) + gain >= best_bad) continue;
                            if (gain < best_gain || (gain == best_gain && (xors() & 1ULL))) {
                                best_gain = gain; chosen_v = v; chosen_c = nw;
                            }
                        }
                    }
                }
                if (chosen_v < 0) continue;
                uint8_t old = col[chosen_v];
                for (int idx = inc_off[chosen_v]; idx < inc_off[chosen_v + 1]; ++idx) {
                    int z = inc_edge[idx];
                    uint8_t& c_old = cnt[static_cast<size_t>(z) * r + old];
                    uint8_t& c_new = cnt[static_cast<size_t>(z) * r + chosen_c];
                    if (c_old == edge_len[z]) set_bad(z, false);
                    --c_old; ++c_new;
                    if (c_new == edge_len[z]) set_bad(z, true);
                }
                col[chosen_v] = static_cast<uint8_t>(chosen_c);
                tabu_until[chosen_v] = steps + 2 + static_cast<int64_t>(xors() % 7);
                if (static_cast<int>(bad_list.size()) < best_bad) {
                    best_bad = static_cast<int>(bad_list.size());
                    best = col;
                    stale = 0;
                    if (best_bad == 0) { found.store(true, std::memory_order_release); break; }
                }
            }
            ++restarts;
        }
        tot_steps.fetch_add(steps, std::memory_order_relaxed);
        #pragma omp critical
        {
            if (best_bad < global_best_bad) { global_best_bad = best_bad; global_best_col = std::move(best); }
        }
    }
    res.best_bad = global_best_bad;
    res.total_steps = tot_steps.load();
    res.coloring = std::move(global_best_col);
    res.seconds = elapsed_s(t0);
    if (res.best_bad == 0) {
        res.found = true;
        res.direct_verified = (direct_count_mono_hyperedges(edges, res.coloring) == 0);
    }
    return res;
}

static CnfFormula build_2col_cnf(int N, const std::vector<std::vector<int>>& edges, bool fix_v0 = true) {
    CnfFormula f;
    f.num_vars = N;
    if (fix_v0 && N > 0) f.clauses.push_back({1});
    for (const auto& e : edges) {
        std::vector<int32_t> pos, neg;
        pos.reserve(e.size()); neg.reserve(e.size());
        for (int v : e) { pos.push_back(v + 1); neg.push_back(-(v + 1)); }
        f.clauses.push_back(std::move(pos));
        f.clauses.push_back(std::move(neg));
    }
    return f;
}

static CnfFormula build_rcol_cnf(int N, int r, const std::vector<std::vector<int>>& edges, bool sym_rgs = true) {
    CnfFormula f;
    auto vid = [&](int v, int c) -> int32_t { return static_cast<int32_t>(v * r + c + 1); };
    f.num_vars = N * r;
    for (int v = 0; v < N; ++v) {
        std::vector<int32_t> alo;
        for (int c = 0; c < r; ++c) alo.push_back(vid(v, c));
        f.clauses.push_back(std::move(alo));
        for (int c1 = 0; c1 < r; ++c1)
            for (int c2 = c1 + 1; c2 < r; ++c2)
                f.clauses.push_back({-vid(v, c1), -vid(v, c2)});
    }
    for (const auto& e : edges) {
        for (int c = 0; c < r; ++c) {
            std::vector<int32_t> cl;
            cl.reserve(e.size());
            for (int v : e) cl.push_back(-vid(v, c));
            f.clauses.push_back(std::move(cl));
        }
    }
    if (sym_rgs && N > 0) {
        f.clauses.push_back({vid(0, 0)});
        if (N >= 2 && r >= 3) {
            for (int c = 2; c < r; ++c) f.clauses.push_back({-vid(1, c)});
        }
    }
    return f;
}

static std::vector<uint8_t> decode_2col(int N, const std::vector<int32_t>& m) {
    std::vector<uint8_t> c(N, 0);
    for (int i = 0; i < N && i < static_cast<int>(m.size()); ++i) c[i] = (m[i] > 0) ? 1 : 0;
    return c;
}

static std::vector<uint8_t> decode_rcol(int N, int r, const std::vector<int32_t>& m) {
    std::vector<uint8_t> col(N, 0);
    for (int v = 0; v < N; ++v) {
        for (int c = 0; c < r; ++c) {
            int idx = v * r + c;
            if (idx < static_cast<int>(m.size()) && m[idx] > 0) { col[v] = static_cast<uint8_t>(c); break; }
        }
    }
    return col;
}

// ============================================================================
// Pure C++20 Mirror-Prox Minimax Solver on the Probability Simplex
// Solves:  min_{w in Delta_d} [ max_{i=0..M-1} (A_i . w) + c . w ]
// ============================================================================

struct MinimaxOut {
    std::vector<double> w;
    double max_val = 1e30; // max_i (A_i . w)
    double obj_val = 1e30; // max_val + c . w
};

static MinimaxOut solve_simplex_minimax_mirror_prox(
    const double* A, int M, int d,
    const std::vector<double>& lin_c,
    int iters = 3500) {
    // Normalize A scale for stable step size
    double amax = 1e-12;
    for (size_t k = 0; k < static_cast<size_t>(M) * d; ++k) {
        double v = std::abs(A[k]);
        if (v > amax) amax = v;
    }
    for (double cv : lin_c) amax = std::max(amax, std::abs(cv));

    std::vector<double> w(d, 1.0 / d), p(M, 1.0 / M);
    std::vector<double> w_mid(d), p_mid(M), gw(d), gp(M), w_avg(d, 0.0);
    double avg_cnt = 0.0;

    std::vector<double> best_w = w;
    double best_obj = 1e30, best_mx = 1e30;

    auto eval_w = [&](const std::vector<double>& wv, double& out_mx) -> double {
        double mx = -1e30;
        #pragma omp parallel for reduction(max:mx) if(M > 2000)
        for (int i = 0; i < M; ++i) {
            const double* row = A + static_cast<size_t>(i) * d;
            double s = 0.0;
            for (int j = 0; j < d; ++j) s += row[j] * wv[j];
            if (s > mx) mx = s;
        }
        double lc = 0.0;
        for (int j = 0; j < d; ++j) lc += lin_c[j] * wv[j];
        out_mx = mx;
        return mx + lc;
    };

    const double eta_w = 0.65 / amax;
    const double eta_p = 0.65 / amax;

    auto exp_step = [](const std::vector<double>& cur, const std::vector<double>& grad,
                       double step, std::vector<double>& dst) {
        const size_t n = cur.size();
        double mx = -1e30;
        for (size_t i = 0; i < n; ++i) {
            double v = step * grad[i];
            if (v > mx) mx = v;
        }
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double val = cur[i] * std::exp(step * grad[i] - mx);
            dst[i] = val;
            sum += val;
        }
        double inv = 1.0 / std::max(sum, 1e-300);
        for (size_t i = 0; i < n; ++i) dst[i] *= inv;
    };

    auto matvec = [&](const std::vector<double>& wv, std::vector<double>& out_gp) {
        #pragma omp parallel for schedule(static) if(M > 1500)
        for (int i = 0; i < M; ++i) {
            const double* row = A + static_cast<size_t>(i) * d;
            double s = 0.0;
            for (int j = 0; j < d; ++j) s += row[j] * wv[j];
            out_gp[i] = s;
        }
    };
    auto matvec_t = [&](const std::vector<double>& pv, std::vector<double>& out_gw) {
        std::fill(out_gw.begin(), out_gw.end(), 0.0);
        if (M > 2000) {
            #pragma omp parallel
            {
                std::vector<double> loc(d, 0.0);
                #pragma omp for schedule(static)
                for (int i = 0; i < M; ++i) {
                    double pi = pv[i];
                    if (pi < 1e-18) continue;
                    const double* row = A + static_cast<size_t>(i) * d;
                    for (int j = 0; j < d; ++j) loc[j] += pi * row[j];
                }
                #pragma omp critical
                {
                    for (int j = 0; j < d; ++j) out_gw[j] += loc[j];
                }
            }
        } else {
            for (int i = 0; i < M; ++i) {
                double pi = pv[i];
                if (pi < 1e-18) continue;
                const double* row = A + static_cast<size_t>(i) * d;
                for (int j = 0; j < d; ++j) out_gw[j] += pi * row[j];
            }
        }
        for (int j = 0; j < d; ++j) out_gw[j] += lin_c[j];
    };

    for (int it = 0; it < iters; ++it) {
        matvec(w, gp);
        matvec_t(p, gw);
        exp_step(w, gw, -eta_w, w_mid);
        exp_step(p, gp, +eta_p, p_mid);

        matvec(w_mid, gp);
        matvec_t(p_mid, gw);
        exp_step(w, gw, -eta_w, w);
        exp_step(p, gp, +eta_p, p);

        if (it >= iters / 3) {
            for (int j = 0; j < d; ++j) w_avg[j] += w_mid[j];
            avg_cnt += 1.0;
        }
        if ((it & 255) == 255) {
            double mx = 0.0;
            double ov = eval_w(w, mx);
            if (ov < best_obj) { best_obj = ov; best_mx = mx; best_w = w; }
            if (avg_cnt > 0.0) {
                std::vector<double> wa(d);
                for (int j = 0; j < d; ++j) wa[j] = w_avg[j] / avg_cnt;
                double amx = 0.0;
                double aov = eval_w(wa, amx);
                if (aov < best_obj) { best_obj = aov; best_mx = amx; best_w = std::move(wa); }
            }
        }
    }
    return MinimaxOut{std::move(best_w), best_mx, best_obj};
}

// ============================================================================
// Exact 3-Prime 61-Bit NTT Fejer-Riesz Integer SOS Certifier (C++20)
// Certifies: A_0 + sum_{h=1}^K A_h cos(h theta) >= 0 via M^2 A_0 - R[0] >= l1_err
// ============================================================================

struct FejerIntCert {
    bool valid = false;
    int K = 0;
    int64_t A0 = 0;
    int64_t M = 0;
    std::vector<int64_t> Q;
    BigInt margin{0};
    double p_min_fft = 0.0;
};

static double eval_trig_min_fft(const std::vector<int64_t>& A_int, int K) {
    // Evaluates min_theta (sum_{h=1}^K A_h cos(h theta)) over fine FFT grid
    size_t nfft = 4096;
    while (nfft < static_cast<size_t>(16 * (K + 1))) nfft <<= 1;
    if (nfft > (1u << 21)) nfft = (1u << 21);
    std::vector<std::complex<double>> buf(nfft, {0.0, 0.0});
    for (int h = 1; h <= K; ++h) {
        if (A_int[h] != 0) {
            buf[h] = {0.5 * static_cast<double>(A_int[h]), 0.0};
            buf[nfft - h] = {0.5 * static_cast<double>(A_int[h]), 0.0};
        }
    }
    DenseSymLinAlg::fft_complex(buf, false);
    double mn = 1e30;
    for (size_t i = 0; i < nfft; ++i) if (buf[i].real() < mn) mn = buf[i].real();
    return mn;
}

static FejerIntCert certify_fejer_riesz_ntt(const std::vector<int64_t>& A_int, int K) {
    FejerIntCert out;
    out.K = K;
    out.A0 = A_int[0];

    size_t nfft = 4096;
    while (nfft < static_cast<size_t>(16 * (K + 1))) nfft <<= 1;
    if (nfft > (1u << 21)) nfft = (1u << 21);

    std::vector<std::complex<double>> Sf(nfft, {0.0, 0.0});
    Sf[0] = {static_cast<double>(A_int[0]), 0.0};
    for (int h = 1; h <= K; ++h) {
        if (A_int[h] != 0) {
            Sf[h] = {0.5 * static_cast<double>(A_int[h]), 0.0};
            Sf[nfft - h] = {0.5 * static_cast<double>(A_int[h]), 0.0};
        }
    }
    DenseSymLinAlg::fft_complex(Sf, false);
    double p_min = 1e30;
    for (size_t i = 0; i < nfft; ++i) if (Sf[i].real() < p_min) p_min = Sf[i].real();
    out.p_min_fft = p_min;
    if (p_min <= 0.0) return out;

    double shift = 0.45 * p_min;
    for (size_t i = 0; i < nfft; ++i) {
        Sf[i] = {0.5 * std::log(Sf[i].real() - shift), 0.0};
    }
    DenseSymLinAlg::fft_complex(Sf, true);
    std::vector<std::complex<double>> Cc(nfft, {0.0, 0.0});
    Cc[0] = Sf[0];
    for (size_t i = 1; i < nfft / 2; ++i) Cc[i] = 2.0 * Sf[i];
    Cc[nfft / 2] = Sf[nfft / 2];
    DenseSymLinAlg::fft_complex(Cc, false);
    for (size_t i = 0; i < nfft; ++i) Cc[i] = std::exp(Cc[i]);
    DenseSymLinAlg::fft_complex(Cc, true);

    std::vector<double> q_fl(K + 1);
    for (int j = 0; j <= K; ++j) q_fl[j] = Cc[j].real();

    for (int64_t M : {100000LL, 1000000LL, 10000000LL}) {
        std::vector<int64_t> Q(K + 1);
        for (int j = 0; j <= K; ++j) Q[j] = static_cast<int64_t>(std::llround(q_fl[j] * static_cast<double>(M)));
        auto R = CrtEngine::autocorrelation_exact_ntt(Q);
        BigInt M2 = BigInt(M) * BigInt(M);
        BigInt E0 = M2 * BigInt(A_int[0]) - R[0];
        BigInt l1(0);
        for (int h = 1; h <= K; ++h) {
            BigInt diff = M2 * BigInt(A_int[h]) - R[h].shift_left(1);
            l1 += diff.abs();
        }
        BigInt margin = E0 - l1;
        if (!margin.is_negative()) {
            out.valid = true;
            out.M = M;
            out.Q = std::move(Q);
            out.margin = margin;
            return out;
        }
    }
    return out;
}

// Generic FFT-Peak Cutting-Plane + Mirror-Prox Trigonometric Minimax Optimizer:
// Given m basis cosine polynomials f_i(theta) = sum_{(h, coeff)} coeff * cos(h * theta),
// finds nonnegative w in Delta_m minimizing:
//    a0 + span_lambda * sum_i norm_span[i] * w_i
// subject to a0 + sum_i w_i f_i(theta) >= 0 for all theta in [0, pi].
struct TrigOptOut {
    std::vector<double> w;
    double true_a0 = 1e30;
};

static TrigOptOut optimize_trig_weights_cutting_plane(
    const std::vector<std::vector<std::pair<int, double>>>& basis_terms,
    const std::vector<double>& lin_pen,
    int K_max,
    int rounds = 10) {

    const int m = static_cast<int>(basis_terms.size());
    size_t nfft = 4096;
    while (nfft < static_cast<size_t>(8 * (K_max + 1))) nfft <<= 1;
    if (nfft > (1u << 19)) nfft = (1u << 19);

    // Seed active frequencies with 240 Chebyshev/uniform angles + key rational angles
    std::vector<double> thetas;
    thetas.reserve(900);
    for (int i = 0; i <= 240; ++i) thetas.push_back(PI_VAL * i / 240.0);
    for (int q = 2; q <= 24; ++q) {
        for (int p = 1; p < q; ++p) {
            if (std::gcd(p, q) == 1 && 2 * p <= q) thetas.push_back(2.0 * PI_VAL * p / q);
        }
    }
    std::sort(thetas.begin(), thetas.end());
    thetas.erase(std::unique(thetas.begin(), thetas.end(), [](double a, double b){ return std::abs(a - b) < 1e-9; }), thetas.end());

    std::vector<double> best_w(m, 1.0 / m);
    double best_score = 1e30, best_a0 = 1e30;

    for (int rd = 0; rd < rounds; ++rd) {
        const int M = static_cast<int>(thetas.size());
        // Row i of A is -f_j(theta_i) so max_i (A w)_i = max_theta (-sum w_j f_j(theta)) = a0!
        std::vector<double> A(static_cast<size_t>(M) * m, 0.0);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) {
            double th = thetas[i];
            double* row = A.data() + static_cast<size_t>(i) * m;
            for (int j = 0; j < m; ++j) {
                double s = 0.0;
                for (const auto& [h, coef] : basis_terms[j]) s += coef * std::cos(h * th);
                row[j] = -s;
            }
        }
        auto mm = solve_simplex_minimax_mirror_prox(A.data(), M, m, lin_pen, (rd + 1 == rounds) ? 5000 : 2200);

        // Evaluate true worst-case over fine FFT grid!
        std::vector<std::complex<double>> buf(nfft, {0.0, 0.0});
        for (int j = 0; j < m; ++j) {
            double wj = mm.w[j];
            if (wj <= 1e-12) continue;
            for (const auto& [h, coef] : basis_terms[j]) {
                double c = 0.5 * wj * coef;
                buf[h] += std::complex<double>(c, 0.0);
                buf[nfft - h] += std::complex<double>(c, 0.0);
            }
        }
        DenseSymLinAlg::fft_complex(buf, false);

        std::vector<std::pair<double, size_t>> neg_peaks;
        neg_peaks.reserve(nfft / 2 + 1);
        double mn_val = 1e30;
        for (size_t k = 0; k <= nfft / 2; ++k) {
            double rv = buf[k].real();
            if (rv < mn_val) mn_val = rv;
            neg_peaks.push_back({rv, k});
        }
        double true_a0 = -mn_val;
        double pen = 0.0;
        for (int j = 0; j < m; ++j) pen += lin_pen[j] * mm.w[j];
        if (true_a0 + pen < best_score) {
            best_score = true_a0 + pen;
            best_a0 = true_a0;
            best_w = mm.w;
        }
        if (true_a0 <= mm.max_val + 1e-4) break;

        // Add top 45 worst frequencies to active set
        std::nth_element(neg_peaks.begin(), neg_peaks.begin() + std::min<size_t>(45, neg_peaks.size()), neg_peaks.end());
        size_t take = std::min<size_t>(45, neg_peaks.size());
        for (size_t k = 0; k < take; ++k) {
            double th = 2.0 * PI_VAL * static_cast<double>(neg_peaks[k].second) / static_cast<double>(nfft);
            thetas.push_back(th);
        }
        std::sort(thetas.begin(), thetas.end());
        thetas.erase(std::unique(thetas.begin(), thetas.end(), [](double a, double b){ return std::abs(a - b) < 1e-7; }), thetas.end());
    }
    return TrigOptOut{std::move(best_w), best_a0};
}

// ============================================================================
// MODULE 1: Multiplicative-Semigroup Twin Critical (3, 3) Potts Kernels & SOS
// ============================================================================

struct PottsKernel {
    std::string id;
    std::string family;
    int coeff_b = 0;
    int N = 0;
    int L = 0;
    std::vector<int> steps;
    int64_t num_cols = 0;
    int64_t W_ker = 0;
    int64_t B = 0;
    int64_t E_ker = 0;
    double beta = 0.0;
    std::vector<std::tuple<int, int, int64_t>> pairs; // (i, j, w)
    std::map<int, int64_t> lag_w;
};

static std::vector<std::array<uint8_t, 32>> enum_3col_no_mono_omp(int N, const std::vector<int>& steps, size_t cap = 350000) {
    std::vector<std::vector<std::pair<int, int>>> triples_at(N);
    for (int d : steps) {
        for (int i = 2 * d; i < N; ++i) triples_at[i].push_back({i - 2 * d, i - d});
    }
    int split_k = std::min(7, N);
    struct Pref { std::array<uint8_t, 32> c{}; bool seen1 = false; };
    std::vector<Pref> prefs;
    {
        std::array<uint8_t, 32> c{};
        c[0] = 0;
        auto bt = [&](auto&& self, int i, bool seen1) -> void {
            if (i == split_k) { prefs.push_back(Pref{c, seen1}); return; }
            int lim = seen1 ? 3 : 2;
            for (int col = 0; col < lim; ++col) {
                bool bad = false;
                for (auto [a, b] : triples_at[i]) if (c[a] == col && c[b] == col) { bad = true; break; }
                if (bad) continue;
                c[i] = static_cast<uint8_t>(col);
                self(self, i + 1, seen1 || (col == 1));
            }
        };
        bt(bt, 1, false);
    }

    std::atomic<size_t> total_found{0};
    std::vector<std::vector<std::array<uint8_t, 32>>> buckets(prefs.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t pi = 0; pi < prefs.size(); ++pi) {
        if (total_found.load(std::memory_order_relaxed) > cap) continue;
        std::array<uint8_t, 32> c = prefs[pi].c;
        auto& out = buckets[pi];
        auto dfs = [&](auto&& self, int i, bool seen1) -> void {
            if (total_found.load(std::memory_order_relaxed) > cap) return;
            if (i == N) {
                out.push_back(c);
                total_found.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            int lim = seen1 ? 3 : 2;
            for (int col = 0; col < lim; ++col) {
                bool bad = false;
                for (const auto& ab : triples_at[i]) if (c[ab.first] == col && c[ab.second] == col) { bad = true; break; }
                if (bad) continue;
                c[i] = static_cast<uint8_t>(col);
                self(self, i + 1, seen1 || (col == 1));
            }
        };
        dfs(dfs, split_k, prefs[pi].seen1);
    }

    if (total_found.load() > cap) return {};
    std::vector<std::array<uint8_t, 32>> all;
    all.reserve(total_found.load());
    for (auto& b : buckets) {
        all.insert(all.end(), b.begin(), b.end());
    }
    return all;
}

static std::optional<PottsKernel> build_optimal_potts_kernel(
    const std::string& id, const std::string& family, int coeff_b,
    int N, const std::vector<int>& steps) {
    auto t0 = Clock::now();
    auto cols = enum_3col_no_mono_omp(N, steps, 280000);
    if (cols.empty()) {
        std::cout << "  [KER " << id << "] N=" << N << " >280k cols (or 0 cols), skipping.\n" << std::flush;
        return std::nullopt;
    }
    const int M = static_cast<int>(cols.size());
    std::vector<std::pair<int, int>> pairs;
    std::map<std::pair<int, int>, int> pidx;
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j) {
            pidx[{i, j}] = static_cast<int>(pairs.size());
            pairs.push_back({i, j});
        }

    // Group pairs into palindromic orbits {(i,j), (N-1-j, N-1-i)}
    std::vector<std::vector<int>> orbits;
    std::vector<uint8_t> seen(pairs.size(), 0);
    for (int k = 0; k < static_cast<int>(pairs.size()); ++k) {
        if (seen[k]) continue;
        int i = pairs[k].first, j = pairs[k].second;
        int rk = pidx[{N - 1 - j, N - 1 - i}];
        if (rk == k) { orbits.push_back({k}); seen[k] = 1; }
        else { orbits.push_back({k, rk}); seen[k] = seen[rk] = 1; }
    }
    const int O = static_cast<int>(orbits.size());

    // Build normalized orbit matrix A_orb[M * O] where each column j is average Potts score over orbit j
    // (so if z in Delta_O, orbit j gets total weight z_j, each pair in orbit j gets z_j / |orb_j|!)
    std::vector<double> A_orb(static_cast<size_t>(M) * O);
    std::vector<int8_t> A_orb_int(static_cast<size_t>(M) * O); // raw sum over orbit pairs (max +/- 4)
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; ++r) {
        const auto& c = cols[r];
        double* row_d = A_orb.data() + static_cast<size_t>(r) * O;
        int8_t* row_i = A_orb_int.data() + static_cast<size_t>(r) * O;
        for (int o = 0; o < O; ++o) {
            int s = 0;
            for (int k : orbits[o]) {
                auto [u, v] = pairs[k];
                s += (c[u] == c[v]) ? 2 : -1;
            }
            row_i[o] = static_cast<int8_t>(s);
            row_d[o] = static_cast<double>(s) / static_cast<double>(orbits[o].size());
        }
    }

    std::vector<double> zero_c(O, 0.0);
    auto mm = solve_simplex_minimax_mirror_prox(A_orb.data(), M, O, zero_c, (M > 40000) ? 1800 : 3500);

    // Integerize orbit weights y_o = round(scale * z_o / |orb_o|) and verify EXHAUSTIVELY over ALL M colorings!
    auto eval_exact_int = [&](const std::vector<int64_t>& y_orb, int64_t& out_W, int64_t& out_max) {
        int64_t W = 0;
        for (int o = 0; o < O; ++o) W += y_orb[o] * static_cast<int64_t>(orbits[o].size());
        out_W = W;
        if (W <= 0) { out_max = 1000000; return; }
        int64_t mx = -1000000000LL;
        #pragma omp parallel for reduction(max:mx) if(M > 2000)
        for (int r = 0; r < M; ++r) {
            const int8_t* row = A_orb_int.data() + static_cast<size_t>(r) * O;
            int64_t s = 0;
            for (int o = 0; o < O; ++o) s += static_cast<int64_t>(row[o]) * y_orb[o];
            if (s > mx) mx = s;
        }
        out_max = mx;
    };

    double best_beta = -1.0;
    std::vector<int64_t> best_y(O, 0);
    int64_t best_W = 0, best_B = 0;

    for (double scale : {60.0, 150.0, 400.0, 1000.0, 2500.0, 6000.0}) {
        std::vector<int64_t> y(O);
        for (int o = 0; o < O; ++o) {
            y[o] = std::max<int64_t>(0, static_cast<int64_t>(std::llround(scale * mm.w[o] / static_cast<double>(orbits[o].size()))));
        }
        int64_t W = 0, mx = 0;
        eval_exact_int(y, W, mx);
        if (mx < 0) {
            int64_t B = -mx;
            double beta = static_cast<double>(B) / static_cast<double>(2 * W);
            if (beta > best_beta) { best_beta = beta; best_y = y; best_W = W; best_B = B; }
        }
    }

    if (best_beta <= 0.0) {
        std::cout << "  [KER " << id << "] N=" << N << " cols=" << M
                  << " MirrorProx max=" << std::fixed << std::setprecision(5) << mm.max_val
                  << " -> NO positive-beta kernel (obstructed!) [" << elapsed_s(t0) << "s]\n" << std::flush;
        return std::nullopt;
    }

    // Reduce by gcd
    int64_t g = best_B;
    for (int64_t v : best_y) if (v > 0) g = std::gcd(g, v);
    if (g > 1) {
        for (int64_t& v : best_y) v /= g;
        best_B /= g;
        best_W /= g;
    }

    PottsKernel ker;
    ker.id = id;
    ker.family = family;
    ker.coeff_b = coeff_b;
    ker.N = N;
    ker.L = N - 1;
    ker.steps = steps;
    ker.num_cols = M;
    ker.W_ker = best_W;
    ker.B = best_B;
    ker.beta = static_cast<double>(best_B) / static_cast<double>(2 * best_W);
    for (int o = 0; o < O; ++o) {
        if (best_y[o] <= 0) continue;
        for (int k : orbits[o]) {
            auto [u, v] = pairs[k];
            ker.pairs.emplace_back(u, v, best_y[o]);
            ker.lag_w[v - u] += best_y[o];
        }
    }
    int64_t es = 0;
    for (const auto& [h, ch] : ker.lag_w) es += 2LL * (ker.L - h) * ch;
    ker.E_ker = ker.B * ker.L + es;

    std::cout << "  [KER PASS] " << std::left << std::setw(22) << id
              << " N=" << std::setw(2) << N << " cols=" << std::setw(6) << M
              << " W=" << std::setw(5) << ker.W_ker << " B=" << std::setw(4) << ker.B
              << " beta=" << std::fixed << std::setprecision(6) << ker.beta
              << " E=" << ker.E_ker << " [" << std::setprecision(2) << elapsed_s(t0) << "s]\n" << std::flush;
    return ker;
}

struct PottsSosResult {
    bool valid = false;
    std::string id;
    std::string family;
    int coeff_b = 0;
    std::string kernel_id;
    int K_act = 0;
    int max_d = 0;
    int64_t W_ub = 0;
    int64_t A0 = 0;
    int64_t W_tot = 0;
    int64_t S_d = 0;
    int64_t M = 0;
    BigInt margin{0};
    std::vector<std::pair<int, int64_t>> weights;
    std::vector<int64_t> Q;
};

static PottsSosResult certify_potts33_sos(const std::string& cid, const PottsKernel& ker, int M_max, double span_lam) {
    PottsSosResult out;
    out.id = cid;
    out.family = ker.family;
    out.coeff_b = ker.coeff_b;
    out.kernel_id = ker.id;

    std::vector<int> D_list;
    for (int d = 1; d <= M_max; ++d) {
        if (has_quad_rep(d, ker.coeff_b)) D_list.push_back(d);
    }
    int max_lag = 0;
    for (const auto& [h, ch] : ker.lag_w) if (h > max_lag) max_lag = h;
    int K_max = max_lag * D_list.back();

    std::vector<std::vector<std::pair<int, double>>> basis(D_list.size());
    std::vector<double> lin_pen(D_list.size(), 0.0);
    for (size_t i = 0; i < D_list.size(); ++i) {
        int d = D_list[i];
        for (const auto& [h, ch] : ker.lag_w) {
            basis[i].push_back({h * d, static_cast<double>(ch) / static_cast<double>(ker.W_ker)});
        }
        lin_pen[i] = span_lam * static_cast<double>(d) / static_cast<double>(M_max);
    }

    auto opt = optimize_trig_weights_cutting_plane(basis, lin_pen, K_max, 9);
    if (opt.true_a0 >= ker.beta * 0.995) {
        std::cout << "    [SOS " << cid << "] a0=" << std::fixed << std::setprecision(5)
                  << opt.true_a0 << " >= beta=" << ker.beta << " (need higher M_max or stronger kernel)\n" << std::flush;
        return out;
    }

    const int64_t scale_int = 40000;
    std::vector<std::pair<int, int64_t>> nz;
    int64_t W_tot = 0, S_d = 0;
    int max_d = 0;
    for (size_t i = 0; i < D_list.size(); ++i) {
        int64_t wi = static_cast<int64_t>(std::llround(scale_int * opt.w[i]));
        if (wi > 0) {
            nz.push_back({D_list[i], wi});
            W_tot += wi;
            S_d += static_cast<int64_t>(D_list[i]) * wi;
            if (D_list[i] > max_d) max_d = D_list[i];
        }
    }
    int K_act = max_lag * max_d;
    std::vector<int64_t> A_int(K_act + 1, 0);
    for (auto [d, wi] : nz) {
        for (const auto& [j, cj] : ker.lag_w) A_int[j * d] += wi * cj;
    }
    double true_min = eval_trig_min_fft(A_int, K_act);
    int64_t A0_min = static_cast<int64_t>(std::ceil(-true_min)) + 1;
    int64_t A0_max = (ker.B * W_tot - 1) / 2;
    if (A0_min > A0_max) return out;
    int64_t slack = A0_max - A0_min;
    int64_t A0 = A0_min + std::max<int64_t>(1, slack / 5);
    A_int[0] = A0;

    auto cert = certify_fejer_riesz_ntt(A_int, K_act);
    if (!cert.valid) return out;

    int64_t denom = ker.B * W_tot - 2 * A0;
    if (denom <= 0) return out;
    __int128 num = static_cast<__int128>(ker.E_ker) * static_cast<__int128>(S_d);
    int64_t W_ub = std::max<int64_t>(static_cast<int64_t>(ker.L) * max_d + 1, static_cast<int64_t>(num / denom) + 1);

    out.valid = true;
    out.K_act = K_act;
    out.max_d = max_d;
    out.W_ub = W_ub;
    out.A0 = A0;
    out.W_tot = W_tot;
    out.S_d = S_d;
    out.M = cert.M;
    out.margin = cert.margin;
    out.weights = std::move(nz);
    out.Q = std::move(cert.Q);
    std::cout << "    *** [SOS CERTIFIED!] " << cid << ": W_{" << ker.family << "}(3,3) <= "
              << W_ub << " (K=" << K_act << ", a0/beta=" << std::setprecision(4)
              << (static_cast<double>(2 * A0) / static_cast<double>(ker.B * W_tot))
              << ", M=" << cert.M << ") ***\n" << std::flush;
    return out;
}

static void run_module_potts33() {
    std::cout << "\n================ MODULE 1: Multiplicative-Semigroup (3,3) Potts Kernels & SOS ================\n" << std::flush;
    fs::create_directories(OUT_DIR);

    std::vector<PottsKernel> kernels;
    std::vector<PottsSosResult> sos_certs;

    // 1A: a^2 + 2b^2 super-kernels (steps subset of {1,2,3,4,6,8,9}, beating N=11 beta=0.0625!)
    std::cout << "\n--- 1A: {a^2 + 2b^2} Multiplicative-Semigroup Potts Kernels (prev best beta=0.062500) ---\n";
    PottsKernel best_c2;
    for (int N : {11, 13, 15, 16, 17, 18}) {
        std::vector<int> st;
        for (int s : {1, 2, 3, 4, 6, 8, 9}) if (2 * s < N) st.push_back(s);
        auto kopt = build_optimal_potts_kernel("K_c2_N" + std::to_string(N), "a2_2b2", 2, N, st);
        if (kopt) {
            if (kopt->beta > best_c2.beta) best_c2 = *kopt;
            kernels.push_back(*kopt);
        }
    }
    if (best_c2.beta > 0.0) {
        PottsSosResult best_sos;
        for (int M_max : {90, 130, 180, 240}) {
            for (double lam : {0.0, 0.04, 0.10}) {
                auto sr = certify_potts33_sos("W_a2_2b2_3_3_" + best_c2.id + "_M" + std::to_string(M_max), best_c2, M_max, lam);
                if (sr.valid && (!best_sos.valid || sr.W_ub < best_sos.W_ub)) best_sos = std::move(sr);
            }
        }
        if (best_sos.valid) sos_certs.push_back(std::move(best_sos));
    }

    // 1B: a^2 + 3b^2 FIRST-EVER Potts Kernels & SOS Upper Bound (steps subset of {1,3,4,7,9,12})
    std::cout << "\n--- 1B: {a^2 + 3b^2} FIRST-EVER Multiplicative-Semigroup Potts Kernels & SOS ---\n";
    PottsKernel best_c3;
    for (int N : {11, 13, 15, 17, 19, 21}) {
        std::vector<int> st;
        for (int s : {1, 3, 4, 7, 9, 12}) if (2 * s < N) st.push_back(s);
        auto kopt = build_optimal_potts_kernel("K_c3_N" + std::to_string(N), "a2_3b2", 3, N, st);
        if (kopt) {
            if (kopt->beta > best_c3.beta) best_c3 = *kopt;
            kernels.push_back(*kopt);
        }
    }
    if (best_c3.beta > 0.0) {
        PottsSosResult best_sos;
        for (int M_max : {180, 280, 420, 600}) {
            for (double lam : {0.0, 0.05}) {
                auto sr = certify_potts33_sos("W_a2_3b2_3_3_" + best_c3.id + "_M" + std::to_string(M_max), best_c3, M_max, lam);
                if (sr.valid && (!best_sos.valid || sr.W_ub < best_sos.W_ub)) best_sos = std::move(sr);
            }
        }
        if (best_sos.valid) sos_certs.push_back(std::move(best_sos));
    }

    // 1C: a^2 + b^2 Period-3 Barrier Breakthrough at N >= 19 (step 9 = 3^2!)
    std::cout << "\n--- 1C: {a^2 + b^2} Period-3 Sharp Threshold (N=18 barrier vs N>=19 breakthrough!) ---\n";
    PottsKernel best_c1;
    for (int N : {18, 19, 20, 21, 22, 23}) {
        std::vector<int> st;
        for (int s : {1, 2, 4, 5, 8, 9, 10}) if (2 * s < N) st.push_back(s);
        auto kopt = build_optimal_potts_kernel("K_c1_N" + std::to_string(N), "a2_b2", 1, N, st);
        if (kopt) {
            if (kopt->beta > best_c1.beta) best_c1 = *kopt;
            kernels.push_back(*kopt);
        }
    }
    if (best_c1.beta > 0.0) {
        PottsSosResult best_sos;
        for (int M_max : {120, 200, 320, 500}) {
            for (double lam : {0.0, 0.04}) {
                auto sr = certify_potts33_sos("W_a2_b2_3_3_" + best_c1.id + "_M" + std::to_string(M_max), best_c1, M_max, lam);
                if (sr.valid && (!best_sos.valid || sr.W_ub < best_sos.W_ub)) best_sos = std::move(sr);
            }
        }
        if (best_sos.valid) sos_certs.push_back(std::move(best_sos));
    }

    // Export Potts kernels & SOS certificates to JSON
    std::ofstream jf(OUT_DIR / "potts33_breakthrough.json");
    jf << "{\n  \"kernels\": [\n";
    for (size_t i = 0; i < kernels.size(); ++i) {
        const auto& k = kernels[i];
        jf << "    {\"id\":\"" << k.id << "\",\"family\":\"" << k.family << "\",\"coeff_b\":" << k.coeff_b
           << ",\"N\":" << k.N << ",\"L\":" << k.L << ",\"num_cols\":" << k.num_cols
           << ",\"W_ker\":" << k.W_ker << ",\"B\":" << k.B << ",\"E_ker\":" << k.E_ker << ",\"steps\":[";
        for (size_t s = 0; s < k.steps.size(); ++s) jf << (s ? "," : "") << k.steps[s];
        jf << "],\"pairs\":[";
        for (size_t p = 0; p < k.pairs.size(); ++p) {
            if (p) jf << ",";
            auto [u, v, w] = k.pairs[p];
            jf << "[" << u << "," << v << "," << w << "]";
        }
        jf << "]}" << (i + 1 < kernels.size() ? "," : "") << "\n";
    }
    jf << "  ],\n  \"sos_bounds\": [\n";
    for (size_t i = 0; i < sos_certs.size(); ++i) {
        const auto& s = sos_certs[i];
        jf << "    {\"id\":\"" << s.id << "\",\"family\":\"" << s.family << "\",\"coeff_b\":" << s.coeff_b
           << ",\"kernel_id\":\"" << s.kernel_id << "\",\"K\":" << s.K_act << ",\"max_d\":" << s.max_d
           << ",\"W_ub\":" << s.W_ub << ",\"A0\":" << s.A0 << ",\"W_tot\":" << s.W_tot
           << ",\"S_d\":" << s.S_d << ",\"M\":" << s.M << ",\"margin\":\"" << s.margin.to_dec_string()
           << "\",\"weights\":[";
        for (size_t j = 0; j < s.weights.size(); ++j) jf << (j ? "," : "") << "[" << s.weights[j].first << "," << s.weights[j].second << "]";
        jf << "],\"Q\":[";
        for (size_t j = 0; j < s.Q.size(); ++j) jf << (j ? "," : "") << s.Q[j];
        jf << "]}" << (i + 1 < sos_certs.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
}

// ============================================================================
// MODULE 2: Modular Divisibility-Jump & Twisted-Affine Lifting Theorem
// ============================================================================

struct LiftRecord {
    std::string target;
    std::string mode; // "twisted_affine_1d", "torus_2d", "modular_1d"
    int m = 0;
    int twist_c = 0;
    int64_t jump = 0;
    int64_t new_lb = 0;
    int64_t prev_lb = 0;
    std::vector<uint8_t> witness; // length m (for 1D) or m*m (for 2D)
};

static std::vector<int> nonzero_squares_mod(int m) {
    std::set<int> s;
    for (int a = 1; a < m; ++a) {
        int r = (a * a) % m;
        if (r != 0) s.insert(r);
    }
    return std::vector<int>(s.begin(), s.end());
}

static std::vector<int> nonzero_quad_mod(int m, int c) {
    std::set<int> s;
    for (int a = 0; a < m; ++a)
        for (int b = 0; b < m; ++b) {
            if (a == 0 && b == 0) continue;
            int r = (a * a + c * b * b) % m;
            if (r != 0) s.insert(r);
        }
    return std::vector<int>(s.begin(), s.end());
}

static bool solve_modular_edges(int N_vars, int r, const std::vector<std::vector<int>>& edges,
                                std::vector<uint8_t>& out_col, int64_t conflict_cap = 150000, double tabu_sec = 0.8) {
    if (r == 2) {
        auto cnf = build_2col_cnf(N_vars, edges, true);
        auto sr = solve_with_cadical_proof(cnf, false, conflict_cap);
        if (sr.status == SatStatus::SAT) {
            auto col = decode_2col(N_vars, sr.model);
            if (direct_count_mono_hyperedges(edges, col) == 0) { out_col = std::move(col); return true; }
        }
        if (sr.status == SatStatus::UNSAT) return false;
    } else {
        auto cnf = build_rcol_cnf(N_vars, r, edges, true);
        auto sr = solve_with_cadical_proof(cnf, false, conflict_cap);
        if (sr.status == SatStatus::SAT) {
            auto col = decode_rcol(N_vars, r, sr.model);
            if (direct_count_mono_hyperedges(edges, col) == 0) { out_col = std::move(col); return true; }
        }
        if (sr.status == SatStatus::UNSAT) return false;
    }
    auto tr = run_hyperedge_tabu_omp(N_vars, r, edges, tabu_sec, 400000, 91234 + N_vars);
    if (tr.found && tr.direct_verified) { out_col = std::move(tr.coloring); return true; }
    return false;
}

static void run_module_lifts() {
    std::cout << "\n================ MODULE 2: Modular Divisibility-Jump & Twisted-Affine Lifts ================\n" << std::flush;
    fs::create_directories(OUT_DIR);
    std::vector<LiftRecord> records;

    // 2A: R_{n^2}(2) — 2D Pure-Square Rectangles (prev repo LB 32, our raw tabu 55)
    std::cout << "\n--- 2A: R_{n^2}(2) 2D Pure-Square Rectangles (prev LB 32 / raw tabu 55) ---\n";
    LiftRecord best_rect; best_rect.target = "R_n2_2"; best_rect.prev_lb = 55; best_rect.new_lb = 55;
    // Try Twisted-Affine f((x - c*y) mod m) on squarefree m up to 210
    for (int m : {11, 13, 14, 15, 17, 19, 21, 22, 26, 30, 33, 35, 39, 42, 55, 65, 66, 70, 77, 105, 110, 130, 154, 165, 210}) {
        int64_t J = zero_jump_squares(m);
        if (J + 1 <= best_rect.new_lb) continue;
        auto sqs = nonzero_squares_mod(m);
        // Choose up to 6 good twists c (preferring quadratic non-residues mod primes dividing m)
        std::vector<int> twists;
        for (int c = 2; c < m && twists.size() < 6; ++c) {
            if (std::gcd(c, m) != 1) continue;
            bool non_sq = (std::find(sqs.begin(), sqs.end(), c) == sqs.end());
            if (non_sq) twists.push_back(c);
        }
        if (twists.empty()) twists.push_back(1);
        for (int c : twists) {
            std::set<std::vector<int>> uniq;
            for (int z = 0; z < m; ++z) {
                for (int d1 : sqs) {
                    for (int d2 : sqs) {
                        std::vector<int> e = {z, (z + d1) % m, ((z - c * d2) % m + m) % m, ((z + d1 - c * d2) % m + m) % m};
                        std::sort(e.begin(), e.end());
                        e.erase(std::unique(e.begin(), e.end()), e.end());
                        uniq.insert(std::move(e));
                    }
                }
            }
            std::vector<std::vector<int>> edges(uniq.begin(), uniq.end());
            std::vector<uint8_t> col;
            if (solve_modular_edges(m, 2, edges, col, 60000, 0.4)) {
                best_rect = {"R_n2_2", "twisted_affine_1d", m, c, J, J + 1, 55, std::move(col)};
                std::cout << "  *** [TWISTED-AFFINE!] R_{n^2}(2) >= " << (J + 1)
                          << " (m=" << m << ", c=" << c << ", |SQ*|=" << sqs.size() << ") ***\n" << std::flush;
                break;
            }
        }
    }
    // Also try Full 2D Torus (Z/mZ)^2 for moderate m!
    for (int m : {11, 13, 15, 17, 19, 21, 22, 26, 30, 35}) {
        int64_t J = zero_jump_squares(m);
        if (J + 1 <= best_rect.new_lb) continue;
        auto sqs = nonzero_squares_mod(m);
        std::vector<std::vector<int>> edges;
        edges.reserve(static_cast<size_t>(m) * m * sqs.size() * sqs.size());
        for (int x = 0; x < m; ++x)
            for (int y = 0; y < m; ++y)
                for (int d1 : sqs)
                    for (int d2 : sqs) {
                        int x2 = (x + d1) % m, y2 = (y + d2) % m;
                        edges.push_back({x * m + y, x2 * m + y, x * m + y2, x2 * m + y2});
                    }
        std::vector<uint8_t> col;
        if (solve_modular_edges(m * m, 2, edges, col, 120000, 1.5)) {
            best_rect = {"R_n2_2", "torus_2d", m, 0, J, J + 1, 55, std::move(col)};
            std::cout << "  *** [2D TORUS!] R_{n^2}(2) >= " << (J + 1)
                      << " (torus " << m << "x" << m << ", |SQ*|=" << sqs.size() << ") ***\n" << std::flush;
        }
    }
    if (!best_rect.witness.empty()) records.push_back(best_rect);

    // 2B: C_{n^2}(2) — 2D Pure-Square Corners {(x,y),(x+d,y),(x,y+d)} (prev repo LB 26, UB 8338!)
    std::cout << "\n--- 2B: C_{n^2}(2) 2D Pure-Square Corners (prev LB 26, UB 8,338) ---\n";
    LiftRecord best_cor; best_cor.target = "C_n2_2"; best_cor.prev_lb = 26; best_cor.new_lb = 26;
    for (int m : {7, 10, 11, 13, 14, 15, 17, 19, 21, 22, 26, 30, 33, 35, 39, 42, 55, 65, 66, 70, 77, 105, 130, 154, 165, 210}) {
        int64_t J = zero_jump_squares(m);
        if (J + 1 <= best_cor.new_lb) continue;
        auto sqs = nonzero_squares_mod(m);
        for (int c : {2, 3, 5, 7, 11}) {
            if (c >= m || std::gcd(c, m) != 1) continue;
            std::set<std::vector<int>> uniq;
            for (int z = 0; z < m; ++z) {
                for (int d : sqs) {
                    std::vector<int> e = {z, (z + d) % m, ((z - c * d) % m + m) % m};
                    std::sort(e.begin(), e.end());
                    e.erase(std::unique(e.begin(), e.end()), e.end());
                    uniq.insert(std::move(e));
                }
            }
            std::vector<std::vector<int>> edges(uniq.begin(), uniq.end());
            std::vector<uint8_t> col;
            if (solve_modular_edges(m, 2, edges, col, 80000, 0.5)) {
                best_cor = {"C_n2_2", "twisted_affine_1d", m, c, J, J + 1, 26, std::move(col)};
                std::cout << "  *** [TWISTED-AFFINE!] C_{n^2}(2) >= " << (J + 1)
                          << " (m=" << m << ", c=" << c << ") ***\n" << std::flush;
                break;
            }
        }
    }
    // Also try Full 2D Torus (Z/mZ)^2 for C_{n^2}(2)!
    for (int m : {15, 17, 19, 21}) {
        int64_t J = zero_jump_squares(m);
        if (J + 1 <= best_cor.new_lb) continue;
        auto sqs = nonzero_squares_mod(m);
        std::vector<std::vector<int>> edges;
        edges.reserve(static_cast<size_t>(m) * m * sqs.size());
        for (int x = 0; x < m; ++x)
            for (int y = 0; y < m; ++y)
                for (int d : sqs) {
                    int x2 = (x + d) % m, y2 = (y + d) % m;
                    edges.push_back({x * m + y, x2 * m + y, x * m + y2});
                }
        std::vector<uint8_t> col;
        if (solve_modular_edges(m * m, 2, edges, col, 150000, 2.0)) {
            best_cor = {"C_n2_2", "torus_2d", m, 0, J, J + 1, 26, std::move(col)};
            std::cout << "  *** [2D TORUS!] C_{n^2}(2) >= " << (J + 1)
                      << " (torus " << m << "x" << m << ", |SQ*|=" << sqs.size() << ") ***\n" << std::flush;
        }
    }
    if (!best_cor.witness.empty()) records.push_back(best_cor);

    // 2C: G_2^{a^2+b^2}(2) — 2D Sum-of-Two-Squares Gallai-Witt Squares (prev repo LB 26, UB 50,261!)
    std::cout << "\n--- 2C: G_2^{a^2+b^2}(2) 2D Gallai-Witt Squares (prev LB 26, UB 50,261) ---\n";
    LiftRecord best_g2; best_g2.target = "G2_a2_b2_2"; best_g2.prev_lb = 26; best_g2.new_lb = 26;
    for (int m : {7, 11, 19, 21, 23, 31, 33, 43, 47, 57, 59, 67, 69, 71, 77, 79, 83, 93, 103, 107}) {
        int64_t J = zero_jump_quad(m, 1);
        if (J + 1 <= best_g2.new_lb) continue;
        auto steps = nonzero_quad_mod(m, 1);
        bool hit = false;
        for (int c : {2, 3, 5, 7, 11, 13}) {
            if (c >= m || std::gcd(c, m) != 1 || std::gcd(c + 1, m) != 1) continue;
            std::set<std::vector<int>> uniq;
            for (int z = 0; z < m; ++z) {
                for (int d : steps) {
                    std::vector<int> e = {z, (z + d) % m, ((z - c * d) % m + m) % m, ((z + d - c * d) % m + m) % m};
                    std::sort(e.begin(), e.end());
                    e.erase(std::unique(e.begin(), e.end()), e.end());
                    uniq.insert(std::move(e));
                }
            }
            std::vector<std::vector<int>> edges(uniq.begin(), uniq.end());
            std::vector<uint8_t> col;
            if (solve_modular_edges(m, 2, edges, col, 60000, 0.4)) {
                best_g2 = {"G2_a2_b2_2", "twisted_affine_1d", m, c, J, J + 1, 26, std::move(col)};
                std::cout << "  *** [INERT TWISTED-AFFINE!] G_2^{a^2+b^2}(2) >= " << (J + 1)
                          << " (m=" << m << ", c=" << c << ", jump=" << J << ") ***\n" << std::flush;
                hit = true;
                break;
            }
        }
        if (!hit && m <= 23) {
            std::vector<std::vector<int>> edges;
            for (int x = 0; x < m; ++x)
                for (int y = 0; y < m; ++y)
                    for (int d : steps) {
                        int x2 = (x + d) % m, y2 = (y + d) % m;
                        edges.push_back({x * m + y, x2 * m + y, x * m + y2, x2 * m + y2});
                    }
            std::vector<uint8_t> col;
            if (solve_modular_edges(m * m, 2, edges, col, 80000, 1.0)) {
                best_g2 = {"G2_a2_b2_2", "torus_2d", m, 0, J, J + 1, 26, std::move(col)};
                std::cout << "  *** [INERT 2D TORUS!] G_2^{a^2+b^2}(2) >= " << (J + 1)
                          << " (torus " << m << "x" << m << ") ***\n" << std::flush;
            }
        }
    }
    if (!best_g2.witness.empty()) records.push_back(best_g2);

    // 2D: G_2^{n^2}(2) — 2D Pure-Square Gallai-Witt Squares
    std::cout << "\n--- 2D: G_2^{n^2}(2) 2D Pure-Square Gallai-Witt Squares ---\n";
    LiftRecord best_g2sq; best_g2sq.target = "G2_n2_2"; best_g2sq.prev_lb = 1; best_g2sq.new_lb = 1;
    for (int m : {11, 15, 21, 30, 35, 55, 65, 70, 77, 105, 130, 154, 165, 210}) {
        int64_t J = zero_jump_squares(m);
        if (J + 1 <= best_g2sq.new_lb) continue;
        auto sqs = nonzero_squares_mod(m);
        for (int c : {2, 3, 5, 7}) {
            if (c >= m || std::gcd(c, m) != 1 || std::gcd(c + 1, m) != 1) continue;
            std::set<std::vector<int>> uniq;
            for (int z = 0; z < m; ++z) {
                for (int d : sqs) {
                    std::vector<int> e = {z, (z + d) % m, ((z - c * d) % m + m) % m, ((z + d - c * d) % m + m) % m};
                    std::sort(e.begin(), e.end());
                    e.erase(std::unique(e.begin(), e.end()), e.end());
                    uniq.insert(std::move(e));
                }
            }
            std::vector<std::vector<int>> edges(uniq.begin(), uniq.end());
            std::vector<uint8_t> col;
            if (solve_modular_edges(m, 2, edges, col, 60000, 0.4)) {
                best_g2sq = {"G2_n2_2", "twisted_affine_1d", m, c, J, J + 1, 1, std::move(col)};
                std::cout << "  *** [TWISTED-AFFINE!] G_2^{n^2}(2) >= " << (J + 1)
                          << " (m=" << m << ", c=" << c << ") ***\n" << std::flush;
                break;
            }
        }
    }
    if (!best_g2sq.witness.empty()) records.push_back(best_g2sq);

    // 2E: W_{n^2}(4, 2) — 1D Pure-Square 4-APs via Squarefree Modular Lift!
    std::cout << "\n--- 2E: W_{n^2}(4, 2) 1D Pure-Square 4-APs via Squarefree Modular Lift ---\n";
    LiftRecord best_w42; best_w42.target = "W_n2_4_2"; best_w42.prev_lb = 1; best_w42.new_lb = 1;
    for (int m : {11, 13, 15, 17, 19, 21, 23, 29, 30, 31, 35, 37, 41, 43, 55, 65, 77}) {
        int64_t J = zero_jump_squares(m);
        if (3 * J + 1 <= best_w42.new_lb) continue;
        auto sqs = nonzero_squares_mod(m);
        std::set<std::vector<int>> uniq;
        for (int z = 0; z < m; ++z) {
            for (int d : sqs) {
                std::vector<int> e = {z, (z + d) % m, (z + 2 * d) % m, (z + 3 * d) % m};
                std::sort(e.begin(), e.end());
                e.erase(std::unique(e.begin(), e.end()), e.end());
                // Keep ALL deduplicated hyperedges (including size 2 or 3 when 2*d or 3*d == 0 mod m!)
                if (e.size() >= 2) uniq.insert(std::move(e));
            }
        }
        std::vector<std::vector<int>> edges(uniq.begin(), uniq.end());
        std::vector<uint8_t> col;
        if (solve_modular_edges(m, 2, edges, col, 150000, 1.0)) {
            best_w42 = {"W_n2_4_2", "modular_1d_4ap", m, 0, J, 3 * J + 1, 1, std::move(col)};
            std::cout << "  *** [SQUAREFREE LIFT!] W_{n^2}(4, 2) >= " << (3 * J + 1)
                      << " (m=" << m << ", jump=" << J << ") ***\n" << std::flush;
        }
    }
    if (!best_w42.witness.empty()) records.push_back(best_w42);

    // 2F: Exterior-Barrier (5, 2) Inert-Prime Lifts for a^2+b^2, a^2+2b^2, a^2+3b^2
    std::cout << "\n--- 2F: Exterior-Barrier (5, 2) Inert-Prime Lifts ---\n";
    struct Inert52 { std::string target; int coeff_b; int p; };
    for (const auto& tc : std::vector<Inert52>{{"W_a2_b2_5_2", 1, 31}, {"W_a2_2b2_5_2", 2, 37}, {"W_a2_3b2_5_2", 3, 29}}) {
        int p = tc.p;
        int64_t J = zero_jump_quad(p, tc.coeff_b);
        std::set<std::vector<int>> uniq;
        for (int d = 1; d <= (p - 1) / 2; ++d) {
            for (int u = 0; u < p; ++u) {
                std::vector<int> e(5);
                for (int j = 0; j < 5; ++j) e[j] = (u + j * d) % p;
                std::sort(e.begin(), e.end());
                uniq.insert(std::move(e));
            }
        }
        std::vector<std::vector<int>> edges(uniq.begin(), uniq.end());
        std::vector<uint8_t> col;
        if (solve_modular_edges(p, 2, edges, col, 200000, 0.5)) {
            records.push_back({tc.target, "inert_prime_5ap", p, tc.coeff_b, J, 4 * J + 1, 1, std::move(col)});
            std::cout << "  *** [INERT-PRIME (5,2)!] " << tc.target << " >= " << (4 * J + 1)
                      << " (inert prime p=" << p << ", jump=" << J << ") ***\n" << std::flush;
        }
    }

    // Export lift certificates
    std::ofstream jf(OUT_DIR / "modular_lifts.json");
    jf << "{\n  \"lifts\": [\n";
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& r = records[i];
        jf << "    {\"target\":\"" << r.target << "\",\"mode\":\"" << r.mode
           << "\",\"m\":" << r.m << ",\"twist_c\":" << r.twist_c
           << ",\"jump\":" << r.jump << ",\"prev_lb\":" << r.prev_lb
           << ",\"new_lb\":" << r.new_lb << ",\"witness\":" << col_to_json(r.witness)
           << "}" << (i + 1 < records.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
}

// ============================================================================
// MODULE 3: New Exact 2WL-DRUP + O(1) LRAT Closures & Complete Prime Spectra
// ============================================================================

static std::vector<std::vector<int>> build_quad_ap_edges(int N, int k_ap, int coeff_b) {
    std::vector<std::vector<int>> edges;
    for (int d = 1; (k_ap - 1) * d < N; ++d) {
        if (!has_quad_rep(d, coeff_b)) continue;
        for (int i = 0; i + (k_ap - 1) * d < N; ++i) {
            std::vector<int> e(k_ap);
            for (int j = 0; j < k_ap; ++j) e[j] = i + j * d;
            edges.push_back(std::move(e));
        }
    }
    return edges;
}

static std::vector<std::vector<int>> build_cyclic_kap_edges(int p, int k_ap) {
    std::set<std::vector<int>> uniq;
    for (int d = 1; d <= (p - 1) / 2; ++d) {
        for (int u = 0; u < p; ++u) {
            std::vector<int> e(k_ap);
            for (int j = 0; j < k_ap; ++j) e[j] = (u + j * d) % p;
            std::sort(e.begin(), e.end());
            e.erase(std::unique(e.begin(), e.end()), e.end());
            if (static_cast<int>(e.size()) == k_ap) uniq.insert(std::move(e));
        }
    }
    return std::vector<std::vector<int>>(uniq.begin(), uniq.end());
}

static void run_module_exact_drup() {
    std::cout << "\n================ MODULE 3: New Exact DRUP/LRAT Closures & Prime Spectra ================\n" << std::flush;
    fs::create_directories(OUT_DIR);

    std::ofstream jf(OUT_DIR / "exact_drup_results.json");
    jf << "{\n  \"quad42_new_discriminants\": [\n";

    // 3A: NEW Discriminants c in {5, 6, 7} for W_{a^2 + c*b^2}(4, 2)
    std::cout << "\n--- 3A: New Discriminants W_{a^2 + c*b^2}(4, 2) for c = 5, 6, 7 ---\n";
    const std::vector<int> c_list = {5, 6, 7};
    for (size_t ci = 0; ci < c_list.size(); ++ci) {
        int c = c_list[ci];
        int sat_N = 0, unsat_N = -1;
        std::vector<uint8_t> sat_col;
        int64_t lrat_steps = 0;
        std::string nm = "W_a2_" + std::to_string(c) + "b2_4_2";

        // Bracket
        for (int N : {120, 180, 260, 380, 520, 720, 950}) {
            auto edges = build_quad_ap_edges(N, 4, c);
            auto cnf = build_2col_cnf(N, edges, true);
            auto sr = solve_with_cadical_proof(cnf, false, 800000);
            if (sr.status == SatStatus::SAT) {
                sat_N = N; sat_col = decode_2col(N, sr.model);
            } else if (sr.status == SatStatus::UNSAT) {
                unsat_N = N; break;
            } else break;
        }
        if (unsat_N > 0) {
            int lo = sat_N, hi = unsat_N;
            while (hi - lo > 1) {
                int mid = (lo + hi) / 2;
                auto edges = build_quad_ap_edges(mid, 4, c);
                auto cnf = build_2col_cnf(mid, edges, true);
                auto sr = solve_with_cadical_proof(cnf, false, 2000000);
                if (sr.status == SatStatus::SAT) { lo = mid; sat_N = mid; sat_col = decode_2col(mid, sr.model); }
                else if (sr.status == SatStatus::UNSAT) { hi = mid; unsat_N = mid; }
                else break;
            }
            auto edges = build_quad_ap_edges(unsat_N, 4, c);
            auto cnf = build_2col_cnf(unsat_N, edges, true);
            auto srp = solve_with_cadical_proof(cnf, true, 3000000);
            if (srp.status == SatStatus::UNSAT) {
                auto vr = Flat2WLVerifier::verify_drup(cnf, srp.drup, true);
                if (vr.verified_unsat && Flat2WLVerifier::verify_lrat(cnf, vr.trimmed_lrat)) {
                    lrat_steps = vr.trimmed_lrat_steps;
                    save_dimacs_cnf(OUT_DIR / (nm + "_N" + std::to_string(unsat_N) + ".cnf"), cnf);
                    save_text_drup(OUT_DIR / (nm + "_N" + std::to_string(unsat_N) + ".drup"), srp.drup);
                }
            }
        }
        std::cout << "  *** " << nm << ": sat_N=" << sat_N << " unsat_N=" << unsat_N
                  << " exact=" << ((unsat_N > 0 && sat_N + 1 == unsat_N) ? "YES" : "NO")
                  << " LRAT=" << lrat_steps << " ***\n" << std::flush;
        jf << "    {\"name\":\"" << nm << "\",\"coeff_b\":" << c
           << ",\"sat_N\":" << sat_N << ",\"unsat_N\":" << unsat_N
           << ",\"lrat_steps\":" << lrat_steps << ",\"witness\":" << col_to_json(sat_col)
           << "}" << (ci + 1 < c_list.size() ? "," : "") << "\n";
    }

    // 3B: Deep Climb & Closure Attempt on W_{a^2 + 3b^2}(3, 3) (currently LB >= 88!)
    std::cout << "\n--- 3B: Deep Climb & Exact Closure Attempt on W_{a^2 + 3b^2}(3, 3) (prev LB >= 88) ---\n";
    int q33_sat_N = 87, q33_unsat_N = -1;
    std::vector<uint8_t> q33_col;
    int64_t q33_lrat = 0;
    auto t3b = Clock::now();
    for (int cur = 88; cur <= 160 && elapsed_s(t3b) < 25.0; ++cur) {
        auto edges = build_quad_ap_edges(cur, 3, 3);
        auto tr = run_hyperedge_tabu_omp(cur, 3, edges, 1.5, 600000, 3300 + cur);
        if (tr.found && tr.direct_verified) {
            q33_sat_N = cur; q33_col = std::move(tr.coloring);
            std::cout << "  [SAT-TABU] W_{a^2+3b^2}(3,3) > " << cur << " [" << std::fixed << std::setprecision(2) << tr.seconds << "s]\n" << std::flush;
            continue;
        }
        auto cnf = build_rcol_cnf(cur, 3, edges, true);
        auto sr = solve_with_cadical_proof(cnf, false, 600000);
        if (sr.status == SatStatus::SAT) {
            auto col = decode_rcol(cur, 3, sr.model);
            if (direct_count_mono_hyperedges(edges, col) == 0) {
                q33_sat_N = cur; q33_col = std::move(col);
                std::cout << "  [SAT-CADICAL] W_{a^2+3b^2}(3,3) > " << cur << " [" << sr.seconds << "s]\n" << std::flush;
                continue;
            }
        } else if (sr.status == SatStatus::UNSAT) {
            q33_unsat_N = cur;
            auto srp = solve_with_cadical_proof(cnf, true, 1500000);
            if (srp.status == SatStatus::UNSAT) {
                auto vr = Flat2WLVerifier::verify_drup(cnf, srp.drup, true);
                if (vr.verified_unsat && Flat2WLVerifier::verify_lrat(cnf, vr.trimmed_lrat)) {
                    q33_lrat = vr.trimmed_lrat_steps;
                    save_dimacs_cnf(OUT_DIR / ("W_a2_3b2_3_3_N" + std::to_string(cur) + ".cnf"), cnf);
                    save_text_drup(OUT_DIR / ("W_a2_3b2_3_3_N" + std::to_string(cur) + ".drup"), srp.drup);
                    std::cout << "  *** EXACT CLOSURE! W_{a^2+3b^2}(3,3) == " << cur
                              << " (LRAT=" << q33_lrat << " steps!) ***\n" << std::flush;
                }
            }
            break;
        }
        std::cout << "  [STOP] W_{a^2+3b^2}(3,3) at N=" << cur << " (tabu best_bad=" << tr.best_bad << ", cadical=LIMIT)\n" << std::flush;
        break;
    }

    jf << "  ],\n  \"W_a2_3b2_3_3\": {\"sat_N\":" << q33_sat_N << ",\"unsat_N\":" << q33_unsat_N
       << ",\"lrat_steps\":" << q33_lrat << ",\"witness\":" << col_to_json(q33_col) << "},\n";

    // 3C: Complete Prime Spectra for Cyclic (4, 2) and Cyclic (3, 3) + Push Cyclic (5, 2) to p = 89!
    std::cout << "\n--- 3C: Complete Cyclic (4, 2) & (3, 3) Prime Spectra + Cyclic (5, 2) p=89 ---\n";
    jf << "  \"cyclic_spectra\": [\n";
    struct SpecJob { std::string label; int k; int r; std::vector<int> primes; };
    std::vector<SpecJob> jobs = {
        {"cyclic_4_2", 4, 2, {5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41}},
        {"cyclic_3_3", 3, 3, {5, 7, 11, 13, 17, 19, 23, 29}},
        {"cyclic_5_2_ext", 5, 2, {89, 97}},
    };
    bool first_sp = true;
    for (const auto& jb : jobs) {
        std::cout << "  [" << jb.label << "]:\n";
        for (int p : jb.primes) {
            auto edges = build_cyclic_kap_edges(p, jb.k);
            CnfFormula cnf = (jb.r == 2) ? build_2col_cnf(p, edges, false) : build_rcol_cnf(p, jb.r, edges, false);
            if (jb.r == 2) { cnf.clauses.push_back({-1}); cnf.clauses.push_back({2}); }
            else { cnf.clauses.push_back({1}); cnf.clauses.push_back({5}); } // AGL(1, p): col[0]=0, col[1]=1

            std::string status = "LIMIT";
            int64_t lrat = 0;
            std::vector<uint8_t> wit;
            if (jb.label == "cyclic_5_2_ext") {
                // Parallel OpenMP Cube-and-Conquer for p = 89, 97!
                auto sr = solve_cube_and_conquer_omp(cnf, 3);
                if (sr.status == SatStatus::SAT) {
                    status = "SAT"; wit = decode_2col(p, sr.model);
                } else if (sr.status == SatStatus::UNSAT) {
                    auto vr = Flat2WLVerifier::verify_drup(cnf, sr.drup, true);
                    if (vr.verified_unsat && Flat2WLVerifier::verify_lrat(cnf, vr.trimmed_lrat)) {
                        status = "UNSAT"; lrat = vr.trimmed_lrat_steps;
                        save_dimacs_cnf(OUT_DIR / ("cyclic52_p" + std::to_string(p) + ".cnf"), cnf);
                        save_text_drup(OUT_DIR / ("cyclic52_p" + std::to_string(p) + ".drup"), sr.drup);
                    }
                }
            } else {
                auto sr = solve_with_cadical_proof(cnf, true, 1500000);
                if (sr.status == SatStatus::SAT) {
                    status = "SAT";
                    wit = (jb.r == 2) ? decode_2col(p, sr.model) : decode_rcol(p, jb.r, sr.model);
                } else if (sr.status == SatStatus::UNSAT) {
                    auto vr = Flat2WLVerifier::verify_drup(cnf, sr.drup, true);
                    if (vr.verified_unsat && Flat2WLVerifier::verify_lrat(cnf, vr.trimmed_lrat)) {
                        status = "UNSAT"; lrat = vr.trimmed_lrat_steps;
                    }
                }
            }
            std::cout << "    p=" << std::setw(3) << p << ": " << std::setw(5) << status
                      << (lrat > 0 ? (" [LRAT=" + std::to_string(lrat) + "]") : "") << "\n" << std::flush;
            if (!first_sp) jf << ",\n";
            first_sp = false;
            jf << "    {\"label\":\"" << jb.label << "\",\"k\":" << jb.k << ",\"r\":" << jb.r
               << ",\"p\":" << p << ",\"status\":\"" << status << "\",\"lrat_steps\":" << lrat
               << ",\"witness\":" << col_to_json(wit) << "}";
        }
    }
    jf << "\n  ]\n}\n";
}

// ============================================================================
// MODULE 4: Span-Penalized 2D Tensor SOS R_{n^2}(2) & 6-Col Pure-Square W_{n^2}(2,6)
// ============================================================================

static void run_module_tensor_sos() {
    std::cout << "\n================ MODULE 4: Span-Penalized Pure-Square SOS Upper Bounds ================\n" << std::flush;
    fs::create_directories(OUT_DIR);

    // 4A: 6-Color Pure-Square Sarkozy W_{n^2}(2, 6) (prev <= 221,846)
    std::cout << "\n--- 4A: 6-Color Pure-Square Sarkozy W_{n^2}(2, 6) (prev <= 221,846) ---\n";
    int64_t best_sq6_ub = 221846;
    int best_sq6_K = 0;
    int64_t best_sq6_A0 = 0, best_sq6_M = 0;
    std::vector<std::pair<int, int64_t>> best_sq6_w;
    std::vector<int64_t> best_sq6_Q;

    for (int Dmax : {100, 120, 145}) {
        std::vector<int> sqs;
        for (int a = 1; a <= Dmax; ++a) sqs.push_back(a * a);
        int K_max = Dmax * Dmax;
        std::vector<std::vector<std::pair<int, double>>> basis(sqs.size());
        for (size_t i = 0; i < sqs.size(); ++i) basis[i].push_back({sqs[i], 1.0});

        for (double lam : {0.0, 0.03, 0.08, 0.16}) {
            std::vector<double> pen(sqs.size());
            for (size_t i = 0; i < sqs.size(); ++i) pen[i] = lam * static_cast<double>(sqs[i]) / static_cast<double>(K_max);
            auto opt = optimize_trig_weights_cutting_plane(basis, pen, K_max, 9);
            if (opt.true_a0 >= 0.199) continue; // need A0 / W_tot < 1/5 = 0.20 for 6 colors!

            const int64_t sc = 50000;
            std::vector<std::pair<int, int64_t>> nz;
            int64_t W_tot = 0, S_d = 0;
            int K_act = 0;
            for (size_t i = 0; i < sqs.size(); ++i) {
                int64_t wi = static_cast<int64_t>(std::llround(sc * opt.w[i]));
                if (wi > 0) {
                    nz.push_back({sqs[i], wi});
                    W_tot += wi;
                    S_d += static_cast<int64_t>(sqs[i]) * wi;
                    K_act = sqs[i];
                }
            }
            std::vector<int64_t> A_int(K_act + 1, 0);
            for (auto [d, wi] : nz) A_int[d] = wi; // A0 + sum w_d cos(d theta) >= 0 (exact MasterTransfer convention!)
            double tmin = eval_trig_min_fft(A_int, K_act);
            int64_t A0_min = static_cast<int64_t>(std::ceil(-tmin)) + 2;
            int64_t A0_max = (W_tot - 1) / 5;
            if (A0_min > A0_max) continue;
            int64_t A0_half = A0_min + std::max<int64_t>(1, (A0_max - A0_min) / 5);
            A_int[0] = A0_half;

            auto cert = certify_fejer_riesz_ntt(A_int, K_act);
            if (!cert.valid) continue;
            int64_t denom = W_tot - 5 * A0_half;
            int64_t ub = std::max<int64_t>(K_act, S_d / denom + 1);
            std::cout << "  [6-Col Sq] Dmax=" << Dmax << " lam=" << lam << " A0/W=" << std::fixed << std::setprecision(5)
                      << (static_cast<double>(A0_half) / W_tot) << " => W_{n^2}(2,6) <= " << ub << "\n" << std::flush;
            if (ub < best_sq6_ub) {
                best_sq6_ub = ub;
                best_sq6_K = K_act;
                best_sq6_A0 = A0_half;
                best_sq6_M = cert.M;
                best_sq6_w = std::move(nz);
                best_sq6_Q = std::move(cert.Q);
                std::cout << "  *** NEW 6-COLOR PURE-SQUARE RECORD: W_{n^2}(2, 6) <= " << best_sq6_ub << " (was 221,846!) ***\n" << std::flush;
            }
        }
    }

    // 4B: 2D Tensor-Product SOS Pure-Square Rectangles R_{n^2}(2) (prev <= 3,838,974 in CERT_09!)
    std::cout << "\n--- 4B: 2D Tensor-Product SOS R_{n^2}(2) (prev <= 3,838,974) ---\n";
    struct OneDSos {
        bool valid = false;
        int K = 0;
        int64_t A0 = 0, W_tot = 0, S_span = 0, M = 0;
        double gamma = 1.0;
        std::vector<std::array<int64_t, 4>> triples; // (a,b,c,w) for U
        std::vector<std::pair<int, int64_t>> steps;  // (d,w) for V
        std::vector<int64_t> Q;
    };

    std::vector<OneDSos> U_cands, V_cands;

    // Build span-penalized Pythagorean U candidates
    for (int Cmax : {145, 185, 225}) {
        std::map<int, int> sq_map;
        for (int k = 1; k <= Cmax; ++k) sq_map[k * k] = k;
        std::vector<std::array<int, 3>> trs;
        for (int a = 1; a <= Cmax; ++a)
            for (int b = a + 1; b <= Cmax; ++b) {
                auto it = sq_map.find(a * a + b * b);
                if (it != sq_map.end()) trs.push_back({a, b, it->second});
            }
        int K_max = Cmax * Cmax;
        std::vector<std::vector<std::pair<int, double>>> basis(trs.size());
        for (size_t i = 0; i < trs.size(); ++i) {
            basis[i].push_back({trs[i][0] * trs[i][0], 1.0 / 3.0});
            basis[i].push_back({trs[i][1] * trs[i][1], 1.0 / 3.0});
            basis[i].push_back({trs[i][2] * trs[i][2], 1.0 / 3.0});
        }
        for (double lam : {0.0, 0.04, 0.10}) {
            std::vector<double> pen(trs.size());
            for (size_t i = 0; i < trs.size(); ++i) pen[i] = lam * static_cast<double>(trs[i][2] * trs[i][2]) / static_cast<double>(K_max);
            auto opt = optimize_trig_weights_cutting_plane(basis, pen, K_max, 9);
            const int64_t sc = 50000;
            OneDSos u;
            int K_act = 0;
            for (size_t i = 0; i < trs.size(); ++i) {
                int64_t wi = static_cast<int64_t>(std::llround(sc * opt.w[i]));
                if (wi > 0) {
                    u.triples.push_back({trs[i][0], trs[i][1], trs[i][2], wi});
                    u.W_tot += wi;
                    u.S_span += wi * static_cast<int64_t>(trs[i][2]) * trs[i][2];
                    K_act = std::max(K_act, trs[i][2] * trs[i][2]);
                }
            }
            if (u.W_tot == 0) continue;
            // Exact CERT_09 / TensorRectAndFrobenius.lean convention:
            // A_int[d] sums triple weights over {a^2, b^2, c^2}, so W_U = sum_{h>=1} A_int[h] = 3 * sum(w_i),
            // and A_0 satisfies A_0 + sum_{h>=1} A_int[h] cos(h theta) >= 0 (gamma_U = A_0 / W_U).
            u.W_tot *= 3;
            std::vector<int64_t> A_int(K_act + 1, 0);
            for (const auto& t : u.triples) {
                A_int[t[0] * t[0]] += t[3];
                A_int[t[1] * t[1]] += t[3];
                A_int[t[2] * t[2]] += t[3];
            }
            double tmin = eval_trig_min_fft(A_int, K_act);
            int64_t A0_u = static_cast<int64_t>(std::ceil(-tmin * 1.003)) + std::max<int64_t>(2, u.W_tot / 500);
            A_int[0] = A0_u;
            auto cert = certify_fejer_riesz_ntt(A_int, K_act);
            if (!cert.valid) continue;
            u.valid = true; u.K = K_act; u.A0 = A0_u; u.M = cert.M; u.Q = std::move(cert.Q);
            u.gamma = static_cast<double>(u.A0) / static_cast<double>(u.W_tot);
            std::cout << "  [U Pyth] Cmax=" << Cmax << " lam=" << lam << " K_U=" << K_act
                      << " gamma_U=" << std::fixed << std::setprecision(5) << u.gamma << "\n" << std::flush;
            U_cands.push_back(std::move(u));
        }
    }

    // Build span-penalized Pure-Square V candidates
    for (int Smax : {140, 180, 220}) {
        std::vector<int> sqs;
        for (int a = 1; a <= Smax; ++a) sqs.push_back(a * a);
        int K_max = Smax * Smax;
        std::vector<std::vector<std::pair<int, double>>> basis(sqs.size());
        for (size_t i = 0; i < sqs.size(); ++i) basis[i].push_back({sqs[i], 1.0});
        for (double lam : {0.0, 0.04, 0.10}) {
            std::vector<double> pen(sqs.size());
            for (size_t i = 0; i < sqs.size(); ++i) pen[i] = lam * static_cast<double>(sqs[i]) / static_cast<double>(K_max);
            auto opt = optimize_trig_weights_cutting_plane(basis, pen, K_max, 9);
            const int64_t sc = 50000;
            OneDSos v;
            int K_act = 0;
            for (size_t i = 0; i < sqs.size(); ++i) {
                int64_t wi = static_cast<int64_t>(std::llround(sc * opt.w[i]));
                if (wi > 0) {
                    v.steps.push_back({sqs[i], wi});
                    v.W_tot += wi;
                    v.S_span += wi * static_cast<int64_t>(sqs[i]);
                    K_act = sqs[i];
                }
            }
            if (v.W_tot == 0) continue;
            std::vector<int64_t> A_int(K_act + 1, 0);
            for (auto [d, wi] : v.steps) A_int[d] = wi;
            double tmin = eval_trig_min_fft(A_int, K_act);
            int64_t A0_v = static_cast<int64_t>(std::ceil(-tmin * 1.004)) + 2;
            A_int[0] = A0_v;
            auto cert = certify_fejer_riesz_ntt(A_int, K_act);
            if (!cert.valid) continue;
            v.valid = true; v.K = K_act; v.A0 = A0_v; v.M = cert.M; v.Q = std::move(cert.Q);
            v.gamma = static_cast<double>(v.A0) / static_cast<double>(v.W_tot);
            std::cout << "  [V Sq  ] Smax=" << Smax << " lam=" << lam << " K_V=" << K_act
                      << " gamma_V=" << std::fixed << std::setprecision(5) << v.gamma << "\n" << std::flush;
            V_cands.push_back(std::move(v));
        }
    }

    // Evaluate all (U, V) tensor pairs with exact Lean 4 Theorem 65 integer formula!
    int64_t best_R_ub = 3838974;
    int best_ui = -1, best_vi = -1;
    for (int ui = 0; ui < static_cast<int>(U_cands.size()); ++ui) {
        const auto& u = U_cands[ui];
        for (int vi = 0; vi < static_cast<int>(V_cands.size()); ++vi) {
            const auto& v = V_cands[vi];
            __int128 Wu = u.W_tot, Wv = v.W_tot, Au = u.A0, Av = v.A0;
            __int128 denom = 6 * (Wu - Au) * (Wv - Av) - 4 * Wu * Wv;
            if (denom <= 0) continue;
            __int128 numer = 36 * Wv * static_cast<__int128>(u.S_span) + 8 * Wu * static_cast<__int128>(v.S_span);
            int64_t R_ub = std::max<int64_t>({static_cast<int64_t>(u.K), static_cast<int64_t>(v.K), static_cast<int64_t>(numer / denom) + 1});
            if (R_ub < best_R_ub) {
                best_R_ub = R_ub; best_ui = ui; best_vi = vi;
                std::cout << "  *** NEW 2D TENSOR SOS RECORD! R_{n^2}(2) <= " << best_R_ub
                          << " (was 3,838,974! K_U=" << u.K << ", K_V=" << v.K
                          << ", prod=" << std::setprecision(5) << ((1.0 - u.gamma) * (1.0 - v.gamma)) << ") ***\n" << std::flush;
            }
        }
    }

    // Export Tensor SOS & 6-col SOS results
    std::ofstream jf(OUT_DIR / "tensor_sos_results.json");
    jf << "{\n  \"puresq_6col\": {\"prev_ub\":221846,\"new_ub\":" << best_sq6_ub
       << ",\"K\":" << best_sq6_K << ",\"A0_half\":" << best_sq6_A0 << ",\"M\":" << best_sq6_M
       << ",\"weights\":[";
    for (size_t i = 0; i < best_sq6_w.size(); ++i) jf << (i ? "," : "") << "[" << best_sq6_w[i].first << "," << best_sq6_w[i].second << "]";
    jf << "],\"Q\":[";
    for (size_t i = 0; i < best_sq6_Q.size(); ++i) jf << (i ? "," : "") << best_sq6_Q[i];
    jf << "]},\n  \"rect_2d_tensor_sos\": {\"prev_ub\":3838974,\"new_ub\":" << best_R_ub;
    if (best_ui >= 0 && best_vi >= 0) {
        const auto& u = U_cands[best_ui];
        const auto& v = V_cands[best_vi];
        jf << ",\"U\":{\"K\":" << u.K << ",\"A0\":" << u.A0 << ",\"W_tot\":" << u.W_tot
           << ",\"S_span\":" << u.S_span << ",\"M\":" << u.M << ",\"triples\":[";
        for (size_t i = 0; i < u.triples.size(); ++i) {
            if (i) jf << ",";
            jf << "[" << u.triples[i][0] << "," << u.triples[i][1] << "," << u.triples[i][2] << "," << u.triples[i][3] << "]";
        }
        jf << "],\"Q\":[";
        for (size_t i = 0; i < u.Q.size(); ++i) jf << (i ? "," : "") << u.Q[i];
        jf << "]},\"V\":{\"K\":" << v.K << ",\"A0\":" << v.A0 << ",\"W_tot\":" << v.W_tot
           << ",\"S_span\":" << v.S_span << ",\"M\":" << v.M << ",\"steps\":[";
        for (size_t i = 0; i < v.steps.size(); ++i) jf << (i ? "," : "") << "[" << v.steps[i].first << "," << v.steps[i].second << "]";
        jf << "],\"Q\":[";
        for (size_t i = 0; i < v.Q.size(); ++i) jf << (i ? "," : "") << v.Q[i];
        jf << "]}";
    }
    jf << "}\n}\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "all";
    auto t0 = Clock::now();
    std::cout << "======================================================================\n";
    std::cout << "  RESEARCH PUSH V2: NEW THEORY + C++20/AVX-512/NTT/CaDiCaL CAMPAIGNS\n";
    std::cout << "======================================================================\n";
    if (mode == "all" || mode == "potts33")    run_module_potts33();
    if (mode == "all" || mode == "lifts")      run_module_lifts();
    if (mode == "all" || mode == "exact_drup") run_module_exact_drup();
    if (mode == "all" || mode == "tensor_sos") run_module_tensor_sos();
    std::cout << "\n======================================================================\n";
    std::cout << "  ALL MODULES DONE in " << std::fixed << std::setprecision(2) << elapsed_s(t0) << "s.\n";
    std::cout << "======================================================================\n";
    return 0;
}
