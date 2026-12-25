#include "accel/cuda_ptx_driver.hpp"
#include "accel/exact_arith.hpp"
#include "accel/sat_sym_bdrup.hpp"
#include "accel/sdp_admm_rounder.hpp"
#include "accel/simd_bitsearch.hpp"
#include "accel/sos_farkas_cert.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace accel;
namespace fs = std::filesystem;

static const fs::path RESULTS_DIR = "campaigns/results";

static bool has_quad_rep(int n, int coeff_b) {
    if (n <= 0) return false;
    for (int b = 0; coeff_b * b * b <= n; ++b) {
        int rem = n - coeff_b * b * b;
        int a = static_cast<int>(std::sqrt(static_cast<double>(rem)));
        while (a * a < rem) ++a;
        while (a * a > rem) --a;
        if (a * a == rem) return true;
    }
    return false;
}

static bool is_prime_i(int n) {
    if (n < 2) return false;
    for (int d = 2; d * d <= n; ++d) if (n % d == 0) return false;
    return true;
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

// Fast flat-CSR OpenMP tabu solver on arbitrary hyperedges (N vertices, r colors)
static VdwTabuResult run_hyperedge_tabu_omp(
    int N, int r,
    const std::vector<std::vector<int>>& edges,
    double max_seconds,
    int64_t max_steps_per_thread = 600000,
    uint64_t base_seed = 1337) {
    auto t0 = std::chrono::steady_clock::now();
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
        if (rng == 0) rng = 987654321ULL + tid;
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
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= max_seconds) break;
            if (restarts > 0) {
                col = best;
                int pert = std::max(2, N / 25);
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
            while (!bad_list.empty() && stale < 40000 && steps < max_steps_per_thread) {
                if ((steps & 255) == 0) {
                    if (found.load(std::memory_order_relaxed)) break;
                    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= max_seconds) break;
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
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (res.best_bad == 0) {
        res.found = true;
        res.direct_verified = (direct_count_mono_hyperedges(edges, res.coloring) == 0);
    }
    return res;
}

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

// 2-color compact CNF (1 var per vertex, col[0]=0 unit clause {1})
static CnfFormula build_2col_hyperedge_cnf(int N, const std::vector<std::vector<int>>& edges, bool sym_first = true) {
    CnfFormula f;
    f.num_vars = N;
    if (sym_first && N > 0) f.clauses.push_back({1});
    for (const auto& e : edges) {
        std::vector<int32_t> pos, neg;
        pos.reserve(e.size()); neg.reserve(e.size());
        for (int v : e) { pos.push_back(v + 1); neg.push_back(-(v + 1)); }
        f.clauses.push_back(std::move(pos));
        f.clauses.push_back(std::move(neg));
    }
    return f;
}

// r-color one-hot CNF with RGS symmetry breaking
static CnfFormula build_rcol_hyperedge_cnf(int N, int r, const std::vector<std::vector<int>>& edges, bool sym_rgs = true) {
    CnfFormula f;
    auto vid = [&](int v, int c) -> int32_t { return static_cast<int32_t>(v * r + c + 1); };
    int top_id = N * r;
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
        // WLOG vertex 0 gets color 0, and vertex 1 gets color 0 or 1 (for r >= 3)
        f.clauses.push_back({vid(0, 0)});
        if (N >= 2 && r >= 3) {
            for (int c = 2; c < r; ++c) f.clauses.push_back({-vid(1, c)});
        }
    }
    f.num_vars = top_id;
    return f;
}

static std::vector<uint8_t> decode_2col_model(int N, const std::vector<int32_t>& model) {
    std::vector<uint8_t> col(N, 0);
    for (int i = 0; i < N && i < static_cast<int>(model.size()); ++i) {
        col[i] = (model[i] > 0) ? 1 : 0;
    }
    return col;
}

static std::vector<uint8_t> decode_rcol_model(int N, int r, const std::vector<int32_t>& model) {
    std::vector<uint8_t> col(N, 0);
    for (int v = 0; v < N; ++v) {
        for (int c = 0; c < r; ++c) {
            int idx = v * r + c;
            if (idx < static_cast<int>(model.size()) && model[idx] > 0) {
                col[v] = static_cast<uint8_t>(c);
                break;
            }
        }
    }
    return col;
}

static std::string col_to_json_array(const std::vector<uint8_t>& col) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < col.size(); ++i) {
        if (i) ss << ",";
        ss << static_cast<int>(col[i]);
    }
    ss << "]";
    return ss.str();
}

// ============================================================================
// CAMPAIGN 1: Quadratic-Form (4, 2) Exact SAT/DRUP + Weighted Zero-Fourier Cliques
// ============================================================================

static int64_t eval_clique_bound_exact(
    const std::vector<int>& A, const std::vector<int64_t>& q,
    int64_t W_ker, int64_t B_ker, int64_t E_ker, int64_t L_span) {
    const int m = static_cast<int>(A.size());
    __int128 sum_q = 0, sum_q2 = 0;
    for (int i = 0; i < m; ++i) {
        sum_q += q[i];
        sum_q2 += static_cast<__int128>(q[i]) * q[i];
    }
    __int128 two_sum_qq = sum_q * sum_q - sum_q2;
    __int128 den = static_cast<__int128>(B_ker) * two_sum_qq - static_cast<__int128>(W_ker) * sum_q2;
    if (den <= 0) return std::numeric_limits<int64_t>::max();
    __int128 pair_sum = 0;
    for (int i = 0; i < m; ++i)
        for (int j = i + 1; j < m; ++j)
            pair_sum += static_cast<__int128>(q[i]) * q[j] * (A[j] - A[i]);
    __int128 num = static_cast<__int128>(2) * E_ker * pair_sum;
    int64_t b1 = L_span * (A.back() - A.front()) + 1;
    int64_t b2 = static_cast<int64_t>(num / den) + 1;
    return std::max(b1, b2);
}

static std::vector<int64_t> optimize_clique_weights(
    const std::vector<int>& A, int64_t W_ker, int64_t B_ker, int64_t E_ker, int64_t L_span) {
    const int m = static_cast<int>(A.size());
    std::vector<int64_t> q(m, 10);
    int64_t best = eval_clique_bound_exact(A, q, W_ker, B_ker, E_ker, L_span);
    // Symmetric vertex weights (center heavier than endpoints) coordinate descent
    for (int pass = 0; pass < 40; ++pass) {
        bool improved = false;
        for (int i = 0; i < m; ++i) {
            for (int delta : {-3, -1, 1, 3, 7}) {
                int64_t nq = q[i] + delta;
                if (nq < 1 || nq > 400) continue;
                int64_t old = q[i];
                q[i] = nq;
                int64_t val = eval_clique_bound_exact(A, q, W_ker, B_ker, E_ker, L_span);
                if (val < best) { best = val; improved = true; }
                else q[i] = old;
            }
        }
        if (!improved) break;
    }
    int64_t g = q[0];
    for (int i = 1; i < m; ++i) g = std::gcd(g, q[i]);
    if (g > 1) for (auto& v : q) v /= g;
    return q;
}

static void run_campaign_quad42() {
    std::cout << "\n================ CAMPAIGN 1: Quadratic-Form (4, 2) Exact SAT/DRUP + Cliques ================\n";
    fs::create_directories(RESULTS_DIR);

    struct Quad42Case {
        std::string name;
        int coeff_b;
        int64_t prev_ub;
        int64_t E_ker;
        int64_t L_span;
    };
    const std::vector<Quad42Case> cases = {
        {"W_sum2sq_4_2", 1, 85091, 52, 6},
        {"W_a2_2b2_4_2", 2, 111627, 52, 6},
        {"W_a2_3b2_4_2", 3, 302410, 124, 12},
    };

    std::ofstream jf(RESULTS_DIR / "quad42_results.json");
    jf << "{\n  \"campaign\": \"quad42_exact_and_cliques\",\n  \"results\": [\n";

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        std::cout << "\n--- Target: " << tc.name << " (a^2 + " << tc.coeff_b << "b^2, prev UB <= " << tc.prev_ub << ") ---\n";

        // Part 1A: Exact SAT / DRUP probe!
        int best_sat_N = 0;
        std::vector<uint8_t> best_sat_col;
        int best_unsat_N = -1;
        DrupProof best_unsat_drup;
        CnfFormula best_unsat_cnf;
        int64_t best_lrat_steps = 0;

        // First bracket with fast CaDiCaL probes (conflict cap 1,200,000)
        std::vector<int> probes = (tc.coeff_b == 2)
            ? std::vector<int>{140, 160}
            : std::vector<int>{300, 360, 440, 540, 680, 850, 1100, 1400};
        for (int N : probes) {
            auto edges = build_quad_ap_edges(N, 4, tc.coeff_b);
            auto cnf = build_2col_hyperedge_cnf(N, edges, true);
            auto sr = solve_with_cadical_proof(cnf, false, 1200000);
            std::cout << "  Probe N=" << N << " (edges=" << edges.size() << "): "
                      << (sr.status == SatStatus::SAT ? "SAT" : (sr.status == SatStatus::UNSAT ? "UNSAT" : "LIMIT"))
                      << " [" << std::fixed << std::setprecision(3) << sr.seconds << "s]\n" << std::flush;
            if (sr.status == SatStatus::SAT) {
                auto col = decode_2col_model(N, sr.model);
                if (direct_count_mono_hyperedges(edges, col) == 0) {
                    best_sat_N = N;
                    best_sat_col = std::move(col);
                }
            } else if (sr.status == SatStatus::UNSAT) {
                best_unsat_N = N;
                break;
            } else {
                break;
            }
        }

        // If bracketed [best_sat_N, best_unsat_N], binary search to EXACT threshold!
        if (best_unsat_N > 0) {
            int lo = best_sat_N;
            int hi = best_unsat_N;
            while (hi - lo > 1) {
                int mid = (lo + hi) / 2;
                auto edges = build_quad_ap_edges(mid, 4, tc.coeff_b);
                auto cnf = build_2col_hyperedge_cnf(mid, edges, true);
                auto sr = solve_with_cadical_proof(cnf, false, 3000000);
                std::cout << "  BinSearch N=" << mid << ": "
                          << (sr.status == SatStatus::SAT ? "SAT" : (sr.status == SatStatus::UNSAT ? "UNSAT" : "LIMIT"))
                          << " [" << sr.seconds << "s]\n" << std::flush;
                if (sr.status == SatStatus::SAT) {
                    auto col = decode_2col_model(mid, sr.model);
                    if (direct_count_mono_hyperedges(edges, col) == 0) {
                        lo = mid;
                        best_sat_N = mid;
                        best_sat_col = std::move(col);
                    }
                } else if (sr.status == SatStatus::UNSAT) {
                    hi = mid;
                    best_unsat_N = mid;
                } else {
                    break;
                }
            }
            // Generate & verify complete DRUP + trimmed LRAT proof at best_unsat_N!
            auto edges = build_quad_ap_edges(best_unsat_N, 4, tc.coeff_b);
            best_unsat_cnf = build_2col_hyperedge_cnf(best_unsat_N, edges, true);
            auto sr_proof = solve_with_cadical_proof(best_unsat_cnf, true, 5000000);
            if (sr_proof.status == SatStatus::UNSAT) {
                auto vr = Flat2WLVerifier::verify_drup(best_unsat_cnf, sr_proof.drup, true);
                bool lok = vr.verified_unsat && Flat2WLVerifier::verify_lrat(best_unsat_cnf, vr.trimmed_lrat);
                if (lok) {
                    best_unsat_drup = std::move(sr_proof.drup);
                    best_lrat_steps = vr.trimmed_lrat_steps;
                    save_dimacs_cnf(RESULTS_DIR / (tc.name + "_N" + std::to_string(best_unsat_N) + ".cnf"), best_unsat_cnf);
                    save_text_drup(RESULTS_DIR / (tc.name + "_N" + std::to_string(best_unsat_N) + ".drup"), best_unsat_drup);
                    std::cout << "  *** BREAKTHROUGH! " << tc.name << (best_sat_N + 1 == best_unsat_N ? " == " : " <= ")
                              << best_unsat_N << " (was <= " << tc.prev_ub << "!) | DRUP=" << vr.rup_steps_checked
                              << " -> LRAT=" << best_lrat_steps << " verified! ***\n";
                }
            }
        }

        // Also run a fast 16T Flat-CSR Tabu climb past best_sat_N if not yet closed UNSAT
        if (best_unsat_N < 0 && best_sat_N > 0) {
            int cur = best_sat_N + 40;
            for (int tries = 0; tries < 6; ++tries) {
                auto edges = build_quad_ap_edges(cur, 4, tc.coeff_b);
                auto tr = run_hyperedge_tabu_omp(cur, 2, edges, 2.5, 600000, 1420 + cur);
                if (tr.found && tr.direct_verified) {
                    best_sat_N = cur;
                    best_sat_col = std::move(tr.coloring);
                    std::cout << "  [TABU-CLIMB] " << tc.name << " > " << cur << " (0 mono) [" << tr.seconds << "s]\n" << std::flush;
                    cur += 40;
                } else {
                    break;
                }
            }
        }

        // Part 1B: Also run fast bitset clique search over [0..1600] for stronger zero-Fourier clique!
        const int Smax = (tc.coeff_b == 3) ? 1600 : 1200;
        const int W = (Smax + 64) / 64;
        std::vector<std::vector<uint64_t>> adj(Smax + 1, std::vector<uint64_t>(W, 0));
        for (int u = 0; u <= Smax; ++u) {
            for (int v = u + 1; v <= Smax; ++v) {
                if (has_quad_rep(v - u, tc.coeff_b)) {
                    adj[u][v >> 6] |= (1ULL << (v & 63));
                    adj[v][u >> 6] |= (1ULL << (u & 63));
                }
            }
        }
        int64_t best_clique_ub = tc.prev_ub;
        std::vector<int> best_clique_A;
        std::vector<int64_t> best_clique_q;
        auto cl_t0 = std::chrono::steady_clock::now();
        std::vector<int> cur_cl = {0};
        std::vector<uint64_t> init_cand = adj[0];

        auto popc_vec = [&](const std::vector<uint64_t>& bs) {
            int c = 0; for (uint64_t w : bs) c += std::popcount(w); return c;
        };
        int nodes = 0;
        auto dfs_cl = [&](auto&& self, const std::vector<uint64_t>& cand) -> void {
            if (++nodes > 400000) return;
            if ((nodes & 4095) == 0 &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - cl_t0).count() > 2.5) return;
            int m = static_cast<int>(cur_cl.size());
            if (m >= 13) {
                std::vector<int64_t> qu(m, 1);
                int64_t ub0 = eval_clique_bound_exact(cur_cl, qu, 11, 1, tc.E_ker, tc.L_span);
                if (ub0 < best_clique_ub * 2) {
                    auto qopt = optimize_clique_weights(cur_cl, 11, 1, tc.E_ker, tc.L_span);
                    int64_t ub = eval_clique_bound_exact(cur_cl, qopt, 11, 1, tc.E_ker, tc.L_span);
                    if (ub < best_clique_ub) {
                        best_clique_ub = ub;
                        best_clique_A = cur_cl;
                        best_clique_q = std::move(qopt);
                    }
                }
            }
            if (m >= 22) return;
            int rem_cnt = popc_vec(cand);
            if (m + rem_cnt < 13) return;
            std::vector<uint64_t> rem = cand;
            for (int w = 0; w < W; ++w) {
                while (rem[w]) {
                    int v = (w << 6) + std::countr_zero(rem[w]);
                    rem[w] &= (rem[w] - 1ULL);
                    if (v > Smax) break;
                    // Prune if L_span * v already >= best_clique_ub
                    if (tc.L_span * v + 1 >= best_clique_ub) return;
                    std::vector<uint64_t> nxt(W);
                    int cnt_nxt = 0;
                    for (int k = 0; k < W; ++k) {
                        nxt[k] = rem[k] & adj[v][k];
                        cnt_nxt += std::popcount(nxt[k]);
                    }
                    if (m + 1 + cnt_nxt < 13) continue;
                    cur_cl.push_back(v);
                    self(self, nxt);
                    cur_cl.pop_back();
                }
            }
        };
        dfs_cl(dfs_cl, init_cand);

        std::cout << "  Clique search best zero-Fourier UB: " << best_clique_ub
                  << " (prev " << tc.prev_ub << ", m=" << best_clique_A.size() << ")\n";

        jf << "    {\n"
           << "      \"name\": \"" << tc.name << "\",\n"
           << "      \"coeff_b\": " << tc.coeff_b << ",\n"
           << "      \"prev_ub\": " << tc.prev_ub << ",\n"
           << "      \"sat_lb_N\": " << best_sat_N << ",\n"
           << "      \"sat_witness\": " << col_to_json_array(best_sat_col) << ",\n"
           << "      \"unsat_ub_N\": " << best_unsat_N << ",\n"
           << "      \"exact_closed\": " << ((best_unsat_N > 0 && best_sat_N + 1 == best_unsat_N) ? "true" : "false") << ",\n"
           << "      \"cnf_file\": \"" << (best_unsat_N > 0 ? (tc.name + "_N" + std::to_string(best_unsat_N) + ".cnf") : "") << "\",\n"
           << "      \"drup_file\": \"" << (best_unsat_N > 0 ? (tc.name + "_N" + std::to_string(best_unsat_N) + ".drup") : "") << "\",\n"
           << "      \"trimmed_lrat_steps\": " << best_lrat_steps << ",\n"
           << "      \"best_clique_ub\": " << best_clique_ub << ",\n"
           << "      \"E_ker\": " << tc.E_ker << ",\n"
           << "      \"L_span\": " << tc.L_span << ",\n"
           << "      \"clique_A\": [";
        for (size_t k = 0; k < best_clique_A.size(); ++k) jf << (k ? "," : "") << best_clique_A[k];
        jf << "],\n      \"clique_q\": [";
        for (size_t k = 0; k < best_clique_q.size(); ++k) jf << (k ? "," : "") << best_clique_q[k];
        jf << "]\n    }" << (ci + 1 < cases.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
}

// ============================================================================
// CAMPAIGN 2: Quadratic-Form (3, 3) Exact SAT/Tabu Climb + Bigger 3-Color Potts DFS
// ============================================================================

struct PottsKernelEval {
    int m = 0, L = 0;
    int64_t num_colorings = 0;
    int64_t W_ker = 0;
    int64_t B = 0;
    int64_t E_ker = 0;
    double beta = 0.0;
    double seconds = 0.0;
};

// OpenMP parallel exact exhaustive 3-color Potts DFS on V = [0..m-1] for steps in a^2 + coeff_b * b^2
// Uniform pair weights w_uv = 1 on all pairs u < v (or weighted). Computes exact -B = max_potts!
static PottsKernelEval eval_3col_potts_kernel_omp(int m, int coeff_b) {
    auto t0 = std::chrono::steady_clock::now();
    PottsKernelEval out;
    out.m = m;
    out.L = m - 1;
    out.W_ker = static_cast<int64_t>(m) * (m - 1) / 2;

    std::vector<std::vector<std::pair<int, int>>> triples_at(m);
    for (int ic = 0; ic < m; ++ic) {
        for (int ib = 0; ib < ic; ++ib) {
            int d = ic - ib;
            int ia = ib - d;
            if (ia >= 0 && has_quad_rep(d, coeff_b)) {
                triples_at[ic].push_back({ia, ib});
            }
        }
    }

    // Parallelize across valid prefixes of length split_k = min(6, m)
    const int split_k = std::min(6, m);
    struct Prefix {
        uint8_t c[8];
        bool seen1;
        int64_t match3;
    };
    std::vector<Prefix> prefixes;
    {
        uint8_t c[16] = {};
        auto gen_pref = [&](auto&& self, int i, bool seen1, int64_t m3) -> void {
            if (i == split_k) {
                Prefix pf;
                std::copy(c, c + split_k, pf.c);
                pf.seen1 = seen1;
                pf.match3 = m3;
                prefixes.push_back(pf);
                return;
            }
            int lim = seen1 ? 3 : 2;
            for (int col = 0; col < lim; ++col) {
                bool bad = false;
                for (auto [a, b] : triples_at[i]) {
                    if (c[a] == col && c[b] == col) { bad = true; break; }
                }
                if (bad) continue;
                c[i] = static_cast<uint8_t>(col);
                int64_t add3 = 0;
                for (int u = 0; u < i; ++u) if (c[u] == col) add3 += 3;
                self(self, i + 1, seen1 || (col == 1), m3 + add3);
            }
        };
        c[0] = 0;
        gen_pref(gen_pref, 1, false, 0);
    }

    int64_t total_cols = 0;
    int64_t global_max_match3 = -1000000000LL;

    #pragma omp parallel for schedule(dynamic) reduction(+:total_cols) reduction(max:global_max_match3)
    for (size_t pi = 0; pi < prefixes.size(); ++pi) {
        uint8_t c[32] = {};
        int cnt_col[3] = {0, 0, 0};
        for (int i = 0; i < split_k; ++i) {
            c[i] = prefixes[pi].c[i];
            ++cnt_col[c[i]];
        }
        int64_t loc_cnt = 0;
        int64_t loc_max = -1000000000LL;
        auto dfs = [&](auto&& self, int i, bool seen1, int64_t m3) -> void {
            if (i == m) {
                ++loc_cnt;
                if (m3 > loc_max) loc_max = m3;
                return;
            }
            int lim = seen1 ? 3 : 2;
            const auto& ti = triples_at[i];
            for (int col = 0; col < lim; ++col) {
                bool bad = false;
                for (const auto& ab : ti) {
                    if (c[ab.first] == col && c[ab.second] == col) { bad = true; break; }
                }
                if (bad) continue;
                c[i] = static_cast<uint8_t>(col);
                int64_t add3 = 3LL * cnt_col[col];
                ++cnt_col[col];
                self(self, i + 1, seen1 || (col == 1), m3 + add3);
                --cnt_col[col];
            }
        };
        dfs(dfs, split_k, prefixes[pi].seen1, prefixes[pi].match3);
        total_cols += loc_cnt;
        if (loc_max > global_max_match3) global_max_match3 = loc_max;
    }

    out.num_colorings = total_cols;
    int64_t max_potts = -out.W_ker + global_max_match3;
    out.B = -max_potts;
    out.beta = static_cast<double>(out.B) / static_cast<double>(2 * out.W_ker);
    int64_t e_sum = 0;
    for (int h = 1; h <= out.L; ++h) {
        int64_t ch = m - h;
        e_sum += 2LL * (out.L - h) * ch;
    }
    out.E_ker = out.B * out.L + e_sum;
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

static void run_campaign_quad33() {
    std::cout << "\n================ CAMPAIGN 2: Quadratic-Form (3, 3) Exact Climb + Potts DFS ================\n";
    fs::create_directories(RESULTS_DIR);

    struct Q33Case {
        std::string name;
        int coeff_b;
        int start_N;
        int prev_lb;
        int64_t prev_ub;
    };
    const std::vector<Q33Case> cases = {
        {"W_a2_3b2_3_3", 3, 87, 87, 3052563},
        {"W_sum2sq_3_3", 1, 181, 181, 107471310},
    };

    std::ofstream jf(RESULTS_DIR / "quad33_results.json");
    jf << "{\n  \"campaign\": \"quad33_attack\",\n  \"results\": [\n";

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        std::cout << "\n--- Target: " << tc.name << " (prev [" << tc.prev_lb << ", " << tc.prev_ub << "]) ---\n";

        int best_sat_N = tc.prev_lb - 1;
        std::vector<uint8_t> best_sat_col;
        int unsat_N = -1;
        int64_t lrat_steps = 0;

        // Climb lower bound step-by-step with 16T Flat-CSR Tabu (no 30s CaDiCaL stall!)
        int cur_N = tc.start_N;
        int step = (tc.coeff_b == 3) ? 1 : 2;
        auto t_start = std::chrono::steady_clock::now();

        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() < 22.0) {
            auto edges = build_quad_ap_edges(cur_N, 3, tc.coeff_b);
            auto tr = run_hyperedge_tabu_omp(cur_N, 3, edges, 3.0, 900000, 777 + cur_N);
            if (tr.found && tr.direct_verified) {
                best_sat_N = cur_N;
                best_sat_col = std::move(tr.coloring);
                std::cout << "  [SAT-TABU] " << tc.name << " > " << cur_N
                          << " (0 mono / " << edges.size() << " 3-APs) [" << std::fixed << std::setprecision(2) << tr.seconds << "s]\n" << std::flush;
                cur_N += step;
            } else if (step > 1) {
                cur_N = best_sat_N + 1;
                step = 1;
            } else {
                // One quick CaDiCaL probe (120k conflicts ~ 3s) at the sticking point
                auto cnf = build_rcol_hyperedge_cnf(cur_N, 3, edges, true);
                auto sr = solve_with_cadical_proof(cnf, false, 120000);
                std::cout << "  [STOP] N=" << cur_N << ": tabu best_bad=" << tr.best_bad
                          << " cadical=" << (sr.status == SatStatus::SAT ? "SAT" : (sr.status == SatStatus::UNSAT ? "UNSAT" : "LIMIT"))
                          << " [" << sr.seconds << "s]\n" << std::flush;
                if (sr.status == SatStatus::SAT) {
                    auto col = decode_rcol_model(cur_N, 3, sr.model);
                    if (direct_count_mono_hyperedges(edges, col) == 0) {
                        best_sat_N = cur_N;
                        best_sat_col = std::move(col);
                        cur_N += 1;
                        continue;
                    }
                } else if (sr.status == SatStatus::UNSAT) {
                    unsat_N = cur_N;
                    auto srp = solve_with_cadical_proof(cnf, true, 500000);
                    if (srp.status == SatStatus::UNSAT) {
                        auto vr = Flat2WLVerifier::verify_drup(cnf, srp.drup, true);
                        if (vr.verified_unsat && Flat2WLVerifier::verify_lrat(cnf, vr.trimmed_lrat)) {
                            lrat_steps = vr.trimmed_lrat_steps;
                            save_dimacs_cnf(RESULTS_DIR / (tc.name + "_N" + std::to_string(unsat_N) + ".cnf"), cnf);
                            save_text_drup(RESULTS_DIR / (tc.name + "_N" + std::to_string(unsat_N) + ".drup"), srp.drup);
                        }
                    }
                }
                break;
            }
        }

        // Part 2B: Evaluate exact m=19..21 3-color Potts kernel DFS in OpenMP C++20!
        std::cout << "  [POTTS-DFS] Testing exact uniform-pair 3-color Potts kernels for a^2+" << tc.coeff_b << "b^2:\n";
        int best_km = 0;
        PottsKernelEval best_ke;
        for (int m_try : {18, 19, 20}) {
            auto ke = eval_3col_potts_kernel_omp(m_try, tc.coeff_b);
            std::cout << "    m=" << m_try << ": cols=" << ke.num_colorings
                      << " B=" << ke.B << "/" << (2 * ke.W_ker)
                      << " (beta=" << std::setprecision(5) << ke.beta << ") [" << ke.seconds << "s]\n" << std::flush;
            if (ke.beta > best_ke.beta) { best_ke = ke; best_km = m_try; }
        }

        jf << "    {\n"
           << "      \"name\": \"" << tc.name << "\",\n"
           << "      \"coeff_b\": " << tc.coeff_b << ",\n"
           << "      \"prev_lb\": " << tc.prev_lb << ",\n"
           << "      \"new_lb\": " << (best_sat_N + 1) << ",\n"
           << "      \"witness_N\": " << best_sat_N << ",\n"
           << "      \"witness\": " << col_to_json_array(best_sat_col) << ",\n"
           << "      \"unsat_ub\": " << unsat_N << ",\n"
           << "      \"trimmed_lrat_steps\": " << lrat_steps << ",\n"
           << "      \"potts_best_m\": " << best_km << ",\n"
           << "      \"potts_B\": " << best_ke.B << ",\n"
           << "      \"potts_W_ker\": " << best_ke.W_ker << ",\n"
           << "      \"potts_num_colorings\": " << best_ke.num_colorings << "\n"
           << "    }" << (ci + 1 < cases.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
}

// ============================================================================
// CAMPAIGN 3: Cyclic (5, 2) Prime Revival Spectrum Beyond p = 17
// ============================================================================

static std::vector<std::vector<int>> build_cyclic_5ap_edges(int p) {
    std::set<std::vector<int>> uniq;
    for (int d = 1; d <= (p - 1) / 2; ++d) {
        for (int u = 0; u < p; ++u) {
            std::vector<int> e(5);
            for (int j = 0; j < 5; ++j) e[j] = (u + j * d) % p;
            std::sort(e.begin(), e.end());
            e.erase(std::unique(e.begin(), e.end()), e.end());
            if (e.size() == 5) uniq.insert(std::move(e));
        }
    }
    return std::vector<std::vector<int>>(uniq.begin(), uniq.end());
}

static void run_campaign_cyclic52_primes() {
    std::cout << "\n================ CAMPAIGN 3: Cyclic (5, 2) Complete Prime Spectrum p in [17, 179] ================\n";
    fs::create_directories(RESULTS_DIR);

    struct PrimeEntry {
        int p;
        std::string status; // SAT, UNSAT, LIMIT
        bool verified = false;
        int64_t rup_steps = 0;
        int64_t lrat_steps = 0;
        double seconds = 0.0;
        std::vector<uint8_t> witness;
    };
    std::vector<PrimeEntry> entries;

    for (int p = 17; p <= 179; ++p) {
        if (!is_prime_i(p)) continue;
        auto edges = build_cyclic_5ap_edges(p);
        // Sound AGL(1, p) symmetry break: col[0] = 0 (-1), col[1] = 1 (+2)
        CnfFormula cnf = build_2col_hyperedge_cnf(p, edges, false);
        cnf.clauses.push_back({-1});
        cnf.clauses.push_back({2});

        PrimeEntry pe;
        pe.p = p;
        auto t0 = std::chrono::steady_clock::now();

        // Full verified DRUP+LRAT proof for p <= 83; fast CaDiCaL + Tabu scan for p = 89..179
        int64_t budget = (p <= 83) ? 1500000 : 120000;
        bool need_proof = (p <= 83);
        auto sr = solve_with_cadical_proof(cnf, need_proof, budget);
        if (sr.status == SatStatus::SAT) {
            pe.status = "SAT";
            pe.witness = decode_2col_model(p, sr.model);
            pe.verified = (direct_count_mono_hyperedges(edges, pe.witness) == 0);
        } else if (sr.status == SatStatus::UNSAT) {
            pe.status = "UNSAT";
            if (need_proof) {
                auto vr = Flat2WLVerifier::verify_drup(cnf, sr.drup, true);
                pe.verified = vr.verified_unsat && Flat2WLVerifier::verify_lrat(cnf, vr.trimmed_lrat);
                pe.rup_steps = vr.rup_steps_checked;
                pe.lrat_steps = vr.trimmed_lrat_steps;
                if (pe.verified && p <= 47) {
                    save_dimacs_cnf(RESULTS_DIR / ("cyclic52_p" + std::to_string(p) + ".cnf"), cnf);
                    save_text_drup(RESULTS_DIR / ("cyclic52_p" + std::to_string(p) + ".drup"), sr.drup);
                }
            } else {
                pe.verified = false; // CaDiCaL UNSAT without full DRUP replay to stay fast
            }
        } else {
            auto tr = run_hyperedge_tabu_omp(p, 2, edges, 1.0, 200000, 52000 + p);
            if (tr.found && tr.direct_verified) {
                pe.status = "SAT";
                pe.witness = std::move(tr.coloring);
                pe.verified = true;
            } else {
                pe.status = "LIMIT";
            }
        }
        pe.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  p=" << std::setw(3) << p << " (5-APs=" << std::setw(5) << edges.size() << "): "
                  << std::setw(5) << pe.status << " verified=" << (pe.verified ? "YES" : "NO");
        if (pe.status == "UNSAT" && pe.verified) std::cout << " [RUP=" << pe.rup_steps << " -> LRAT=" << pe.lrat_steps << "]";
        if (pe.status == "SAT") std::cout << "  *** PRIME REVIVAL FOUND! ***";
        std::cout << " (" << std::fixed << std::setprecision(3) << pe.seconds << "s)\n" << std::flush;
        entries.push_back(std::move(pe));
    }

    std::ofstream jf(RESULTS_DIR / "cyclic52_primes.json");
    jf << "{\n  \"campaign\": \"cyclic52_prime_spectrum\",\n  \"primes\": [\n";
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        jf << "    {\"p\":" << e.p << ",\"status\":\"" << e.status
           << "\",\"verified\":" << (e.verified ? "true" : "false")
           << ",\"rup_steps\":" << e.rup_steps << ",\"lrat_steps\":" << e.lrat_steps
           << ",\"witness\":" << col_to_json_array(e.witness) << "}"
           << (i + 1 < entries.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
}

// ============================================================================
// CAMPAIGN 4: Classical Gallai / Rado Climbs + R_{n^2}(2) 2D Grid & Pure-Sq SOS
// ============================================================================

static std::vector<std::vector<int>> build_2d_puresq_rect_edges(int N) {
    std::vector<int> sqs;
    for (int a = 1; a * a < N; ++a) sqs.push_back(a * a);
    std::vector<std::vector<int>> edges;
    for (int x = 0; x < N; ++x) {
        for (int dx : sqs) {
            if (x + dx >= N) break;
            for (int y = 0; y < N; ++y) {
                for (int dy : sqs) {
                    if (y + dy >= N) break;
                    edges.push_back({x * N + y, (x + dx) * N + y, x * N + (y + dy), (x + dx) * N + (y + dy)});
                }
            }
        }
    }
    return edges;
}

static void run_campaign_gallai_rado_puresq() {
    std::cout << "\n================ CAMPAIGN 4: Gallai / Rado Climbs & Pure-Square R_{n^2}(2) ================\n";
    fs::create_directories(RESULTS_DIR);

    struct ClimbTarget {
        std::string name;
        int r;
        int prev_lb;
        std::vector<std::vector<int>> shapes;
    };
    const std::vector<ClimbTarget> targets = {
        {"G_3_016", 3, 82, {{0, 1, 6}}},
        {"G_3_017", 3, 98, {{0, 1, 7}}},
        {"R_4_z2x3y", 4, 59, {{0, 1, 3}, {0, 2, 3}}},
    };

    std::ofstream jf(RESULTS_DIR / "gallai_rado_results.json");
    jf << "{\n  \"campaign\": \"gallai_rado_and_puresq\",\n  \"climbs\": [\n";

    for (size_t ti = 0; ti < targets.size(); ++ti) {
        const auto& tg = targets[ti];
        std::cout << "\n--- Climbing " << tg.name << " (r=" << tg.r << ", prev LB >= " << tg.prev_lb << ") ---\n";
        int best_N = tg.prev_lb - 1;
        std::vector<uint8_t> best_col;
        int cur_N = tg.prev_lb;
        int step = 2;
        auto t0 = std::chrono::steady_clock::now();

        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 14.0) {
            auto tr = vdw_gallai_tabu_omp(cur_N, tg.r, tg.shapes, 2.5, 500000, 4040 + cur_N);
            if (tr.found && tr.direct_verified) {
                best_N = cur_N;
                best_col = std::move(tr.coloring);
                std::cout << "  [NEW LB!] " << tg.name << " > " << cur_N << " (LB >= " << (cur_N + 1)
                          << ") [" << std::fixed << std::setprecision(2) << tr.seconds << "s]\n" << std::flush;
                cur_N += step;
            } else {
                // Also try CaDiCaL with RGS at cur_N (short 3s burst)
                auto cnf = encode_vdw_gallai_cnf(cur_N, tg.r, tg.shapes);
                auto sr = solve_with_cadical_proof(cnf, false, 60000);
                if (sr.status == SatStatus::SAT) {
                    auto edges = build_homothet_hyperedges(cur_N, tg.shapes);
                    auto col = decode_rcol_model(cur_N, tg.r, sr.model);
                    if (direct_count_mono_hyperedges(edges, col) == 0) {
                        best_N = cur_N;
                        best_col = std::move(col);
                        std::cout << "  [NEW LB-SAT!] " << tg.name << " > " << cur_N << " (LB >= " << (cur_N + 1) << ")\n" << std::flush;
                        cur_N += step;
                        continue;
                    }
                }
                if (step > 1) {
                    cur_N = best_N + 1;
                    step = 1;
                } else {
                    std::cout << "  Stopped at N=" << cur_N << " (tabu best_bad=" << tr.best_bad << ")\n";
                    break;
                }
            }
        }
        jf << "    {\"name\":\"" << tg.name << "\",\"r\":" << tg.r
           << ",\"prev_lb\":" << tg.prev_lb << ",\"new_lb\":" << (best_N + 1)
           << ",\"witness_N\":" << best_N << ",\"witness\":" << col_to_json_array(best_col) << "},\n";
    }

    // 4D: 2D Pure-Square Rectangles R_{n^2}(2) (prev LB >= 32, prev UB <= 221,846)
    std::cout << "\n--- Attacking 2D Pure-Square Rectangles R_{n^2}(2) (prev [32, 221846]) ---\n";
    int best_rect_N = 31;
    std::vector<uint8_t> best_rect_grid;
    int rect_unsat_N = -1;
    int64_t rect_lrat = 0;

    for (int N : {50, 52, 54, 56, 58, 60, 62, 65, 70, 75}) {
        auto edges = build_2d_puresq_rect_edges(N);
        auto tr = run_hyperedge_tabu_omp(N * N, 2, edges, 3.5, 1200000, 9000 + N);
        if (tr.found && tr.direct_verified) {
            best_rect_N = N;
            best_rect_grid = std::move(tr.coloring);
            std::cout << "  [NEW LB-TABU!] R_{n^2}(2) > " << N << " (grid " << N << "x" << N
                      << ", " << edges.size() << " rects, 0 mono) [" << std::fixed << std::setprecision(2) << tr.seconds << "s]\n" << std::flush;
            continue;
        }
        std::cout << "  [TABU-STOP] R_{n^2}(2) N=" << N << " best_bad=" << tr.best_bad << " [" << tr.seconds << "s]\n" << std::flush;
        break;
    }

    // 4E: Pure-Square 6-color Sarkozy SOS upper bound optimization (prev <= 221,846 at K=14161)
    std::cout << "\n--- Optimizing 6-Color Pure-Square Sarkozy Fejer-Riesz SOS (prev <= 221,846) ---\n";
    int64_t best_sq6_ub = 221846;
    int best_sq6_K = 0;
    std::vector<std::pair<int, int64_t>> best_sq6_weights;
    std::vector<int64_t> best_sq6_Q;
    int64_t best_sq6_M = 0;
    BigInt best_sq6_A0(0);

    // Search weight profiles over squares d^2 (d = 1..Dmax) excluding Pythagorean 3-clique {9, 16, 25}
    // Using fast C++20 Cepstral FFT + exact 3-prime 61-bit NTT verification!
    for (int Dmax : {95, 105, 115, 125, 140, 155}) {
        int K = Dmax * Dmax;
        std::vector<int> sq_steps;
        for (int a = 1; a <= Dmax; ++a) {
            int d = a * a;
            if (d == 9 || d == 16 || d == 25) continue;
            sq_steps.push_back(d);
        }
        for (double pwr : {0.35, 0.50, 0.65, 0.80, 1.00}) {
            std::vector<std::pair<int, int64_t>> wlist;
            int64_t W_tot = 0, sum_dW = 0;
            std::vector<double> t_fl(K, 0.0);
            for (int d : sq_steps) {
                double frac = 1.0 - static_cast<double>(d) / static_cast<double>(K + 1);
                int64_t wi = std::max<int64_t>(1, static_cast<int64_t>(std::llround(10000.0 * std::pow(frac, pwr))));
                wlist.push_back({d, wi});
                W_tot += wi;
                sum_dW += static_cast<int64_t>(d) * wi;
                t_fl[d - 1] = static_cast<double>(wi);
            }
            // Evaluate min of sum w_d cos(d theta) via radix-2 FFT
            size_t Nfft = 1;
            while (Nfft < static_cast<size_t>(4 * (K + 1))) Nfft <<= 1;
            std::vector<std::complex<double>> buf(Nfft, {0.0, 0.0});
            for (auto [d, wi] : wlist) buf[d] = {static_cast<double>(wi), 0.0};
            DenseSymLinAlg::fft_complex(buf, false);
            double min_g = 1e30;
            for (size_t m = 0; m < Nfft; ++m) if (buf[m].real() < min_g) min_g = buf[m].real();

            double a0_est = std::max(1.0, -min_g);
            // Quick check before exact NTT: need W_tot - 5 * A0 > 0 and projected bound < best_sq6_ub
            if (static_cast<double>(W_tot) - 5.0 * a0_est <= 0.0) continue;
            double proj_ub = static_cast<double>(sum_dW) / (static_cast<double>(W_tot) - 5.0 * a0_est) + 1.0;
            if (proj_ub >= static_cast<double>(best_sq6_ub) * 0.995) continue;

            // Cepstral factorization of A0_spec + 2 * sum w_d cos(d theta) > 0
            double a0_spec = 2.0 * a0_est * 1.003;
            std::vector<std::complex<double>> Sf(Nfft, {0.0, 0.0});
            Sf[0] = {a0_spec, 0.0};
            for (auto [d, wi] : wlist) {
                Sf[d] = {static_cast<double>(wi), 0.0};
                Sf[Nfft - d] = {static_cast<double>(wi), 0.0};
            }
            DenseSymLinAlg::fft_complex(Sf, false);
            bool pos = true;
            for (size_t m = 0; m < Nfft; ++m) {
                if (Sf[m].real() <= 1e-12) { pos = false; break; }
                Sf[m] = {0.5 * std::log(Sf[m].real()), 0.0};
            }
            if (!pos) continue;
            DenseSymLinAlg::fft_complex(Sf, true);
            std::vector<std::complex<double>> Cc(Nfft, {0.0, 0.0});
            Cc[0] = Sf[0];
            for (size_t m = 1; m < Nfft / 2; ++m) Cc[m] = 2.0 * Sf[m];
            Cc[Nfft / 2] = Sf[Nfft / 2];
            DenseSymLinAlg::fft_complex(Cc, false);
            for (size_t m = 0; m < Nfft; ++m) Cc[m] = std::exp(Cc[m]);
            DenseSymLinAlg::fft_complex(Cc, true);

            const int64_t M = 1000000LL;
            std::vector<int64_t> Q(K + 1);
            for (int j = 0; j <= K; ++j) Q[j] = static_cast<int64_t>(std::llround(Cc[j].real() * static_cast<double>(M)));

            // Exact 3-prime 61-bit NTT integer autocorrelation!
            auto R = CrtEngine::autocorrelation_exact_ntt(Q);
            BigInt M2 = BigInt(M) * BigInt(M);
            std::vector<int64_t> A_int(K + 1, 0);
            for (auto [d, wi] : wlist) A_int[d] = wi;
            BigInt l1_err(0);
            for (int h = 1; h <= K; ++h) {
                BigInt diff = M2 * BigInt(A_int[h]) - R[h].shift_left(1);
                l1_err += diff.abs();
            }
            // Minimal integer A0 such that M^2 * A0 >= R[0] + l1_err:
            BigInt need_num = R[0] + l1_err;
            auto [q_div, r_rem] = BigInt::divmod(need_num, M2);
            BigInt A0_exact = r_rem.is_zero() ? q_div : (q_div + BigInt(1));
            // Check denom = W_tot - 5 * A0_exact > 0
            BigInt denom = BigInt(W_tot) - A0_exact.mul_u64(5);
            if (!denom.is_positive()) continue;
            BigInt ub_big = BigInt(sum_dW) / denom + BigInt(1);
            int64_t ub_val = std::max<int64_t>(K, static_cast<int64_t>(ub_big.limbs()[0]));
            if (ub_val < best_sq6_ub) {
                best_sq6_ub = ub_val;
                best_sq6_K = K;
                best_sq6_weights = wlist;
                best_sq6_Q = std::move(Q);
                best_sq6_M = M;
                best_sq6_A0 = A0_exact;
                std::cout << "  *** NEW 6-COL PURE-SQUARE SOS RECORD! W_{n^2}(2,6) <= " << best_sq6_ub
                          << " (R_{n^2}(2) <= " << best_sq6_ub << ", was 221,846!) [Dmax=" << Dmax
                          << ", K=" << K << ", pwr=" << pwr << "] ***\n" << std::flush;
            }
        }
    }

    jf << "    {\"name\":\"R_n2_2_2D_grid\",\"r\":2,\"prev_lb\":32,\"new_lb\":" << (best_rect_N + 1)
       << ",\"witness_N\":" << best_rect_N << ",\"unsat_ub\":" << rect_unsat_N
       << ",\"trimmed_lrat_steps\":" << rect_lrat
       << ",\"witness\":" << col_to_json_array(best_rect_grid) << "}\n  ],\n"
       << "  \"puresq_6col_sos\": {\n"
       << "    \"prev_ub\": 221846,\n"
       << "    \"new_ub\": " << best_sq6_ub << ",\n"
       << "    \"degree_K\": " << best_sq6_K << ",\n"
       << "    \"A0\": \"" << best_sq6_A0.to_dec_string() << "\",\n"
       << "    \"M\": " << best_sq6_M << ",\n"
       << "    \"weights\": [";
    for (size_t i = 0; i < best_sq6_weights.size(); ++i) {
        if (i) jf << ",";
        jf << "[" << best_sq6_weights[i].first << "," << best_sq6_weights[i].second << "]";
    }
    jf << "],\n    \"Q\": [";
    for (size_t i = 0; i < best_sq6_Q.size(); ++i) {
        if (i) jf << ",";
        jf << best_sq6_Q[i];
    }
    jf << "]\n  }\n}\n";
}

// ============================================================================
// CAMPAIGN 5: Open Book Ramsey R(B_4, B_7) (n=22) & R(B_7, B_11) (n=37) + RTX 4060 Verify
// ============================================================================

struct BookSearchOut {
    int p = 0, q = 0, n = 0;
    int best_viol = 0;
    int64_t total_steps = 0;
    double seconds = 0.0;
    bool gpu_verified_zero = false;
    std::vector<uint64_t> best_adj_r;
};

static BookSearchOut search_open_book_omp(int p, int q, int n, double max_seconds) {
    auto t0 = std::chrono::steady_clock::now();
    BookSearchOut out;
    out.p = p; out.q = q; out.n = n;
    const uint64_t full_mask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);

    std::atomic<bool> found{false};
    std::atomic<int64_t> tot_steps{0};
    int global_best_viol = 1000000;
    std::vector<uint64_t> global_best_r(64, 0);

    // Penalty = sum over red edges of max(0, codeg_r - (p-1)) + sum over blue edges of max(0, codeg_b - (q-1))
    auto eval_graph_energy = [&](const uint64_t* ar, const uint64_t* ab, int& raw_viol) -> int {
        int en = 0;
        raw_viol = 0;
        for (int u = 0; u < n; ++u) {
            uint64_t ru = ar[u], bu = ab[u];
            for (int v = u + 1; v < n; ++v) {
                if ((ru >> v) & 1ULL) {
                    int c = std::popcount(ru & ar[v]);
                    if (c >= p) { en += (c - p + 1); ++raw_viol; }
                } else {
                    int c = std::popcount(bu & ab[v]);
                    if (c >= q) { en += (c - q + 1); ++raw_viol; }
                }
            }
        }
        return en;
    };

    // O(n) exact incremental energy delta when flipping edge (u, v)!
    auto flip_delta = [&](const uint64_t* ar, const uint64_t* ab, int u, int v) -> int {
        bool was_red = ((ar[u] >> v) & 1ULL) != 0;
        uint64_t bit_u = 1ULL << u, bit_v = 1ULL << v;
        int delta = 0;

        // 1. Edge (u, v) itself flips color
        int cr_uv = std::popcount(ar[u] & ar[v]);
        int cb_uv = std::popcount(ab[u] & ab[v]);
        if (was_red) {
            if (cr_uv >= p) delta -= (cr_uv - p + 1);
            if (cb_uv >= q) delta += (cb_uv - q + 1);
        } else {
            if (cb_uv >= q) delta -= (cb_uv - q + 1);
            if (cr_uv >= p) delta += (cr_uv - p + 1);
        }

        // 2. Incident edges (u, w) and (v, w) for w != u, v: their common neighbors change by +/- 1
        //    For (u, w) with w red-adj to u: if w is red-adj to v, v leaves/enters N_r(u) & N_r(w)!
        uint64_t ru_other = ar[u] & ~bit_v;
        uint64_t rv_other = ar[v] & ~bit_u;
        uint64_t bu_other = ab[u] & ~bit_v;
        uint64_t bv_other = ab[v] & ~bit_u;

        // Edges (u, w) whose codegree changes:
        // If was_red (red -> blue):
        //   - For red (u, w) with w in rv_other: cr(u,w) decreases by 1 (loses v)
        //   - For blue (u, w) with w in bv_other: cb(u,w) increases by 1 (gains v)
        //   - Symmetrically for (v, w)!
        auto adj_pair = [&](uint64_t mask_dec_r, uint64_t mask_inc_r,
                            uint64_t mask_dec_b, uint64_t mask_inc_b, int anchor) {
            uint64_t m = mask_dec_r;
            while (m) {
                int w = std::countr_zero(m); m &= (m - 1ULL);
                int c = std::popcount(ar[anchor] & ar[w]);
                if (c >= p) delta -= 1;
            }
            m = mask_inc_r;
            while (m) {
                int w = std::countr_zero(m); m &= (m - 1ULL);
                int c = std::popcount(ar[anchor] & ar[w]);
                if (c >= p - 1) delta += 1;
            }
            m = mask_dec_b;
            while (m) {
                int w = std::countr_zero(m); m &= (m - 1ULL);
                int c = std::popcount(ab[anchor] & ab[w]);
                if (c >= q) delta -= 1;
            }
            m = mask_inc_b;
            while (m) {
                int w = std::countr_zero(m); m &= (m - 1ULL);
                int c = std::popcount(ab[anchor] & ab[w]);
                if (c >= q - 1) delta += 1;
            }
        };

        if (was_red) {
            adj_pair(ru_other & rv_other, 0ULL, 0ULL, bu_other & bv_other, u);
            adj_pair(rv_other & ru_other, 0ULL, 0ULL, bv_other & bu_other, v);
        } else {
            adj_pair(0ULL, ru_other & rv_other, bu_other & bv_other, 0ULL, u);
            adj_pair(0ULL, rv_other & ru_other, bv_other & bu_other, 0ULL, v);
        }
        return delta;
    };

    #pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        uint64_t rng = 0x517cc1b727220a95ULL ^ (static_cast<uint64_t>(tid + 1) * 0x9e3779b97f4a7c15ULL);
        auto xors = [&]() noexcept -> uint64_t {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
        };

        uint64_t ar[64] = {}, ab[64] = {};
        uint64_t best_ar[64] = {};
        int local_best_viol = 1000000;
        int64_t steps = 0;
        double target_red_prob = static_cast<double>(p) / static_cast<double>(p + q);
        uint64_t prob_thresh = static_cast<uint64_t>(target_red_prob * 10000.0);

        while (!found.load(std::memory_order_relaxed)) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= max_seconds) break;
            std::fill(ar, ar + 64, 0ULL);
            std::fill(ab, ab + 64, 0ULL);
            for (int u = 0; u < n; ++u) {
                for (int v = u + 1; v < n; ++v) {
                    if ((xors() % 10000ULL) < prob_thresh) {
                        ar[u] |= (1ULL << v); ar[v] |= (1ULL << u);
                    } else {
                        ab[u] |= (1ULL << v); ab[v] |= (1ULL << u);
                    }
                }
            }

            int raw_v = 0;
            int cur_en = eval_graph_energy(ar, ab, raw_v);
            int best_en = cur_en;
            if (raw_v < local_best_viol) {
                local_best_viol = raw_v;
                std::copy(ar, ar + 64, best_ar);
                if (raw_v == 0) { found.store(true, std::memory_order_release); break; }
            }

            std::vector<int64_t> tabu(n * n, 0);
            int stale = 0;
            while (stale < 15000 && !found.load(std::memory_order_relaxed)) {
                if ((steps & 511) == 0 &&
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= max_seconds) break;
                ++steps; ++stale;

                // Sample 24 random candidate flips + pick best non-tabu move
                int bu = -1, bv = -1, b_delta = 1000000;
                for (int tries = 0; tries < 28; ++tries) {
                    int u = static_cast<int>(xors() % n);
                    int v = static_cast<int>(xors() % (n - 1));
                    if (v >= u) ++v;
                    if (u > v) std::swap(u, v);
                    int d = flip_delta(ar, ab, u, v);
                    bool is_t = tabu[u * n + v] > steps;
                    if (is_t && cur_en + d >= best_en) continue;
                    if (d < b_delta || (d == b_delta && (xors() & 1ULL))) {
                        b_delta = d; bu = u; bv = v;
                    }
                }
                if (bu < 0) continue;
                uint64_t m_u = 1ULL << bu, m_v = 1ULL << bv;
                ar[bu] ^= m_v; ar[bv] ^= m_u;
                ab[bu] ^= m_v; ab[bv] ^= m_u;
                cur_en += b_delta;
                tabu[bu * n + bv] = steps + 5 + static_cast<int64_t>(xors() % 11);

                if (cur_en < best_en) {
                    best_en = cur_en;
                    stale = 0;
                    int rv_chk = 0;
                    int en_chk = eval_graph_energy(ar, ab, rv_chk);
                    cur_en = en_chk;
                    if (rv_chk < local_best_viol) {
                        local_best_viol = rv_chk;
                        std::copy(ar, ar + 64, best_ar);
                        if (rv_chk == 0) { found.store(true, std::memory_order_release); break; }
                    }
                }
            }
        }
        tot_steps.fetch_add(steps, std::memory_order_relaxed);
        #pragma omp critical
        {
            if (local_best_viol < global_best_viol) {
                global_best_viol = local_best_viol;
                global_best_r.assign(best_ar, best_ar + 64);
            }
        }
    }

    out.best_viol = global_best_viol;
    out.total_steps = tot_steps.load();
    out.best_adj_r = std::move(global_best_r);
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Independent RTX 4060 CUDA-PTX verification of best graph!
    std::vector<uint64_t> best_ab(64, 0);
    for (int u = 0; u < n; ++u) best_ab[u] = (full_mask & ~(1ULL << u)) & ~out.best_adj_r[u];
    CudaPtxEngine gpu;
    std::vector<int32_t> vr, vb;
    if (gpu.is_available() &&
        gpu.eval_book_ramsey_violations_gpu(p, q, n, 1, out.best_adj_r.data(), best_ab.data(), vr, vb)) {
        int sum_v = 0;
        for (size_t i = 0; i < vr.size(); ++i) sum_v += vr[i] + vb[i];
        out.gpu_verified_zero = (sum_v == 0);
        out.best_viol = sum_v;
    }
    return out;
}

static void run_campaign_open_books() {
    std::cout << "\n================ CAMPAIGN 5: Open Book Ramsey R(B4,B7) n=22 & R(B7,B11) n=37 (16T + RTX 4060) ================\n";
    fs::create_directories(RESULTS_DIR);
    auto r22 = search_open_book_omp(4, 7, 22, 12.0);
    std::cout << "  R(B4, B7)  n=22: best_viol=" << r22.best_viol
              << " steps=" << r22.total_steps << " gpu_zero=" << (r22.gpu_verified_zero ? "YES" : "NO")
              << " [" << std::fixed << std::setprecision(2) << r22.seconds << "s]\n";
    auto r37 = search_open_book_omp(7, 11, 37, 12.0);
    std::cout << "  R(B7, B11) n=37: best_viol=" << r37.best_viol
              << " steps=" << r37.total_steps << " gpu_zero=" << (r37.gpu_verified_zero ? "YES" : "NO")
              << " [" << std::fixed << std::setprecision(2) << r37.seconds << "s]\n";

    std::ofstream jf(RESULTS_DIR / "open_books_results.json");
    auto dump_adj = [&](const BookSearchOut& b) {
        std::ostringstream ss;
        ss << "[";
        for (int u = 0; u < b.n; ++u) {
            if (u) ss << ",";
            ss << "\"";
            for (int v = 0; v < b.n; ++v) ss << (((b.best_adj_r[u] >> v) & 1ULL) ? '1' : '0');
            ss << "\"";
        }
        ss << "]";
        return ss.str();
    };
    jf << "{\n  \"campaign\": \"open_books_ramsey\",\n  \"results\": [\n"
       << "    {\"p\":4,\"q\":7,\"n\":22,\"best_viol\":" << r22.best_viol
       << ",\"steps\":" << r22.total_steps << ",\"gpu_verified_zero\":" << (r22.gpu_verified_zero ? "true" : "false")
       << ",\"adj\":" << dump_adj(r22) << "},\n"
       << "    {\"p\":7,\"q\":11,\"n\":37,\"best_viol\":" << r37.best_viol
       << ",\"steps\":" << r37.total_steps << ",\"gpu_verified_zero\":" << (r37.gpu_verified_zero ? "true" : "false")
       << ",\"adj\":" << dump_adj(r37) << "}\n  ]\n}\n";
}

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "all";
    if (mode == "all" || mode == "quad42") run_campaign_quad42();
    if (mode == "all" || mode == "quad33") run_campaign_quad33();
    if (mode == "all" || mode == "cyclic52") run_campaign_cyclic52_primes();
    if (mode == "all" || mode == "gallai") run_campaign_gallai_rado_puresq();
    if (mode == "all" || mode == "books") run_campaign_open_books();
    return 0;
}
