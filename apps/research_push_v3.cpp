#include "accel/sat_sym_bdrup.hpp"
#include "accel/simd_bitsearch.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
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

static const fs::path OUT_DIR = "campaigns/push_v3_results";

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
    int64_t lim = static_cast<int64_t>(m) * m;
    for (int64_t mult = m; mult <= lim; mult += m) {
        if (has_quad_rep(static_cast<int>(mult), c)) return mult;
    }
    return lim;
}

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

static std::vector<uint8_t> decode_2col(int N, const std::vector<int32_t>& m) {
    std::vector<uint8_t> c(N, 0);
    for (int i = 0; i < N && i < static_cast<int>(m.size()); ++i) c[i] = (m[i] > 0) ? 1 : 0;
    return c;
}

static VdwTabuResult run_hyperedge_tabu_omp(
    int N, int r,
    const std::vector<std::vector<int>>& edges,
    double max_seconds,
    int64_t max_steps_per_thread = 1200000,
    uint64_t base_seed = 7777) {
    auto t0 = Clock::now();
    VdwTabuResult res;
    res.N = N; res.r = r;
    const int E = static_cast<int>(edges.size());
    if (E == 0) { res.found = true; res.coloring.assign(N, 0); res.direct_verified = true; return res; }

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
        std::vector<int> bad_list; bad_list.reserve(E);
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
                if ((restarts & 3) == 0) {
                    for (int i = 0; i < N; ++i) col[i] = static_cast<uint8_t>(xors() % r);
                } else {
                    col = best;
                    int pert = std::max(3, N / 18);
                    for (int q = 0; q < pert; ++q) col[xors() % N] = static_cast<uint8_t>(xors() % r);
                }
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
                if ((steps & 255) == 0 && (found.load(std::memory_order_relaxed) || elapsed_s(t0) >= max_seconds)) break;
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
                tabu_until[chosen_v] = steps + 2 + static_cast<int64_t>(xors() % 9);
                if (static_cast<int>(bad_list.size()) < best_bad) {
                    best_bad = static_cast<int>(bad_list.size());
                    best = col;
                    stale = 0;
                    if (best_bad == 0) { found.store(true, std::memory_order_release); break; }
                }
            }
            ++restarts;
        }
        #pragma omp critical
        {
            if (best_bad < global_best_bad) { global_best_bad = best_bad; global_best_col = std::move(best); }
        }
    }
    res.best_bad = global_best_bad;
    res.coloring = std::move(global_best_col);
    res.seconds = elapsed_s(t0);
    if (res.best_bad == 0) {
        res.found = true;
        res.direct_verified = (direct_count_mono_hyperedges(edges, res.coloring) == 0);
    }
    return res;
}

static bool solve_2col_fast(int N_vars, const std::vector<std::vector<int>>& edges,
                            std::vector<uint8_t>& out_col, int64_t conflict_cap, double tabu_sec) {
    auto cnf = build_2col_cnf(N_vars, edges, true);
    auto sr = solve_with_cadical_proof(cnf, false, conflict_cap);
    if (sr.status == SatStatus::SAT) {
        auto col = decode_2col(N_vars, sr.model);
        if (direct_count_mono_hyperedges(edges, col) == 0) { out_col = std::move(col); return true; }
    }
    if (sr.status == SatStatus::UNSAT) return false;
    auto tr = run_hyperedge_tabu_omp(N_vars, 2, edges, tabu_sec, 1200000, 314159 + N_vars);
    if (tr.found && tr.direct_verified) { out_col = std::move(tr.coloring); return true; }
    return false;
}

// ============================================================================
// PART 1: Quotient-Torus Subgroup Lifting T[(x - c*y) mod m, y mod k] (k | m)
// ============================================================================

struct QTorusRec {
    std::string target;
    std::string family;
    int m = 0;
    int k = 0;
    int twist_c = 0;
    int64_t jump = 0;
    int64_t new_lb = 0;
    int64_t prev_lb = 0;
    std::vector<uint8_t> witness; // length m*k
};

static void run_part1_quotient_torus() {
    std::cout << "\n================ PART 1: Quotient-Torus Subgroup Lifting Theorem ================\n" << std::flush;
    fs::create_directories(OUT_DIR);
    std::vector<QTorusRec> hits;

    auto test_qtorus_2d = [&](const std::string& target, const std::string& shape, const std::string& family,
                              int64_t prev_lb, const std::vector<std::pair<int, int>>& mk_list) {
        std::cout << "\n--- " << target << " (prev LB >= " << prev_lb << ") ---\n" << std::flush;
        QTorusRec best;
        best.target = target; best.family = family; best.prev_lb = prev_lb; best.new_lb = prev_lb;

        for (auto [m, k] : mk_list) {
            int64_t J = (family == "squares") ? zero_jump_squares(m) : zero_jump_quad(m, 1);
            if (J + 1 <= best.new_lb) continue;
            auto steps = (family == "squares") ? nonzero_squares_mod(m) : nonzero_quad_mod(m, 1);

            std::vector<int> twists;
            if (k == m) {
                twists = {0}; // Full torus: (x mod m, y mod m) via c = 0!
            } else {
                for (int c = 1; c < m && twists.size() < 4; ++c) {
                    if (std::gcd(c, m) != 1) continue;
                    bool non_sq = (std::find(steps.begin(), steps.end(), c) == steps.end());
                    if (non_sq) twists.push_back(c);
                }
                if (twists.empty()) twists.push_back(1);
            }

            for (int c : twists) {
                std::set<std::vector<int>> uniq;
                auto vid = [&](int z, int y0) -> int {
                    z = ((z % m) + m) % m;
                    y0 = ((y0 % k) + k) % k;
                    return z * k + y0;
                };
                for (int z = 0; z < m; ++z) {
                    for (int y0 = 0; y0 < k; ++y0) {
                        if (shape == "rect") {
                            for (int d1 : steps) {
                                for (int d2 : steps) {
                                    std::vector<int> e = {
                                        vid(z, y0), vid(z + d1, y0),
                                        vid(z - c * d2, y0 + d2), vid(z + d1 - c * d2, y0 + d2)
                                    };
                                    std::sort(e.begin(), e.end());
                                    e.erase(std::unique(e.begin(), e.end()), e.end());
                                    if (e.size() >= 2) uniq.insert(std::move(e));
                                }
                            }
                        } else if (shape == "corner") {
                            for (int d : steps) {
                                std::vector<int> e = {
                                    vid(z, y0), vid(z + d, y0), vid(z - c * d, y0 + d)
                                };
                                std::sort(e.begin(), e.end());
                                e.erase(std::unique(e.begin(), e.end()), e.end());
                                if (e.size() >= 2) uniq.insert(std::move(e));
                            }
                        } else { // gw_square
                            for (int d : steps) {
                                std::vector<int> e = {
                                    vid(z, y0), vid(z + d, y0),
                                    vid(z - c * d, y0 + d), vid(z + d - c * d, y0 + d)
                                };
                                std::sort(e.begin(), e.end());
                                e.erase(std::unique(e.begin(), e.end()), e.end());
                                if (e.size() >= 2) uniq.insert(std::move(e));
                            }
                        }
                    }
                }
                std::vector<std::vector<int>> edges(uniq.begin(), uniq.end());
                std::vector<uint8_t> col;
                if (solve_2col_fast(m * k, edges, col, 300000, 3.0)) {
                    best = {target, family, m, k, c, J, J + 1, prev_lb, std::move(col)};
                    std::cout << "  *** [Q-TORUS RECORD!] " << target << " >= " << (J + 1)
                              << " (m=" << m << ", k=" << k << ", c=" << c << ", vars=" << (m * k)
                              << ", edges=" << edges.size() << ") ***\n" << std::flush;
                    break;
                }
            }
        }
        if (!best.witness.empty()) hits.push_back(std::move(best));
    };

    // 1A: R_{n^2}(2) — prev 170 (m=13)
    test_qtorus_2d("R_n2_2", "rect", "squares", 170, {
        {14, 2}, {14, 7}, {14, 14},
        {15, 3}, {15, 5}, {15, 15},
        {17, 17}, {19, 19},
        {21, 3}, {21, 7},
        {22, 2}, {22, 11},
        {26, 2}, {26, 13},
        {30, 3}, {30, 5}, {30, 6},
        {33, 3}, {35, 5}, {35, 7},
    });

    // 1B: C_{n^2}(2) — prev 170 (m=13)
    test_qtorus_2d("C_n2_2", "corner", "squares", 170, {
        {14, 2}, {14, 7}, {14, 14},
        {15, 3}, {15, 5}, {15, 15},
        {17, 17}, {19, 19},
        {21, 3}, {21, 7}, {21, 21},
        {22, 2}, {22, 11},
        {26, 2}, {26, 13},
        {30, 2}, {30, 3}, {30, 5}, {30, 6},
        {33, 3}, {35, 5}, {35, 7}, {42, 3}, {42, 6},
    });

    // 1C: G_2^{a^2+b^2}(2) — prev 122 (m=11), inert primes & inert products (all p == 3 mod 4)
    test_qtorus_2d("G2_a2_b2_2", "gw_square", "a2_b2", 122, {
        {19, 19}, {21, 3}, {21, 7}, {21, 21}, {23, 23},
        {33, 3}, {33, 11}, {57, 3}, {69, 3}, {77, 7},
    });

    // 1D: G_2^{n^2}(2) — prev 122 (m=11)
    test_qtorus_2d("G2_n2_2", "gw_square", "squares", 122, {
        {13, 13}, {14, 2}, {14, 7}, {15, 3}, {15, 5}, {15, 15},
        {17, 17}, {19, 19}, {21, 3}, {21, 7}, {22, 2}, {26, 2},
        {30, 3}, {30, 5}, {33, 3}, {35, 5},
    });

    // 1E: W_{n^2}(4, 2) deeper prime & squarefree scan (prev 868 at p=17!)
    std::cout << "\n--- W_{n^2}(4, 2) Deep Squarefree Scan (prev LB >= 868) ---\n" << std::flush;
    QTorusRec best_w42; best_w42.target = "W_n2_4_2"; best_w42.family = "squares"; best_w42.prev_lb = 868; best_w42.new_lb = 868;
    for (int m : {19, 21, 22, 23, 26, 29, 30, 31, 33, 34, 35, 37, 38, 39, 41, 42, 43, 46, 47, 51, 55, 58, 65, 66, 70, 77, 105}) {
        int64_t J = zero_jump_squares(m);
        if (3 * J + 1 <= best_w42.new_lb) continue;
        auto sqs = nonzero_squares_mod(m);
        std::set<std::vector<int>> uniq;
        for (int z = 0; z < m; ++z) {
            for (int d : sqs) {
                std::vector<int> e = {z, (z + d) % m, (z + 2 * d) % m, (z + 3 * d) % m};
                std::sort(e.begin(), e.end());
                e.erase(std::unique(e.begin(), e.end()), e.end());
                if (e.size() >= 2) uniq.insert(std::move(e));
            }
        }
        std::vector<std::vector<int>> edges(uniq.begin(), uniq.end());
        std::vector<uint8_t> col;
        if (solve_2col_fast(m, edges, col, 400000, 3.0)) {
            best_w42 = {"W_n2_4_2", "squares", m, 1, 0, J, 3 * J + 1, 868, std::move(col)};
            std::cout << "  *** [SQUAREFREE 4-AP RECORD!] W_{n^2}(4, 2) >= " << (3 * J + 1)
                      << " (m=" << m << ", jump=" << J << ", |SQ*|=" << sqs.size() << ") ***\n" << std::flush;
        }
    }
    if (!best_w42.witness.empty()) hits.push_back(std::move(best_w42));

    std::ofstream jf(OUT_DIR / "quotient_torus_lifts.json");
    jf << "{\n  \"lifts\": [\n";
    for (size_t i = 0; i < hits.size(); ++i) {
        const auto& r = hits[i];
        jf << "    {\"target\":\"" << r.target << "\",\"family\":\"" << r.family
           << "\",\"m\":" << r.m << ",\"k\":" << r.k << ",\"twist_c\":" << r.twist_c
           << ",\"jump\":" << r.jump << ",\"prev_lb\":" << r.prev_lb
           << ",\"new_lb\":" << r.new_lb << ",\"witness\":" << col_to_json(r.witness)
           << "}" << (i + 1 < hits.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
}

// ============================================================================
// PART 2: Extended Inert-Prime Discriminant Law W_{a^2 + c*b^2}(4, 2), c in {8, 10, 11, 13, 14}
// ============================================================================

static std::vector<std::vector<int>> build_quad_ap_edges(int N, int k_ap, int c) {
    std::vector<std::vector<int>> edges;
    for (int d = 1; (k_ap - 1) * d < N; ++d) {
        if (!has_quad_rep(d, c)) continue;
        for (int i = 0; i + (k_ap - 1) * d < N; ++i) {
            std::vector<int> e(k_ap);
            for (int j = 0; j < k_ap; ++j) e[j] = i + j * d;
            edges.push_back(std::move(e));
        }
    }
    return edges;
}

static void run_part2_discriminants() {
    std::cout << "\n================ PART 2: Extended Discriminant Law W_{a^2 + c*b^2}(4, 2) ================\n" << std::flush;
    fs::create_directories(OUT_DIR);
    std::ofstream jf(OUT_DIR / "discriminants_ext.json");
    jf << "{\n  \"discriminants\": [\n";

    const std::vector<int> c_list = {8, 10, 11, 13, 14};
    for (size_t ci = 0; ci < c_list.size(); ++ci) {
        int c = c_list[ci];
        std::string nm = "W_a2_" + std::to_string(c) + "b2_4_2";
        int sat_N = 0, unsat_N = -1;
        std::vector<uint8_t> sat_col;
        int64_t lrat_steps = 0;

        for (int N : {90, 155, 240, 370, 520, 750}) {
            auto edges = build_quad_ap_edges(N, 4, c);
            auto cnf = build_2col_cnf(N, edges, true);
            auto sr = solve_with_cadical_proof(cnf, false, 1200000);
            if (sr.status == SatStatus::SAT) { sat_N = N; sat_col = decode_2col(N, sr.model); }
            else if (sr.status == SatStatus::UNSAT) { unsat_N = N; break; }
            else break;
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
        std::cout << "  *** " << std::left << std::setw(16) << nm
                  << " sat_N=" << std::setw(4) << sat_N << " unsat_N=" << std::setw(4) << unsat_N
                  << " exact=" << ((unsat_N > 0 && sat_N + 1 == unsat_N) ? "YES" : "NO ")
                  << " LRAT=" << lrat_steps << " ***\n" << std::flush;
        jf << "    {\"name\":\"" << nm << "\",\"coeff_b\":" << c
           << ",\"sat_N\":" << sat_N << ",\"unsat_N\":" << unsat_N
           << ",\"lrat_steps\":" << lrat_steps << ",\"witness\":" << col_to_json(sat_col)
           << "}" << (ci + 1 < c_list.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
}

// ============================================================================
// PART 3: High-Speed 16-Thread C++20 3-Coloring Enumerator Binary Dump for HiGHS
// ============================================================================

static void dump_3col_binary(const std::string& tag, int N, const std::vector<int>& steps, size_t cap) {
    auto t0 = Clock::now();
    std::vector<std::vector<std::pair<int, int>>> triples_at(N);
    for (int d : steps) {
        for (int i = 2 * d; i < N; ++i) triples_at[i].push_back({i - 2 * d, i - d});
    }
    int split_k = std::min(8, N);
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

    std::atomic<size_t> total{0};
    std::vector<std::vector<uint8_t>> buckets(prefs.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t pi = 0; pi < prefs.size(); ++pi) {
        if (total.load(std::memory_order_relaxed) > cap) continue;
        std::array<uint8_t, 32> c = prefs[pi].c;
        auto& out = buckets[pi];
        auto dfs = [&](auto&& self, int i, bool seen1) -> void {
            if (total.load(std::memory_order_relaxed) > cap) return;
            if (i == N) {
                out.insert(out.end(), c.begin(), c.begin() + N);
                total.fetch_add(1, std::memory_order_relaxed);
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

    size_t n_cols = total.load();
    if (n_cols > cap) {
        std::cout << "  [ENUM " << tag << "] N=" << N << " >" << cap << " colorings (skipped dump) [" << elapsed_s(t0) << "s]\n" << std::flush;
        return;
    }
    fs::path bin_path = OUT_DIR / (tag + ".bin");
    std::ofstream out(bin_path, std::ios::binary);
    uint32_t hdr[2] = {static_cast<uint32_t>(n_cols), static_cast<uint32_t>(N)};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    for (const auto& b : buckets) {
        if (!b.empty()) out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    }
    std::cout << "  [ENUM " << tag << "] N=" << N << " cols=" << n_cols
              << " dumped to " << bin_path.filename().string()
              << " [" << std::fixed << std::setprecision(2) << elapsed_s(t0) << "s]\n" << std::flush;
}

static void run_part3_potts_enum() {
    std::cout << "\n================ PART 3: High-Speed 16T 3-Coloring Enumeration for Super-Kernels ================\n" << std::flush;
    fs::create_directories(OUT_DIR);
    // a^2 + 2b^2: steps {1,2,3,4,6,8,9} at N=17, 19!
    dump_3col_binary("c2_N17", 17, {1, 2, 3, 4, 6, 8}, 500000);
    dump_3col_binary("c2_N19", 19, {1, 2, 3, 4, 6, 8, 9}, 600000);
    // a^2 + 3b^2: steps {1,3,4,7,9} at N=17, 19!
    dump_3col_binary("c3_N17", 17, {1, 3, 4, 7}, 500000);
    dump_3col_binary("c3_N19", 19, {1, 3, 4, 7, 9}, 1600000);
    // a^2 + b^2: steps {1,2,4,5,8,9} at N=19 (Period-3 breakthrough!)
    dump_3col_binary("c1_N19", 19, {1, 2, 4, 5, 8, 9}, 1600000);
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "all";
    auto t0 = Clock::now();
    std::cout << "======================================================================\n";
    std::cout << "  RESEARCH PUSH V3: QUOTIENT-TORUS LIFTS, 11-DISCRIMINANT LAW & POTTS\n";
    std::cout << "======================================================================\n";
    if (mode == "all" || mode == "lifts")         run_part1_quotient_torus();
    if (mode == "all" || mode == "discriminants") run_part2_discriminants();
    if (mode == "all" || mode == "potts_enum")    run_part3_potts_enum();
    std::cout << "\nDONE push_v3 in " << std::fixed << std::setprecision(2) << elapsed_s(t0) << "s.\n";
    return 0;
}
