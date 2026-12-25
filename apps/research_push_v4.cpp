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

static const fs::path OUT_DIR = "campaigns/push_v4_results";

static bool is_prime_int(int n) {
    if (n < 2) return false;
    for (int p = 2; p * p <= n; ++p)
        if (n % p == 0) return false;
    return true;
}

static bool is_square_int(int n) {
    if (n <= 0) return false;
    int r = static_cast<int>(std::sqrt(static_cast<double>(n)));
    while (r * r < n) ++r;
    while (r * r > n) --r;
    return r * r == n;
}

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

static bool in_family(const std::string& fam, int d) {
    if (d <= 0) return false;
    if (fam == "squares") return is_square_int(d);
    if (fam == "a2_b2") return has_quad_rep(d, 1);
    if (fam == "a2_2b2") return has_quad_rep(d, 2);
    if (fam == "a2_3b2") return has_quad_rep(d, 3);
    if (fam == "pm1") return is_prime_int(d + 1);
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
    int64_t lim = static_cast<int64_t>(m) * m * 4;
    for (int64_t mult = m; mult <= lim; mult += m) {
        if (has_quad_rep(static_cast<int>(mult), c)) return mult;
    }
    return static_cast<int64_t>(m) * m;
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
    // Check all pairs (a, b) mod m (for composite m, checking 0..m-1 covers all residue classes!)
    for (int a = 0; a < m; ++a) {
        for (int b = 0; b < m; ++b) {
            if (a == 0 && b == 0) continue;
            int r = (a * a + c * b * b) % m;
            if (r != 0) s.insert(r);
        }
    }
    return std::vector<int>(s.begin(), s.end());
}

static void write_dimacs_cnf(const fs::path& path, const CnfFormula& cnf) {
    std::ofstream out(path);
    out << "p cnf " << cnf.num_vars << " " << cnf.clauses.size() << "\n";
    for (const auto& cl : cnf.clauses) {
        for (int32_t lit : cl) out << lit << " ";
        out << "0\n";
    }
}

static void write_text_drup(const fs::path& path, const DrupProof& proof) {
    std::ofstream out(path);
    for (const auto& st : proof.steps) {
        if (st.is_delete) out << "d ";
        for (int32_t lit : st.lits) out << lit << " ";
        out << "0\n";
    }
}

static std::vector<int> model_to_bits(const std::vector<int32_t>& model, int n) {
    std::vector<int> bits(n, 0);
    for (int32_t lit : model) {
        int v = std::abs(lit);
        if (v >= 1 && v <= n) bits[v - 1] = (lit > 0) ? 1 : 0;
    }
    return bits;
}

static std::vector<int> model_to_rcols(const std::vector<int32_t>& model, int n, int r) {
    std::vector<int> cols(n, 0);
    for (int32_t lit : model) {
        if (lit > 0 && lit <= n * r) {
            int idx = lit - 1;
            cols[idx / r] = idx % r;
        }
    }
    return cols;
}

static std::string vec_to_json(const std::vector<int>& v) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) oss << ",";
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

// ============================================================================
// PART 1: COMPLETE CYCLIC (5, 2) PRIME REVIVAL SPECTRUM (p in [5, 113])
// Settles FRONTIER_AND_OBSTRUCTIONS.md Line 52 ("prime revivals beyond 17")!
// ============================================================================
struct CyclicPrimeRow {
    int p = 0;
    std::string status; // "SAT", "UNSAT", "UNKNOWN"
    int64_t lrat_steps = 0;
    int64_t drup_steps = 0;
    double seconds = 0.0;
    std::vector<int> witness;
};

static CnfFormula build_cyclic_5_2_cnf(int p) {
    CnfFormula cnf;
    cnf.num_vars = p;
    cnf.clauses.push_back({1}); // Color symmetry breaking: v_0 = 1
    for (int x = 0; x < p; ++x) {
        for (int d = 1; d <= (p - 1) / 2; ++d) {
            std::vector<int32_t> pos, neg;
            for (int j = 0; j < 5; ++j) {
                int v = ((x + j * d) % p) + 1;
                pos.push_back(v);
                neg.push_back(-v);
            }
            cnf.clauses.push_back(std::move(pos));
            cnf.clauses.push_back(std::move(neg));
        }
    }
    return cnf;
}

static void run_part1_cyclic52_primes() {
    std::cout << "\n======================================================================\n";
    std::cout << "PART 1: COMPLETE CYCLIC (5, 2) PRIME-REVIVAL CLASSIFICATION (p<=113)\n";
    std::cout << "======================================================================\n";

    std::vector<int> primes = {
        5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
        101, 103, 107, 109, 113
    };
    std::vector<CyclicPrimeRow> rows;

    for (int p : primes) {
        auto t0 = Clock::now();
        CnfFormula cnf = build_cyclic_5_2_cnf(p);
        SatSolveResult res;
        if (p <= 79) {
            res = solve_with_cadical_proof(cnf, true, 1200000);
            if (res.status == SatStatus::UNKNOWN) {
                res = solve_cube_and_conquer_omp(cnf, 4);
            }
        } else {
            // For p >= 83, try quick SAT / direct UNSAT first, then 16T Cube-and-Conquer!
            res = solve_with_cadical_proof(cnf, true, 500000);
            if (res.status == SatStatus::UNKNOWN && p <= 103) {
                res = solve_cube_and_conquer_omp(cnf, 4);
            }
        }

        CyclicPrimeRow row;
        row.p = p;
        row.seconds = elapsed_s(t0);
        if (res.status == SatStatus::SAT) {
            row.status = "SAT";
            row.witness = model_to_bits(res.model, p);
            // Self-verify witness!
            for (int x = 0; x < p; ++x) {
                for (int d = 1; d < p; ++d) {
                    int c0 = row.witness[x];
                    bool mono = true;
                    for (int j = 1; j < 5; ++j)
                        if (row.witness[(x + j * d) % p] != c0) { mono = false; break; }
                    if (mono) {
                        std::cerr << "BUG: cyclic(5,2) SAT witness failed at p=" << p << "\n";
                        std::exit(1);
                    }
                }
            }
            std::cout << "  [CYC(5,2)] p=" << std::setw(3) << p
                      << " => SAT" << (p > 17 ? " *** PRIME REVIVAL BEYOND 17! ***" : "")
                      << " (" << std::fixed << std::setprecision(3) << row.seconds << "s)\n" << std::flush;
        } else if (res.status == SatStatus::UNSAT) {
            row.status = "UNSAT";
            auto dv = Flat2WLVerifier::verify_drup(cnf, res.drup, true);
            std::string lerr;
            bool lok = dv.verified_unsat && Flat2WLVerifier::verify_lrat(cnf, dv.trimmed_lrat, &lerr);
            if (!lok) {
                std::cerr << "DRUP/LRAT verify failed on cyclic(5,2) p=" << p << ": " << dv.error << " " << lerr << "\n";
                std::exit(1);
            }
            row.lrat_steps = dv.trimmed_lrat_steps;
            row.drup_steps = dv.rup_steps_checked;
            // Save compact .cnf and .drup for all p <= 83 (and cnf for all!)
            write_dimacs_cnf(OUT_DIR / ("cyc52_p" + std::to_string(p) + ".cnf"), cnf);
            if (p <= 83) {
                write_text_drup(OUT_DIR / ("cyc52_p" + std::to_string(p) + ".drup"), res.drup);
            }
            std::cout << "  [CYC(5,2)] p=" << std::setw(3) << p
                      << " => UNSAT (DRUP=" << row.drup_steps << ", LRAT=" << row.lrat_steps
                      << ", " << std::fixed << std::setprecision(2) << row.seconds << "s)\n" << std::flush;
        } else {
            row.status = "UNKNOWN";
            std::cout << "  [CYC(5,2)] p=" << std::setw(3) << p
                      << " => UNKNOWN (budget hit, " << std::fixed << std::setprecision(2) << row.seconds << "s)\n" << std::flush;
        }
        rows.push_back(std::move(row));
    }

    std::ofstream jf(OUT_DIR / "cyclic52_primes.json");
    jf << "{\n  \"primes\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {\"p\":" << r.p << ",\"status\":\"" << r.status
           << "\",\"drup_steps\":" << r.drup_steps
           << ",\"lrat_steps\":" << r.lrat_steps
           << ",\"witness\":" << vec_to_json(r.witness) << "}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
}

// ============================================================================
// PART 2: COMPOSITE RAMIFIED-INERT JUMPS + 3-COLOR & 2-COLOR QUOTIENT-TORUS LIFTS
// ============================================================================
struct LiftRecord {
    std::string target;
    std::string family;
    int coeff_b = 0; // 0 for squares, c for a^2 + c*b^2
    int r_colors = 2;
    int m = 0;
    int k = 1;
    int twist_c = 0;
    int64_t jump = 0;
    int64_t new_lb = 0;
    std::vector<int> witness; // length m*k, values in 0..r-1
};

// Build r-color Quotient-Torus CNF for 2D Rectangle / Corner / GW-Square or 1D 3-AP!
static CnfFormula build_qtorus_cnf(
    const std::string& shape, // "rect", "corner", "gw", "1d_3ap"
    int r_colors, int m, int k, int twist_c,
    const std::vector<int>& steps)
{
    int V = m * k;
    CnfFormula cnf;
    auto vid = [&](int z, int y0) { return z * k + y0; };

    if (r_colors == 2) {
        cnf.num_vars = V;
        cnf.clauses.push_back({1});
        auto add_mono = [&](const std::vector<int>& vs) {
            std::vector<int> uniq = vs;
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            if (uniq.size() < 2) return;
            std::vector<int32_t> pos, neg;
            for (int u : uniq) { pos.push_back(u + 1); neg.push_back(-(u + 1)); }
            cnf.clauses.push_back(std::move(pos));
            cnf.clauses.push_back(std::move(neg));
        };
        if (shape == "rect") {
            for (int z = 0; z < m; ++z)
                for (int y0 = 0; y0 < k; ++y0)
                    for (int d1 : steps)
                        for (int d2 : steps) {
                            int v0 = vid(z, y0);
                            int v1 = vid((z + d1) % m, y0);
                            int z2 = ((z - twist_c * d2) % m + m) % m;
                            int y2 = (y0 + d2) % k;
                            int v2 = vid(z2, y2);
                            int v3 = vid((z2 + d1) % m, y2);
                            add_mono({v0, v1, v2, v3});
                        }
        } else if (shape == "corner") {
            for (int z = 0; z < m; ++z)
                for (int y0 = 0; y0 < k; ++y0)
                    for (int d : steps) {
                        int v0 = vid(z, y0);
                        int v1 = vid((z + d) % m, y0);
                        int z2 = ((z - twist_c * d) % m + m) % m;
                        int y2 = (y0 + d) % k;
                        int v2 = vid(z2, y2);
                        add_mono({v0, v1, v2});
                    }
        } else if (shape == "gw") {
            for (int z = 0; z < m; ++z)
                for (int y0 = 0; y0 < k; ++y0)
                    for (int d : steps) {
                        int v0 = vid(z, y0);
                        int v1 = vid((z + d) % m, y0);
                        int z2 = ((z - twist_c * d) % m + m) % m;
                        int y2 = (y0 + d) % k;
                        int v2 = vid(z2, y2);
                        int v3 = vid((z2 + d) % m, y2);
                        add_mono({v0, v1, v2, v3});
                    }
        }
    } else {
        // r_colors >= 3: one-hot variable v*r + c + 1
        cnf.num_vars = V * r_colors;
        auto var = [&](int v, int c) -> int32_t { return v * r_colors + c + 1; };
        for (int v = 0; v < V; ++v) {
            std::vector<int32_t> alo;
            for (int c = 0; c < r_colors; ++c) alo.push_back(var(v, c));
            cnf.clauses.push_back(std::move(alo));
            for (int c1 = 0; c1 < r_colors; ++c1)
                for (int c2 = c1 + 1; c2 < r_colors; ++c2)
                    cnf.clauses.push_back({-var(v, c1), -var(v, c2)});
        }
        // Symmetry break cell 0 -> color 0, cell 1 -> color 0 or 1
        cnf.clauses.push_back({var(0, 0)});
        if (V >= 2 && r_colors >= 3) {
            for (int c = 2; c < r_colors; ++c) cnf.clauses.push_back({-var(1, c)});
        }
        auto add_mono_r = [&](const std::vector<int>& vs) {
            std::vector<int> uniq = vs;
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            if (uniq.size() < 2) return;
            for (int c = 0; c < r_colors; ++c) {
                std::vector<int32_t> cl;
                for (int u : uniq) cl.push_back(-var(u, c));
                cnf.clauses.push_back(std::move(cl));
            }
        };
        if (shape == "rect") {
            for (int z = 0; z < m; ++z)
                for (int y0 = 0; y0 < k; ++y0)
                    for (int d1 : steps)
                        for (int d2 : steps) {
                            int v0 = vid(z, y0);
                            int v1 = vid((z + d1) % m, y0);
                            int z2 = ((z - twist_c * d2) % m + m) % m;
                            int y2 = (y0 + d2) % k;
                            int v2 = vid(z2, y2);
                            int v3 = vid((z2 + d1) % m, y2);
                            add_mono_r({v0, v1, v2, v3});
                        }
        } else if (shape == "1d_3ap") {
            for (int z = 0; z < m; ++z)
                for (int d : steps) {
                    int v0 = vid(z, 0);
                    int v1 = vid((z + d) % m, 0);
                    int v2 = vid((z + 2 * d) % m, 0);
                    add_mono_r({v0, v1, v2});
                }
        }
    }
    return cnf;
}

static bool try_lift(
    const std::string& target, const std::string& family, int coeff_b,
    const std::string& shape, int r_colors, int m, int k, int twist_c,
    int64_t confl_lim, LiftRecord& out)
{
    if (m % k != 0) return false;
    std::vector<int> steps = (coeff_b == 0) ? nonzero_squares_mod(m) : nonzero_quad_mod(m, coeff_b);
    int64_t jump = (coeff_b == 0) ? zero_jump_squares(m) : zero_jump_quad(m, coeff_b);
    CnfFormula cnf = build_qtorus_cnf(shape, r_colors, m, k, twist_c, steps);
    auto res = solve_with_cadical_proof(cnf, false, confl_lim);
    if (res.status != SatStatus::SAT) return false;
    out.target = target;
    out.family = family;
    out.coeff_b = coeff_b;
    out.r_colors = r_colors;
    out.m = m;
    out.k = k;
    out.twist_c = twist_c;
    out.jump = jump;
    out.new_lb = (shape == "1d_3ap") ? (2 * jump + 1) : (jump + 1);
    out.witness = (r_colors == 2) ? model_to_bits(res.model, m * k)
                                  : model_to_rcols(res.model, m * k, r_colors);
    return true;
}

static void run_part2_composite_and_qtorus_lifts() {
    std::cout << "\n======================================================================\n";
    std::cout << "PART 2: COMPOSITE RAMIFIED-INERT & 3-COLOR/2-COLOR QUOTIENT-TORUS LIFTS\n";
    std::cout << "======================================================================\n";
    std::vector<LiftRecord> records;

    // 2A. 3-Color 2D Rectangles R_D(3) for a^2+b^2, a^2+2b^2, a^2+3b^2, and Pure Squares!
    struct Rect3Spec { std::string target; std::string fam; int c; std::vector<std::pair<int,int>> mk; };
    std::vector<Rect3Spec> r3_specs = {
        {"R_a2_b2_3",  "a2_b2",  1, {{7,7}, {12,12}, {14,14}}},
        {"R_a2_2b2_3", "a2_2b2", 2, {{7,7}, {10,10}, {14,14}, {20,10}, {20,20}}},
        {"R_a2_3b2_3", "a2_3b2", 3, {{10,10}, {15,15}, {20,10}, {20,20}, {30,6}, {30,10}, {30,15}}},
        {"R_n2_3",     "squares",0, {{13,13}, {14,14}, {15,15}, {17,17}, {19,19}, {21,7}, {22,11}, {26,13}, {30,10}}},
    };
    for (const auto& sp : r3_specs) {
        LiftRecord best;
        for (auto [m, k] : sp.mk) {
            int64_t j = (sp.c == 0) ? zero_jump_squares(m) : zero_jump_quad(m, sp.c);
            if (j + 1 <= best.new_lb) continue;
            LiftRecord cand;
            if (try_lift(sp.target, sp.fam, sp.c, "rect", 3, m, k, 0, 150000, cand)) {
                best = cand;
                std::cout << "  [LIFT 3COL] " << std::setw(12) << sp.target
                          << " m=" << std::setw(2) << m << " k=" << std::setw(2) << k
                          << " jump=" << std::setw(4) << best.jump
                          << " => LB >= " << best.new_lb << "!\n" << std::flush;
            }
        }
        if (best.new_lb > 0) records.push_back(best);
    }

    // 2B. Push 2-Color Pure-Square Rectangles R_{n^2}(2) beyond 170!
    {
        LiftRecord best;
        best.new_lb = 170;
        for (int m : {14, 15, 17, 19, 21, 22, 26}) {
            std::vector<int> ks;
            for (int k = 1; k <= m; ++k) if (m % k == 0 && m * k <= 400) ks.push_back(k);
            std::reverse(ks.begin(), ks.end());
            bool hit = false;
            for (int k : ks) {
                if (hit) break;
                LiftRecord cand;
                if (try_lift("R_n2_2", "squares", 0, "rect", 2, m, k, 0, 120000, cand)) {
                    best = cand;
                    hit = true;
                    std::cout << "  [LIFT 2COL] R_n2_2       m=" << m << " k=" << k
                              << " jump=" << best.jump << " => NEW RECORD LB >= " << best.new_lb << "!\n" << std::flush;
                }
            }
        }
        if (best.m > 0) records.push_back(best);
    }

    // 2C. Push 2-Color Pure-Square Corners C_{n^2}(2) beyond 170 via Quotient-Torus!
    {
        LiftRecord best;
        best.new_lb = 170;
        for (int m : {14, 15, 17, 19, 21, 22, 23, 26, 29, 30}) {
            bool hit = false;
            for (int k : {1, 2, 3, 5, 6, 7}) {
                if (hit || m % k != 0 || m * k > 200) continue;
                for (int tc = 0; tc < m; ++tc) {
                    LiftRecord cand;
                    if (try_lift("C_n2_2", "squares", 0, "corner", 2, m, k, tc, 40000, cand)) {
                        best = cand;
                        hit = true;
                        std::cout << "  [LIFT 2COL] C_n2_2       m=" << m << " k=" << k << " c=" << tc
                                  << " jump=" << best.jump << " => NEW RECORD LB >= " << best.new_lb << "!\n" << std::flush;
                        break;
                    }
                }
            }
        }
        if (best.m > 0) records.push_back(best);
    }

    // 2D. Push 2-Color Pure-Square Gallai-Witt G2_{n^2}(2) beyond 677 (targeting >= 1,000+)!
    {
        LiftRecord best;
        best.new_lb = 677;
        for (int m : {29, 30, 31, 33, 34, 35, 37, 38, 39, 41, 42}) {
            bool hit = false;
            for (int k : {1, 2, 3, 5, 6, 7}) {
                if (hit || m % k != 0 || m * k > 150) continue;
                // Try diverse twists c in [1..m-1]
                for (int tc = 1; tc < m; ++tc) {
                    if (std::gcd(tc, m) != 1 && m > 31) continue;
                    LiftRecord cand;
                    if (try_lift("G2_n2_2", "squares", 0, "gw", 2, m, k, tc, 15000, cand)) {
                        best = cand;
                        hit = true;
                        std::cout << "  [LIFT 2COL] G2_n2_2      m=" << m << " k=" << k << " c=" << tc
                                  << " jump=" << best.jump << " => NEW RECORD LB >= " << best.new_lb << "!\n" << std::flush;
                        break;
                    }
                }
            }
        }
        if (best.m > 0) records.push_back(best);
    }

    // 2E. Composite Ramified-Inert 1D (3, 3) Lift for W_{a^2+3b^2}(3, 3) (prior LB >= 87)!
    {
        LiftRecord best;
        for (int m : {10, 15, 20, 22, 30, 44}) {
            int64_t j = zero_jump_quad(m, 3);
            if (2 * j + 1 <= best.new_lb) continue;
            LiftRecord cand;
            if (try_lift("W_a2_3b2_3_3", "a2_3b2", 3, "1d_3ap", 3, m, 1, 0, 150000, cand)) {
                best = cand;
                std::cout << "  [LIFT 1D33] W_a2_3b2_3_3 m=" << m
                          << " jump=" << best.jump << " => NEW RECORD LB >= " << best.new_lb << "!\n" << std::flush;
            }
        }
        if (best.m > 0) records.push_back(best);
    }

    std::ofstream jf(OUT_DIR / "torus_lifts_v4.json");
    jf << "{\n  \"lifts\": [\n";
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& r = records[i];
        jf << "    {\"target\":\"" << r.target << "\",\"family\":\"" << r.family
           << "\",\"coeff_b\":" << r.coeff_b << ",\"r_colors\":" << r.r_colors
           << ",\"m\":" << r.m << ",\"k\":" << r.k << ",\"twist_c\":" << r.twist_c
           << ",\"jump\":" << r.jump << ",\"new_lb\":" << r.new_lb
           << ",\"witness\":" << vec_to_json(r.witness) << "}"
           << (i + 1 < records.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
}

// ============================================================================
// PART 3: EXACT CLOSURES — ExtPar5_{a^2+3b^2}(2), ExtPar5_{P-1}(2), & W_D(2, 5)
// ============================================================================
struct ExactClosure {
    std::string name;
    std::string prob; // "ExtPar5_2D", "W_2_5", "W_3_3"
    std::string family;
    int sat_N = 0;
    int unsat_N = -1;
    int64_t drup_steps = 0;
    int64_t lrat_steps = 0;
    std::vector<int> witness; // flat grid (sat_N*sat_N) or 1D array (sat_N)
};

// Exact ExtPar5_2D CNF matching kelley_meka_exterior_vdw_2026::reconstruct_extpar5_2d!
static CnfFormula build_extpar5_2d_cnf(int N, const std::string& fam) {
    std::vector<int> steps;
    std::vector<uint8_t> in_d(N + 1, 0);
    for (int d = 1; d < N; ++d) {
        if (in_family(fam, d)) { steps.push_back(d); in_d[d] = 1; }
    }
    CnfFormula cnf;
    cnf.num_vars = N * N;
    cnf.clauses.push_back({1}); // symmetry breaking: (0,0) = 1
    auto v = [&](int x, int y) -> int32_t { return x * N + y + 1; };
    for (int x = 0; x < N; ++x) {
        for (int d : steps) {
            if (x + d >= N) break;
            for (int y = 0; y < N; ++y) {
                for (size_t i1 = 0; i1 < steps.size(); ++i1) {
                    int s1 = steps[i1];
                    if (y + s1 >= N) break;
                    for (size_t i2 = i1 + 1; i2 < steps.size(); ++i2) {
                        int s2 = steps[i2];
                        if (y + s2 >= N) break;
                        if (in_d[s2 - s1]) {
                            int32_t a = v(x, y);
                            int32_t b = v(x + d, y);
                            int32_t c = v(x, y + s1);
                            int32_t e = v(x + d, y + s1);
                            int32_t f = v(x, y + s2);
                            cnf.clauses.push_back({a, b, c, e, f});
                            cnf.clauses.push_back({-a, -b, -c, -e, -f});
                        }
                    }
                }
            }
        }
    }
    return cnf;
}

static CnfFormula build_w_2_r_cnf(int N, int r, const std::string& fam) {
    std::vector<int> steps;
    for (int d = 1; d < N; ++d)
        if (in_family(fam, d)) steps.push_back(d);
    CnfFormula cnf;
    cnf.num_vars = N * r;
    auto var = [&](int x, int c) -> int32_t { return x * r + c + 1; };
    for (int x = 0; x < N; ++x) {
        std::vector<int32_t> alo;
        for (int c = 0; c < r; ++c) alo.push_back(var(x, c));
        cnf.clauses.push_back(std::move(alo));
        for (int c1 = 0; c1 < r; ++c1)
            for (int c2 = c1 + 1; c2 < r; ++c2)
                cnf.clauses.push_back({-var(x, c1), -var(x, c2)});
    }
    // Simple exact S_r symmetry break on vertex 0 -> color 0, and if d=1 in fam, vertex 1 -> color 1
    cnf.clauses.push_back({var(0, 0)});
    if (N >= 2 && in_family(fam, 1)) {
        cnf.clauses.push_back({var(1, 1)});
    }
    for (int x = 0; x < N; ++x) {
        for (int d : steps) {
            if (x + d >= N) break;
            for (int c = 0; c < r; ++c) {
                cnf.clauses.push_back({-var(x, c), -var(x + d, c)});
            }
        }
    }
    return cnf;
}

static CnfFormula build_w_3_3_cnf(int N, const std::string& fam) {
    std::vector<int> steps;
    for (int d = 1; 2 * d < N; ++d)
        if (in_family(fam, d)) steps.push_back(d);
    CnfFormula cnf;
    cnf.num_vars = N * 3;
    auto var = [&](int x, int c) -> int32_t { return x * 3 + c + 1; };
    for (int x = 0; x < N; ++x) {
        cnf.clauses.push_back({var(x, 0), var(x, 1), var(x, 2)});
        cnf.clauses.push_back({-var(x, 0), -var(x, 1)});
        cnf.clauses.push_back({-var(x, 0), -var(x, 2)});
        cnf.clauses.push_back({-var(x, 1), -var(x, 2)});
    }
    cnf.clauses.push_back({var(0, 0)});
    if (N >= 2) cnf.clauses.push_back({-var(1, 2)}); // RGS: v1 in {0, 1}
    for (int x = 0; x < N; ++x) {
        for (int d : steps) {
            if (x + 2 * d >= N) break;
            for (int c = 0; c < 3; ++c)
                cnf.clauses.push_back({-var(x, c), -var(x + d, c), -var(x + 2 * d, c)});
        }
    }
    return cnf;
}

static void run_part3_exact_closures() {
    std::cout << "\n======================================================================\n";
    std::cout << "PART 3: CLOSING OPEN EXACT THRESHOLDS (ExtPar5, W_D(2,5), W_{a^2+3b^2}(3,3))\n";
    std::cout << "======================================================================\n";
    std::vector<ExactClosure> closures;

    // 3A. Close ExtPar5_{a^2+3b^2}(2) and ExtPar5_{P-1}(2) (OPEN in kelley_meka_exterior_vdw_2026!)
    for (const auto& [name, fam, startN, maxN] : std::vector<std::tuple<std::string,std::string,int,int>>{
             {"ExtPar5_a2_3b2_2", "a2_3b2", 18, 45},
             {"ExtPar5_pm1_2",    "pm1",    14, 42},
         }) {
        auto t0 = Clock::now();
        ExactClosure ec;
        ec.name = name;
        ec.prob = "ExtPar5_2D";
        ec.family = fam;
        // Exponential / stepped bracket search to find SAT..UNSAT quickly
        int lo = startN, hi = -1;
        std::vector<int> best_wit;
        for (int N = startN; N <= maxN; ++N) {
            CnfFormula cnf = build_extpar5_2d_cnf(N, fam);
            auto res = solve_with_cadical_proof(cnf, false, 300000);
            if (res.status == SatStatus::SAT) {
                lo = N;
                best_wit = model_to_bits(res.model, N * N);
                std::cout << "  [ExtPar5] " << name << " N=" << N << " SAT (" << cnf.clauses.size() << " cls)\n" << std::flush;
            } else if (res.status == SatStatus::UNSAT) {
                hi = N;
                std::cout << "  [ExtPar5] " << name << " N=" << N << " UNSAT! Recording proof...\n" << std::flush;
                break;
            } else {
                std::cout << "  [ExtPar5] " << name << " N=" << N << " UNKNOWN (cap hit)\n" << std::flush;
                break;
            }
        }
        ec.sat_N = lo;
        ec.witness = best_wit;
        if (hi == lo + 1) {
            CnfFormula cnf = build_extpar5_2d_cnf(hi, fam);
            auto res = solve_with_cadical_proof(cnf, true, 1500000);
            if (res.status == SatStatus::UNSAT) {
                auto dv = Flat2WLVerifier::verify_drup(cnf, res.drup, true);
                std::string lerr;
                bool lok = dv.verified_unsat && Flat2WLVerifier::verify_lrat(cnf, dv.trimmed_lrat, &lerr);
                if (!lok) {
                    std::cerr << "DRUP/LRAT failed on " << name << ": " << dv.error << " " << lerr << "\n";
                    std::exit(1);
                }
                ec.unsat_N = hi;
                ec.drup_steps = dv.rup_steps_checked;
                ec.lrat_steps = dv.trimmed_lrat_steps;
                write_dimacs_cnf(OUT_DIR / (name + "_eq_" + std::to_string(hi) + ".cnf"), cnf);
                write_text_drup(OUT_DIR / (name + "_eq_" + std::to_string(hi) + ".drup"), res.drup);
                std::cout << "  *** [EXACT CLOSED] " << name << " == " << hi
                          << " (DRUP=" << ec.drup_steps << ", LRAT=" << ec.lrat_steps
                          << ", " << std::fixed << std::setprecision(2) << elapsed_s(t0) << "s) ***\n" << std::flush;
            }
        }
        closures.push_back(std::move(ec));
    }

    // 3B. Exact 5-Color Chromatic Thresholds W_D(2, 5) for a^2+2b^2, a^2+b^2, a^2+3b^2, P-1, and Pure Squares!
    for (const auto& [name, fam, startN, maxN] : std::vector<std::tuple<std::string,std::string,int,int>>{
             {"W_a2_2b2_2_5", "a2_2b2",  8,  30},
             {"W_a2_b2_2_5",  "a2_b2",  11,  35},
             {"W_a2_3b2_2_5", "a2_3b2", 17,  60},
             {"W_pm1_2_5",    "pm1",    17,  60},
             {"W_n2_2_5",     "squares",58, 160},
         }) {
        auto t0 = Clock::now();
        ExactClosure ec;
        ec.name = name;
        ec.prob = "W_2_5";
        ec.family = fam;
        int lo = startN, hi = -1;
        std::vector<int> best_wit;
        // First jump by +4 for pure squares to avoid scanning 58..110 one by one
        int step_inc = (fam == "squares") ? 5 : 1;
        for (int N = startN; N <= maxN; N += step_inc) {
            CnfFormula cnf = build_w_2_r_cnf(N, 5, fam);
            auto res = solve_with_cadical_proof(cnf, false, (fam == "squares") ? 200000 : 800000);
            if (res.status == SatStatus::SAT) {
                lo = N;
                best_wit = model_to_rcols(res.model, N, 5);
                if (fam == "squares")
                    std::cout << "  [W(2,5)] " << name << " N=" << N << " SAT\n" << std::flush;
            } else if (res.status == SatStatus::UNSAT) {
                hi = N;
                break;
            } else {
                std::cout << "  [W(2,5)] " << name << " N=" << N << " UNKNOWN (LB >= " << (lo + 1) << ")\n" << std::flush;
                break;
            }
        }
        // Binary refine if step_inc > 1 and hi found
        if (hi > 0 && step_inc > 1) {
            while (hi - lo > 1) {
                int mid = (lo + hi) / 2;
                CnfFormula cnf = build_w_2_r_cnf(mid, 5, fam);
                auto res = solve_with_cadical_proof(cnf, false, 600000);
                if (res.status == SatStatus::SAT) {
                    lo = mid;
                    best_wit = model_to_rcols(res.model, mid, 5);
                } else if (res.status == SatStatus::UNSAT) {
                    hi = mid;
                } else {
                    hi = -1;
                    break;
                }
            }
        }
        ec.sat_N = lo;
        ec.witness = best_wit;
        if (hi == lo + 1) {
            CnfFormula cnf = build_w_2_r_cnf(hi, 5, fam);
            auto res = solve_with_cadical_proof(cnf, true, 1500000);
            if (res.status == SatStatus::UNSAT) {
                auto dv = Flat2WLVerifier::verify_drup(cnf, res.drup, true);
                std::string lerr;
                bool lok = dv.verified_unsat && Flat2WLVerifier::verify_lrat(cnf, dv.trimmed_lrat, &lerr);
                if (!lok) {
                    std::cerr << "DRUP/LRAT failed on " << name << "\n";
                    std::exit(1);
                }
                ec.unsat_N = hi;
                ec.drup_steps = dv.rup_steps_checked;
                ec.lrat_steps = dv.trimmed_lrat_steps;
                write_dimacs_cnf(OUT_DIR / (name + "_eq_" + std::to_string(hi) + ".cnf"), cnf);
                write_text_drup(OUT_DIR / (name + "_eq_" + std::to_string(hi) + ".drup"), res.drup);
                std::cout << "  *** [EXACT CLOSED] " << name << " == " << hi
                          << " (DRUP=" << ec.drup_steps << ", LRAT=" << ec.lrat_steps
                          << ", " << std::fixed << std::setprecision(2) << elapsed_s(t0) << "s) ***\n" << std::flush;
            }
        } else {
            std::cout << "  [W(2,5) LB] " << name << " >= " << (lo + 1)
                      << " (" << std::fixed << std::setprecision(2) << elapsed_s(t0) << "s)\n" << std::flush;
        }
        closures.push_back(std::move(ec));
    }

    // 3C. Push W_{a^2+3b^2}(3, 3) direct SAT LB far beyond 87!
    {
        auto t0 = Clock::now();
        ExactClosure ec;
        ec.name = "W_a2_3b2_3_3_direct";
        ec.prob = "W_3_3";
        ec.family = "a2_3b2";
        int lo = 87;
        std::vector<int> best_wit;
        for (int N : {95, 105, 115, 125, 135, 145, 155, 165, 175, 185, 195, 205}) {
            CnfFormula cnf = build_w_3_3_cnf(N, "a2_3b2");
            auto res = solve_with_cadical_proof(cnf, false, 300000);
            if (res.status == SatStatus::SAT) {
                lo = N;
                best_wit = model_to_rcols(res.model, N, 3);
                std::cout << "  [W_c3(3,3)] N=" << N << " SAT => LB >= " << (N + 1)
                          << " (" << std::fixed << std::setprecision(2) << elapsed_s(t0) << "s)\n" << std::flush;
            } else if (res.status == SatStatus::UNSAT) {
                std::cout << "  [W_c3(3,3)] N=" << N << " UNSAT!\n" << std::flush;
                break;
            } else {
                std::cout << "  [W_c3(3,3)] N=" << N << " UNKNOWN (budget cap)\n" << std::flush;
                break;
            }
        }
        ec.sat_N = lo;
        ec.witness = best_wit;
        closures.push_back(std::move(ec));
    }

    std::ofstream jf(OUT_DIR / "exact_closures_v4.json");
    jf << "{\n  \"closures\": [\n";
    for (size_t i = 0; i < closures.size(); ++i) {
        const auto& c = closures[i];
        jf << "    {\"name\":\"" << c.name << "\",\"prob\":\"" << c.prob
           << "\",\"family\":\"" << c.family << "\",\"sat_N\":" << c.sat_N
           << ",\"unsat_N\":" << c.unsat_N << ",\"drup_steps\":" << c.drup_steps
           << ",\"lrat_steps\":" << c.lrat_steps
           << ",\"witness\":" << vec_to_json(c.witness) << "}"
           << (i + 1 < closures.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
}

// ============================================================================
// PART 4: 16-THREAD 3-COLORING SUPER-KERNEL DUMP FOR a^2+3b^2 AT N=20, N=21
// ============================================================================
static void dump_3col_bin(const std::string& label, int N, const std::vector<int>& steps, uint64_t max_cols) {
    auto t0 = Clock::now();
    std::vector<std::vector<std::pair<int,int>>> triples_at(N);
    for (int d : steps)
        for (int i = 2 * d; i < N; ++i)
            triples_at[i].push_back({i - 2 * d, i - d});

    // Generate prefixes of length P = 7 for OpenMP parallelism
    constexpr int P = 7;
    struct Pref { std::array<uint8_t, P> c; bool seen1; };
    std::vector<Pref> prefs;
    {
        std::array<uint8_t, P> cur{};
        cur[0] = 0;
        auto bt_p = [&](auto&& self, int i, bool seen1) -> void {
            if (i == P) { prefs.push_back({cur, seen1}); return; }
            int lim = seen1 ? 3 : 2;
            for (int col = 0; col < lim; ++col) {
                bool bad = false;
                for (auto [a, b] : triples_at[i])
                    if (cur[a] == col && cur[b] == col) { bad = true; break; }
                if (!bad) {
                    cur[i] = static_cast<uint8_t>(col);
                    self(self, i + 1, seen1 || (col == 1));
                }
            }
        };
        bt_p(bt_p, 1, false);
    }

    std::atomic<bool> overflow{false};
    std::atomic<uint64_t> total{0};
    std::vector<std::vector<uint8_t>> buckets(prefs.size());

    #pragma omp parallel for schedule(dynamic, 1)
    for (int pi = 0; pi < static_cast<int>(prefs.size()); ++pi) {
        if (overflow.load(std::memory_order_relaxed)) continue;
        std::vector<uint8_t> local;
        std::array<uint8_t, 32> c{};
        for (int j = 0; j < P; ++j) c[j] = prefs[pi].c[j];
        uint64_t lcnt = 0;
        auto bt = [&](auto&& self, int i, bool seen1) -> void {
            if (overflow.load(std::memory_order_relaxed)) return;
            if (i == N) {
                local.insert(local.end(), c.begin(), c.begin() + N);
                if ((++lcnt & 4095) == 0) {
                    if (total.fetch_add(4096, std::memory_order_relaxed) + 4096 > max_cols)
                        overflow.store(true, std::memory_order_relaxed);
                }
                return;
            }
            int lim = seen1 ? 3 : 2;
            for (int col = 0; col < lim; ++col) {
                bool bad = false;
                for (auto [a, b] : triples_at[i])
                    if (c[a] == col && c[b] == col) { bad = true; break; }
                if (!bad) {
                    c[i] = static_cast<uint8_t>(col);
                    self(self, i + 1, seen1 || (col == 1));
                }
            }
        };
        bt(bt, P, prefs[pi].seen1);
        total.fetch_add(lcnt & 4095, std::memory_order_relaxed);
        buckets[pi] = std::move(local);
    }

    if (overflow.load()) {
        std::cout << "  [ENUM SKIP] " << label << " N=" << N << " exceeded cap " << max_cols
                  << " (" << std::fixed << std::setprecision(2) << elapsed_s(t0) << "s)\n" << std::flush;
        return;
    }
    uint64_t exact_cnt = 0;
    for (const auto& b : buckets) exact_cnt += b.size() / N;
    fs::path p = OUT_DIR / (label + ".bin");
    std::ofstream out(p, std::ios::binary);
    uint32_t hdr[2] = {static_cast<uint32_t>(exact_cnt), static_cast<uint32_t>(N)};
    out.write(reinterpret_cast<const char*>(hdr), 8);
    for (const auto& b : buckets)
        if (!b.empty()) out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    std::cout << "  [ENUM DUMP] " << label << " N=" << N << " cols=" << exact_cnt
              << " (" << std::fixed << std::setprecision(2) << elapsed_s(t0) << "s)\n" << std::flush;
}

} // namespace

int main() {
    auto t0 = Clock::now();
    fs::create_directories(OUT_DIR);

    run_part1_cyclic52_primes();
    run_part2_composite_and_qtorus_lifts();
    run_part3_exact_closures();

    std::cout << "\n======================================================================\n";
    std::cout << "PART 4: 16-THREAD SUPER-KERNEL DUMPS (a^2+3b^2 AT N=20, 21)\n";
    std::cout << "======================================================================\n";
    dump_3col_bin("c3_N20", 20, {1, 3, 4, 7, 9}, 2500000);
    dump_3col_bin("c3_N21", 21, {1, 3, 4, 7, 9}, 3500000);

    std::cout << "\nALL RESEARCH_PUSH_V4 C++20 CAMPAIGNS FINISHED in "
              << std::fixed << std::setprecision(2) << elapsed_s(t0) << "s.\n";
    return 0;
}
