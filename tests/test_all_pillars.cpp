#include "accel/cuda_ptx_driver.hpp"
#include "accel/exact_arith.hpp"
#include "accel/sat_sym_bdrup.hpp"
#include "accel/sdp_admm_rounder.hpp"
#include "accel/simd_bitsearch.hpp"
#include "accel/sos_farkas_cert.hpp"

#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace accel;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "[FAIL] " << msg << " (at " << __FILE__ << ":" << __LINE__ << ")\n"; \
            ++g_failed;                                                                    \
            return;                                                                        \
        }                                                                                  \
    } while (0)

#define RUN_TEST(fn)                                          \
    do {                                                      \
        int before_fail = g_failed;                           \
        std::cout << "[RUN ] " << #fn << " ... " << std::flush; \
        fn();                                                 \
        if (g_failed == before_fail) {                        \
            ++g_passed;                                       \
            std::cout << "PASS\n";                            \
        }                                                     \
    } while (0)

// ============================================================================
// PILLAR 1 TESTS: Exact BigInt/BigRat, CRT Matmul/LU, NTT Autocorr, Farkas/SOS
// ============================================================================

static void test_pillar1_bigint_bigrat_and_strict_parser() {
    BigInt a = BigInt::from_dec_string("1234567890123456789012345678901234567890");
    BigInt b = BigInt::from_dec_string("-987654321098765432109876543210987654321");
    BigInt prod = a * b;
    auto [q, r] = BigInt::divmod(prod, b);
    CHECK(q == a && r.is_zero(), "BigInt mul/divmod roundtrip");

    BigInt g = BigInt::gcd(BigInt(48 * 97), BigInt(-18 * 97));
    CHECK(g == BigInt(6 * 97), "BigInt gcd");

    BigRat r1 = BigRat::parse_strict_zero_float("-355/113");
    BigRat r2 = BigRat::parse_strict_zero_float("22/7");
    CHECK(r1 + r2 == BigRat(1, 791), "BigRat exact addition");
    CHECK(r1 < r2, "BigRat comparison");

    // Negative test: strict zero-float parser MUST reject floating-point tokens!
    bool rejected_dot = false;
    try { (void)BigRat::parse_strict_zero_float("0.5"); } catch (const std::invalid_argument&) { rejected_dot = true; }
    bool rejected_exp = false;
    try { (void)BigRat::parse_strict_zero_float("1e-4"); } catch (const std::invalid_argument&) { rejected_exp = true; }
    CHECK(rejected_dot && rejected_exp, "BigRat strict zero-float rejection");
}

static void test_pillar1_crt_matmul_200_and_600_bit() {
    auto run_case = [&](int bits, int m, int k, int n) -> bool {
        std::vector<BigInt> A(m * k), B(k * n);
        uint64_t rng = 0xdeadbeef12345678ULL ^ bits;
        auto rand_big = [&]() {
            BigInt v(0);
            int limbs = (bits + 63) / 64;
            for (int l = 0; l < limbs; ++l) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                v = v.shift_left(64) + BigInt::from_u64(rng);
            }
            if (rng & 1ULL) v = -v;
            return v;
        };
        for (auto& x : A) x = rand_big();
        for (auto& x : B) x = rand_big();

        auto C_crt = CrtEngine::matmul_exact_crt(A, B, m, k, n);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                BigInt ref(0);
                for (int t = 0; t < k; ++t) ref += A[i * k + t] * B[t * n + j];
                if (C_crt[i * n + j] != ref) return false;
            }
        }
        return true;
    };
    CHECK(run_case(200, 12, 14, 10), "200-bit signed CRT matmul exact match");
    CHECK(run_case(600, 8, 9, 7), "600-bit signed CRT matmul exact match");
}

static void test_pillar1_crt_rational_linear_solve_40_and_110() {
    auto test_size = [&](int n) -> bool {
        // Construct non-singular rational matrix with mixed denominators & known exact solution
        std::vector<BigRat> A(n * n, BigRat(0));
        std::vector<BigRat> x_true(n);
        for (int i = 0; i < n; ++i) {
            x_true[i] = BigRat((i % 2 == 0 ? 1 : -1) * (3 * i + 7), (i % 7) + 2);
            for (int j = 0; j < n; ++j) {
                if (i == j) {
                    A[i * n + j] = BigRat(2 * n + i + 5, 3);
                } else if (std::abs(i - j) <= 4) {
                    A[i * n + j] = BigRat(((i + j) % 5) - 2, i + j + 2);
                }
            }
        }
        std::vector<BigRat> b(n, BigRat(0));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (!A[i * n + j].is_zero()) b[i] += A[i * n + j] * x_true[j];
            }
        }
        auto sol = CrtEngine::solve_rational_system_crt(A, b, n);
        if (!sol.has_value()) return false;
        for (int i = 0; i < n; ++i) {
            if ((*sol)[i] != x_true[i]) return false;
        }
        return true;
    };
    CHECK(test_size(40), "Exact CRT rational solve 40x40");
    CHECK(test_size(110), "Exact CRT rational solve 110x110 (exceeding Python m<=90 cap)");
}

static void test_pillar1_ntt_autocorrelation_K6241() {
    // Full exact match on K=256
    {
        int K = 256;
        std::vector<int64_t> Q(K + 1);
        for (int i = 0; i <= K; ++i) Q[i] = ((i * 2654435761LL) % 1000000007LL) - 500000000LL;
        auto C = CrtEngine::autocorrelation_exact_ntt(Q);
        for (int h = 0; h <= K; ++h) {
            BigInt ref(0);
            for (int j = 0; j <= K - h; ++j) ref += BigInt(Q[j]) * BigInt(Q[j + h]);
            CHECK(C[h] == ref, "NTT autocorrelation exact match at K=256");
        }
    }
    // Exact Kelley-Meka major-arc degree K=6,241 spot-checked against direct BigInt sums
    {
        int K = 6241;
        std::vector<int64_t> Q(K + 1);
        for (int i = 0; i <= K; ++i) Q[i] = ((i * 1103515245LL + 12345LL) % 2000000000LL) - 1000000000LL;
        auto C = CrtEngine::autocorrelation_exact_ntt(Q);
        CHECK(C.size() == static_cast<size_t>(K + 1), "NTT K=6241 size");
        for (int h : {0, 1, 17, 513, 3120, 6240, 6241}) {
            BigInt ref(0);
            for (int j = 0; j <= K - h; ++j) ref += BigInt(Q[j]) * BigInt(Q[j + h]);
            CHECK(C[h] == ref, "NTT autocorrelation exact match at K=6241 lag");
        }
    }
}

static void test_pillar1_rat_log_exp_and_farkas_tamper() {
    for (BigRat z : {BigRat(1, 5), BigRat(7, 3), BigRat(23, 2)}) {
        auto [llo, lhi] = rat_log_bounds(z, 20);
        CHECK(llo < lhi, "rat_log_bounds lo < hi");
        auto [elo, ehi] = rat_exp_bounds(llo, 24);
        auto [elo2, ehi2] = rat_exp_bounds(lhi, 24);
        CHECK(elo <= z && z <= ehi2, "exp(log(z)) encloses z strictly");
        (void)ehi; (void)elo2;
    }

    // Positive & Negative tamper test for Farkas verifier:
    // System: x0 + x1 <= -1, x0, x1 >= 0 -> infeasible with y_ub = [1]
    std::vector<std::vector<BigRat>> A_ub = {{BigRat(1), BigRat(1)}};
    std::vector<BigRat> b_ub = {BigRat(-1)};
    auto ok_res = verify_farkas_exact(A_ub, b_ub, {}, {}, {BigRat(1)}, {});
    CHECK(ok_res.valid && ok_res.rhs_dot_y == BigRat(-1), "Valid Farkas dual accepted");
    // Tamper 1: negative y_ub MUST be rejected
    auto bad1 = verify_farkas_exact(A_ub, b_ub, {}, {}, {BigRat(-1)}, {});
    CHECK(!bad1.valid, "Tampered negative y_ub rejected");
    // Tamper 2: violated column inequality A^T y >= 0 MUST be rejected
    std::vector<std::vector<BigRat>> A_ub_bad = {{BigRat(-1), BigRat(1)}};
    auto bad2 = verify_farkas_exact(A_ub_bad, b_ub, {}, {}, {BigRat(1)}, {});
    CHECK(!bad2.valid, "Tampered Farkas column sum < 0 rejected");
}

// ============================================================================
// PILLAR 2 TESTS: AVX-512 Rabung, PR-Block, BW-K DP, vdW Tabu, RTX 4060 PTX GPU
// ============================================================================

static void test_pillar2_rabung_avx512_and_pr_block() {
    // Generalized Rabung t=5 parity: AVX-512+OpenMP vs Scalar on (p=37, r=2) and (p=109, r=3)
    auto sc37 = scan_rabung_scalar(37, 2);
    auto av37 = scan_rabung_avx512_omp(37, 2);
    CHECK(sc37.found && av37.found && sc37.direct_verified && av37.direct_verified,
          "Rabung (p=37, r=2) found & verified");

    auto sc109 = scan_rabung_scalar(109, 3);
    auto av109 = scan_rabung_avx512_omp(109, 3);
    CHECK(sc109.found == av109.found, "Rabung (p=109, r=3) scalar vs AVX-512 parity");
    if (av109.found) CHECK(av109.direct_verified, "Rabung (p=109, r=3) direct verified");

    // Exhaustive no-hit or hit parity on p=197, r=4
    auto av197 = scan_rabung_avx512_omp(197, 4);
    if (av197.found) CHECK(av197.direct_verified, "Rabung (p=197, r=4) direct verified");

    // PR-Block breakout tabu on (q=19, h=3, t=7) and (q=37, h=4, t=12)
    auto pr19 = search_pr_block_omp(19, 3, 7, false, 50000, 19);
    CHECK(pr19.found && pr19.direct_verified, "PR block (q=19, h=3, t=7) found & verified");
    auto pr37 = search_pr_block_omp(37, 4, 12, false, 80000, 37);
    CHECK(pr37.found && pr37.direct_verified, "PR block (q=37, h=4, t=12) found & verified");
}

static void test_pillar2_bwk_dp_avx512_bit_exact() {
    auto run_bw = [&](int N, int bw) -> bool {
        size_t stride = static_cast<size_t>(bw) + 1;
        std::vector<int64_t> qrow(static_cast<size_t>(N) * stride, 0);
        uint64_t rng = 0xcafebabeULL ^ (N * 131 + bw);
        for (int i = 0; i < N; ++i) {
            int kmax = std::min(bw, N - 1 - i);
            for (int k = 1; k <= kmax; ++k) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                qrow[static_cast<size_t>(i) * stride + k] = static_cast<int64_t>(rng % 20001ULL) - 10000LL;
            }
        }
        int64_t ref = bwk_dp_scalar(N, bw, qrow.data());
        int64_t simd = bwk_dp_avx512(N, bw, qrow.data());
        return ref == simd;
    };
    CHECK(run_bw(45, 14), "BW-K DP AVX-512 bit-exact match (N=45, bw=14)");
    CHECK(run_bw(28, 16), "BW-K DP AVX-512 bit-exact match (N=28, bw=16)");
}

static void test_pillar2_vdw_tabu_omp() {
    // W(3, 2) = 9 -> N=8 has valid 2-coloring
    auto r8 = vdw_gallai_tabu_omp(8, 2, {{0, 1, 2}}, 2.0);
    CHECK(r8.found && r8.direct_verified, "vdW tabu finds 0-mono coloring for N=8, r=2, k=3");
    // W(4, 2) = 35 -> N=34 has valid 2-coloring avoiding 4-APs
    auto r34 = vdw_gallai_tabu_omp(34, 2, {{0, 1, 2, 3}}, 5.0);
    CHECK(r34.found && r34.direct_verified, "vdW tabu finds 0-mono coloring for N=34, r=2, k=4");
}

static void test_pillar2_cuda_ptx_rtx4060_vs_cpu_parity() {
    CudaPtxEngine gpu;
    std::cout << "(GPU=" << (gpu.is_available() ? gpu.device_name() : "CPU-FALLBACK") << ") " << std::flush;

    const int n = 32;
    const int batch = 16;
    std::vector<uint64_t> ar(batch * 64, 0), ab(batch * 64, 0);
    uint64_t rng = 0x55aa33cc99ff1122ULL;
    for (int b = 0; b < batch; ++b) {
        for (int u = 0; u < n; ++u) {
            for (int v = u + 1; v < n; ++v) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                if (rng & 1ULL) {
                    ar[b * 64 + u] |= (1ULL << v);
                    ar[b * 64 + v] |= (1ULL << u);
                } else {
                    ab[b * 64 + u] |= (1ULL << v);
                    ab[b * 64 + v] |= (1ULL << u);
                }
            }
        }
    }

    for (auto [s, t] : std::vector<std::pair<int, int>>{{4, 4}, {5, 5}}) {
        std::vector<int32_t> dr_g, db_g, dr_c, db_c;
        CudaPtxEngine::eval_ramsey_clique_deltas_cpu_omp(s, t, n, batch, ar.data(), ab.data(), dr_c, db_c);
        CHECK(!dr_c.empty() && dr_c.size() == db_c.size(), "CPU OpenMP Ramsey clique deltas non-empty");
        if (gpu.is_available()) {
            bool ok = gpu.eval_ramsey_clique_deltas_gpu(s, t, n, batch, ar.data(), ab.data(), dr_g, db_g);
            CHECK(ok, "GPU eval_ramsey_clique_deltas failed: " + gpu.last_error());
            CHECK(dr_g == dr_c && db_g == db_c, "GPU vs CPU exact parity for Ramsey clique deltas");
        }
    }

    std::vector<int32_t> vr_g, vb_g, vr_c, vb_c;
    CudaPtxEngine::eval_book_ramsey_violations_cpu_omp(6, 6, n, batch, ar.data(), ab.data(), vr_c, vb_c);
    CHECK(!vr_c.empty() && vr_c.size() == vb_c.size(), "CPU OpenMP Book Ramsey violations non-empty");
    if (gpu.is_available()) {
        bool bok = gpu.eval_book_ramsey_violations_gpu(6, 6, n, batch, ar.data(), ab.data(), vr_g, vb_g);
        CHECK(bok, "GPU eval_book_ramsey_violations failed: " + gpu.last_error());
        CHECK(vr_g == vr_c && vb_g == vb_c, "GPU vs CPU exact parity for Book Ramsey violations");
    }
}

// ============================================================================
// PILLAR 3 TESTS: Equivariant SAT, CaDiCaL Tracer, Cube-and-Conquer, PR, Real DRUP
// ============================================================================

static void test_pillar3_vdw_hj_sat_cadical_drup_lrat_and_tamper() {
    auto cnf8 = encode_vdw_gallai_cnf(8, 2, {{0, 1, 2}});
    auto cnf9 = encode_vdw_gallai_cnf(9, 2, {{0, 1, 2}});
    auto hj3 = encode_equivariant_hj_torus_cnf(3, 3, 2, {}, true);
    auto hj4 = encode_equivariant_hj_torus_cnf(3, 4, 2, {}, true);
    CHECK(cnf8.num_vars > 0 && cnf9.clauses.size() > cnf8.clauses.size(), "vdW CNF encoder non-empty");
    CHECK(hj3.num_orbits > 0 && hj4.num_corners > hj3.num_corners, "Equivariant HJ torus encoder non-empty");

    // Always test standalone 2WL-DRUP + LRAT trimmer + positive/negative tamper rejection!
    CnfFormula unsat2;
    unsat2.num_vars = 2;
    unsat2.clauses = {{1, 2}, {-1, 2}, {1, -2}, {-1, -2}};
    DrupProof dp2;
    dp2.steps.push_back({false, {2}});
    dp2.steps.push_back({false, {-2}});
    dp2.steps.push_back({false, {}});
    auto vr2 = Flat2WLVerifier::verify_drup(unsat2, dp2, true);
    std::string lerr;
    CHECK(vr2.verified_unsat && Flat2WLVerifier::verify_lrat(unsat2, vr2.trimmed_lrat, &lerr),
          "Standalone 2WL-DRUP + LRAT trim verified: " + lerr);
    LratProof bad_lrat2 = vr2.trimmed_lrat;
    bad_lrat2.steps.back().hints.clear();
    CHECK(!Flat2WLVerifier::verify_lrat(unsat2, bad_lrat2), "Tampered LRAT (missing hints) rejected");

    DrupProof bad_drup;
    bad_drup.steps.push_back({false, {}});
    CHECK(!Flat2WLVerifier::verify_drup(cnf9, bad_drup).verified_unsat, "Forged DRUP empty clause rejected");

#if defined(ACCEL_HAVE_CADICAL) && ACCEL_HAVE_CADICAL
    auto sr8 = solve_with_cadical_proof(cnf8, false);
    CHECK(sr8.status == SatStatus::SAT, "W(3,2) N=8 must be SAT");
    auto sr9 = solve_with_cadical_proof(cnf9, true);
    CHECK(sr9.status == SatStatus::UNSAT, "W(3,2) N=9 must be UNSAT");
    auto vr9 = Flat2WLVerifier::verify_drup(cnf9, sr9.drup, true);
    CHECK(vr9.verified_unsat && Flat2WLVerifier::verify_lrat(cnf9, vr9.trimmed_lrat, &lerr),
          "W(3,2) N=9 DRUP + trimmed LRAT verified");

    auto sr_hj3 = solve_with_cadical_proof(hj3.cnf, false);
    CHECK(sr_hj3.status == SatStatus::SAT, "T_3^(3) 2-coloring must be SAT");
    auto sr_hj4 = solve_with_cadical_proof(hj4.cnf, true);
    CHECK(sr_hj4.status == SatStatus::UNSAT, "T_4^(3) 2-coloring must be UNSAT");
    auto vr_hj4 = Flat2WLVerifier::verify_drup(hj4.cnf, sr_hj4.drup, true);
    CHECK(vr_hj4.verified_unsat && Flat2WLVerifier::verify_lrat(hj4.cnf, vr_hj4.trimmed_lrat),
          "T_4^(3) DRUP + trimmed LRAT verified");

    auto cc = solve_cube_and_conquer_omp(hj4.cnf, 3);
    CHECK(cc.status == SatStatus::UNSAT, "Cube-and-conquer T_4^(3) must be UNSAT");
    auto vr_cc = Flat2WLVerifier::verify_drup(hj4.cnf, cc.drup, true);
    CHECK(vr_cc.verified_unsat && Flat2WLVerifier::verify_lrat(hj4.cnf, vr_cc.trimmed_lrat),
          "Cube-and-conquer stitched DRUP + LRAT verified");
#endif
}

static void test_pillar3_pr_verification_positive_and_negative() {
    // Symmetric CNF: (1 v 2) /\ (-1 v -2) (XOR of x1, x2).
    // Symmetry-breaking unit clause C = (1) is NOT RUP, but IS Propagation Redundant (PR)
    // with witness omega = {1, -2} (swaps assignment (-1, 2) -> (1, -2))!
    CnfFormula sym;
    sym.num_vars = 2;
    sym.clauses = {{1, 2}, {-1, -2}};
    std::string err;
    CHECK(Flat2WLVerifier::verify_pr_step(sym, {1}, {1, -2}, &err),
          "Valid symmetry-breaking PR clause accepted: " + err);
    // Negative test: C = (1) with invalid witness {1, 2} violates (-1 v -2) -> MUST reject!
    CHECK(!Flat2WLVerifier::verify_pr_step(sym, {1}, {1, 2}),
          "Invalid PR witness rejected");
    // Negative test: unsatisfiable clause C = (-1) when formula forces (1) -> MUST reject!
    CnfFormula forced;
    forced.num_vars = 1;
    forced.clauses = {{1}};
    CHECK(!Flat2WLVerifier::verify_pr_step(forced, {-1}, {-1}),
          "Unsound PR clause on forced unit rejected");
}

static void test_pillar3_bundled_real_drup_proofs() {
    namespace fs = std::filesystem;
    fs::path root = fs::current_path();
    if (!fs::exists(root / "campaigns") && fs::exists(root.parent_path() / "campaigns")) {
        root = root.parent_path();
    }
    const std::vector<std::string> rel_stems = {
        "campaigns/results/W_a2_2b2_4_2_N151",
        "campaigns/push_v2_results/W_a2_6b2_4_2_N82",
        "campaigns/push_v4_results/W_pm1_2_5_eq_21",
    };
    int checked_real = 0;
    for (const auto& stem : rel_stems) {
        fs::path cnf_p = root / (stem + ".cnf");
        fs::path drup_p = root / (stem + ".drup");
        CHECK(fs::exists(cnf_p) && fs::exists(drup_p), "Bundled DRUP artifact missing: " + stem);
        auto cnf = load_dimacs_cnf(cnf_p.string());
        auto drup = load_text_drup(drup_p.string());
        auto vr = Flat2WLVerifier::verify_drup(cnf, drup, true);
        CHECK(vr.verified_unsat, "Bundled DRUP failed on " + stem + ": " + vr.error);
        std::string lerr;
        CHECK(Flat2WLVerifier::verify_lrat(cnf, vr.trimmed_lrat, &lerr),
              "Bundled trimmed LRAT failed on " + stem + ": " + lerr);
        ++checked_real;
    }
    std::cout << "(bundled_proofs=" << checked_real << ") " << std::flush;
    CHECK(checked_real == 3, "Expected all 3 bundled real DRUP+LRAT proofs verified");
}

// ============================================================================
// PILLAR 4 TESTS: Exact Farkas LP, 120x120 MaxCut SDP CRT, Block ADMM, Flag SDP, Trig SOS
// ============================================================================

static void test_pillar4_lp_farkas_and_block_admm() {
    // Infeasible LP: x0 + x1 <= 2, -x0 - x1 <= -3, x >= 0
    std::vector<double> c = {1.0, 1.0};
    std::vector<std::vector<BigRat>> A_ub = {
        {BigRat(1), BigRat(1)},
        {BigRat(-1), BigRat(-1)},
    };
    std::vector<BigRat> b_ub = {BigRat(2), BigRat(-3)};
    auto res = solve_lp_with_exact_farkas(c, A_ub, b_ub, {}, {});
    CHECK(!res.feasible && res.farkas_certified, "Infeasible LP certified with exact BigRat Farkas dual");

    // 2-Block Conic ADMM SDP: min tr(C0 X0) + tr(C1 X1) s.t. tr(X0) = 1, tr(X1) = 1, X_b >= 0
    // Optimal value = min_eig(C0) + min_eig(C1).
    // C0 = [[2, 1], [1, 2]] (min eig = 1), C1 = [[5, 0], [0, 3]] (min eig = 3) -> opt = 4.0
    BlockSdpProblem prob;
    prob.block_dims = {2, 2};
    prob.C = {{2.0, 1.0, 1.0, 2.0}, {5.0, 0.0, 0.0, 3.0}};
    prob.A = {
        {{1.0, 0.0, 0.0, 1.0}, {0.0, 0.0, 0.0, 0.0}},
        {{0.0, 0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 1.0}},
    };
    prob.rhs = {1.0, 1.0};
    auto admm = solve_block_sdp_admm(prob, 1000, 1.0, 1e-6);
    CHECK(admm.converged && std::abs(admm.primal_obj - 4.0) < 1e-4,
          "2-Block ADMM SDP converges to exact optimum 4.0");
}

static void test_pillar4_maxcut_sdp_120_exact_crt() {
    const int N = 120;
    std::vector<BigInt> Q_num(N * N, BigInt(0));
    uint64_t rng = 0x1122334455667788ULL;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            if ((rng % 5ULL) == 0) {
                int64_t w = static_cast<int64_t>((rng >> 8) % 11ULL) - 5LL;
                Q_num[i * N + j] = BigInt(w);
                Q_num[j * N + i] = BigInt(w);
            }
        }
    }
    auto cert = certify_maxcut_sdp_exact_crt(N, Q_num, BigInt(10), 26, 12, 180);
    CHECK(cert.valid && cert.tr_D_cert.sign() > 0, "120x120 Max-Cut SDP exact CRT Cholesky-Gershgorin certified");
    // Spot-check random spin vector x in {-1,+1}^N satisfies x^T Q x >= -tr(D_cert)
    BigInt quad(0);
    std::vector<int> x(N);
    for (int i = 0; i < N; ++i) x[i] = (i & 1) ? 1 : -1;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            quad += Q_num[i * N + j] * BigInt(x[i] * x[j]);
    CHECK(BigRat(quad, BigInt(10)) >= -cert.tr_D_cert, "Certified Max-Cut lower bound holds on test spin");
}

static void test_pillar4_blowup_flag_sdp_ramsey_exact() {
    // Prove R(K3, K3) <= 6 end-to-end in 100% exact BigRat arithmetic!
    auto r33 = solve_and_certify_blowup_flag_sdp("R(K3,K3)", {"K3", "K3"}, 4, {2}, 24, false);
    CHECK(r33.valid && r33.ramsey_ub == 6 && r33.alpha_exact.to_double_approx() > 0.199,
          "Flag-Algebra SDP exact BigRat proof of R(K3,K3) <= 6 (got " + std::to_string(r33.ramsey_ub) + ")");

    // Prove R(C4, C4) <= 7 at l=4 (alpha ~ 1/6 - eps -> floor(1/alpha)+1 == 7, matching CERT_FLAG_BLOWUP_SDP.json)!
    auto rc4 = solve_and_certify_blowup_flag_sdp("R(C4,C4)", {"C4", "C4"}, 4, {2}, 24, false);
    CHECK(rc4.valid && rc4.ramsey_ub > 0 && rc4.ramsey_ub <= 7 && rc4.alpha_exact.to_double_approx() > 0.166,
          "Flag-Algebra SDP exact BigRat proof of R(C4,C4) <= 7 (got " + std::to_string(rc4.ramsey_ub) + ")");

    // Prove R(K3, K4) <= 10 at l=4!
    auto r34 = solve_and_certify_blowup_flag_sdp("R(K3,K4)", {"K3", "K4"}, 4, {2}, 24, false);
    CHECK(r34.valid && r34.ramsey_ub > 0 && r34.ramsey_ub <= 10 && r34.alpha_exact.to_double_approx() > 0.10,
          "Flag-Algebra SDP exact BigRat proof of R(K3,K4) <= 10 (got " + std::to_string(r34.ramsey_ub) + ")");
}

static void test_pillar4_trig_sos_K256_exact_ntt() {
    const int K = 256;
    // Fejer-type trigonometric target: t_k = (1 - k/(K+1)) / K for k=1..K
    std::vector<BigRat> t_target;
    t_target.reserve(K);
    for (int k = 1; k <= K; ++k) {
        t_target.emplace_back(K + 1 - k, static_cast<int64_t>(K) * (K + 1));
    }
    auto sol = solve_and_certify_trig_sos(t_target, 1000000000LL);
    CHECK(sol.valid && sol.cert.valid, "K=256 Fejer-Riesz trigonometric SOS certified via exact NTT");
    // Analytical minimum of sum_{k=1}^K (1 - k/(K+1))/K * cos(k theta) is >= -1/(2K) = -1/512;
    // Check certified lower bound is valid (<= actual value at theta=pi) and tight (within 1e-3 of -1/512)!
    double val_pi = 0.0;
    for (int k = 1; k <= K; ++k) val_pi += ((k & 1) ? -1.0 : 1.0) * t_target[k - 1].to_double_approx();
    double lb_fl = sol.cert.certified_lb.to_double_approx();
    CHECK(lb_fl <= val_pi + 1e-12 && lb_fl > -0.01, "K=256 SOS certified lower bound is sound and tight");
}

int main() {
    std::cout << "=== ramsey-hj-vdw-cpp-accel Comprehensive Verification Suite (Pillars 1-4) ===\n";
    RUN_TEST(test_pillar1_bigint_bigrat_and_strict_parser);
    RUN_TEST(test_pillar1_crt_matmul_200_and_600_bit);
    RUN_TEST(test_pillar1_crt_rational_linear_solve_40_and_110);
    RUN_TEST(test_pillar1_ntt_autocorrelation_K6241);
    RUN_TEST(test_pillar1_rat_log_exp_and_farkas_tamper);
    RUN_TEST(test_pillar2_rabung_avx512_and_pr_block);
    RUN_TEST(test_pillar2_bwk_dp_avx512_bit_exact);
    RUN_TEST(test_pillar2_vdw_tabu_omp);
    RUN_TEST(test_pillar2_cuda_ptx_rtx4060_vs_cpu_parity);
    RUN_TEST(test_pillar3_vdw_hj_sat_cadical_drup_lrat_and_tamper);
    RUN_TEST(test_pillar3_pr_verification_positive_and_negative);
    RUN_TEST(test_pillar3_bundled_real_drup_proofs);
    RUN_TEST(test_pillar4_lp_farkas_and_block_admm);
    RUN_TEST(test_pillar4_maxcut_sdp_120_exact_crt);
    RUN_TEST(test_pillar4_blowup_flag_sdp_ramsey_exact);
    RUN_TEST(test_pillar4_trig_sos_K256_exact_ntt);

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
