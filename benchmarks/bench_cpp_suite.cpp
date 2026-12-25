#include "accel/cuda_ptx_driver.hpp"
#include "accel/exact_arith.hpp"
#include "accel/sat_sym_bdrup.hpp"
#include "accel/sdp_admm_rounder.hpp"
#include "accel/simd_bitsearch.hpp"

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace accel;

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    std::cout << std::fixed << std::setprecision(3);

    // 1. Pillar 1A: Exact CRT rational linear solve 60x60 (comparable to Python core_exact _exact_rational_solve)
    {
        const int n = 60;
        std::vector<BigRat> A(n * n, BigRat(0)), b(n, BigRat(0));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (i == j) A[i * n + j] = BigRat(2 * n + i + 3, 5);
                else if (std::abs(i - j) <= 3) A[i * n + j] = BigRat(((i * 3 + j) % 7) - 3, i + j + 2);
            }
            b[i] = BigRat(i + 1, 7);
        }
        auto t0 = std::chrono::steady_clock::now();
        auto sol = CrtEngine::solve_rational_system_crt(A, b, n);
        double dt = ms_since(t0);
        std::cout << "BENCH pillar1_crt_lu_60x60 " << dt << " ms ok=" << (sol.has_value() ? 1 : 0) << "\n";
    }

    // 2. Pillar 1B: Exact NTT Integer Autocorrelation K = 6,241 (Kelley-Meka major-arc degree)
    {
        const int K = 6241;
        std::vector<int64_t> Q(K + 1);
        for (int i = 0; i <= K; ++i) Q[i] = ((i * 1103515245LL + 12345LL) % 2000000000LL) - 1000000000LL;
        auto t0 = std::chrono::steady_clock::now();
        auto C = CrtEngine::autocorrelation_exact_ntt(Q);
        double dt = ms_since(t0);
        std::cout << "BENCH pillar1_ntt_autocorr_K6241 " << dt << " ms C0_bits=" << C[0].bit_length() << "\n";
    }

    // 3. Pillar 2A: Rabung exhaustive bitset-prefix scan (p=401, r=4): Scalar vs AVX-512+OpenMP
    {
        auto sc = scan_rabung_scalar(401, 4);
        auto av = scan_rabung_avx512_omp(401, 4);
        std::cout << "BENCH pillar2_rabung_p401_r4_scalar " << (sc.seconds * 1000.0) << " ms found=" << sc.found << "\n";
        std::cout << "BENCH pillar2_rabung_p401_r4_avx512_omp " << (av.seconds * 1000.0) << " ms found=" << av.found << "\n";
    }

    // 4. Pillar 2B: BW-K Exact int64 DP (N=36, bw=18): Scalar vs AVX-512+OpenMP
    {
        const int N = 36, bw = 18;
        std::vector<int64_t> qrow(static_cast<size_t>(N) * (bw + 1), 0);
        uint64_t rng = 0x9988776655443322ULL;
        for (int i = 0; i < N; ++i) {
            for (int k = 1; k <= std::min(bw, N - 1 - i); ++k) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                qrow[static_cast<size_t>(i) * (bw + 1) + k] = static_cast<int64_t>(rng % 10001ULL) - 5000LL;
            }
        }
        auto t0 = std::chrono::steady_clock::now();
        int64_t r1 = bwk_dp_scalar(N, bw, qrow.data());
        double dt1 = ms_since(t0);
        auto t1 = std::chrono::steady_clock::now();
        int64_t r2 = bwk_dp_avx512(N, bw, qrow.data());
        double dt2 = ms_since(t1);
        std::cout << "BENCH pillar2_bwk_dp_N36_bw18_scalar " << dt1 << " ms val=" << r1 << "\n";
        std::cout << "BENCH pillar2_bwk_dp_N36_bw18_avx512 " << dt2 << " ms val=" << r2 << "\n";
    }

    // 5. Pillar 2C: RTX 4060 CUDA-PTX vs 16T CPU on R(5,5) clique deltas (n=43, batch=64)
    {
        const int n = 43, batch = 64;
        std::vector<uint64_t> ar(batch * 64, 0), ab(batch * 64, 0);
        uint64_t rng = 0xabcdef0123456789ULL;
        for (int b = 0; b < batch; ++b) {
            for (int u = 0; u < n; ++u) {
                for (int v = u + 1; v < n; ++v) {
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                    if (rng & 1ULL) { ar[b * 64 + u] |= (1ULL << v); ar[b * 64 + v] |= (1ULL << u); }
                    else            { ab[b * 64 + u] |= (1ULL << v); ab[b * 64 + v] |= (1ULL << u); }
                }
            }
        }
        std::vector<int32_t> dr_c, db_c, dr_g, db_g;
        auto tc0 = std::chrono::steady_clock::now();
        CudaPtxEngine::eval_ramsey_clique_deltas_cpu_omp(5, 5, n, batch, ar.data(), ab.data(), dr_c, db_c);
        double dt_cpu = ms_since(tc0);
        std::cout << "BENCH pillar2_ramsey_K5_n43_B64_cpu16t " << dt_cpu << " ms\n";

        CudaPtxEngine gpu;
        if (gpu.is_available()) {
            // Warm up PTX JIT compilation once, then measure hot execution
            gpu.eval_ramsey_clique_deltas_gpu(5, 5, n, batch, ar.data(), ab.data(), dr_g, db_g);
            auto tg0 = std::chrono::steady_clock::now();
            gpu.eval_ramsey_clique_deltas_gpu(5, 5, n, batch, ar.data(), ab.data(), dr_g, db_g);
            double dt_gpu = ms_since(tg0);
            std::cout << "BENCH pillar2_ramsey_K5_n43_B64_rtx4060 " << dt_gpu << " ms dev=" << gpu.device_name() << "\n";
        }
    }

    // 6. Pillar 3: Bundled real DRUP verification + LRAT trimming (W_a2_3b2_4_2_N365)
    {
        namespace fs = std::filesystem;
        fs::path root = fs::current_path();
        if (!fs::exists(root / "campaigns") && fs::exists(root.parent_path() / "campaigns")) {
            root = root.parent_path();
        }
        fs::path cnf_p = root / "campaigns/results/W_a2_3b2_4_2_N365.cnf";
        fs::path drup_p = root / "campaigns/results/W_a2_3b2_4_2_N365.drup";
        if (fs::exists(cnf_p) && fs::exists(drup_p)) {
            auto cnf = load_dimacs_cnf(cnf_p.string());
            auto drup = load_text_drup(drup_p.string());
            auto t0 = std::chrono::steady_clock::now();
            auto vr = Flat2WLVerifier::verify_drup(cnf, drup, true);
            double dt = ms_since(t0);
            auto t1 = std::chrono::steady_clock::now();
            bool lok = Flat2WLVerifier::verify_lrat(cnf, vr.trimmed_lrat);
            double dt_lrat = ms_since(t1);
            std::cout << "BENCH pillar3_drup_verify_trim_W_a2_3b2_365 " << dt << " ms rup=" << vr.rup_steps_checked
                      << " lrat=" << vr.trimmed_lrat_steps << "\n";
            std::cout << "BENCH pillar3_lrat_replay_W_a2_3b2_365 " << dt_lrat << " ms ok=" << lok << "\n";
        }
    }

    // 7. Pillar 4: Max-Cut GW Mixing + Exact CRT Cholesky-Gershgorin Certification (N=150)
    {
        const int N = 150;
        std::vector<BigInt> Q_num(N * N, BigInt(0));
        uint64_t rng = 0x3141592653589793ULL;
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                if ((rng % 4ULL) == 0) {
                    int64_t w = static_cast<int64_t>((rng >> 8) % 11ULL) - 5LL;
                    Q_num[i * N + j] = BigInt(w);
                    Q_num[j * N + i] = BigInt(w);
                }
            }
        }
        auto t0 = std::chrono::steady_clock::now();
        auto cert = certify_maxcut_sdp_exact_crt(N, Q_num, BigInt(10), 28, 16, 300);
        double dt = ms_since(t0);
        std::cout << "BENCH pillar4_maxcut_sdp_cert_N150 " << dt << " ms valid=" << cert.valid << "\n";
    }

    // 8. Pillar 4B: Flag-Algebra Blow-up SDP R(K3, K3) l=5
    {
        auto t0 = std::chrono::steady_clock::now();
        auto r = solve_and_certify_blowup_flag_sdp("R(K3,K3) l=5", {"K3", "K3"}, 5, {1}, 24, false);
        double dt = ms_since(t0);
        std::cout << "BENCH pillar4_flag_sdp_R33_l5 " << dt << " ms ub=" << r.ramsey_ub << "\n";
    }

    return 0;
}
