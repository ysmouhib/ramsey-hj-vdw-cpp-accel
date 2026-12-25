#include "accel/cuda_ptx_driver.hpp"
#include "accel/exact_arith.hpp"
#include "accel/sat_sym_bdrup.hpp"
#include "accel/sdp_admm_rounder.hpp"
#include "accel/simd_bitsearch.hpp"
#include "accel/sos_farkas_cert.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace accel;

static void print_usage() {
    std::cout << "ramsey-hj-vdw-cpp-accel CLI (Pillars 1-4)\n"
              << "Subcommands:\n"
              << "  verify-drup <cnf> <drup> [--trim-lrat]\n"
              << "  solve-vdw-sat <N> <r> <k> [--cubes <depth>]\n"
              << "  rabung-scan <p> <r> [--scalar]\n"
              << "  vdw-tabu <N> <r> <k> [seconds]\n"
              << "  ramsey-gpu <s_clique> <t_clique> <n> <batch>\n"
              << "  flag-sdp <l> <target1> <target2> [type_size]\n"
              << "  bench-ntt <K>\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string cmd = argv[1];

    try {
        if (cmd == "verify-drup") {
            if (argc < 4) { print_usage(); return 2; }
            bool trim = (argc >= 5 && std::string(argv[4]) == "--trim-lrat");
            auto cnf = load_dimacs_cnf(argv[2]);
            auto drup = load_text_drup(argv[3]);
            auto vr = Flat2WLVerifier::verify_drup(cnf, drup, trim);
            std::cout << "verified_unsat=" << (vr.verified_unsat ? "true" : "false")
                      << " rup_steps=" << vr.rup_steps_checked
                      << " del_steps=" << vr.delete_steps
                      << " seconds=" << std::fixed << std::setprecision(6) << vr.seconds;
            if (trim && vr.verified_unsat) {
                std::string lerr;
                bool lok = Flat2WLVerifier::verify_lrat(cnf, vr.trimmed_lrat, &lerr);
                std::cout << " trimmed_lrat_steps=" << vr.trimmed_lrat_steps
                          << " lrat_reverified=" << (lok ? "true" : "false");
                if (!lok) {
                    std::cerr << "\nLRAT error: " << lerr << "\n";
                    return 3;
                }
            }
            std::cout << "\n";
            if (!vr.verified_unsat) {
                std::cerr << "Error: " << vr.error << "\n";
                return 3;
            }
            return 0;
        }

        if (cmd == "solve-vdw-sat") {
            if (argc < 5) { print_usage(); return 2; }
            int N = std::stoi(argv[2]);
            int r = std::stoi(argv[3]);
            int k = std::stoi(argv[4]);
            int cubes = 0;
            if (argc >= 7 && std::string(argv[5]) == "--cubes") cubes = std::stoi(argv[6]);
            std::vector<int> ap(k);
            for (int i = 0; i < k; ++i) ap[i] = i;
            auto cnf = encode_vdw_gallai_cnf(N, r, {ap});
            auto sr = (cubes > 0) ? solve_cube_and_conquer_omp(cnf, cubes)
                                  : solve_with_cadical_proof(cnf, true);
            std::cout << "status=" << (sr.status == SatStatus::SAT ? "SAT" :
                                       (sr.status == SatStatus::UNSAT ? "UNSAT" : "UNKNOWN"))
                      << " vars=" << cnf.num_vars
                      << " clauses=" << cnf.clauses.size()
                      << " seconds=" << std::fixed << std::setprecision(6) << sr.seconds;
            if (sr.status == SatStatus::UNSAT) {
                auto vr = Flat2WLVerifier::verify_drup(cnf, sr.drup, true);
                bool lok = vr.verified_unsat && Flat2WLVerifier::verify_lrat(cnf, vr.trimmed_lrat);
                std::cout << " drup_steps=" << vr.rup_steps_checked
                          << " lrat_trimmed=" << vr.trimmed_lrat_steps
                          << " verified=" << (lok ? "true" : "false");
            }
            std::cout << "\n";
            return 0;
        }

        if (cmd == "rabung-scan") {
            if (argc < 4) { print_usage(); return 2; }
            int p = std::stoi(argv[2]);
            int r = std::stoi(argv[3]);
            bool scalar = (argc >= 5 && std::string(argv[4]) == "--scalar");
            auto rr = scalar ? scan_rabung_scalar(p, r) : scan_rabung_avx512_omp(p, r);
            std::cout << "found=" << (rr.found ? "true" : "false")
                      << " p=" << rr.p << " r=" << rr.r << " g=" << rr.g
                      << " prefixes=" << rr.prefixes << " unions=" << rr.unions
                      << " verified=" << (rr.direct_verified ? "true" : "false")
                      << " seconds=" << std::fixed << std::setprecision(6) << rr.seconds;
            if (rr.found) {
                std::cout << " S=[";
                for (size_t i = 0; i < rr.S.size(); ++i) std::cout << (i ? "," : "") << rr.S[i];
                std::cout << "]";
            }
            std::cout << "\n";
            return 0;
        }

        if (cmd == "vdw-tabu") {
            if (argc < 5) { print_usage(); return 2; }
            int N = std::stoi(argv[2]);
            int r = std::stoi(argv[3]);
            int k = std::stoi(argv[4]);
            double sec = (argc >= 6) ? std::stod(argv[5]) : 3.0;
            std::vector<int> ap(k);
            for (int i = 0; i < k; ++i) ap[i] = i;
            auto res = vdw_gallai_tabu_omp(N, r, {ap}, sec);
            std::cout << "found=" << (res.found ? "true" : "false")
                      << " best_bad=" << res.best_bad
                      << " steps=" << res.total_steps
                      << " verified=" << (res.direct_verified ? "true" : "false")
                      << " seconds=" << std::fixed << std::setprecision(6) << res.seconds << "\n";
            return res.found ? 0 : 1;
        }

        if (cmd == "ramsey-gpu") {
            if (argc < 6) { print_usage(); return 2; }
            int s = std::stoi(argv[2]);
            int t = std::stoi(argv[3]);
            int n = std::stoi(argv[4]);
            int batch = std::stoi(argv[5]);
            CudaPtxEngine gpu;
            std::vector<uint64_t> ar(static_cast<size_t>(batch) * 64, 0);
            std::vector<uint64_t> ab(static_cast<size_t>(batch) * 64, 0);
            uint64_t rng = 0x123456789abcdef0ULL;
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
            std::vector<int32_t> dr, db;
            auto t0 = std::chrono::steady_clock::now();
            bool ok = false;
            if (gpu.is_available()) {
                ok = gpu.eval_ramsey_clique_deltas_gpu(s, t, n, batch, ar.data(), ab.data(), dr, db);
            } else {
                CudaPtxEngine::eval_ramsey_clique_deltas_cpu_omp(s, t, n, batch, ar.data(), ab.data(), dr, db);
                ok = true;
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "gpu=" << (gpu.is_available() ? gpu.device_name() : "CPU-fallback")
                      << " ok=" << (ok ? "true" : "false")
                      << " evals=" << dr.size()
                      << " seconds=" << std::fixed << std::setprecision(6) << dt << "\n";
            return ok ? 0 : 3;
        }

        if (cmd == "flag-sdp") {
            if (argc < 5) { print_usage(); return 2; }
            int l = std::stoi(argv[2]);
            std::vector<std::string> targets = {argv[3], argv[4]};
            int ts = (argc >= 6) ? std::stoi(argv[5]) : ((l % 2 == 0) ? 2 : 1);
            auto r = solve_and_certify_blowup_flag_sdp("CLI", targets, l, {ts});
            std::cout << "valid=" << (r.valid ? "true" : "false")
                      << " flags=" << r.num_flags
                      << " types=" << r.num_types
                      << " alpha=" << r.alpha_exact.to_string()
                      << " ramsey_ub=" << r.ramsey_ub
                      << " seconds=" << std::fixed << std::setprecision(6) << r.seconds << "\n";
            return r.valid ? 0 : 3;
        }

        if (cmd == "bench-ntt") {
            if (argc < 3) { print_usage(); return 2; }
            int K = std::stoi(argv[2]);
            std::vector<int64_t> Q(K + 1);
            for (int i = 0; i <= K; ++i) Q[i] = ((i * 1315423911LL) % 2000003LL) - 1000001LL;
            auto t0 = std::chrono::steady_clock::now();
            auto C = CrtEngine::autocorrelation_exact_ntt(Q);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "K=" << K << " C0=" << C[0].to_dec_string()
                      << " CK=" << C[K].to_dec_string()
                      << " seconds=" << std::fixed << std::setprecision(6) << dt << "\n";
            return 0;
        }

        print_usage();
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "Exception: " << e.what() << "\n";
        return 1;
    }
}
