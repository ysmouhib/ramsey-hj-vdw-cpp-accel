#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace accel {

// ============================================================================
// 1. AVX-512 + OpenMP Generalized Rabung Bitset-Prefix Scanner (t = 5)
// ============================================================================
struct RabungResult {
    bool found = false;
    int p = 0;
    int r = 0;
    int g = 0;
    std::vector<int> S;
    int64_t prefixes = 0;
    int64_t unions = 0;
    double seconds = 0.0;
    bool direct_verified = false;
};

bool direct_verify_rabung(int p, int r, int g, const std::vector<int>& S);
RabungResult scan_rabung_scalar(int p, int r);
RabungResult scan_rabung_avx512_omp(int p, int r);

// ============================================================================
// 2. OpenMP Breakout-Weighted Power-Residue Polychromatic Block Search
// ============================================================================
struct PrBlockResult {
    bool found = false;
    int q = 0;
    int h = 0;
    int t = 0;
    int best_bad = 0;
    std::vector<int> S;
    double seconds = 0.0;
    bool direct_verified = false;
};

bool direct_verify_pr_block(int q, int h, const std::vector<int>& S);
PrBlockResult search_pr_block_omp(
    int q, int h, int t, bool sym,
    int max_iters_per_thread = 150000,
    int cand_k = 64,
    uint64_t base_seed = 0x9e3779b97f4a7c15ULL);

// ============================================================================
// 3. AVX-512 Exact int64_t Treewidth BW-K Max-Cut DP (round10_fast_kernels upgrade)
//    Maximizes -sum_{i<j} 2 * x_i * x_j * Q[i,j] over x in {-1, +1}^N
//    where Q_row[i * (bw + 1) + k] = Q[i, i + k] for 1 <= k <= min(bw, N - 1 - i).
// ============================================================================
int64_t bwk_dp_scalar(int N, int bw, const int64_t* qrow);
int64_t bwk_dp_avx512(int N, int bw, const int64_t* qrow);

// ============================================================================
// 4. Flat-CSR OpenMP Portfolio Incremental Tabu Search for vdW / Homothetic Gallai
// ============================================================================
struct VdwTabuResult {
    bool found = false;
    int N = 0;
    int r = 0;
    int best_bad = 0;
    int64_t total_steps = 0;
    double seconds = 0.0;
    std::vector<uint8_t> coloring;
    bool direct_verified = false;
};

// Build all homothets {b + k*a : a in shape} inside [0, N-1] for given normalized shapes.
std::vector<std::vector<int>> build_homothet_hyperedges(
    int N, const std::vector<std::vector<int>>& shapes);

int direct_count_mono_hyperedges(
    const std::vector<std::vector<int>>& edges,
    const std::vector<uint8_t>& coloring);

VdwTabuResult vdw_gallai_tabu_omp(
    int N, int r,
    const std::vector<std::vector<int>>& shapes,
    double max_seconds = 5.0,
    int64_t max_steps_per_thread = 500000,
    uint64_t base_seed = 42);

} // namespace accel
