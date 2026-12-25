#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace accel {

// Zero-nvcc CUDA Driver API + Dynamic PTX Engine (dlopen libcuda.so.1 / LoadLibrary nvcuda.dll)
// Runs batched 64-vertex bitboard Ramsey clique-delta & Book Ramsey common-neighbor kernels
// directly on NVIDIA GPUs (e.g. RTX 4060 Laptop GPU) without cuda.h or nvcc.
class CudaPtxEngine {
public:
    CudaPtxEngine();
    ~CudaPtxEngine();
    CudaPtxEngine(const CudaPtxEngine&) = delete;
    CudaPtxEngine& operator=(const CudaPtxEngine&) = delete;

    bool is_available() const noexcept { return available_; }
    const std::string& device_name() const noexcept { return device_name_; }
    const std::string& last_error() const noexcept { return last_error_; }

    // Dynamic PTX source generators (matching ramsey-bounds-repo/src/ramsey_lab/gpu_ptx.py).
    static std::string build_ramsey_clique_delta_ptx(int s, int t);
    static std::string build_book_ramsey_eval_ptx(int p, int q);

    // Batched GPU evaluation of exact (delta_red_Ks, delta_blue_Kt) for flipping each edge (u, v)
    // across `batch_size` graphs of size `n <= 64`.
    // adj_r / adj_b layout: [batch_size * 64] uint64_t rows.
    // out_dr / out_db layout: [batch_size * num_edges] int32_t where num_edges = n*(n-1)/2.
    bool eval_ramsey_clique_deltas_gpu(
        int s, int t, int n, int batch_size,
        const uint64_t* adj_r,
        const uint64_t* adj_b,
        std::vector<int32_t>& out_dr,
        std::vector<int32_t>& out_db);

    // Batched GPU evaluation of Book Ramsey R(B_p, B_q) per-edge violations across `batch_size` graphs.
    // For each edge (u, v) in graph b:
    //   out_red_viol[b*E + e]  = 1 if edge is red  and popc(adj_r[u] & adj_r[v]) >= p else 0
    //   out_blue_viol[b*E + e] = 1 if edge is blue and popc(adj_b[u] & adj_b[v]) >= q else 0
    bool eval_book_ramsey_violations_gpu(
        int p, int q, int n, int batch_size,
        const uint64_t* adj_r,
        const uint64_t* adj_b,
        std::vector<int32_t>& out_red_viol,
        std::vector<int32_t>& out_blue_viol);

    // Matching OpenMP + hardware popcount CPU reference / fallback implementations.
    static void eval_ramsey_clique_deltas_cpu_omp(
        int s, int t, int n, int batch_size,
        const uint64_t* adj_r,
        const uint64_t* adj_b,
        std::vector<int32_t>& out_dr,
        std::vector<int32_t>& out_db);

    static void eval_book_ramsey_violations_cpu_omp(
        int p, int q, int n, int batch_size,
        const uint64_t* adj_r,
        const uint64_t* adj_b,
        std::vector<int32_t>& out_red_viol,
        std::vector<int32_t>& out_blue_viol);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool available_ = false;
    std::string device_name_;
    std::string last_error_;
};

} // namespace accel
