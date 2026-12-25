#include "accel/cuda_ptx_driver.hpp"

#include <bit>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace accel {

// Minimal CUDA Driver API typedefs (zero cuda.h dependency).
using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUdeviceptr = uint64_t;
using CUstream = void*;

struct CudaApi {
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (*cuCtxDestroy_v2)(CUcontext) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuLaunchKernel)(
        CUfunction,
        unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**) = nullptr;
    CUresult (*cuCtxSynchronize)() = nullptr;
};

struct CachedKernel {
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
};

struct PersistentBatchBufs {
    int n = 0;
    int batch_size = 0;
    uint32_t num_e = 0;
    CUdeviceptr d_adj_r = 0;
    CUdeviceptr d_adj_b = 0;
    CUdeviceptr d_u = 0;
    CUdeviceptr d_v = 0;
    CUdeviceptr d_o0 = 0;
    CUdeviceptr d_o1 = 0;
};

struct CudaPtxEngine::Impl {
    void* lib_handle = nullptr;
    CudaApi api;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    std::unordered_map<std::string, CachedKernel> kernel_cache;
    PersistentBatchBufs bufs;

    void free_persistent_bufs() {
        if (!ctx) return;
        if (bufs.d_adj_r) api.cuMemFree_v2(bufs.d_adj_r);
        if (bufs.d_adj_b) api.cuMemFree_v2(bufs.d_adj_b);
        if (bufs.d_u) api.cuMemFree_v2(bufs.d_u);
        if (bufs.d_v) api.cuMemFree_v2(bufs.d_v);
        if (bufs.d_o0) api.cuMemFree_v2(bufs.d_o0);
        if (bufs.d_o1) api.cuMemFree_v2(bufs.d_o1);
        bufs = PersistentBatchBufs{};
    }

    ~Impl() {
        if (ctx) {
            if (api.cuCtxSetCurrent) api.cuCtxSetCurrent(ctx);
            free_persistent_bufs();
            for (auto& [k, ck] : kernel_cache) {
                if (ck.mod && api.cuModuleUnload) api.cuModuleUnload(ck.mod);
            }
            if (api.cuCtxDestroy_v2) api.cuCtxDestroy_v2(ctx);
        }
#ifdef _WIN32
        if (lib_handle) FreeLibrary(static_cast<HMODULE>(lib_handle));
#else
        if (lib_handle) dlclose(lib_handle);
#endif
    }

    template <typename Fn>
    bool load_sym(Fn& out, const char* name) {
#ifdef _WIN32
        out = reinterpret_cast<Fn>(GetProcAddress(static_cast<HMODULE>(lib_handle), name));
#else
        out = reinterpret_cast<Fn>(dlsym(lib_handle, name));
#endif
        return out != nullptr;
    }

    CachedKernel* get_or_compile(const std::string& cache_key, const std::string& ptx,
                                 const char* entry_name, std::string& err_out) {
        auto it = kernel_cache.find(cache_key);
        if (it != kernel_cache.end()) return &it->second;
        CUmodule mod = nullptr;
        CUresult r = api.cuModuleLoadData(&mod, ptx.c_str());
        if (r != 0) {
            err_out = "cuModuleLoadData failed with CUresult=" + std::to_string(r);
            return nullptr;
        }
        CUfunction fn = nullptr;
        r = api.cuModuleGetFunction(&fn, mod, entry_name);
        if (r != 0) {
            api.cuModuleUnload(mod);
            err_out = "cuModuleGetFunction failed with CUresult=" + std::to_string(r);
            return nullptr;
        }
        auto [ins, _] = kernel_cache.emplace(cache_key, CachedKernel{mod, fn});
        return &ins->second;
    }

    bool launch_edge_batch_kernel(
        const std::string& cache_key,
        const std::string& ptx,
        const char* entry,
        int n, int batch_size,
        const uint64_t* adj_r,
        const uint64_t* adj_b,
        std::vector<int32_t>& out0,
        std::vector<int32_t>& out1,
        std::string& err_out);
};

CudaPtxEngine::CudaPtxEngine() : impl_(new Impl()) {
#ifdef _WIN32
    impl_->lib_handle = static_cast<void*>(LoadLibraryA("nvcuda.dll"));
#else
    impl_->lib_handle = dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_LAZY);
    if (!impl_->lib_handle) impl_->lib_handle = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!impl_->lib_handle) impl_->lib_handle = dlopen("libcuda.so", RTLD_LAZY);
#endif
    if (!impl_->lib_handle) {
        last_error_ = "CUDA driver shared library not found";
        return;
    }

    bool syms_ok =
        impl_->load_sym(impl_->api.cuInit, "cuInit") &&
        impl_->load_sym(impl_->api.cuDeviceGetCount, "cuDeviceGetCount") &&
        impl_->load_sym(impl_->api.cuDeviceGet, "cuDeviceGet") &&
        impl_->load_sym(impl_->api.cuDeviceGetName, "cuDeviceGetName") &&
        impl_->load_sym(impl_->api.cuCtxCreate_v2, "cuCtxCreate_v2") &&
        impl_->load_sym(impl_->api.cuCtxDestroy_v2, "cuCtxDestroy_v2") &&
        impl_->load_sym(impl_->api.cuCtxSetCurrent, "cuCtxSetCurrent") &&
        impl_->load_sym(impl_->api.cuModuleLoadData, "cuModuleLoadData") &&
        impl_->load_sym(impl_->api.cuModuleUnload, "cuModuleUnload") &&
        impl_->load_sym(impl_->api.cuModuleGetFunction, "cuModuleGetFunction") &&
        impl_->load_sym(impl_->api.cuMemAlloc_v2, "cuMemAlloc_v2") &&
        impl_->load_sym(impl_->api.cuMemFree_v2, "cuMemFree_v2") &&
        impl_->load_sym(impl_->api.cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2") &&
        impl_->load_sym(impl_->api.cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2") &&
        impl_->load_sym(impl_->api.cuLaunchKernel, "cuLaunchKernel") &&
        impl_->load_sym(impl_->api.cuCtxSynchronize, "cuCtxSynchronize");

    if (!syms_ok) {
        last_error_ = "Failed to resolve one or more CUDA driver API symbols";
        return;
    }

    if (impl_->api.cuInit(0) != 0) {
        last_error_ = "cuInit(0) failed";
        return;
    }
    int count = 0;
    if (impl_->api.cuDeviceGetCount(&count) != 0 || count <= 0) {
        last_error_ = "No CUDA GPU devices detected";
        return;
    }
    if (impl_->api.cuDeviceGet(&impl_->dev, 0) != 0) {
        last_error_ = "cuDeviceGet(0) failed";
        return;
    }
    char name_buf[256] = {};
    if (impl_->api.cuDeviceGetName(name_buf, sizeof(name_buf), impl_->dev) == 0) {
        device_name_ = name_buf;
    }
    if (impl_->api.cuCtxCreate_v2(&impl_->ctx, 0, impl_->dev) != 0) {
        last_error_ = "cuCtxCreate_v2 failed";
        return;
    }
    available_ = true;
}

CudaPtxEngine::~CudaPtxEngine() {
    delete impl_;
}

static std::string emit_ptx_clique_loop(
    const std::string& prefix,
    const std::string& adj_reg,
    const std::string& mask_reg,
    const std::string& out_reg,
    int need,
    std::vector<std::string>& reg_decls) {
    std::ostringstream ss;
    if (need <= 0) {
        ss << "    mov.u32 " << out_reg << ", 1;\n";
        return ss.str();
    }
    if (need == 1) {
        ss << "    popc.b64 " << out_reg << ", " << mask_reg << ";\n";
        return ss.str();
    }
    ss << "    mov.u32 " << out_reg << ", 0;\n";
    std::string src_mask = mask_reg;
    for (int lvl = need; lvl >= 2; --lvl) {
        std::string suf = "_" + prefix + "_" + std::to_string(lvl);
        std::string rem = "%rem" + suf;
        std::string neg = "%neg" + suf;
        std::string lsb = "%lsb" + suf;
        std::string m1 = "%m1" + suf;
        std::string w = "%w" + suf;
        std::string idx = "%idx" + suf;
        std::string off = "%off" + suf;
        std::string ptr = "%ptr" + suf;
        std::string row = "%row" + suf;
        std::string nxt = "%nxt" + suf;
        std::string pc = "%pc" + suf;
        std::string rpc = "%rpc" + suf;
        std::string p_done = "%p" + suf + "_done";
        std::string p_skip = "%p" + suf + "_skip";

        reg_decls.push_back("    .reg .u64 " + rem + ", " + neg + ", " + lsb + ", " + m1 + ", " +
                            off + ", " + ptr + ", " + row + ", " + nxt + ";\n");
        reg_decls.push_back("    .reg .u32 " + w + ", " + idx + ", " + pc + ", " + rpc + ";\n");
        reg_decls.push_back("    .reg .pred " + p_done + ", " + p_skip + ";\n");

        ss << "    mov.u64 " << rem << ", " << src_mask << ";\n";
        ss << prefix << "_L" << lvl << "_loop:\n";
        ss << "    popc.b64 " << rpc << ", " << rem << ";\n";
        ss << "    setp.lt.u32 " << p_done << ", " << rpc << ", " << lvl << ";\n";
        ss << "    @" << p_done << " bra " << prefix << "_L" << lvl << "_end;\n";
        ss << "    sub.u64 " << neg << ", 0, " << rem << ";\n";
        ss << "    and.b64 " << lsb << ", " << rem << ", " << neg << ";\n";
        ss << "    xor.b64 " << rem << ", " << rem << ", " << lsb << ";\n";
        ss << "    sub.u64 " << m1 << ", " << lsb << ", 1;\n";
        ss << "    popc.b64 " << w << ", " << m1 << ";\n";
        ss << "    mad.lo.u32 " << idx << ", %bid, 64, " << w << ";\n";
        ss << "    mul.wide.u32 " << off << ", " << idx << ", 8;\n";
        ss << "    add.u64 " << ptr << ", " << adj_reg << ", " << off << ";\n";
        ss << "    ld.global.u64 " << row << ", [" << ptr << "];\n";
        ss << "    and.b64 " << nxt << ", " << rem << ", " << row << ";\n";
        ss << "    popc.b64 " << pc << ", " << nxt << ";\n";
        if (lvl == 2) {
            ss << "    add.u32 " << out_reg << ", " << out_reg << ", " << pc << ";\n";
            ss << "    bra " << prefix << "_L" << lvl << "_loop;\n";
        } else {
            ss << "    setp.lt.u32 " << p_skip << ", " << pc << ", " << (lvl - 1) << ";\n";
            ss << "    @" << p_skip << " bra " << prefix << "_L" << lvl << "_loop;\n";
            src_mask = nxt;
        }
    }
    for (int lvl = 2; lvl <= need; ++lvl) {
        if (lvl > 2) ss << "    bra " << prefix << "_L" << lvl << "_loop;\n";
        ss << prefix << "_L" << lvl << "_end:\n";
    }
    return ss.str();
}

std::string CudaPtxEngine::build_ramsey_clique_delta_ptx(int s, int t) {
    if (s < 2 || s > 7 || t < 2 || t > 7) {
        throw std::invalid_argument("PTX Ramsey clique delta supports 2 <= s, t <= 7");
    }
    std::vector<std::string> reg_decls = {
        "    .reg .u64 %adj_r, %adj_b, %u_arr, %v_arr, %dr_out, %db_out;\n",
        "    .reg .u64 %off_u, %off_v, %ptr_u, %ptr_v, %ru, %rv, %bu, %bv;\n",
        "    .reg .u64 %mask_r, %mask_b, %sh_r, %is_r_b, %out_off;\n",
        "    .reg .u32 %r_tid, %r_ntid, %r_ctax, %bid, %num_e, %u, %v, %cr, %cb;\n",
        "    .reg .u32 %idx_u, %idx_v, %out_idx, %is_r;\n",
        "    .reg .s32 %dr_val, %db_val;\n",
        "    .reg .pred %p_oob, %p_is_red;\n",
    };
    std::string body_r = emit_ptx_clique_loop("r", "%adj_r", "%mask_r", "%cr", s - 2, reg_decls);
    std::string body_b = emit_ptx_clique_loop("b", "%adj_b", "%mask_b", "%cb", t - 2, reg_decls);

    std::ostringstream ss;
    ss << ".version 7.5\n"
       << ".target sm_75\n"
       << ".address_size 64\n\n"
       << ".visible .entry eval_deltas(\n"
       << "    .param .u64 p_adj_r,\n"
       << "    .param .u64 p_adj_b,\n"
       << "    .param .u64 p_u,\n"
       << "    .param .u64 p_v,\n"
       << "    .param .u32 p_num_e,\n"
       << "    .param .u64 p_dr,\n"
       << "    .param .u64 p_db\n"
       << ") {\n";
    for (const auto& d : reg_decls) ss << d;
    ss << R"(
    mov.u32 %r_ctax, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_tid, %r_ctax, %r_ntid, %r_tid;
    ld.param.u32 %num_e, [p_num_e];
    setp.ge.u32 %p_oob, %r_tid, %num_e;
    @%p_oob bra EXIT;

    mov.u32 %bid, %ctaid.y;
    ld.param.u64 %adj_r, [p_adj_r];
    ld.param.u64 %adj_b, [p_adj_b];
    ld.param.u64 %u_arr, [p_u];
    ld.param.u64 %v_arr, [p_v];
    ld.param.u64 %dr_out, [p_dr];
    ld.param.u64 %db_out, [p_db];
    cvta.to.global.u64 %adj_r, %adj_r;
    cvta.to.global.u64 %adj_b, %adj_b;
    cvta.to.global.u64 %u_arr, %u_arr;
    cvta.to.global.u64 %v_arr, %v_arr;
    cvta.to.global.u64 %dr_out, %dr_out;
    cvta.to.global.u64 %db_out, %db_out;

    mul.wide.u32 %off_u, %r_tid, 4;
    add.u64 %ptr_u, %u_arr, %off_u;
    add.u64 %ptr_v, %v_arr, %off_u;
    ld.global.u32 %u, [%ptr_u];
    ld.global.u32 %v, [%ptr_v];

    mad.lo.u32 %idx_u, %bid, 64, %u;
    mad.lo.u32 %idx_v, %bid, 64, %v;
    mul.wide.u32 %off_u, %idx_u, 8;
    mul.wide.u32 %off_v, %idx_v, 8;

    add.u64 %ptr_u, %adj_r, %off_u;
    add.u64 %ptr_v, %adj_r, %off_v;
    ld.global.u64 %ru, [%ptr_u];
    ld.global.u64 %rv, [%ptr_v];
    and.b64 %mask_r, %ru, %rv;

    add.u64 %ptr_u, %adj_b, %off_u;
    add.u64 %ptr_v, %adj_b, %off_v;
    ld.global.u64 %bu, [%ptr_u];
    ld.global.u64 %bv, [%ptr_v];
    and.b64 %mask_b, %bu, %bv;

    shr.u64 %sh_r, %ru, %v;
    and.b64 %is_r_b, %sh_r, 1;
    cvt.u32.u64 %is_r, %is_r_b;
    setp.ne.u32 %p_is_red, %is_r, 0;
)";
    ss << body_r << body_b;
    ss << R"(
    @%p_is_red bra EDGE_IS_RED;
    mov.s32 %dr_val, %cr;
    sub.s32 %db_val, 0, %cb;
    bra STORE_OUT;
EDGE_IS_RED:
    sub.s32 %dr_val, 0, %cr;
    mov.s32 %db_val, %cb;
STORE_OUT:
    mad.lo.u32 %out_idx, %bid, %num_e, %r_tid;
    mul.wide.u32 %out_off, %out_idx, 4;
    add.u64 %ptr_u, %dr_out, %out_off;
    add.u64 %ptr_v, %db_out, %out_off;
    st.global.s32 [%ptr_u], %dr_val;
    st.global.s32 [%ptr_v], %db_val;
EXIT:
    ret;
}
)";
    return ss.str();
}

std::string CudaPtxEngine::build_book_ramsey_eval_ptx(int p, int q) {
    std::ostringstream ss;
    ss << ".version 7.5\n"
       << ".target sm_75\n"
       << ".address_size 64\n\n"
       << ".visible .entry eval_books(\n"
       << "    .param .u64 p_adj_r,\n"
       << "    .param .u64 p_adj_b,\n"
       << "    .param .u64 p_u,\n"
       << "    .param .u64 p_v,\n"
       << "    .param .u32 p_num_e,\n"
       << "    .param .u64 p_vr,\n"
       << "    .param .u64 p_vb\n"
       << ") {\n"
       << "    .reg .u64 %adj_r, %adj_b, %u_arr, %v_arr, %vr_out, %vb_out;\n"
       << "    .reg .u64 %off_u, %off_v, %ptr_u, %ptr_v, %ru, %rv, %bu, %bv;\n"
       << "    .reg .u64 %mask_r, %mask_b, %sh_r, %is_r_b, %out_off;\n"
       << "    .reg .u32 %r_tid, %r_ntid, %r_ctax, %bid, %num_e, %u, %v, %cr, %cb;\n"
       << "    .reg .u32 %idx_u, %idx_v, %out_idx, %is_r;\n"
       << "    .reg .s32 %vr_val, %vb_val;\n"
       << "    .reg .pred %p_oob, %p_is_red, %p_ge_p, %p_ge_q;\n"
       << R"(
    mov.u32 %r_ctax, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_tid, %r_ctax, %r_ntid, %r_tid;
    ld.param.u32 %num_e, [p_num_e];
    setp.ge.u32 %p_oob, %r_tid, %num_e;
    @%p_oob bra EXIT;

    mov.u32 %bid, %ctaid.y;
    ld.param.u64 %adj_r, [p_adj_r];
    ld.param.u64 %adj_b, [p_adj_b];
    ld.param.u64 %u_arr, [p_u];
    ld.param.u64 %v_arr, [p_v];
    ld.param.u64 %vr_out, [p_vr];
    ld.param.u64 %vb_out, [p_vb];
    cvta.to.global.u64 %adj_r, %adj_r;
    cvta.to.global.u64 %adj_b, %adj_b;
    cvta.to.global.u64 %u_arr, %u_arr;
    cvta.to.global.u64 %v_arr, %v_arr;
    cvta.to.global.u64 %vr_out, %vr_out;
    cvta.to.global.u64 %vb_out, %vb_out;

    mul.wide.u32 %off_u, %r_tid, 4;
    add.u64 %ptr_u, %u_arr, %off_u;
    add.u64 %ptr_v, %v_arr, %off_u;
    ld.global.u32 %u, [%ptr_u];
    ld.global.u32 %v, [%ptr_v];

    mad.lo.u32 %idx_u, %bid, 64, %u;
    mad.lo.u32 %idx_v, %bid, 64, %v;
    mul.wide.u32 %off_u, %idx_u, 8;
    mul.wide.u32 %off_v, %idx_v, 8;

    add.u64 %ptr_u, %adj_r, %off_u;
    add.u64 %ptr_v, %adj_r, %off_v;
    ld.global.u64 %ru, [%ptr_u];
    ld.global.u64 %rv, [%ptr_v];
    and.b64 %mask_r, %ru, %rv;
    popc.b64 %cr, %mask_r;

    add.u64 %ptr_u, %adj_b, %off_u;
    add.u64 %ptr_v, %adj_b, %off_v;
    ld.global.u64 %bu, [%ptr_u];
    ld.global.u64 %bv, [%ptr_v];
    and.b64 %mask_b, %bu, %bv;
    popc.b64 %cb, %mask_b;

    shr.u64 %sh_r, %ru, %v;
    and.b64 %is_r_b, %sh_r, 1;
    cvt.u32.u64 %is_r, %is_r_b;
    setp.ne.u32 %p_is_red, %is_r, 0;
    mov.s32 %vr_val, 0;
    mov.s32 %vb_val, 0;
)";
    ss << "    setp.ge.u32 %p_ge_p, %cr, " << p << ";\n"
       << "    setp.ge.u32 %p_ge_q, %cb, " << q << ";\n"
       << "    @%p_is_red bra CHK_RED;\n"
       << "    @%p_ge_q mov.s32 %vb_val, 1;\n"
       << "    bra STORE_OUT;\n"
       << "CHK_RED:\n"
       << "    @%p_ge_p mov.s32 %vr_val, 1;\n"
       << "STORE_OUT:\n"
       << "    mad.lo.u32 %out_idx, %bid, %num_e, %r_tid;\n"
       << "    mul.wide.u32 %out_off, %out_idx, 4;\n"
       << "    add.u64 %ptr_u, %vr_out, %out_off;\n"
       << "    add.u64 %ptr_v, %vb_out, %out_off;\n"
       << "    st.global.s32 [%ptr_u], %vr_val;\n"
       << "    st.global.s32 [%ptr_v], %vb_val;\n"
       << "EXIT:\n"
       << "    ret;\n"
       << "}\n";
    return ss.str();
}

bool CudaPtxEngine::Impl::launch_edge_batch_kernel(
    const std::string& cache_key,
    const std::string& ptx,
    const char* entry,
    int n, int batch_size,
    const uint64_t* adj_r,
    const uint64_t* adj_b,
    std::vector<int32_t>& out0,
    std::vector<int32_t>& out1,
    std::string& err_out) {
    if (n <= 1 || n > 64 || batch_size <= 0) {
        err_out = "Invalid n (must be 2..64) or batch_size";
        return false;
    }
    api.cuCtxSetCurrent(ctx);
    CachedKernel* ck = get_or_compile(cache_key, ptx, entry, err_out);
    if (!ck) return false;

    const uint32_t num_e = static_cast<uint32_t>(n * (n - 1) / 2);
    const size_t adj_bytes = static_cast<size_t>(batch_size) * 64 * sizeof(uint64_t);
    const size_t edge_bytes = static_cast<size_t>(num_e) * sizeof(uint32_t);
    const size_t out_bytes = static_cast<size_t>(batch_size) * num_e * sizeof(int32_t);

    if (bufs.n != n || bufs.batch_size != batch_size) {
        free_persistent_bufs();
        std::vector<uint32_t> u_list, v_list;
        u_list.reserve(num_e);
        v_list.reserve(num_e);
        for (uint32_t u = 0; u < static_cast<uint32_t>(n); ++u) {
            for (uint32_t v = u + 1; v < static_cast<uint32_t>(n); ++v) {
                u_list.push_back(u);
                v_list.push_back(v);
            }
        }
        if (api.cuMemAlloc_v2(&bufs.d_adj_r, adj_bytes) != 0 ||
            api.cuMemAlloc_v2(&bufs.d_adj_b, adj_bytes) != 0 ||
            api.cuMemAlloc_v2(&bufs.d_u, edge_bytes) != 0 ||
            api.cuMemAlloc_v2(&bufs.d_v, edge_bytes) != 0 ||
            api.cuMemAlloc_v2(&bufs.d_o0, out_bytes) != 0 ||
            api.cuMemAlloc_v2(&bufs.d_o1, out_bytes) != 0) {
            err_out = "cuMemAlloc_v2 failed";
            free_persistent_bufs();
            return false;
        }
        if (api.cuMemcpyHtoD_v2(bufs.d_u, u_list.data(), edge_bytes) != 0 ||
            api.cuMemcpyHtoD_v2(bufs.d_v, v_list.data(), edge_bytes) != 0) {
            err_out = "cuMemcpyHtoD_v2 (edge table) failed";
            free_persistent_bufs();
            return false;
        }
        bufs.n = n;
        bufs.batch_size = batch_size;
        bufs.num_e = num_e;
    }

    if (api.cuMemcpyHtoD_v2(bufs.d_adj_r, adj_r, adj_bytes) != 0 ||
        api.cuMemcpyHtoD_v2(bufs.d_adj_b, adj_b, adj_bytes) != 0) {
        err_out = "cuMemcpyHtoD_v2 failed";
        return false;
    }

    uint32_t ne_arg = num_e;
    void* params[7] = {&bufs.d_adj_r, &bufs.d_adj_b, &bufs.d_u, &bufs.d_v, &ne_arg, &bufs.d_o0, &bufs.d_o1};
    unsigned int block_x = 128;
    unsigned int grid_x = (num_e + block_x - 1) / block_x;
    unsigned int grid_y = static_cast<unsigned int>(batch_size);

    CUresult r = api.cuLaunchKernel(
        ck->fn, grid_x, grid_y, 1, block_x, 1, 1, 0, nullptr, params, nullptr);
    if (r != 0) {
        err_out = "cuLaunchKernel failed with CUresult=" + std::to_string(r);
        return false;
    }
    if (api.cuCtxSynchronize() != 0) {
        err_out = "cuCtxSynchronize failed";
        return false;
    }

    const size_t total_out = static_cast<size_t>(batch_size) * num_e;
    if (out0.size() != total_out) out0.resize(total_out);
    if (out1.size() != total_out) out1.resize(total_out);
    if (api.cuMemcpyDtoH_v2(out0.data(), bufs.d_o0, out_bytes) != 0 ||
        api.cuMemcpyDtoH_v2(out1.data(), bufs.d_o1, out_bytes) != 0) {
        err_out = "cuMemcpyDtoH_v2 failed";
        return false;
    }

    return true;
}

bool CudaPtxEngine::eval_ramsey_clique_deltas_gpu(
    int s, int t, int n, int batch_size,
    const uint64_t* adj_r,
    const uint64_t* adj_b,
    std::vector<int32_t>& out_dr,
    std::vector<int32_t>& out_db) {
    if (!available_) {
        last_error_ = "GPU unavailable";
        return false;
    }
    std::string key = "clique_" + std::to_string(s) + "_" + std::to_string(t);
    std::string ptx = build_ramsey_clique_delta_ptx(s, t);
    return impl_->launch_edge_batch_kernel(
        key, ptx, "eval_deltas", n, batch_size, adj_r, adj_b, out_dr, out_db, last_error_);
}

bool CudaPtxEngine::eval_book_ramsey_violations_gpu(
    int p, int q, int n, int batch_size,
    const uint64_t* adj_r,
    const uint64_t* adj_b,
    std::vector<int32_t>& out_red_viol,
    std::vector<int32_t>& out_blue_viol) {
    if (!available_) {
        last_error_ = "GPU unavailable";
        return false;
    }
    std::string key = "book_" + std::to_string(p) + "_" + std::to_string(q);
    std::string ptx = build_book_ramsey_eval_ptx(p, q);
    return impl_->launch_edge_batch_kernel(
        key, ptx, "eval_books", n, batch_size, adj_r, adj_b,
        out_red_viol, out_blue_viol, last_error_);
}

// CPU OpenMP reference / fallback using hardware POPCNT + TZCNT.
static inline int32_t count_cliques_bitmask(const uint64_t* adj, uint64_t mask, int need) noexcept {
    if (need <= 0) return 1;
    if (need == 1) return static_cast<int32_t>(std::popcount(mask));
    int32_t total = 0;
    uint64_t rem = mask;
    while (std::popcount(rem) >= need) {
        int w = std::countr_zero(rem);
        rem &= (rem - 1ULL);
        uint64_t nxt = rem & adj[w];
        if (need == 2) {
            total += static_cast<int32_t>(std::popcount(nxt));
        } else if (std::popcount(nxt) >= need - 1) {
            total += count_cliques_bitmask(adj, nxt, need - 1);
        }
    }
    return total;
}

void CudaPtxEngine::eval_ramsey_clique_deltas_cpu_omp(
    int s, int t, int n, int batch_size,
    const uint64_t* adj_r,
    const uint64_t* adj_b,
    std::vector<int32_t>& out_dr,
    std::vector<int32_t>& out_db) {
    const int num_e = n * (n - 1) / 2;
    std::vector<int> u_list, v_list;
    u_list.reserve(num_e);
    v_list.reserve(num_e);
    for (int u = 0; u < n; ++u) {
        for (int v = u + 1; v < n; ++v) {
            u_list.push_back(u);
            v_list.push_back(v);
        }
    }
    out_dr.resize(static_cast<size_t>(batch_size) * num_e);
    out_db.resize(static_cast<size_t>(batch_size) * num_e);

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < batch_size; ++b) {
        const uint64_t* ar = adj_r + static_cast<size_t>(b) * 64;
        const uint64_t* ab = adj_b + static_cast<size_t>(b) * 64;
        int32_t* dr = out_dr.data() + static_cast<size_t>(b) * num_e;
        int32_t* db = out_db.data() + static_cast<size_t>(b) * num_e;
        for (int e = 0; e < num_e; ++e) {
            int u = u_list[e], v = v_list[e];
            uint64_t mr = ar[u] & ar[v];
            uint64_t mb = ab[u] & ab[v];
            int32_t cr = count_cliques_bitmask(ar, mr, s - 2);
            int32_t cb = count_cliques_bitmask(ab, mb, t - 2);
            bool is_red = ((ar[u] >> v) & 1ULL) != 0;
            dr[e] = is_red ? -cr : cr;
            db[e] = is_red ? cb : -cb;
        }
    }
}

void CudaPtxEngine::eval_book_ramsey_violations_cpu_omp(
    int p, int q, int n, int batch_size,
    const uint64_t* adj_r,
    const uint64_t* adj_b,
    std::vector<int32_t>& out_red_viol,
    std::vector<int32_t>& out_blue_viol) {
    const int num_e = n * (n - 1) / 2;
    std::vector<int> u_list, v_list;
    u_list.reserve(num_e);
    v_list.reserve(num_e);
    for (int u = 0; u < n; ++u) {
        for (int v = u + 1; v < n; ++v) {
            u_list.push_back(u);
            v_list.push_back(v);
        }
    }
    out_red_viol.resize(static_cast<size_t>(batch_size) * num_e);
    out_blue_viol.resize(static_cast<size_t>(batch_size) * num_e);

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < batch_size; ++b) {
        const uint64_t* ar = adj_r + static_cast<size_t>(b) * 64;
        const uint64_t* ab = adj_b + static_cast<size_t>(b) * 64;
        int32_t* vr = out_red_viol.data() + static_cast<size_t>(b) * num_e;
        int32_t* vb = out_blue_viol.data() + static_cast<size_t>(b) * num_e;
        for (int e = 0; e < num_e; ++e) {
            int u = u_list[e], v = v_list[e];
            bool is_red = ((ar[u] >> v) & 1ULL) != 0;
            int cr = static_cast<int>(std::popcount(ar[u] & ar[v]));
            int cb = static_cast<int>(std::popcount(ab[u] & ab[v]));
            vr[e] = (is_red && cr >= p) ? 1 : 0;
            vb[e] = (!is_red && cb >= q) ? 1 : 0;
        }
    }
}

} // namespace accel
