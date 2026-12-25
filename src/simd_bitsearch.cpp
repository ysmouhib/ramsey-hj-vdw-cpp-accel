#include "accel/simd_bitsearch.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace accel {

// ============================================================================
// Number-theoretic helpers for finite fields F_p
// ============================================================================

static std::vector<int> prime_factors_int(int n) {
    std::vector<int> f;
    for (int q = 2; static_cast<long long>(q) * q <= n; ++q) {
        if (n % q == 0) {
            f.push_back(q);
            while (n % q == 0) n /= q;
        }
    }
    if (n > 1) f.push_back(n);
    return f;
}

static int modpow_int(long long a, long long e, int p) {
    long long z = 1;
    a %= p;
    while (e > 0) {
        if (e & 1LL) z = (z * a) % p;
        a = (a * a) % p;
        e >>= 1;
    }
    return static_cast<int>(z);
}

static bool is_prime_int(int n) {
    if (n < 2) return false;
    for (int q = 2; static_cast<long long>(q) * q <= n; ++q) {
        if (n % q == 0) return false;
    }
    return true;
}

static int primitive_root_int(int p) {
    auto f = prime_factors_int(p - 1);
    for (int g = 2; g < p; ++g) {
        bool ok = true;
        for (int q : f) {
            if (modpow_int(g, (p - 1) / q, p) == 1) {
                ok = false;
                break;
            }
        }
        if (ok) return g;
    }
    return -1;
}

static inline uint64_t xorshift64(uint64_t& s) noexcept {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
}

// ============================================================================
// 1. AVX-512 + OpenMP Generalized Rabung Bitset-Prefix Scanner
// ============================================================================

bool direct_verify_rabung(int p, int r, int g, const std::vector<int>& S) {
    if (!is_prime_int(p) || (p - 1) % r != 0 || S.empty()) return false;
    std::vector<int> chi(p, r);
    int x = 1;
    for (int i = 0; i < p - 1; ++i) {
        chi[x] = i % r;
        x = static_cast<int>((static_cast<long long>(x) * g) % p);
    }
    for (int y = 0; y < p; ++y) {
        int only = -1;
        int n = 0;
        bool ok = false;
        for (int s : S) {
            int z = y + s;
            if (z >= p) z -= p;
            if (z == 0) continue;
            ++n;
            if (only < 0) only = chi[z];
            else if (only != chi[z]) {
                ok = true;
                break;
            }
        }
        if (!ok && n > 0) return false;
    }
    return true;
}

struct RabungTable {
    int p, r, g, W, W_pad;
    std::vector<int> chi;
    // 64-byte aligned bitset table: E[(c * p + s) * W_pad + w]
    uint64_t* E = nullptr;

    RabungTable(int p_, int r_) : p(p_), r(r_), g(primitive_root_int(p_)), W((p_ + 63) / 64) {
        if (!is_prime_int(p) || (p - 1) % r != 0 || g < 0) {
            throw std::invalid_argument("Invalid prime p or divisor r for Rabung scanner");
        }
        W_pad = ((W + 7) / 8) * 8; // Multiple of 8 uint64_t (512 bits = 64 bytes)
        chi.assign(p, r);
        int x = 1;
        for (int i = 0; i < p - 1; ++i) {
            chi[x] = i % r;
            x = static_cast<int>((static_cast<long long>(x) * g) % p);
        }
        size_t total_words = static_cast<size_t>(r) * p * W_pad;
        size_t bytes = total_words * sizeof(uint64_t);
        E = static_cast<uint64_t*>(std::aligned_alloc(64, ((bytes + 63) / 64) * 64));
        if (!E) throw std::bad_alloc();
        std::memset(E, 0, bytes);
        for (int s = 0; s < p; ++s) {
            for (int xv = 1; xv < p; ++xv) {
                int y = xv - s;
                if (y < 0) y += p;
                E[(static_cast<size_t>(chi[xv]) * p + s) * W_pad + (y >> 6)] |= (1ULL << (y & 63));
            }
        }
    }

    ~RabungTable() { std::free(E); }
    RabungTable(const RabungTable&) = delete;
    RabungTable& operator=(const RabungTable&) = delete;

    inline const uint64_t* bits(int c, int s) const noexcept {
        return E + (static_cast<size_t>(c) * p + s) * W_pad;
    }
};

static inline bool andnot_is_empty_avx512(uint64_t* __restrict a,
                                          const uint64_t* __restrict b,
                                          int W_pad) noexcept {
#if defined(__AVX512F__)
    __m512i acc = _mm512_setzero_si512();
    for (int w = 0; w < W_pad; w += 8) {
        __m512i va = _mm512_load_si512(reinterpret_cast<const __m512i*>(a + w));
        __m512i vb = _mm512_load_si512(reinterpret_cast<const __m512i*>(b + w));
        __m512i vn = _mm512_andnot_si512(vb, va); // (~vb) & va
        _mm512_store_si512(reinterpret_cast<__m512i*>(a + w), vn);
        acc = _mm512_or_si512(acc, vn);
    }
    return _mm512_test_epi64_mask(acc, acc) == 0;
#else
    uint64_t any = 0;
    for (int w = 0; w < W_pad; ++w) {
        a[w] &= ~b[w];
        any |= a[w];
    }
    return any == 0;
#endif
}

static inline bool andnot_is_empty_scalar(uint64_t* __restrict a,
                                          const uint64_t* __restrict b,
                                          int W) noexcept {
    uint64_t any = 0;
    for (int w = 0; w < W; ++w) {
        a[w] &= ~b[w];
        any |= a[w];
    }
    return any == 0;
}

template <bool UseSimd>
static int rabung_final_element(
    const RabungTable& T,
    int a, int b,
    const uint64_t* I3,
    uint64_t* allowed,
    uint64_t* I_buf,
    int64_t& local_unions) noexcept {
    const int p = T.p;
    const int r = T.r;
    const int W = T.W;
    const int W_pad = T.W_pad;

    // Initialize allowed bitmask = {x : b < x < p}
    for (int w = 0; w < W_pad; ++w) {
        if (w >= W) {
            allowed[w] = 0ULL;
            continue;
        }
        int lo = w * 64;
        uint64_t m = ~0ULL;
        if (lo + 63 >= p && (p & 63) != 0) m &= ((1ULL << (p & 63)) - 1ULL);
        if (lo <= b) {
            int k = b - lo;
            m = (k >= 63) ? 0ULL : ~((1ULL << (k + 1)) - 1ULL);
            if (lo + 63 >= p && (p & 63) != 0) m &= ((1ULL << (p & 63)) - 1ULL);
        }
        allowed[w] = m;
    }

    const int S[4] = {0, 1, a, b};
    for (int c = 0; c < r; ++c) {
        // Failure (C): a prefix value is zero and all remaining 3 values have color c.
        for (int j = 0; j < 4; ++j) {
            int s0 = S[j];
            bool mono = true;
            for (int h = 0; h < 4; ++h) {
                if (h == j) continue;
                int d = S[h] - s0;
                if (d < 0) d += p;
                if (d == 0 || T.chi[d] != c) {
                    mono = false;
                    break;
                }
            }
            if (mono) {
                int sh = (s0 == 0) ? 0 : (p - s0);
                ++local_unions;
                bool empty = UseSimd ? andnot_is_empty_avx512(allowed, T.bits(c, sh), W_pad)
                                     : andnot_is_empty_scalar(allowed, T.bits(c, sh), W);
                if (empty) return -1;
            }
        }

        const uint64_t* i3c = I3 + static_cast<size_t>(c) * W_pad;
        const uint64_t* eb = T.bits(c, b);
#if defined(__AVX512F__)
        if constexpr (UseSimd) {
            for (int w = 0; w < W_pad; w += 8) {
                __m512i v1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(i3c + w));
                __m512i v2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(eb + w));
                _mm512_store_si512(reinterpret_cast<__m512i*>(I_buf + w), _mm512_and_si512(v1, v2));
            }
        } else
#endif
        {
            for (int w = 0; w < W; ++w) I_buf[w] = i3c[w] & eb[w];
        }

        for (int w = 0; w < W; ++w) {
            uint64_t z = I_buf[w];
            while (z) {
                int y = (w << 6) + std::countr_zero(z);
                z &= (z - 1ULL);
                if (y >= p) continue;
                // Failure (A): all 5 values have color c.
                ++local_unions;
                bool empty = UseSimd ? andnot_is_empty_avx512(allowed, T.bits(c, y), W_pad)
                                     : andnot_is_empty_scalar(allowed, T.bits(c, y), W);
                if (empty) return -1;
                // Failure (B): final value is zero and prefix has color c.
                int x = (y == 0) ? 0 : (p - y);
                allowed[x >> 6] &= ~(1ULL << (x & 63));
            }
        }
    }

    for (int w = 0; w < W; ++w) {
        if (allowed[w]) return (w << 6) + std::countr_zero(allowed[w]);
    }
    return -1;
}

RabungResult scan_rabung_scalar(int p, int r) {
    auto t0 = std::chrono::steady_clock::now();
    RabungTable T(p, r);
    RabungResult res;
    res.p = p;
    res.r = r;
    res.g = T.g;

    std::vector<uint64_t> I3(static_cast<size_t>(r) * T.W_pad, 0);
    std::vector<uint64_t> allowed(T.W_pad, 0);
    std::vector<uint64_t> I_buf(T.W_pad, 0);

    for (int a = 2; a < p - 2; ++a) {
        for (int c = 0; c < r; ++c) {
            const uint64_t* e0 = T.bits(c, 0);
            const uint64_t* e1 = T.bits(c, 1);
            const uint64_t* ea = T.bits(c, a);
            uint64_t* dst = &I3[static_cast<size_t>(c) * T.W_pad];
            for (int w = 0; w < T.W; ++w) dst[w] = e0[w] & e1[w] & ea[w];
        }
        for (int b = a + 1; b < p - 1; ++b) {
            ++res.prefixes;
            int z = rabung_final_element<false>(T, a, b, I3.data(), allowed.data(), I_buf.data(), res.unions);
            if (z > b) {
                res.found = true;
                res.S = {0, 1, a, b, z};
                res.direct_verified = direct_verify_rabung(p, r, T.g, res.S);
                res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return res;
            }
        }
    }
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

RabungResult scan_rabung_avx512_omp(int p, int r) {
    auto t0 = std::chrono::steady_clock::now();
    RabungTable T(p, r);
    RabungResult res;
    res.p = p;
    res.r = r;
    res.g = T.g;

    std::atomic<bool> found_flag{false};
    std::atomic<int64_t> tot_prefixes{0};
    std::atomic<int64_t> tot_unions{0};
    std::vector<int> found_S;

    #pragma omp parallel
    {
        // Per-thread 64-byte aligned buffers: zero heap allocation inside inner loop!
        size_t i3_bytes = static_cast<size_t>(r) * T.W_pad * sizeof(uint64_t);
        size_t w_bytes = static_cast<size_t>(T.W_pad) * sizeof(uint64_t);
        uint64_t* I3 = static_cast<uint64_t*>(std::aligned_alloc(64, ((i3_bytes + 63) / 64) * 64));
        uint64_t* allowed = static_cast<uint64_t*>(std::aligned_alloc(64, ((w_bytes + 63) / 64) * 64));
        uint64_t* I_buf = static_cast<uint64_t*>(std::aligned_alloc(64, ((w_bytes + 63) / 64) * 64));
        int64_t loc_pref = 0;
        int64_t loc_uni = 0;

        #pragma omp for schedule(dynamic, 4)
        for (int a = 2; a < p - 2; ++a) {
            if (found_flag.load(std::memory_order_relaxed)) continue;
            for (int c = 0; c < r; ++c) {
                const uint64_t* e0 = T.bits(c, 0);
                const uint64_t* e1 = T.bits(c, 1);
                const uint64_t* ea = T.bits(c, a);
                uint64_t* dst = I3 + static_cast<size_t>(c) * T.W_pad;
#if defined(__AVX512F__)
                for (int w = 0; w < T.W_pad; w += 8) {
                    __m512i v0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(e0 + w));
                    __m512i v1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(e1 + w));
                    __m512i va = _mm512_load_si512(reinterpret_cast<const __m512i*>(ea + w));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dst + w),
                                       _mm512_and_si512(_mm512_and_si512(v0, v1), va));
                }
#else
                for (int w = 0; w < T.W_pad; ++w) dst[w] = e0[w] & e1[w] & ea[w];
#endif
            }
            for (int b = a + 1; b < p - 1; ++b) {
                if ((b & 15) == 0 && found_flag.load(std::memory_order_relaxed)) break;
                ++loc_pref;
                int z = rabung_final_element<true>(T, a, b, I3, allowed, I_buf, loc_uni);
                if (z > b) {
                    if (!found_flag.exchange(true, std::memory_order_acq_rel)) {
                        #pragma omp critical
                        {
                            found_S = {0, 1, a, b, z};
                        }
                    }
                    break;
                }
            }
        }
        tot_prefixes.fetch_add(loc_pref, std::memory_order_relaxed);
        tot_unions.fetch_add(loc_uni, std::memory_order_relaxed);
        std::free(I3);
        std::free(allowed);
        std::free(I_buf);
    }

    res.prefixes = tot_prefixes.load();
    res.unions = tot_unions.load();
    if (found_flag.load() && !found_S.empty()) {
        res.found = true;
        res.S = std::move(found_S);
        res.direct_verified = direct_verify_rabung(p, r, T.g, res.S);
    }
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ============================================================================
// 2. OpenMP Breakout-Weighted Power-Residue Polychromatic Block Search
// ============================================================================

bool direct_verify_pr_block(int q, int h, const std::vector<int>& S) {
    if (!is_prime_int(q) || (q - 1) % h != 0 || S.empty()) return false;
    int g = primitive_root_int(q);
    std::vector<uint8_t> chi(q, 255);
    int x = 1;
    for (int i = 0; i < q - 1; ++i) {
        chi[x] = static_cast<uint8_t>(i % h);
        x = static_cast<int>((static_cast<long long>(x) * g) % q);
    }
    uint32_t full_mask = (1U << h) - 1U;
    for (int y = 0; y < q; ++y) {
        uint32_t mask = 0;
        for (int s : S) {
            int z = y + s;
            if (z >= q) z -= q;
            if (chi[z] < h) mask |= (1U << chi[z]);
        }
        if (mask != full_mask) return false;
    }
    return true;
}

PrBlockResult search_pr_block_omp(
    int q, int h, int t, bool sym,
    int max_iters_per_thread, int cand_k, uint64_t base_seed) {
    auto t0 = std::chrono::steady_clock::now();
    PrBlockResult res;
    res.q = q;
    res.h = h;
    res.t = t;
    res.best_bad = q + 1;
    if (!is_prime_int(q) || (q - 1) % h != 0 || h <= 0 || h > 16 || t <= 0 || t > q) {
        return res;
    }

    int g = primitive_root_int(q);
    std::vector<uint8_t> chi(q, 255);
    int xv = 1;
    for (int i = 0; i < q - 1; ++i) {
        chi[xv] = static_cast<uint8_t>(i % h);
        xv = static_cast<int>((static_cast<long long>(xv) * g) % q);
    }
    // Doubled chi table eliminates modular wrap branch inside hot loops!
    std::vector<uint8_t> chi2(2 * q);
    for (int i = 0; i < q; ++i) {
        chi2[i] = chi[i];
        chi2[i + q] = chi[i];
    }

    std::atomic<bool> found{false};
    int global_best_bad = q + 1;
    std::vector<int> global_best_S;

    #pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        uint64_t rng = base_seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1));
        if (rng == 0) rng = 88172645463325252ULL;

        std::vector<int> S(t);
        std::vector<uint8_t> in_S(q, 0);
        std::vector<int> cnt(static_cast<size_t>(q) * h, 0);
        std::vector<int> weight(q, 1);
        std::vector<int> tabu(q, 0);
        std::vector<uint16_t> miss_mask(q, 0);
        std::vector<uint16_t> no_rem_mask(q, 0);
        std::vector<int> bad_list;
        bad_list.reserve(q);

        int cur_t = 0;
        if (sym) {
            if (t & 1) { S[cur_t++] = 0; in_S[0] = 1; }
            while (cur_t < t) {
                int x = static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(q - 1)) + 1;
                if (!in_S[x] && x != q - x && !in_S[q - x]) {
                    S[cur_t++] = x; S[cur_t++] = q - x;
                    in_S[x] = 1; in_S[q - x] = 1;
                }
            }
        } else {
            while (cur_t < t) {
                int x = static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(q));
                if (!in_S[x]) { S[cur_t++] = x; in_S[x] = 1; }
            }
        }

        for (int j = 0; j < t; ++j) {
            int s = S[j];
            for (int y = 0; y < q; ++y) {
                uint8_t c = chi2[y + s];
                if (c < h) cnt[y * h + c] += 1;
            }
        }

        int local_best_bad = q + 1;
        std::vector<int> local_best_S = S;
        int64_t cur_wpen = 0;
        for (int y = 0; y < q; ++y) {
            uint16_t mm = 0;
            for (int c = 0; c < h; ++c) {
                if (cnt[y * h + c] == 0) mm |= static_cast<uint16_t>(1U << c);
            }
            miss_mask[y] = mm;
            if (mm) cur_wpen += weight[y];
        }

        int no_imp = 0;
        int tabu_len = (q > 400) ? 14 : 8;
        int rem_start = (sym && (t & 1)) ? 1 : 0;
        int n_choices = sym ? ((t - rem_start) / 2) : (t - rem_start);

        for (int it = 0; it < max_iters_per_thread; ++it) {
            if ((it & 63) == 0 && found.load(std::memory_order_relaxed)) break;

            int unwt_bad = 0;
            bad_list.clear();
            for (int y = 0; y < q; ++y) {
                if (miss_mask[y]) {
                    ++unwt_bad;
                    bad_list.push_back(y);
                }
            }
            if (unwt_bad < local_best_bad) {
                local_best_bad = unwt_bad;
                local_best_S = S;
                no_imp = 0;
                if (unwt_bad == 0) {
                    found.store(true, std::memory_order_release);
                    break;
                }
            }

            if (n_choices <= 0) break;

            // Choose least damaging removal among 3 random slots
            int best_idx = rem_start + (sym ? 2 * static_cast<int>(xorshift64(rng) % n_choices)
                                            : static_cast<int>(xorshift64(rng) % n_choices));
            int64_t best_rem_pen = std::numeric_limits<int64_t>::max();
            for (int k = 0; k < 3; ++k) {
                int idx = rem_start + (sym ? 2 * static_cast<int>(xorshift64(rng) % n_choices)
                                           : static_cast<int>(xorshift64(rng) % n_choices));
                int s1 = S[idx];
                int s2 = sym ? S[idx + 1] : -1;
                int64_t add_pen = 0;
                for (int y = 0; y < q; ++y) {
                    if (miss_mask[y]) continue;
                    uint8_t c1 = chi2[y + s1];
                    if (!sym) {
                        if (c1 < h && cnt[y * h + c1] == 1) add_pen += weight[y];
                    } else {
                        uint8_t c2 = chi2[y + s2];
                        if ((c1 < h && cnt[y * h + c1] == (1 + (c1 == c2))) ||
                            (c2 < h && cnt[y * h + c2] == (1 + (c1 == c2)))) {
                            add_pen += weight[y];
                        }
                    }
                }
                if (add_pen < best_rem_pen) {
                    best_rem_pen = add_pen;
                    best_idx = idx;
                }
            }

            int s_rem1 = S[best_idx];
            int s_rem2 = sym ? S[best_idx + 1] : -1;
            // Temporarily remove s_rem1 (and s_rem2)
            bad_list.clear();
            int64_t rem_wpen = 0;
            for (int y = 0; y < q; ++y) {
                uint16_t mm = miss_mask[y];
                uint8_t c1 = chi2[y + s_rem1];
                if (c1 < h) {
                    if (--cnt[y * h + c1] == 0) mm |= static_cast<uint16_t>(1U << c1);
                }
                if (sym) {
                    uint8_t c2 = chi2[y + s_rem2];
                    if (c2 < h) {
                        if (--cnt[y * h + c2] == 0) mm |= static_cast<uint16_t>(1U << c2);
                    }
                }
                no_rem_mask[y] = mm;
                if (mm) {
                    bad_list.push_back(y);
                    rem_wpen += weight[y];
                }
            }

            // Pick best candidate replacement
            int best_add1 = -1;
            int64_t best_new_wpen = std::numeric_limits<int64_t>::max();
            int tries = (cand_k > 0 && cand_k < q) ? cand_k : q;
            for (int k = 0; k < tries; ++k) {
                int x;
                if (tries == q) {
                    x = k;
                } else {
                    x = sym ? (static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(q - 1)) + 1)
                            : static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(q));
                }
                if (in_S[x]) continue;
                if (sym && (x == 0 || x == q - x || in_S[q - x])) continue;
                if (tabu[x] > it && tries > 1) continue;

                int x2 = sym ? (q - x) : -1;
                int64_t gain = 0;
                for (int y : bad_list) {
                    uint16_t mm = no_rem_mask[y];
                    uint8_t c1 = chi2[y + x];
                    if (c1 < h) mm &= static_cast<uint16_t>(~(1U << c1));
                    if (sym) {
                        uint8_t c2 = chi2[y + x2];
                        if (c2 < h) mm &= static_cast<uint16_t>(~(1U << c2));
                    }
                    if (mm == 0) gain += weight[y];
                }
                int64_t new_wpen = rem_wpen - gain;
                if (new_wpen < best_new_wpen) {
                    best_new_wpen = new_wpen;
                    best_add1 = x;
                }
            }

            if (best_add1 < 0) {
                // Revert removal
                for (int y = 0; y < q; ++y) {
                    uint8_t c1 = chi2[y + s_rem1];
                    if (c1 < h) ++cnt[y * h + c1];
                    if (sym) {
                        uint8_t c2 = chi2[y + s_rem2];
                        if (c2 < h) ++cnt[y * h + c2];
                    }
                }
                continue;
            }

            // Apply swap
            in_S[s_rem1] = 0;
            tabu[s_rem1] = it + tabu_len;
            S[best_idx] = best_add1;
            in_S[best_add1] = 1;
            int best_add2 = sym ? (q - best_add1) : -1;
            if (sym) {
                in_S[s_rem2] = 0;
                tabu[s_rem2] = it + tabu_len;
                S[best_idx + 1] = best_add2;
                in_S[best_add2] = 1;
            }
            for (int y = 0; y < q; ++y) {
                uint16_t mm = no_rem_mask[y];
                uint8_t c1 = chi2[y + best_add1];
                if (c1 < h) {
                    if (++cnt[y * h + c1] == 1) mm &= static_cast<uint16_t>(~(1U << c1));
                }
                if (sym) {
                    uint8_t c2 = chi2[y + best_add2];
                    if (c2 < h) {
                        if (++cnt[y * h + c2] == 1) mm &= static_cast<uint16_t>(~(1U << c2));
                    }
                }
                miss_mask[y] = mm;
            }

            if (best_new_wpen < cur_wpen) {
                cur_wpen = best_new_wpen;
                no_imp = 0;
            } else {
                cur_wpen = best_new_wpen;
                if (++no_imp >= 60) {
                    // Breakout weight bump on currently unsatisfied translates
                    for (int y = 0; y < q; ++y) {
                        if (miss_mask[y]) {
                            weight[y] += 1;
                            cur_wpen += 1;
                        }
                    }
                    no_imp = 0;
                }
            }
        }

        #pragma omp critical
        {
            if (local_best_bad < global_best_bad) {
                global_best_bad = local_best_bad;
                global_best_S = std::move(local_best_S);
            }
        }
    }

    res.best_bad = global_best_bad;
    res.S = std::move(global_best_S);
    if (res.best_bad == 0) {
        res.found = true;
        res.direct_verified = direct_verify_pr_block(q, h, res.S);
    }
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ============================================================================
// 3. AVX-512 Exact int64_t Treewidth BW-K Max-Cut DP
// ============================================================================

int64_t bwk_dp_scalar(int N, int bw, const int64_t* qrow) {
    if (N <= 0 || bw == 0) return 0;
    const size_t q_stride = static_cast<size_t>(bw) + 1;
    const size_t max_states = static_cast<size_t>(1) << bw;
    std::vector<int64_t> dp0(max_states, 0), dp1(max_states, 0);

    int lim_init = std::min(N, bw);
    dp0[0] = 0;
    dp0[1] = 0;
    for (int i = 1; i < lim_init; ++i) {
        size_t m_prev = static_cast<size_t>(1) << i;
        int64_t w_cache[28];
        for (int k = 0; k < i; ++k) {
            w_cache[k] = 2 * qrow[static_cast<size_t>(k) * q_stride + static_cast<size_t>(i - k)];
        }
        for (size_t s = 0; s < m_prev; ++s) {
            int64_t c = 0;
            for (int j2 = 0; j2 < i; ++j2) {
                int64_t w2 = w_cache[j2];
                if (w2 != 0) c += ((s >> (i - 1 - j2)) & 1ULL) ? w2 : -w2;
            }
            int64_t v = dp0[s];
            dp1[2 * s] = v + c;
            dp1[2 * s + 1] = v - c;
        }
        dp0.swap(dp1);
    }

    if (N > bw) {
        uint32_t b_lo = static_cast<uint32_t>(std::min(bw - 1, 10));
        uint32_t b_hi = static_cast<uint32_t>((bw - 1) - static_cast<int>(b_lo));
        size_t n_lo = static_cast<size_t>(1) << b_lo;
        size_t n_hi = static_cast<size_t>(1) << b_hi;
        size_t half = static_cast<size_t>(1) << (bw - 1);
        std::vector<int64_t> llo(n_lo), lhi(n_hi);

        for (int i = bw; i < N; ++i) {
            for (size_t x = 0; x < n_lo; ++x) {
                int64_t s = 0;
                for (uint32_t k = 0; k < b_lo; ++k) {
                    int64_t w2 = 2 * qrow[static_cast<size_t>(i - 1 - static_cast<int>(k)) * q_stride + (1 + k)];
                    s += ((x >> k) & 1ULL) ? w2 : -w2;
                }
                llo[x] = s;
            }
            for (size_t y = 0; y < n_hi; ++y) {
                int64_t s = 0;
                for (uint32_t k = 0; k < b_hi; ++k) {
                    int64_t w2 = 2 * qrow[static_cast<size_t>(i - 1 - static_cast<int>(b_lo) - static_cast<int>(k)) * q_stride + (1 + b_lo + k)];
                    s += ((y >> k) & 1ULL) ? w2 : -w2;
                }
                lhi[y] = s;
            }
            int64_t w_bw2 = 2 * qrow[static_cast<size_t>(i - bw) * q_stride + static_cast<size_t>(bw)];
            for (size_t y = 0; y < n_hi; ++y) {
                int64_t hi_v = lhi[y];
                size_t base = y << b_lo;
                for (size_t x = 0; x < n_lo; ++x) {
                    size_t s_h = base + x;
                    int64_t d0 = dp0[s_h];
                    int64_t d1 = dp0[s_h + half];
                    int64_t c2 = hi_v + llo[x];
                    int64_t m0 = std::max(d0 - w_bw2, d1 + w_bw2);
                    int64_t m1 = std::max(d0 + w_bw2, d1 - w_bw2);
                    dp1[2 * s_h] = m0 + c2;
                    dp1[2 * s_h + 1] = m1 - c2;
                }
            }
            dp0.swap(dp1);
        }
    }

    size_t final_states = static_cast<size_t>(1) << std::min(N, bw);
    int64_t mx = dp0[0];
    for (size_t s = 1; s < final_states; ++s) {
        if (dp0[s] > mx) mx = dp0[s];
    }
    return mx;
}

int64_t bwk_dp_avx512(int N, int bw, const int64_t* qrow) {
    if (N <= 0 || bw == 0) return 0;
    if (N <= bw || bw < 4) return bwk_dp_scalar(N, bw, qrow);

    const size_t q_stride = static_cast<size_t>(bw) + 1;
    const size_t max_states = static_cast<size_t>(1) << bw;
    std::vector<int64_t> dp0(max_states, 0), dp1(max_states, 0);

    dp0[0] = 0;
    dp0[1] = 0;
    for (int i = 1; i < bw; ++i) {
        size_t m_prev = static_cast<size_t>(1) << i;
        int64_t w_cache[28];
        for (int k = 0; k < i; ++k) {
            w_cache[k] = 2 * qrow[static_cast<size_t>(k) * q_stride + static_cast<size_t>(i - k)];
        }
        for (size_t s = 0; s < m_prev; ++s) {
            int64_t c = 0;
            for (int j2 = 0; j2 < i; ++j2) {
                int64_t w2 = w_cache[j2];
                if (w2 != 0) c += ((s >> (i - 1 - j2)) & 1ULL) ? w2 : -w2;
            }
            int64_t v = dp0[s];
            dp1[2 * s] = v + c;
            dp1[2 * s + 1] = v - c;
        }
        dp0.swap(dp1);
    }

    uint32_t b_lo = static_cast<uint32_t>(std::min(bw - 1, 10));
    uint32_t b_hi = static_cast<uint32_t>((bw - 1) - static_cast<int>(b_lo));
    size_t n_lo = static_cast<size_t>(1) << b_lo;
    size_t n_hi = static_cast<size_t>(1) << b_hi;
    size_t half = static_cast<size_t>(1) << (bw - 1);
    std::vector<int64_t> llo(n_lo), lhi(n_hi);

    for (int i = bw; i < N; ++i) {
        for (size_t x = 0; x < n_lo; ++x) {
            int64_t s = 0;
            for (uint32_t k = 0; k < b_lo; ++k) {
                int64_t w2 = 2 * qrow[static_cast<size_t>(i - 1 - static_cast<int>(k)) * q_stride + (1 + k)];
                s += ((x >> k) & 1ULL) ? w2 : -w2;
            }
            llo[x] = s;
        }
        for (size_t y = 0; y < n_hi; ++y) {
            int64_t s = 0;
            for (uint32_t k = 0; k < b_hi; ++k) {
                int64_t w2 = 2 * qrow[static_cast<size_t>(i - 1 - static_cast<int>(b_lo) - static_cast<int>(k)) * q_stride + (1 + b_lo + k)];
                s += ((y >> k) & 1ULL) ? w2 : -w2;
            }
            lhi[y] = s;
        }
        const int64_t w_bw2 = 2 * qrow[static_cast<size_t>(i - bw) * q_stride + static_cast<size_t>(bw)];
        const int64_t* src = dp0.data();
        int64_t* dst = dp1.data();

#if defined(__AVX512F__)
        const __m512i vw = _mm512_set1_epi64(w_bw2);
        const __m512i idx_lo = _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0);
        const __m512i idx_hi = _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4);
#endif
        #pragma omp parallel for schedule(static) if(n_hi >= 32 && bw >= 15)
        for (int64_t yi = 0; yi < static_cast<int64_t>(n_hi); ++yi) {
            const size_t y = static_cast<size_t>(yi);
            const int64_t hi_v = lhi[y];
            const size_t base = y << b_lo;
#if defined(__AVX512F__)
            const __m512i vhi = _mm512_set1_epi64(hi_v);
            size_t x = 0;
            for (; x + 8 <= n_lo; x += 8) {
                const size_t s_h = base + x;
                __m512i vd0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + s_h));
                __m512i vd1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + s_h + half));
                __m512i vllo = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(llo.data() + x));
                __m512i vc2 = _mm512_add_epi64(vhi, vllo);
                __m512i vm0 = _mm512_max_epi64(_mm512_sub_epi64(vd0, vw), _mm512_add_epi64(vd1, vw));
                __m512i vm1 = _mm512_max_epi64(_mm512_add_epi64(vd0, vw), _mm512_sub_epi64(vd1, vw));
                __m512i vp0 = _mm512_add_epi64(vm0, vc2);
                __m512i vp1 = _mm512_sub_epi64(vm1, vc2);
                __m512i out_lo = _mm512_permutex2var_epi64(vp0, idx_lo, vp1);
                __m512i out_hi = _mm512_permutex2var_epi64(vp0, idx_hi, vp1);
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + 2 * s_h), out_lo);
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + 2 * s_h + 8), out_hi);
            }
            for (; x < n_lo; ++x) {
                size_t s_h = base + x;
                int64_t d0 = src[s_h], d1 = src[s_h + half], c2 = hi_v + llo[x];
                dst[2 * s_h] = std::max(d0 - w_bw2, d1 + w_bw2) + c2;
                dst[2 * s_h + 1] = std::max(d0 + w_bw2, d1 - w_bw2) - c2;
            }
#else
            for (size_t x = 0; x < n_lo; ++x) {
                size_t s_h = base + x;
                int64_t d0 = src[s_h], d1 = src[s_h + half], c2 = hi_v + llo[x];
                dst[2 * s_h] = std::max(d0 - w_bw2, d1 + w_bw2) + c2;
                dst[2 * s_h + 1] = std::max(d0 + w_bw2, d1 - w_bw2) - c2;
            }
#endif
        }
        dp0.swap(dp1);
    }

    int64_t mx = dp0[0];
    for (size_t s = 1; s < max_states; ++s) {
        if (dp0[s] > mx) mx = dp0[s];
    }
    return mx;
}

// ============================================================================
// 4. Flat-CSR OpenMP Portfolio Incremental Tabu Search for vdW / Homothetic Gallai
// ============================================================================

std::vector<std::vector<int>> build_homothet_hyperedges(
    int N, const std::vector<std::vector<int>>& shapes) {
    std::set<std::vector<int>> uniq;
    for (const auto& s : shapes) {
        if (s.size() < 2) continue;
        int mn = *std::min_element(s.begin(), s.end());
        std::vector<int> norm;
        norm.reserve(s.size());
        int amax = 0;
        for (int a : s) {
            int v = a - mn;
            norm.push_back(v);
            if (v > amax) amax = v;
        }
        if (amax == 0) continue;
        for (int k = 1; k * amax < N; ++k) {
            for (int b = 0; b + k * amax < N; ++b) {
                std::vector<int> e;
                e.reserve(norm.size());
                for (int a : norm) e.push_back(b + k * a);
                uniq.insert(std::move(e));
            }
        }
    }
    return std::vector<std::vector<int>>(uniq.begin(), uniq.end());
}

int direct_count_mono_hyperedges(
    const std::vector<std::vector<int>>& edges,
    const std::vector<uint8_t>& coloring) {
    int bad = 0;
    for (const auto& e : edges) {
        if (e.empty()) continue;
        uint8_t c0 = coloring[e[0]];
        bool mono = true;
        for (size_t i = 1; i < e.size(); ++i) {
            if (coloring[e[i]] != c0) {
                mono = false;
                break;
            }
        }
        if (mono) ++bad;
    }
    return bad;
}

VdwTabuResult vdw_gallai_tabu_omp(
    int N, int r,
    const std::vector<std::vector<int>>& shapes,
    double max_seconds,
    int64_t max_steps_per_thread,
    uint64_t base_seed) {
    auto t0 = std::chrono::steady_clock::now();
    VdwTabuResult res;
    res.N = N;
    res.r = r;

    auto edges = build_homothet_hyperedges(N, shapes);
    const int E = static_cast<int>(edges.size());
    if (E == 0) {
        res.found = true;
        res.coloring.assign(N, 0);
        res.direct_verified = true;
        return res;
    }

    // Build flat CSR vertex -> incident edge table + flat edge vertex table
    std::vector<int> edge_off(E + 1, 0);
    std::vector<uint8_t> edge_len(E, 0);
    std::vector<int> deg(N, 0);
    for (int e = 0; e < E; ++e) {
        edge_len[e] = static_cast<uint8_t>(edges[e].size());
        edge_off[e + 1] = edge_off[e] + edge_len[e];
        for (int v : edges[e]) ++deg[v];
    }
    std::vector<int> edge_verts(edge_off[E]);
    for (int e = 0; e < E; ++e) {
        std::copy(edges[e].begin(), edges[e].end(), edge_verts.begin() + edge_off[e]);
    }
    std::vector<int> inc_off(N + 1, 0);
    for (int v = 0; v < N; ++v) inc_off[v + 1] = inc_off[v] + deg[v];
    std::vector<int> inc_edge(inc_off[N]);
    std::vector<int> cur_pos = inc_off;
    for (int e = 0; e < E; ++e) {
        for (int v : edges[e]) inc_edge[cur_pos[v]++] = e;
    }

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

        std::vector<uint8_t> col(N);
        for (int i = 0; i < N; ++i) col[i] = static_cast<uint8_t>(xorshift64(rng) % r);
        std::vector<uint8_t> best = col;
        int best_bad = direct_count_mono_hyperedges(edges, best);
        if (best_bad == 0) found.store(true, std::memory_order_release);

        std::vector<uint8_t> cnt(static_cast<size_t>(E) * r, 0);
        std::vector<int> bad_list;
        bad_list.reserve(E);
        std::vector<int> where(E, -1);
        std::vector<int64_t> tabu_until(N, 0);

        auto set_bad = [&](int e, bool yes) {
            if (yes && where[e] < 0) {
                where[e] = static_cast<int>(bad_list.size());
                bad_list.push_back(e);
            } else if (!yes && where[e] >= 0) {
                int j = where[e];
                int z = bad_list.back();
                bad_list[j] = z;
                where[z] = j;
                bad_list.pop_back();
                where[e] = -1;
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
                for (int q = 0; q < pert; ++q) {
                    col[xorshift64(rng) % N] = static_cast<uint8_t>(xorshift64(rng) % r);
                }
            }
            std::fill(cnt.begin(), cnt.end(), 0);
            bad_list.clear();
            std::fill(where.begin(), where.end(), -1);
            std::fill(tabu_until.begin(), tabu_until.end(), 0);

            for (int e = 0; e < E; ++e) {
                for (int p = edge_off[e]; p < edge_off[e + 1]; ++p) {
                    ++cnt[static_cast<size_t>(e) * r + col[edge_verts[p]]];
                }
                for (int c = 0; c < r; ++c) {
                    if (cnt[static_cast<size_t>(e) * r + c] == edge_len[e]) {
                        set_bad(e, true);
                        break;
                    }
                }
            }

            int64_t stale = 0;
            while (!bad_list.empty() && stale < 50000 && steps < max_steps_per_thread) {
                if ((steps & 255) == 0) {
                    if (found.load(std::memory_order_relaxed)) break;
                    double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    if (el2 >= max_seconds) break;
                }
                ++steps;
                ++stale;

                int e = bad_list[xorshift64(rng) % bad_list.size()];
                int chosen_v = -1;
                int chosen_c = -1;
                int best_gain = std::numeric_limits<int>::max();

                if ((xorshift64(rng) % 100) < 3) {
                    int len = edge_len[e];
                    int v = edge_verts[edge_off[e] + (xorshift64(rng) % len)];
                    int nc = static_cast<int>(xorshift64(rng) % (r - 1));
                    if (nc >= col[v]) ++nc;
                    chosen_v = v;
                    chosen_c = nc;
                } else {
                    for (int p = edge_off[e]; p < edge_off[e + 1]; ++p) {
                        int v = edge_verts[p];
                        uint8_t old = col[v];
                        bool is_tabu = tabu_until[v] > steps;
                        // O(1) per incident hyperedge: only checks old==len and nw==len-1!
                        int lose_mono = 0;
                        int inc_beg = inc_off[v];
                        int inc_end = inc_off[v + 1];
                        for (int idx = inc_beg; idx < inc_end; ++idx) {
                            int z = inc_edge[idx];
                            if (cnt[static_cast<size_t>(z) * r + old] == edge_len[z]) ++lose_mono;
                        }
                        for (int nw = 0; nw < r; ++nw) {
                            if (nw == old) continue;
                            int add_mono = 0;
                            for (int idx = inc_beg; idx < inc_end; ++idx) {
                                int z = inc_edge[idx];
                                if (cnt[static_cast<size_t>(z) * r + nw] == edge_len[z] - 1) ++add_mono;
                            }
                            int gain = add_mono - lose_mono;
                            if (is_tabu && static_cast<int>(bad_list.size()) + gain >= best_bad) continue;
                            if (gain < best_gain || (gain == best_gain && (xorshift64(rng) & 1ULL))) {
                                best_gain = gain;
                                chosen_v = v;
                                chosen_c = nw;
                            }
                        }
                    }
                }
                if (chosen_v < 0) continue;

                uint8_t old = col[chosen_v];
                int inc_beg = inc_off[chosen_v];
                int inc_end = inc_off[chosen_v + 1];
                for (int idx = inc_beg; idx < inc_end; ++idx) {
                    int z = inc_edge[idx];
                    uint8_t& c_old = cnt[static_cast<size_t>(z) * r + old];
                    uint8_t& c_new = cnt[static_cast<size_t>(z) * r + chosen_c];
                    if (c_old == edge_len[z]) set_bad(z, false);
                    --c_old;
                    ++c_new;
                    if (c_new == edge_len[z]) set_bad(z, true);
                }
                col[chosen_v] = static_cast<uint8_t>(chosen_c);
                tabu_until[chosen_v] = steps + 2 + static_cast<int64_t>(xorshift64(rng) % 7);

                if (static_cast<int>(bad_list.size()) < best_bad) {
                    best_bad = static_cast<int>(bad_list.size());
                    best = col;
                    stale = 0;
                    if (best_bad == 0) {
                        found.store(true, std::memory_order_release);
                        break;
                    }
                }
            }
            ++restarts;
        }

        tot_steps.fetch_add(steps, std::memory_order_relaxed);
        #pragma omp critical
        {
            if (best_bad < global_best_bad) {
                global_best_bad = best_bad;
                global_best_col = std::move(best);
            }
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

} // namespace accel
