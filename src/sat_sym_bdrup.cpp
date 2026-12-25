#include "accel/sat_sym_bdrup.hpp"
#include "accel/simd_bitsearch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(ACCEL_HAVE_CADICAL) && ACCEL_HAVE_CADICAL
#include <cadical.hpp>
#include <cadical/tracer.hpp>
#endif

namespace accel {

// ============================================================================
// 1. Equivariant & Symmetry-Breaking CNF Encoders
// ============================================================================

static std::vector<int> make_vertex_order(int N, VertexOrderMode mode) {
    std::vector<int> ord;
    ord.reserve(N);
    if (mode == VertexOrderMode::LeftToRight) {
        for (int i = 0; i < N; ++i) ord.push_back(i);
        return ord;
    }
    int mid = N / 2;
    std::vector<int> co;
    co.reserve(N);
    co.push_back(mid);
    for (int d = 1; d < N; ++d) {
        if (mid - d >= 0) co.push_back(mid - d);
        if (mid + d < N) co.push_back(mid + d);
    }
    if (mode == VertexOrderMode::CenterOut) return co;
    for (int p : co) if ((p & 1) == 0) ord.push_back(p);
    for (int p : co) if ((p & 1) == 1) ord.push_back(p);
    return ord;
}

static bool shapes_reflection_symmetric(const std::vector<std::vector<int>>& shapes) {
    std::set<std::vector<int>> normed, refl;
    for (const auto& s : shapes) {
        if (s.empty()) continue;
        int mn = *std::min_element(s.begin(), s.end());
        int mx = *std::max_element(s.begin(), s.end());
        std::vector<int> a, b;
        for (int x : s) {
            a.push_back(x - mn);
            b.push_back(mx - x);
        }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        normed.insert(a);
        refl.insert(b);
    }
    return normed == refl;
}

int add_prefix_ladder(
    std::vector<std::vector<int32_t>>& clauses,
    int top_id,
    const std::vector<int32_t>& lits,
    std::optional<int> ub_global,
    const std::map<int, int>& window_lbs,
    const std::map<int, int>& window_ubs) {
    const int m = static_cast<int>(lits.size());
    if (m == 0) return top_id;
    bool has_cuts = false;
    for (const auto& [M, L] : window_lbs) if (M <= m && L > 0) has_cuts = true;
    for (const auto& [M, U] : window_ubs) if (M <= m && U < M) has_cuts = true;
    if (!ub_global.has_value() && !has_cuts) return top_id;

    int K = ub_global.has_value() ? std::min(m, *ub_global + 1) : m;
    if (K <= 0) {
        for (int32_t lit : lits) clauses.push_back({-lit});
        return top_id;
    }

    std::vector<std::vector<int32_t>> P(m, std::vector<int32_t>(K + 1, 0));
    for (int i = 0; i < m; ++i) {
        int lim = std::min(i + 1, K);
        for (int k = 1; k <= lim; ++k) P[i][k] = ++top_id;
    }
    clauses.push_back({-P[0][1], lits[0]});
    clauses.push_back({-lits[0], P[0][1]});

    for (int i = 1; i < m; ++i) {
        int32_t x = lits[i];
        int max_prev = std::min(i, K);
        int max_cur = std::min(i + 1, K);
        clauses.push_back({-P[i][1], P[i - 1][1], x});
        clauses.push_back({-P[i - 1][1], P[i][1]});
        clauses.push_back({-x, P[i][1]});
        for (int k = 2; k <= max_cur; ++k) {
            int32_t cur = P[i][k];
            clauses.push_back({-cur, P[i][k - 1]});
            int32_t prev = (k <= max_prev) ? P[i - 1][k] : 0;
            int32_t prev_low = P[i - 1][k - 1];
            if (prev) {
                clauses.push_back({-cur, prev, x});
                clauses.push_back({-cur, prev, prev_low});
                clauses.push_back({-prev, cur});
                clauses.push_back({-x, -prev_low, cur});
            } else {
                clauses.push_back({-cur, x});
                clauses.push_back({-cur, prev_low});
                clauses.push_back({-x, -prev_low, cur});
            }
        }
    }

    if (ub_global.has_value() && *ub_global < m) {
        clauses.push_back({-P[m - 1][*ub_global + 1]});
    }
    for (const auto& [M, L] : window_lbs) {
        if (L <= 0 || M > m) continue;
        if (L > K) { clauses.push_back({}); continue; }
        for (int a = 0; a <= m - M; ++a) {
            int b = a + M - 1;
            clauses.push_back({P[b][L]});
            if (a > 0) {
                int max_ka = std::min(a, K);
                for (int k = 1; k <= max_ka; ++k) {
                    if (k + L <= K && (!ub_global.has_value() || k + L <= *ub_global)) {
                        clauses.push_back({-P[a - 1][k], P[b][k + L]});
                    }
                }
            }
        }
    }
    for (const auto& [M, U] : window_ubs) {
        if (U >= M || M > m) continue;
        int forbid = U + 1;
        if (forbid <= 0) { clauses.push_back({}); continue; }
        for (int a = 0; a <= m - M; ++a) {
            int b = a + M - 1;
            if (a == 0) {
                if (forbid <= K) clauses.push_back({-P[b][forbid]});
            } else {
                if (forbid <= K) clauses.push_back({P[a - 1][1], -P[b][forbid]});
                int max_ka = std::min(a, K);
                for (int k = 1; k <= max_ka; ++k) {
                    if (k + forbid <= K) {
                        clauses.push_back({-P[a - 1][k], P[a - 1][std::min(k + 1, K)], -P[b][k + forbid]});
                    }
                }
            }
        }
    }
    return top_id;
}

CnfFormula encode_vdw_gallai_cnf(
    int N, int r,
    const std::vector<std::vector<int>>& shapes,
    const SymBreakConfig& cfg) {
    CnfFormula f;
    if (N <= 0 || r < 2) return f;

    auto var_id = [&](int v, int c) -> int32_t {
        return static_cast<int32_t>(v * r + c + 1);
    };
    int top_id = N * r;

    // 1. One-hot color assignment per vertex
    for (int v = 0; v < N; ++v) {
        std::vector<int32_t> alo;
        alo.reserve(r);
        for (int c = 0; c < r; ++c) alo.push_back(var_id(v, c));
        f.clauses.push_back(std::move(alo));
        if (cfg.add_amo || r == 2) {
            for (int c1 = 0; c1 < r; ++c1) {
                for (int c2 = c1 + 1; c2 < r; ++c2) {
                    f.clauses.push_back({-var_id(v, c1), -var_id(v, c2)});
                }
            }
        }
    }

    // 2. Forbid monochromatic homothets
    auto edges = build_homothet_hyperedges(N, shapes);
    for (const auto& e : edges) {
        for (int c = 0; c < r; ++c) {
            std::vector<int32_t> cl;
            cl.reserve(e.size());
            for (int v : e) cl.push_back(-var_id(v, c));
            f.clauses.push_back(std::move(cl));
        }
    }

    // 3. Linear O(r*N) Prefix-OR RGS color-permutation symmetry breaking
    if (cfg.rgs_color_break && N >= 1) {
        auto order = make_vertex_order(N, cfg.order);
        f.clauses.push_back({var_id(order[0], 0)});
        if (r >= 2 && N >= 2) {
            // seen[i][c] <-> color c appeared in order[0..i], for c = 0..r-2
            std::vector<std::vector<int32_t>> seen(N, std::vector<int32_t>(r, 0));
            for (int c = 0; c < r - 1; ++c) {
                seen[0][c] = var_id(order[0], c);
            }
            for (int i = 1; i < N; ++i) {
                int v = order[i];
                int max_c = std::min(i, r - 1);
                // Any color > max_c cannot appear at position i
                for (int c = max_c + 1; c < r; ++c) {
                    f.clauses.push_back({-var_id(v, c)});
                }
                // Color c >= 1 can appear at position i only if c-1 appeared in 0..i-1
                for (int c = 1; c <= max_c; ++c) {
                    f.clauses.push_back({-var_id(v, c), seen[i - 1][c - 1]});
                }
                if (i + 1 < N) {
                    for (int c = 0; c < r - 1; ++c) {
                        if (c == 0) {
                            // color 0 is already fixed at order[0], so seen[i][0] is trivially true
                            seen[i][0] = seen[0][0];
                        } else if (c <= max_c) {
                            int32_t s_var = ++top_id;
                            seen[i][c] = s_var;
                            // s_var <-> seen[i-1][c] OR x_{v,c}
                            f.clauses.push_back({-seen[i - 1][c], s_var});
                            f.clauses.push_back({-var_id(v, c), s_var});
                            f.clauses.push_back({-s_var, seen[i - 1][c], var_id(v, c)});
                        } else {
                            seen[i][c] = seen[i - 1][c];
                        }
                    }
                }
            }
        }
    }

    // 4. S_r-invariant Z_2 reflection symmetry breaking via equality indicators
    //    e_left  <-> (col(0) == col(1))
    //    e_right <-> (col(N-1) == col(N-2))
    //    Break reflection by enforcing e_right -> e_left (invariant under all color perms!).
    if (cfg.reflection_break && N >= 4 && shapes_reflection_symmetric(shapes)) {
        auto make_eq = [&](int u, int v) -> int32_t {
            int32_t eq_var = ++top_id;
            std::vector<int32_t> disj = {-eq_var};
            for (int c = 0; c < r; ++c) {
                int32_t both_c = ++top_id;
                // both_c <-> (x_{u,c} AND x_{v,c})
                f.clauses.push_back({-both_c, var_id(u, c)});
                f.clauses.push_back({-both_c, var_id(v, c)});
                f.clauses.push_back({-var_id(u, c), -var_id(v, c), both_c});
                // both_c -> eq_var
                f.clauses.push_back({-both_c, eq_var});
                disj.push_back(both_c);
            }
            f.clauses.push_back(std::move(disj));
            return eq_var;
        };
        int32_t e_left = make_eq(0, 1);
        int32_t e_right = make_eq(N - 1, N - 2);
        f.clauses.push_back({-e_right, e_left});
    }

    // 5. Optional Prefix-Sum Binary-Diffusion Ladder on color 0
    if (cfg.ub_global.has_value() || !cfg.window_lbs.empty() || !cfg.window_ubs.empty()) {
        std::vector<int32_t> c0_lits;
        c0_lits.reserve(N);
        for (int v = 0; v < N; ++v) c0_lits.push_back(var_id(v, 0));
        top_id = add_prefix_ladder(f.clauses, top_id, c0_lits,
                                   cfg.ub_global, cfg.window_lbs, cfg.window_ubs);
    }

    f.num_vars = top_id;
    return f;
}

EquivHjEncoding encode_equivariant_hj_torus_cnf(
    int t, int N, int r,
    const std::vector<GroupGen>& gens,
    bool break_rgs) {
    EquivHjEncoding out;
    if (t < 2 || N < 1 || r < 2) return out;

    // 1. Enumerate simplex cells: v in Z_>=0^t with sum(v) == N
    std::vector<std::vector<int>> cells;
    std::vector<int> cur(t, 0);
    auto gen_cells = [&](auto&& self, int dim, int rem) -> void {
        if (dim == t - 1) {
            cur[dim] = rem;
            cells.push_back(cur);
            return;
        }
        for (int val = 0; val <= rem; ++val) {
            cur[dim] = val;
            self(self, dim + 1, rem - val);
        }
    };
    gen_cells(gen_cells, 0, N);
    std::map<std::vector<int>, int> cell_idx;
    for (int i = 0; i < static_cast<int>(cells.size()); ++i) cell_idx[cells[i]] = i;
    out.num_cells = static_cast<int>(cells.size());

    // 2. Enumerate upward corners {v + d*e_0, ..., v + d*e_{t-1}} with sum(v) + d == N, d >= 1
    std::vector<std::vector<int>> corners;
    for (int d = 1; d <= N; ++d) {
        std::vector<int> base(t, 0);
        auto gen_base = [&](auto&& self, int dim, int rem) -> void {
            if (dim == t - 1) {
                base[dim] = rem;
                std::vector<int> cor;
                cor.reserve(t);
                for (int a = 0; a < t; ++a) {
                    auto pt = base;
                    pt[a] += d;
                    cor.push_back(cell_idx.at(pt));
                }
                corners.push_back(std::move(cor));
                return;
            }
            for (int val = 0; val <= rem; ++val) {
                base[dim] = val;
                self(self, dim + 1, rem - val);
            }
        };
        gen_base(gen_base, 0, N - d);
    }
    out.num_corners = static_cast<int>(corners.size());

    // 3. Generate closure of symmetry group (H <= S_t, chi: H -> S_r)
    using Elem = std::pair<std::vector<int>, std::vector<int>>;
    std::vector<int> id_p(t), id_c(r);
    std::iota(id_p.begin(), id_p.end(), 0);
    std::iota(id_c.begin(), id_c.end(), 0);
    std::set<Elem> gset;
    std::queue<Elem> q;
    gset.insert({id_p, id_c});
    q.push({id_p, id_c});

    std::vector<Elem> gen_list;
    for (const auto& g : gens) gen_list.push_back({g.coord_perm, g.color_perm});

    auto compose = [&](const Elem& a, const Elem& b) -> Elem {
        std::vector<int> p(t), c(r);
        for (int i = 0; i < t; ++i) p[i] = a.first[b.first[i]];
        for (int i = 0; i < r; ++i) c[i] = a.second[b.second[i]];
        return {std::move(p), std::move(c)};
    };
    while (!q.empty()) {
        Elem cur_e = q.front();
        q.pop();
        for (const auto& g : gen_list) {
            Elem nxt = compose(g, cur_e);
            if (gset.insert(nxt).second) q.push(nxt);
        }
    }
    std::vector<Elem> group(gset.begin(), gset.end());

    // 4. Orbit reduction: each cell maps to (rep_orbit_id, color_map_from_rep)
    std::vector<int> rep_of(out.num_cells, -1);
    std::vector<std::vector<int>> cmap_of(out.num_cells);
    std::vector<int> reps;
    std::vector<std::vector<uint8_t>> allowed_colors; // per orbit: colors fixed by stabilizer

    for (int ci = 0; ci < out.num_cells; ++ci) {
        if (rep_of[ci] >= 0) continue;
        int oid = static_cast<int>(reps.size());
        reps.push_back(ci);
        std::vector<uint8_t> allowed(r, 1);
        for (const auto& [perm, cmap] : group) {
            std::vector<int> img(t);
            for (int a = 0; a < t; ++a) img[a] = cells[ci][perm[a]];
            int cj = cell_idx.at(img);
            if (rep_of[cj] < 0) {
                rep_of[cj] = oid;
                cmap_of[cj] = cmap;
            } else {
                // Stabilizer consistency check: for every color col at rep,
                // cmap[col] must equal existing cmap_of[cj][col]!
                for (int col = 0; col < r; ++col) {
                    if (cmap[col] != cmap_of[cj][col]) allowed[col] = 0;
                }
            }
        }
        bool any_ok = false;
        for (int col = 0; col < r; ++col) if (allowed[col]) any_ok = true;
        if (!any_ok) {
            out.orbit_inconsistent = true;
            return out;
        }
        allowed_colors.push_back(std::move(allowed));
    }
    out.num_orbits = static_cast<int>(reps.size());

    // 5. Emit reduced orbit CNF
    auto var_id = [&](int oid, int c) -> int32_t {
        return static_cast<int32_t>(oid * r + c + 1);
    };
    out.cnf.num_vars = out.num_orbits * r;

    for (int oid = 0; oid < out.num_orbits; ++oid) {
        std::vector<int32_t> alo;
        for (int c = 0; c < r; ++c) {
            if (allowed_colors[oid][c]) {
                alo.push_back(var_id(oid, c));
            } else {
                out.cnf.clauses.push_back({-var_id(oid, c)});
            }
        }
        out.cnf.clauses.push_back(std::move(alo));
        for (int c1 = 0; c1 < r; ++c1) {
            for (int c2 = c1 + 1; c2 < r; ++c2) {
                out.cnf.clauses.push_back({-var_id(oid, c1), -var_id(oid, c2)});
            }
        }
    }

    // Corner constraints: no corner monochromatic in color c_target
    // Cell ci has color c_target iff its rep has color c_rep with cmap_of[ci][c_rep] == c_target.
    std::set<std::vector<int32_t>> dedup_clauses;
    for (const auto& cor : corners) {
        for (int c_target = 0; c_target < r; ++c_target) {
            std::vector<int32_t> cl;
            cl.reserve(t);
            for (int ci : cor) {
                int oid = rep_of[ci];
                int c_rep = -1;
                for (int cr = 0; cr < r; ++cr) {
                    if (cmap_of[ci][cr] == c_target) { c_rep = cr; break; }
                }
                cl.push_back(-var_id(oid, c_rep));
            }
            std::sort(cl.begin(), cl.end());
            cl.erase(std::unique(cl.begin(), cl.end()), cl.end());
            if (dedup_clauses.insert(cl).second) {
                out.cnf.clauses.push_back(std::move(cl));
            }
        }
    }

    // Optional symmetry break on orbit 0 (only safe when group is trivial on colors!)
    bool trivial_color_group = true;
    for (const auto& g : gens) {
        for (int c = 0; c < r; ++c) if (g.color_perm[c] != c) trivial_color_group = false;
    }
    if (break_rgs && trivial_color_group && out.num_orbits > 0 && allowed_colors[0][0]) {
        out.cnf.clauses.push_back({var_id(0, 0)});
    }
    return out;
}

// ============================================================================
// 2. In-Process CaDiCaL 2.1.3 Solver + InMemoryDrupTracer + Cube-and-Conquer
// ============================================================================

#if defined(ACCEL_HAVE_CADICAL) && ACCEL_HAVE_CADICAL
class InMemoryDrupTracer : public CaDiCaL::Tracer {
public:
    DrupProof drup;
    LratProof lrat;

    void add_derived_clause(uint64_t id, bool /*redundant*/,
                            const std::vector<int>& clause,
                            const std::vector<uint64_t>& antecedents) override {
        DrupStep ds;
        ds.is_delete = false;
        ds.lits.assign(clause.begin(), clause.end());
        drup.steps.push_back(std::move(ds));

        LratStep ls;
        ls.id = id;
        ls.lits.assign(clause.begin(), clause.end());
        ls.hints = antecedents;
        lrat.steps.push_back(std::move(ls));
    }

    void delete_clause(uint64_t /*id*/, bool /*redundant*/,
                       const std::vector<int>& clause) override {
        DrupStep ds;
        ds.is_delete = true;
        ds.lits.assign(clause.begin(), clause.end());
        drup.steps.push_back(std::move(ds));
    }
};
#endif

SatSolveResult solve_with_cadical_proof(
    const CnfFormula& cnf,
    bool record_proof,
    int64_t conflict_limit) {
    auto t0 = std::chrono::steady_clock::now();
    SatSolveResult res;

#if defined(ACCEL_HAVE_CADICAL) && ACCEL_HAVE_CADICAL
    CaDiCaL::Solver solver;
    InMemoryDrupTracer tracer;
    if (record_proof) {
        // Connect proof tracer with native LRAT antecedents so every derived clause is RUP!
        solver.set("lrat", 1);
        solver.connect_proof_tracer(&tracer, /*antecedents=*/true, /*finalize_clauses=*/false);
    }
    if (conflict_limit >= 0) {
        solver.limit("conflicts", static_cast<int>(std::min<int64_t>(conflict_limit, 2000000000LL)));
    }

    for (const auto& cl : cnf.clauses) {
        for (int32_t lit : cl) solver.add(lit);
        solver.add(0);
    }

    int status = solver.solve();
    if (record_proof) {
        solver.disconnect_proof_tracer(&tracer);
    }

    if (status == 10) {
        res.status = SatStatus::SAT;
        res.model.reserve(cnf.num_vars);
        for (int v = 1; v <= cnf.num_vars; ++v) {
            int val = solver.val(v);
            res.model.push_back(val > 0 ? v : -v);
        }
    } else if (status == 20) {
        res.status = SatStatus::UNSAT;
        if (record_proof) {
            res.drup = std::move(tracer.drup);
            res.cadical_lrat = std::move(tracer.lrat);
        }
    } else {
        res.status = SatStatus::UNKNOWN;
    }
#else
    (void)cnf; (void)record_proof; (void)conflict_limit;
    res.status = SatStatus::UNKNOWN;
#endif

    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

SatSolveResult solve_cube_and_conquer_omp(const CnfFormula& cnf, int cube_depth) {
    auto t0 = std::chrono::steady_clock::now();
    SatSolveResult res;
    if (cube_depth <= 0 || cnf.num_vars < cube_depth) {
        return solve_with_cadical_proof(cnf, true);
    }

    // Select top `cube_depth` most-occurring variables in the CNF
    std::vector<int> occ(cnf.num_vars + 1, 0);
    for (const auto& cl : cnf.clauses) {
        for (int32_t lit : cl) {
            int v = lit > 0 ? lit : -lit;
            if (v <= cnf.num_vars) ++occ[v];
        }
    }
    std::vector<int> vars(cnf.num_vars);
    std::iota(vars.begin(), vars.end(), 1);
    std::partial_sort(vars.begin(), vars.begin() + cube_depth, vars.end(),
                      [&](int a, int b) { return occ[a] > occ[b]; });
    std::vector<int> split_vars(vars.begin(), vars.begin() + cube_depth);

    const int num_cubes = 1 << cube_depth;
    std::vector<SatSolveResult> cube_res(num_cubes);
    std::atomic<int> sat_idx{-1};

    #pragma omp parallel for schedule(dynamic)
    for (int mask = 0; mask < num_cubes; ++mask) {
        if (sat_idx.load(std::memory_order_relaxed) >= 0) continue;
        CnfFormula sub = cnf;
        for (int b = 0; b < cube_depth; ++b) {
            int32_t lit = ((mask >> b) & 1) ? split_vars[b] : -split_vars[b];
            sub.clauses.push_back({lit});
        }
        cube_res[mask] = solve_with_cadical_proof(sub, true);
        if (cube_res[mask].status == SatStatus::SAT) {
            int expected = -1;
            sat_idx.compare_exchange_strong(expected, mask);
        }
    }

    int s_idx = sat_idx.load();
    if (s_idx >= 0) {
        res.status = SatStatus::SAT;
        res.model = std::move(cube_res[s_idx].model);
        res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    for (int mask = 0; mask < num_cubes; ++mask) {
        if (cube_res[mask].status != SatStatus::UNSAT) {
            res.status = SatStatus::UNKNOWN;
            res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
    }

    // Stitch all 2^d cube refutations into ONE globally valid DRUP UNSAT proof!
    res.status = SatStatus::UNSAT;
    for (int mask = 0; mask < num_cubes; ++mask) {
        std::vector<int32_t> neg_cube;
        neg_cube.reserve(cube_depth);
        for (int b = 0; b < cube_depth; ++b) {
            int32_t lit = ((mask >> b) & 1) ? -split_vars[b] : split_vars[b];
            neg_cube.push_back(lit);
        }

        // Lift every derived clause C in this cube's proof to (C \/ neg_cube).
        std::vector<std::vector<int32_t>> added_in_cube;
        bool reached_cube_empty = false;
        for (const auto& st : cube_res[mask].drup.steps) {
            if (st.is_delete) continue; // Keep all active within cube; clean up after cube closes!
            std::vector<int32_t> lifted = st.lits;
            lifted.insert(lifted.end(), neg_cube.begin(), neg_cube.end());
            std::sort(lifted.begin(), lifted.end());
            lifted.erase(std::unique(lifted.begin(), lifted.end()), lifted.end());
            bool taut = false;
            for (size_t i = 0; i < lifted.size(); ++i) {
                if (std::binary_search(lifted.begin(), lifted.end(), -lifted[i])) {
                    taut = true;
                    break;
                }
            }
            if (taut) continue;
            if (st.lits.empty()) reached_cube_empty = true;
            res.drup.steps.push_back({false, lifted});
            if (!st.lits.empty()) added_in_cube.push_back(std::move(lifted));
            if (reached_cube_empty) break;
        }
        if (!reached_cube_empty) {
            // Cube itself was immediately UNSAT under unit propagation -> neg_cube is directly RUP!
            res.drup.steps.push_back({false, neg_cube});
        }
        // Delete intermediate cube clauses to keep global DB tiny, keeping neg_cube!
        for (const auto& cl : added_in_cube) {
            res.drup.steps.push_back({true, cl});
        }
    }

    // Binary-tree resolution of the 2^d negated cube clauses down to the empty clause `0`!
    for (int level = cube_depth - 1; level >= 0; --level) {
        int count = 1 << level;
        for (int mask = 0; mask < count; ++mask) {
            std::vector<int32_t> cl;
            cl.reserve(level);
            for (int b = 0; b < level; ++b) {
                int32_t lit = ((mask >> b) & 1) ? -split_vars[b] : split_vars[b];
                cl.push_back(lit);
            }
            res.drup.steps.push_back({false, std::move(cl)});
        }
    }

    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ============================================================================
// 3. Flat-Pool 2WL DRUP Verifier, Backward Trimmer -> LRAT, O(1) LRAT & PR
// ============================================================================

static inline uint32_t lit_to_idx(int32_t lit) noexcept {
    return (lit > 0) ? static_cast<uint32_t>(lit << 1)
                     : static_cast<uint32_t>(((-lit) << 1) | 1);
}

static inline uint64_t hash_sorted_lits(const std::vector<int32_t>& sorted_lits) noexcept {
    uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(sorted_lits.size());
    for (int32_t lit : sorted_lits) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(lit)) + 0x9e3779b97f4a7c15ULL;
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static bool normalize_clause(const std::vector<int32_t>& raw, std::vector<int32_t>& out) {
    out = raw;
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    size_t l = 0, r = out.size();
    if (r >= 2) {
        --r;
        while (l < r) {
            int32_t s = out[l] + out[r];
            if (s == 0) return true; // tautology
            if (s < 0) ++l;
            else --r;
        }
    }
    return false;
}

DrupVerifyResult Flat2WLVerifier::verify_drup(
    const CnfFormula& cnf,
    const DrupProof& proof,
    bool emit_trimmed_lrat) {
    auto t0 = std::chrono::steady_clock::now();
    DrupVerifyResult res;

    // Determine max variable across CNF and DRUP
    int max_var = cnf.num_vars;
    for (const auto& cl : cnf.clauses) {
        for (int32_t lit : cl) max_var = std::max(max_var, lit > 0 ? lit : -lit);
    }
    for (const auto& st : proof.steps) {
        for (int32_t lit : st.lits) max_var = std::max(max_var, lit > 0 ? lit : -lit);
    }

    const size_t lit_cap = static_cast<size_t>(2 * max_var + 4);

    struct Clause {
        uint64_t id = 0; // 1-based clause ID (matches original CNF order + derived steps)
        std::vector<int32_t> lits;   // watched at lits[0], lits[1]
        std::vector<int32_t> key;    // sorted canonical lits for exact deletion
        uint64_t hash = 0;
        bool active = true;
        bool is_derived = false;
        std::vector<uint64_t> hints; // antecedent IDs if derived
    };

    std::vector<Clause> db;
    db.reserve(cnf.clauses.size() + proof.steps.size() + 8);
    std::vector<std::vector<uint32_t>> watches(lit_cap);
    std::unordered_map<uint64_t, std::vector<uint32_t>> hmap;
    hmap.reserve((cnf.clauses.size() + proof.steps.size()) * 2 + 16);
    std::vector<uint32_t> unit_cids;

    // Generation-stamped assignment: assign_gen[lit_idx] == cur_gen means TRUE!
    std::vector<uint32_t> assign_gen(lit_cap, 0);
    std::vector<uint32_t> reason_cid(max_var + 2, UINT32_MAX);
    std::vector<uint32_t> trail;
    trail.reserve(max_var + 2);
    uint32_t cur_gen = 1;

    auto is_true = [&](uint32_t li) noexcept -> bool { return assign_gen[li] == cur_gen; };
    auto is_false = [&](uint32_t li) noexcept -> bool { return assign_gen[li ^ 1U] == cur_gen; };

    // Conflict clause index + optional contradicting literal pair at root/assumption
    uint32_t conf_cid = UINT32_MAX;
    uint32_t conf_extra_reason = UINT32_MAX;

    auto enqueue = [&](int32_t lit, uint32_t r_cid) -> bool {
        uint32_t li = lit_to_idx(lit);
        if (is_true(li)) return true;
        if (is_false(li)) {
            conf_cid = r_cid;
            conf_extra_reason = reason_cid[li >> 1];
            return false;
        }
        assign_gen[li] = cur_gen;
        reason_cid[li >> 1] = r_cid;
        trail.push_back(li);
        return true;
    };

    auto run_bcp = [&](size_t& qhead) -> bool {
        while (qhead < trail.size()) {
            uint32_t p = trail[qhead++];
            uint32_t false_li = p ^ 1U;
            auto& wl = watches[false_li];
            size_t i = 0;
            while (i < wl.size()) {
                uint32_t cid = wl[i];
                if (!db[cid].active) {
                    wl[i] = wl.back();
                    wl.pop_back();
                    continue;
                }
                auto& lits = db[cid].lits;
                int32_t flit = (false_li & 1U) ? -static_cast<int32_t>(false_li >> 1)
                                               : static_cast<int32_t>(false_li >> 1);
                if (lits[0] == flit) std::swap(lits[0], lits[1]);
                if (lits[1] != flit) {
                    ++i;
                    continue;
                }
                uint32_t li0 = lit_to_idx(lits[0]);
                if (is_true(li0)) {
                    ++i;
                    continue;
                }
                bool moved = false;
                for (size_t k = 2; k < lits.size(); ++k) {
                    uint32_t lik = lit_to_idx(lits[k]);
                    if (!is_false(lik)) {
                        std::swap(lits[1], lits[k]);
                        watches[lik].push_back(cid);
                        wl[i] = wl.back();
                        wl.pop_back();
                        moved = true;
                        break;
                    }
                }
                if (moved) continue;

                if (is_false(li0)) {
                    conf_cid = cid;
                    conf_extra_reason = UINT32_MAX;
                    return false; // Conflict!
                }
                enqueue(lits[0], cid);
                ++i;
            }
        }
        return true;
    };

    uint64_t next_id = 1;
    bool root_empty = false;
    uint32_t root_empty_cid = UINT32_MAX;

    auto add_clause_db = [&](const std::vector<int32_t>& norm, bool is_derived,
                             std::vector<uint64_t> hints = {}) -> uint32_t {
        uint32_t cid = static_cast<uint32_t>(db.size());
        Clause cl;
        cl.id = next_id++;
        cl.lits = norm;
        cl.key = norm;
        cl.hash = hash_sorted_lits(norm);
        cl.active = true;
        cl.is_derived = is_derived;
        cl.hints = std::move(hints);
        db.push_back(std::move(cl));

        if (norm.empty()) {
            root_empty = true;
            root_empty_cid = cid;
        } else if (norm.size() == 1) {
            unit_cids.push_back(cid);
        } else {
            watches[lit_to_idx(norm[0])].push_back(cid);
            watches[lit_to_idx(norm[1])].push_back(cid);
        }
        hmap[db[cid].hash].push_back(cid);
        return cid;
    };

    auto delete_clause_db = [&](const std::vector<int32_t>& norm) -> void {
        uint64_t h = hash_sorted_lits(norm);
        auto it = hmap.find(h);
        if (it == hmap.end()) return;
        auto& bucket = it->second;
        for (size_t i = bucket.size(); i-- > 0;) {
            uint32_t cid = bucket[i];
            if (db[cid].active && db[cid].key == norm) {
                db[cid].active = false;
                bucket.erase(bucket.begin() + static_cast<ptrdiff_t>(i));
                return;
            }
        }
    };

    // Load original CNF clauses (1-based IDs match CNF clause order; keep IDs aligned!)
    for (const auto& raw : cnf.clauses) {
        std::vector<int32_t> norm;
        bool taut = normalize_clause(raw, norm);
        if (taut) {
            // Preserve 1-based ID alignment with original CNF even if tautology existed
            ++next_id;
            continue;
        }
        add_clause_db(norm, false);
    }

    // Collect minimal ordered LRAT antecedents from conflict state on current trail.
    auto collect_conflict_hints = [&]() -> std::vector<uint64_t> {
        std::vector<uint8_t> var_needed(max_var + 2, 0);
        std::vector<uint64_t> hints;
        auto mark_clause = [&](uint32_t cid) {
            if (cid == UINT32_MAX) return;
            for (int32_t lit : db[cid].lits) {
                var_needed[lit_to_idx(lit) >> 1] = 1;
            }
        };

        std::vector<uint32_t> rev_cids;
        if (conf_cid != UINT32_MAX) {
            rev_cids.push_back(conf_cid);
            mark_clause(conf_cid);
        }
        // Walk trail strictly backward so every unit propagation antecedent is emitted
        // in reverse topological order (reversing produces valid forward LRAT replay order).
        for (size_t i = trail.size(); i-- > 0;) {
            uint32_t v = trail[i] >> 1;
            if (!var_needed[v]) continue;
            uint32_t rc = reason_cid[v];
            if (rc != UINT32_MAX && rc != conf_cid) {
                rev_cids.push_back(rc);
                mark_clause(rc);
            }
        }
        std::reverse(rev_cids.begin(), rev_cids.end());
        hints.reserve(rev_cids.size());
        std::set<uint64_t> seen_id;
        for (uint32_t cid : rev_cids) {
            uint64_t id = db[cid].id;
            if (seen_id.insert(id).second) hints.push_back(id);
        }
        return hints;
    };

    // Check RUP for candidate normalized clause `norm` (starts fresh generation stamp: O(1) clear!)
    auto check_rup = [&](const std::vector<int32_t>& norm, std::vector<uint64_t>& hints_out) -> bool {
        if (root_empty) {
            if (emit_trimmed_lrat && root_empty_cid != UINT32_MAX) {
                hints_out = {db[root_empty_cid].id};
            }
            return true;
        }
        if (++cur_gen == 0) {
            std::fill(assign_gen.begin(), assign_gen.end(), 0);
            cur_gen = 1;
        }
        trail.clear();
        conf_cid = UINT32_MAX;
        conf_extra_reason = UINT32_MAX;

        // 1. Enqueue negated candidate literals FIRST (assumption reason = UINT32_MAX)
        //    so active unit clauses already satisfied by assumptions are never emitted as LRAT hints.
        bool ok = true;
        for (int32_t lit : norm) {
            if (!enqueue(-lit, UINT32_MAX)) {
                ok = false;
                break;
            }
        }

        // 2. Enqueue active unit clauses SECOND
        if (ok) {
            for (size_t i = 0; i < unit_cids.size();) {
                uint32_t ucid = unit_cids[i];
                if (!db[ucid].active) {
                    unit_cids[i] = unit_cids.back();
                    unit_cids.pop_back();
                    continue;
                }
                if (!enqueue(db[ucid].lits[0], ucid)) {
                    ok = false;
                    break;
                }
                ++i;
            }
        }

        size_t qhead = 0;
        if (ok) {
            ok = run_bcp(qhead);
        }

        if (ok) return false; // No conflict -> NOT RUP!
        if (emit_trimmed_lrat) {
            hints_out = collect_conflict_hints();
        }
        return true;
    };

    // Replay DRUP steps
    uint32_t final_empty_cid = root_empty_cid;
    bool derived_empty = root_empty;

    for (size_t si = 0; si < proof.steps.size(); ++si) {
        const auto& st = proof.steps[si];
        std::vector<int32_t> norm;
        bool taut = normalize_clause(st.lits, norm);
        if (st.is_delete) {
            ++res.delete_steps;
            if (!taut && !norm.empty()) delete_clause_db(norm);
            continue;
        }
        if (taut) continue;

        std::vector<uint64_t> hints;
        if (!check_rup(norm, hints)) {
            res.verified_unsat = false;
            res.error = "RUP check failed at DRUP step " + std::to_string(si);
            res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
        ++res.rup_steps_checked;
        uint32_t cid = add_clause_db(norm, true, std::move(hints));
        if (norm.empty()) {
            derived_empty = true;
            final_empty_cid = cid;
            break;
        }
    }

    if (!derived_empty) {
        // Also check if empty clause is already RUP directly after all steps
        std::vector<uint64_t> hints;
        if (check_rup({}, hints)) {
            final_empty_cid = add_clause_db({}, true, std::move(hints));
            derived_empty = true;
        }
    }

    res.verified_unsat = derived_empty;
    if (!derived_empty) {
        res.error = "DRUP proof ended without deriving empty clause";
    } else if (emit_trimmed_lrat && final_empty_cid != UINT32_MAX) {
        // Backward Cone-of-Influence Trimming!
        std::unordered_map<uint64_t, uint32_t> id_to_cid;
        id_to_cid.reserve(db.size() * 2);
        for (uint32_t cid = 0; cid < db.size(); ++cid) id_to_cid[db[cid].id] = cid;

        std::vector<uint8_t> used(db.size(), 0);
        used[final_empty_cid] = 1;
        for (uint32_t cid = final_empty_cid + 1; cid-- > 0;) {
            if (!used[cid] || !db[cid].is_derived) continue;
            for (uint64_t hid : db[cid].hints) {
                auto it = id_to_cid.find(hid);
                if (it != id_to_cid.end()) used[it->second] = 1;
            }
        }
        for (uint32_t cid = 0; cid <= final_empty_cid; ++cid) {
            if (used[cid] && db[cid].is_derived) {
                res.trimmed_lrat.steps.push_back(LratStep{db[cid].id, db[cid].key, db[cid].hints});
            }
        }
        res.trimmed_lrat_steps = static_cast<int64_t>(res.trimmed_lrat.steps.size());
    }

    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

bool Flat2WLVerifier::verify_lrat(
    const CnfFormula& cnf,
    const LratProof& lrat,
    std::string* error_out) {
    int max_var = cnf.num_vars;
    for (const auto& cl : cnf.clauses) {
        for (int32_t lit : cl) max_var = std::max(max_var, lit > 0 ? lit : -lit);
    }
    for (const auto& st : lrat.steps) {
        for (int32_t lit : st.lits) max_var = std::max(max_var, lit > 0 ? lit : -lit);
    }

    std::unordered_map<uint64_t, std::vector<int32_t>> clause_by_id;
    clause_by_id.reserve((cnf.clauses.size() + lrat.steps.size()) * 2 + 16);

    uint64_t orig_id = 1;
    bool empty_derived = false;
    for (const auto& raw : cnf.clauses) {
        std::vector<int32_t> norm;
        bool taut = normalize_clause(raw, norm);
        if (!taut) {
            if (norm.empty()) empty_derived = true;
            clause_by_id.emplace(orig_id, std::move(norm));
        }
        ++orig_id;
    }

    std::vector<uint32_t> assign_gen(static_cast<size_t>(2 * max_var + 4), 0);
    uint32_t cur_gen = 1;

    for (size_t si = 0; si < lrat.steps.size(); ++si) {
        const auto& st = lrat.steps[si];
        std::vector<int32_t> norm;
        if (normalize_clause(st.lits, norm)) continue;

        if (++cur_gen == 0) {
            std::fill(assign_gen.begin(), assign_gen.end(), 0);
            cur_gen = 1;
        }

        // Assume negation of candidate clause
        bool conflict = false;
        for (int32_t lit : norm) {
            uint32_t li = lit_to_idx(-lit);
            if (assign_gen[li ^ 1U] == cur_gen) {
                conflict = true;
                break;
            }
            assign_gen[li] = cur_gen;
        }

        // Replay exact O(1) LRAT hints
        if (!conflict) {
            for (uint64_t hid : st.hints) {
                auto it = clause_by_id.find(hid);
                if (it == clause_by_id.end()) {
                    if (error_out) *error_out = "LRAT step " + std::to_string(si) + " references unknown ID " + std::to_string(hid);
                    return false;
                }
                int32_t unit_lit = 0;
                int unass = 0;
                bool sat = false;
                for (int32_t lit : it->second) {
                    uint32_t li = lit_to_idx(lit);
                    if (assign_gen[li] == cur_gen) {
                        sat = true;
                        break;
                    }
                    if (assign_gen[li ^ 1U] != cur_gen) {
                        unit_lit = lit;
                        ++unass;
                        if (unass >= 2) break;
                    }
                }
                if (sat) {
                    if (error_out) *error_out = "LRAT step " + std::to_string(si) + " hint " + std::to_string(hid) + " is already satisfied";
                    return false;
                }
                if (unass == 0) {
                    conflict = true;
                    break;
                }
                if (unass == 1) {
                    assign_gen[lit_to_idx(unit_lit)] = cur_gen;
                } else {
                    if (error_out) *error_out = "LRAT step " + std::to_string(si) + " hint " + std::to_string(hid) + " is not unit";
                    return false;
                }
            }
        }

        if (!conflict) {
            if (error_out) *error_out = "LRAT step " + std::to_string(si) + " did not derive conflict";
            return false;
        }
        if (norm.empty()) empty_derived = true;
        clause_by_id.emplace(st.id, std::move(norm));
        if (empty_derived) break;
    }

    if (!empty_derived && error_out) {
        *error_out = "LRAT proof never derived empty clause";
    }
    return empty_derived;
}

bool Flat2WLVerifier::verify_pr_step(
    const CnfFormula& cnf,
    const std::vector<int32_t>& clause,
    const std::vector<int32_t>& witness,
    std::string* error_out) {
    // 1. Validate witness consistency (no x and -x) and check witness satisfies `clause`.
    std::set<int32_t> wset;
    for (int32_t lit : witness) {
        if (lit == 0) continue;
        if (wset.count(-lit)) {
            if (error_out) *error_out = "PR witness contains contradictory literals";
            return false;
        }
        wset.insert(lit);
    }
    bool w_sat_c = false;
    for (int32_t lit : clause) {
        if (wset.count(lit)) {
            w_sat_c = true;
            break;
        }
    }
    if (!w_sat_c) {
        if (error_out) *error_out = "PR witness does not satisfy candidate PR clause C";
        return false;
    }

    // 2. Build augmented formula F_alpha = cnf /\ ~C (unit clauses -l for l in C)
    CnfFormula f_alpha = cnf;
    for (int32_t lit : clause) {
        f_alpha.clauses.push_back({-lit});
        f_alpha.num_vars = std::max(f_alpha.num_vars, lit > 0 ? lit : -lit);
    }

    // 3. For every clause D in cnf touched (and not satisfied) by witness,
    //    check D|_witness is RUP under F_alpha!
    for (size_t di = 0; di < cnf.clauses.size(); ++di) {
        const auto& D = cnf.clauses[di];
        bool sat_by_w = false;
        bool touched = false;
        std::vector<int32_t> D_red;
        for (int32_t lit : D) {
            if (wset.count(lit)) {
                sat_by_w = true;
                break;
            }
            if (wset.count(-lit)) {
                touched = true;
            } else {
                D_red.push_back(lit);
            }
        }
        if (sat_by_w || !touched) continue;

        // Verify D_red is RUP under F_alpha: equivalently F_alpha /\ ~D_red derives conflict via BCP!
        CnfFormula check_cnf = f_alpha;
        for (int32_t lit : D_red) check_cnf.clauses.push_back({-lit});
        DrupProof empty_step;
        empty_step.steps.push_back({false, {}});
        auto vr = verify_drup(check_cnf, empty_step, false);
        if (!vr.verified_unsat) {
            if (error_out) {
                *error_out = "PR check failed: touched clause #" + std::to_string(di) +
                             " reduced under witness is not RUP under F /\\ ~C";
            }
            return false;
        }
    }
    return true;
}

// ============================================================================
// DIMACS CNF & Text DRUP Loaders
// ============================================================================

CnfFormula load_dimacs_cnf(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open DIMACS CNF: " + path);
    CnfFormula f;
    std::string line;
    std::vector<int32_t> cur;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == 'c' || line[0] == '%') continue;
        if (line[0] == 'p') {
            std::istringstream iss(line);
            std::string p, fmt;
            int nv = 0, nc = 0;
            iss >> p >> fmt >> nv >> nc;
            f.num_vars = std::max(f.num_vars, nv);
            continue;
        }
        std::istringstream iss(line);
        int32_t lit = 0;
        while (iss >> lit) {
            if (lit == 0) {
                f.clauses.push_back(std::move(cur));
                cur.clear();
            } else {
                f.num_vars = std::max(f.num_vars, lit > 0 ? lit : -lit);
                cur.push_back(lit);
            }
        }
    }
    if (!cur.empty()) f.clauses.push_back(std::move(cur));
    return f;
}

DrupProof load_text_drup(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open text DRUP: " + path);
    DrupProof proof;
    std::string line;
    while (std::getline(in, line)) {
        size_t pos = 0;
        while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
        if (pos == line.size() || line[pos] == 'c') continue;
        DrupStep st;
        if (line[pos] == 'd') {
            st.is_delete = true;
            ++pos;
        }
        std::istringstream iss(line.substr(pos));
        int32_t lit = 0;
        while (iss >> lit) {
            if (lit == 0) break;
            st.lits.push_back(lit);
        }
        proof.steps.push_back(std::move(st));
    }
    return proof;
}

} // namespace accel
