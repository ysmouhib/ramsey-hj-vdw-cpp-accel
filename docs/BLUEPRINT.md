# Formal Blueprint & Claim-to-Artifact Traceability (`ramsey-hj-vdw-cpp-accel`)

```mermaid
flowchart TD
  A["ModularDivisibilityLift.lean (Squarefree &amp; Inert-Prime Jumps)"] --> B["Quotient-Torus Lifts: R_{n^2}(2), C_{n^2}(2) >= 170, W_{n^2}(4,2) >= 868, W_D(5,2) >= 5477"]
  C["PushV4Theorems.lean (Composite Ramified-Inert Jump m = 2p)"] --> D["Infinite-Family 3-Color Torus R_{a^2+cb^2}(3) >= 101 &amp; G_2^{n^2}(2) >= 1682"]
  E["PushV4Theorems.lean: pythagorean_3clique_6col_rect_reduction"] --> F["R_{n^2}(2) <= max(26, W_{n^2}(2,6)) <= 61,399"]
  G["Dantzig-Wolfe Column-Gen HiGHS + Exact Kronecker Fejer-Riesz SOS"] --> F
  G --> H["Pure-Square Chromatic Ladder W_{n^2}(2, 6..9) &lt;= 61.4k .. 30.60M (chi >= 10)"]
  I["Exhaustive S_3 Potts Super-Kernels (N=11, N=21: 1.63M cols)"] --> J["W_{a^2+3b^2}(3,3) <= 2,650,970 &amp; W_{a^2+2b^2} SOS <= 83,912"]
  K["Flat2WLVerifier (2WL DRUP -> Trimmed O(1) LRAT) + CNF Clause Audits"] --> L["11/11 Exact W_{a^2+cb^2}(4,2), ExtPar5_{P-1}(2)=23, 4x W_D(2,5), 17/17 Cyclic(5,2) Primes"]
```

## Claim-to-Artifact Traceability Matrix

| Mathematical Claim | Formal / Proof Artifact | Verifier Function (`verify_all.py`) | Tier |
| :--- | :--- | :--- | :--- |
| 11-discriminant exact quantization $W_{a^2+cb^2}(4,2) \in \{365,151,365,365,82,110,152,110,153,110,365\}$ | `campaigns/{results,push_v2_results,push_v3_results}/W_*_4_2_N*.{cnf,drup,drup.xz}` | `verify_section_1_discriminants` + `audit_quad42_cnf` | Tier 2 |
| Cyclic $(5,2)$ prime spectrum ($p \le 103$): 8 SAT witnesses (revivals $19,29,31,37$) + 17/17 UNSAT proofs | `lean/RamseyAccelProofs/PushV4Theorems.lean` (`cyclic_5_2_prime_revival_F19..F37`) + 17 `.drup`/`.drup.xz` | `verify_section_2_cyclic52` + `audit_cyc52_cnf` | Tier 1 + Tier 2 |
| Quotient-torus, twisted-affine, and composite ramified-inert lower bounds ($G_2^{\{n^2\}}(2) \ge 1682$, $R_{a^2+cb^2}(3) \ge 101$, $R_{\{n^2\}}(3) \ge 290$, etc.) | `lean/RamseyAccelProofs/{ModularDivisibilityLift,PushV4Theorems}.lean` + `modular_lifts.json`, `torus_lifts_v4.json` | `verify_section_3_lifts` + `audit_lean_axioms.py` | Tier 1 + Tier 3 |
| Exact closures $`\mathrm{ExtPar5}_{P-1}(2)=23`$ and $`W_D(2,5) \in \{14,21,26,26\}`$ + $`W_{a^2+3b^2}(3,3) \ge 88`$ | `campaigns/push_v4_results/{ExtPar5_pm1_2_eq_23,W_*_2_5_eq_*}.{cnf,drup,drup.xz}`, `exact_closures_v4.json`, `quad33_results.json` | `verify_section_4_exact_closures` + `audit_exact_closure_cnf` | Tier 2 + Tier 3 |
| $(3,3)$ Potts super-kernels (`K_c2_N11_h`, `K_c3_N21_h` $1{,}630{,}416$ cols) & SOS $W_{a^2+3b^2}(3,3) \le 2{,}650{,}970$, $W_{a^2+2b^2}$ SOS $\le 83{,}912$ | `campaigns/push_v4_results/potts33_v4.json` | `verify_section_5_potts_sos` + `verify_fejer_sos` | Tier 3 |
| Pure-square chromatic thresholds $W_{\{n^2\}}(2, 6..9) \le 61{,}399 \dots 30{,}603{,}134$ ($\chi \ge 10$), $R_{\{n^2\}}(2) \le 61{,}399$, $W_{\{n^2-1\}}(2,9) \le 131{,}828{,}201$ | `lean/RamseyAccelProofs/PushV4Theorems.lean` (`pythagorean_3clique_6col_rect_reduction`) + `high_deg_sos_{v3,v4}.json` | `verify_section_6_poly_sos` + `verify_fejer_sos` | Tier 1 + Tier 3 |
