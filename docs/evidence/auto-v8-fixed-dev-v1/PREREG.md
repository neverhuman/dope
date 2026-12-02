# PREREG — `auto-v8-fixed` DEV evaluation v1.2 (new, versioned, pre-registered)

- **Schema:** `dope.v4-prereg-auto-v8-fixed/v1.2` (amends v1.1, sha256 `03fbebc6…`, which superseded v1 `a1644fa7…`)
- **Frozen:** 2026-12-01 16:41 ET (21:41Z), before any `auto-v8-fixed` arm is emitted or scored.
- **Owner instruction:** Jepson t476u ("work on the best actions after the new information"); source of the
  hypotheses: Neon actuarial investigation (`xbabe2:/home/ubuntu/actuarial-neon/NOTES.md`, Ranks 1 and 2).
- **Status of this look:** a NEW evaluation. It does **not** replace, re-score or re-label the official
  v4c result (official_decision_v1_2: v3.0.0 auto-v8 control TRG@4x −0.2954, Transfer Score 70.46;
  v4c decision = HOLD). Nothing here merges, tags, locks or publishes DOPE v4.
- **Scope:** DEV only. No CONFIRM / HOLDOUT / SEALED / FMGAP B/C. `ausprivauto` and `usprivauto` stay excluded
  (already refused by the official_decision_v1_2 registry).

## Code under test

Branch `fix/auto-v8-raw-decode` (off `main` a888ef43):

- **R1** `auto-v8` inner 2-fold router: DSE8 analytic/neural synthetic rows were passed through the Format 1
  model-space inverse (`decoded_v8_to_raw`: `lo + v(hi−lo)`, `expm1`, `level_from_code`), although
  `decode_dse8_rows` already returns raw units and level indices. Fix: format DSE8 rows exactly like the
  served `V8Decoder::write_csv` (`format_cell`); Format 1 keeps `decoded_v8_to_raw`.
  Plus a FIT-only realism guard: a DSE8 candidate may replace Format 1 only if its inner-fold C2ST AUC
  (native `dvs` boosted-tree C2ST, synthetic vs held-out FIT half) is ≤ Format 1's + 0.08; missing C2ST
  keeps Format 1.
- **R2** (v1.1) Multiclass levels below `SUPPORT_FLOOR_K = 10` stay out of the DSE8 packet (its class table
  and the existing k ≥ 10 privacy-floor test are unchanged). At decode time, schema target levels the packet
  omits get a data-free prior: each tail level has pseudo-count 5 (= K/2) against the packet header's
  coarse n_fit, drawn on its own counter-RNG stream. The rule reads only the schema level list (already in
  the artifact) and the header; artifact bytes and decoded rows are identical whatever the tail counts are
  (unit test). The auto-v8 inner folds apply the same rule, so the router scores what is served.

Binaries (rebuilt for v1.1; sha256 recorded in the results receipt):
- `dope-engine-fix-main`: branch head on main (used for the weight-free and v4b2 arms).
- `dope-engine-fix-v4c`: the same patch cherry-picked on `grok/v4c-targetdist` cc44226f (evidence layout v2;
  needed to load v4c weights). Engine diff main↔cc44226f outside this patch: `single_encoding/v8/model.rs` only.

## Amendment log

- **v1 → v1.1 (2026-12-01 16:58 ET, before any DEV cell was emitted):** v1's R2 listed below-floor classes in
  the packet's class table. The full test suite showed this breaks the existing packet privacy contract
  (`tests/single_encoding_v8.rs::zero_illegal_nominal_rows_and_k10_privacy_floor`: a class with < 10 rows must
  never enter the class table). Rather than weaken that test, R2 moved to the decoder (above). One diagnostic
  arm had already been scored on P-DIAG with the v1 binary (`afix-v3-auto-v8`: TRG@4x −0.2724, ΔTRG +0.0230
  [−0.0014, +0.0471] vs v3, HOLD); it is superseded, kept under `runs/superseded_v1/`, and not used.

## Arms

| Arm | Binary | Weights | Role |
|---|---|---|---|
| `dope-v3.0.0-auto-v8` | signed v3.0.0 (8723955b…) | none | control (baseline of every compare) |
| `dope-v3.0.0-v8-analytic` | signed v3.0.0 | none | diagnostic baseline |
| `afix-v3-auto-v8` | fix-main | none | **primary candidate** (weight-free; R1 + R2) |
| `afix-v3-v8-analytic` | fix-main | none | diagnostic: R2 alone on forced analytic DSE8 |
| `afix-v4b2-s{0,1,2}-auto-v8` | fix-main | v4b2-s{1,2,3}-k10000 | secondary (existing weights) |
| `afix-v4c-s{0,1,2}-auto-v8` | fix-v4c | v4c-s{1,2,3}-k10000 | secondary (existing weights) |

All arms: `--budget 2048 --threads 1`, `--task {task2}`, fit/sample seeds from the schedule.

## Panels

1. **P-DEV (decision for this look):** `~/dope_v4/eval/dev_s29_32` — 108 cells, arena `~/dope-data/flat/s3-v250`,
   never emitted or scored before this note (schedule sha256 `03ab4516…`, panel sha256 `b752c31c…`).
   `dev_s17_20` (exposed) and `dev_s21_24` (Option A replication reserve) are not touched.
2. **P-DIAG (diagnostic only):** `official_decision_v1_2` official-test actuarial panel (schedule sha256 `81be1d67…`).
   It is already exposed (v4c scoring + Neon's counterfactual), so it cannot certify anything; it is reported
   to check the counterfactual (+15.8 TS ceiling) and the per-family behaviour.

## Metrics (dope_kpi c01fd919…, contract dope-kpi/v2)

Primary: TRG@4x and Transfer Score TS = 100·(1 + TRG), with dope_kpi bootstrap 95% CI; per task. Paired
`compare` vs `dope-v3.0.0-auto-v8` (ΔTRG + 95% CI, Holm p), `null` (2,000 replicates, seed 20261124) for the
primary candidate. Guards: realism_coverage (and its delta), privacy_coverage, exact-copy excess, budget.

## Decision rule for P-DEV (frozen)

`afix-v3-auto-v8` is **PASS-DEV** only if all hold vs `dope-v3.0.0-auto-v8` on P-DEV:
ΔTRG ≥ +0.020; 95% CI lower bound ≥ +0.005; null flip-guard ≤ 0.05; realism_coverage_delta ≥ −0.03;
privacy_coverage_delta ≥ −0.03 (no exact-copy excess increase); no dope-kpi/v2 guard regression.
Otherwise **HOLD**. Secondary weighted arms are reported with the same statistics but are not promoted by this
look (v4b2/v4c remain HOLD unless separately decided). A PASS-DEV only earns a replication look on a fresh DEV
panel and Jepson's review — never an automatic merge or release.

---

## Amendment v1.2 — Neon Rank 3 target-family arms (frozen 2026-12-01 17:13 ET / 22:13Z, before any R3 emit)

- **Owner instruction:** Jepson t478u ("work on confirming this, and get us to a solid win for V4"): continue to
  Neon Rank 3, a mean-preserving target-family tag in DSE8, family chosen by inner CV on FIT with the signature
  as prior. Evidence: `xbabe2:~/actuarial-neon/SPECIALIST.md` (Tweedie/hurdle beat L2 on 23/25 regression views).
- **Change under test:** commit `83a13cfe` (branch `feat/auto-v8-target-family`, on top of `773dd294`)
  and its v4c cherry-pick `a439a9ba`. New optional DSE8 section `TAG_FAMILY = 0x0D` (7 B, regression only,
  absent = Gaussian; Gaussian packets byte-identical to v1.1). Families: NonNegAdd (`max(0, y)`),
  Count (NB, mean `c·mu(x)`, MoM dispersion), Hurdle (Bernoulli(p_pos) × mean-1 log-normal around
  `c·mu(x)/p_pos`). Chosen on FIT rows only: parameters on the inner train split, choice by 2-sample KS on the
  inner validation split, needing a 0.02 KS gain over Gaussian (0.01 when zero share ≥ 0.5 or skew > 5);
  Count only for non-negative integer targets ≤ 1000, Hurdle only when zero share ≥ 0.2 or skew > 2.
  Aggregate parameters only (≥ 40 rows each). **Log-exposure offset: not implemented in this wave** (no
  exposure column contract in DSE8 / the KPI arena); documented as a follow-up.
- **New arms** (arm file `runs/arms_r3.json`, binaries `dope-engine-r3-main-83a13cfe`,
  `dope-engine-r3-v4c-a439a9ba`): `afix3-v3-auto-v8` (**R3 primary candidate**, weight-free),
  `afix3-v3-v8-analytic` (diagnostic), `afix3-v4b2-s{0,1,2}-auto-v8`, `afix3-v4c-s{0,1,2}-auto-v8` (secondary,
  same weights as v1.1).
- **Panels and metrics:** unchanged (P-DEV `dev_s29_32` decides; P-DIAG `official_decision_v1_2` diagnostic only).
- **Decision rule:** the frozen PASS-DEV rule above applies to `afix3-v3-auto-v8` vs `dope-v3.0.0-auto-v8` on
  P-DEV. Because P-DEV now carries two primary candidates (`afix-v3-auto-v8`, `afix3-v3-auto-v8`), the two
  primary compares are Holm-adjusted together (family of 2) before the CI/p rules are read. The incremental
  R3 effect (`afix3-v3-auto-v8` vs `afix-v3-auto-v8`) and every weighted arm vs v3 and vs its v1.1 twin are
  reported, not promoted. "v4 win" language is only allowed for a weighted arm that itself meets the PASS-DEV rule
  on P-DEV; P-DIAG Transfer Scores are compared to the official v4c HOLD headline (TS 70.46) for context only.
- **Still out of scope:** merge, tag, lock or publish of v4; any headline methodology change (needs Jepson's OK).
