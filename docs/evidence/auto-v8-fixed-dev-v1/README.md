# auto-v8-fixed: DEV evaluation wave v1 (Neon Ranks 1-3)

**Status: research waves, DEV only. HOLD: no arm met the pre-registered DEV bar (see Waves 2 and 3 for the one dope_kpi PROMOTE that missed it).** This is a new,
versioned, pre-registered DEV evaluation (`PREREG.md` here; frozen copies at
`xbabe2:~/dope_v4/prereg/PREREG_auto_v8_fixed_dev_v1{,.1,.2}.md`). It does **not** replace the official v4c
result (official_decision_v1_2: v3.0.0 auto-v8 TRG@4x -0.2954, Transfer Score 70.46, v4c = HOLD). Nothing
here merges, tags, locks or publishes DOPE v4.

## What changed

| Rank | Problem (Neon actuarial investigation) | Fix | Commit |
|---|---|---|---|
| R1 | `auto-v8` scored DSE8 analytic/neural inner-CV rows through `decoded_v8_to_raw`, a Format1 model-space inverse, although `decode_dse8_rows` already returns raw units. Confirmed with a repro: x0 100-9995 became 2.2M-96M, y 1300-32485 became 77M-990M, and a 4-level categorical collapsed to 2 levels. DSE8 therefore almost never won the router. | DSE8 fold rows go through `dse8_rows_to_raw` (the served decoder's `format_cell`), and Format1 keeps `decoded_v8_to_raw`. A FIT-only realism guard (`REALISM_C2ST_MARGIN = 0.08`, fold C2ST with the target column) fails closed. | `cd7099d6` |
| R2 | The `SUPPORT_FLOOR_K = 10` class floor drops rare multiclass levels from the packet, so they can never be emitted. | The packet floor is unchanged (`zero_illegal_nominal_rows_and_k10_privacy_floor` passes and was not weakened). At decode, omitted schema levels get a data-free prior: share `5R/(n_fit+5R)`, uniform over the missing levels, on its own counter stream. No counts from the data reach the artifact or the rows. | `773dd294` |
| R3 | DSE8 regression uses Gaussian noise, which emits negative claims, smears zero spikes, and cannot represent counts. | Optional `TAG_FAMILY = 0x0D` (7 B, regression only). NonNegAdd, NegBin count, or Hurdle (Bernoulli x mean-1 log-normal), all around the fitted raw-scale mean `c*mu(x)`. Chosen on FIT rows only: parameters on the inner train split, choice by KS on the inner validation split with a 0.02 gain needed over Gaussian (0.01 when the signature is strongly zero-inflated or skewed). Gaussian packets are byte-identical to before. **The log-exposure offset is not implemented**: DSE8 and the KPI arena have no exposure-column contract. | `83a13cfe` (v4c cherry-pick `a439a9ba`) |

Tests: full `dope-core` + `dope-ffi` suite green, `clippy -D warnings` clean, `cargo fmt --check` clean on
`773dd294`, and the v4c branch tests are green. New tests:
- `dse8_fold_rows_keep_raw_units_and_match_served_csv`
- `score_three_way_scores_dse8_above_the_floor_on_raw_scale_tables`
- `realism_guard_fails_closed_and_respects_the_margin`
- `rare_multiclass_levels_get_data_free_support_and_the_packet_floor_holds`
- `tail_level_counts_never_reach_the_artifact_or_the_rows`
- `tail_levels_are_off_for_regression_binary_and_complete_class_tables`
- `family_v8::{wire_round_trip_and_gaussian_is_never_written, hurdle_and_count_draws_preserve_the_conditional_mean, zero_inflated_counts_pick_a_non_gaussian_family_and_symmetric_targets_stay_gaussian}`

## Results (dope_kpi dope-kpi/v2, TS = 100 x (1 + TRG@4x), 95% bootstrap CIs)

Control is `dope-v3.0.0-auto-v8` in every row. The "vs v4c HOLD" column is TS minus 70.46, the official
v4c HOLD headline. That headline is the P-DIAG control itself, so on P-DIAG this column equals the TS gain
over v3. Weighted arms are pooled over seeds s0-s2 (`--seed-group`).

### P-DEV `dev_s29_32` (decision panel, 43 informative cells, 10 families; control TS 70.40)

| Arm | TS | ΔTRG vs v3 [95% CI] | Holm p | realism (Δ) | privacy | Outcome |
|---|---|---|---|---|---|---|
| afix-v3-auto-v8 (R1+R2, primary) | 68.45 | -0.0195 [-0.0968, +0.0384] | 0.72 | 0.222 (0.000) | 0.532 | HOLD |
| afix3-v3-auto-v8 (R1+R2+R3, primary) | 68.45 | -0.0195 [-0.0968, +0.0384] | 0.72 | 0.222 (0.000) | 0.532 | HOLD |
| afix-v4b2 (3 seeds) | 69.39 | -0.0101 [-0.0976, +0.0571] | 0.61 | Δ -0.012 | | HOLD (seed signs disagree) |
| afix-v4c (3 seeds) | 68.39 | -0.0201 [-0.0974, +0.0372] | 0.69 | Δ 0.000 | | HOLD |
| afix3-v4b2 / afix3-v4c | 69.39 / 68.39 | same as afix (R3 never activated) | | | | HOLD |
| afix-v3-v8-analytic (diag) | 75.74 | +0.0533 [-0.1694, +0.3113] | 0.35 | 0.185 (-0.037) | 0.618 | HOLD (realism guard fails) |
| dope-v3.0.0-v8-analytic (diag) | 75.54 | n/a | | 0.185 | 0.590 | n/a |

Sign-flip null (2,000 replicates, seed 20261124): the false-promote rate is 0.000 for both primaries.

### P-DIAG `official_decision_v1_2` (diagnostic only, already exposed; 62 cells, 16 families; control TS 70.46)

| Arm | TS | vs v4c HOLD | ΔTRG vs v3 [95% CI] | Holm p | realism (Δ) | privacy | Outcome |
|---|---|---|---|---|---|---|---|
| afix-v3-auto-v8 | 72.76 | +2.30 | +0.0230 [-0.0014, +0.0471] | 0.035 | 0.438 (-0.005) | 0.793 | HOLD (ci_low, mlp_delta) |
| **afix3-v3-auto-v8** | **73.38** | **+2.92** | **+0.0292 [+0.0037, +0.0582]** | 0.021 | 0.444 (0.000) | 0.797 | HOLD (mlp_delta -0.031) |
| afix-v4b2 (3 seeds) | 73.14 | +2.68 | +0.0268 [+0.0038, +0.0497] | 0.007 | Δ +0.003 | | HOLD (mlp_delta -0.045) |
| afix-v4c (3 seeds) | 72.87 | +2.41 | +0.0240 [+0.0013, +0.0466] | 0.018 | Δ +0.012 | | HOLD (mlp_delta -0.046) |
| afix3-v4b2 (3 seeds) | 73.35 | +2.89 | +0.0289 [+0.0064, +0.0555] | 0.021 | Δ +0.010 | | HOLD (mlp_delta -0.054) |
| afix3-v4c (3 seeds) | 73.25 | +2.79 | +0.0278 [+0.0036, +0.0552] | 0.021 | Δ +0.021 | | HOLD (mlp_delta -0.055) |
| afix3-v3-v8-analytic (diag) | 74.24 | +3.78 | +0.0378 [-0.1462, +0.2515] | 0.37 | 0.127 (-0.317) | 0.930 | HOLD (realism) |
| pre-fix v4b2 / v4c auto-v8 (official) | 71.6-72.0 / 70.46 | | | | | | HOLD (official) |

The R3 increment over R1+R2 on P-DIAG is +0.0063 [+0.0000, +0.0172] (Holm p 0.10). R3 is regression-only. With
R3 on, forced-analytic regression TRG improves from -0.313 to -0.173, and auto-v8 regression TRG from -0.225 to -0.207.

## Reading

- **R1 is real and fixed**, but on its own it does not replicate. The DIAG gain (+0.023) turns into -0.0195 on the fresh DEV panel.
  On DEV the damage is in binary (-0.699 vs -0.583). With raw-scale scoring and the realism guard, the router moves 8 cells from
  DSE8-analytic back to Format1 and only 4 the other way. Yet forced analytic beats Format1 on DEV (75.5 vs 70.4) and on DIAG
  binary (-0.16 vs -0.41).
- **R3 helps exactly where it applies.** That is non-negative, zero-inflated, skewed actuarial targets: DIAG regression and the best DIAG
  arm. On the DEV panel it never activated. Every afix3 arm is byte-identical to its afix twin, because those targets look Gaussian.
  So DEV cannot confirm or refute R3.
- **No solid v4 win.** v4b2/v4c weights add nothing distinguishable over the weight-free fix on either panel. Every
  DIAG arm that clears ci_low still fails the frozen `mlp_delta >= 0` guard: the MLP auditor gets about 0.03-0.05 worse.
- Next steps (each needs a new prereg and a fresh panel; `dev_s21_24` is reserved and was not used):
  (a) an actuarial DEV panel that is not the exposed official panel, so R3 can be tested where it applies;
  (b) a router study for binary cells, where DSE8-analytic consistently beats Format1 on TRG but loses realism coverage;
  (c) the log-exposure offset, which needs an exposure-column contract.

## Needs Jepson's OK before anything else

- Any change of the headline method, or of the auto-v8 routing defaults, based on these numbers.
- Wire and semantics: `TAG_FAMILY` packets cannot be read by older decoders, because an unknown tag is an error.
  The R2 decode-side tail prior also changes decode output for existing V8 multiclass artifacts whose schema
  has levels omitted from the packet.
- Merge of the PR. Nothing here is a v4 release.

## Waves 2 and 3 (prereg v2 and v3): fresh DEV panels, router study, R1b

All numbers are from dope_kpi (dope-kpi/v2). Control is `dope-v3.0.0-auto-v8` on the same panel. Weighted arms are
pooled over seeds s0–s2. Prereg copies: `PREREG_v2.md`, `PREREG_v3.md`. Summaries: `summary_w{2,3}_*.txt`.

### Wave 2 (prereg v2, sha `645b3daa…`)

- **P-ACT `act_train_s41_44`:** official-TRAIN rows only (`arena_train_only`), 19 actuarial families, 176 cells, seeds 41–44.
- **P-RTR `dev_s45_48`:** v250 DEV arena, 108 cells, seeds 45–48.

| Panel | Arm | TS (v3 control) | ΔTRG vs v3 [95% CI] | Outcome |
|---|---|---|---|---|
| P-ACT | R1+R2+R3 (margin) | 67.94 (64.59) | +0.0334 [+0.000, +0.082] | HOLD |
| P-ACT | router analytic-if-real | 68.51 | +0.0392 [−0.014, +0.096] | HOLD (mlp_delta −0.080) |
| P-ACT | R3+v4c weights | 67.98 | +0.0339 [−0.009, +0.085] | HOLD |
| P-ACT | R3+v4b2 weights | 67.33 | +0.0274 [−0.010, +0.075] | HOLD |
| P-ACT | router + v4c | 69.47 | +0.0488 [−0.003, +0.104] | HOLD |
| P-RTR | R1+R2+R3 (margin) | 82.38 (84.04) | −0.0166 [−0.054, +0.004] | HOLD |
| P-RTR | router analytic-if-real | 75.90 | −0.0814 [−0.205, +0.009] | HOLD |
| P-RTR | router, binary only | 75.06 | −0.0898 [−0.218, +0.002] | HOLD |

R3 helps on P-ACT as expected (regression TRG −0.434 for R1+R2 → −0.378 with R3; v3 −0.434). Nothing passed.

### Router study: why the fix loses binary TRG

- The loss is concentrated in **one table** (`0a64bb31…`, 8 cells on each v250 panel). On those cells Format 1's
  inner-fold fit or sample fails: Format 1 has no fold rows, so its fold score is −1 and it has no C2ST.
- The new R1 realism guard failed closed, so it vetoed DSE8 analytic although analytic scored 0.75–1.10 in inner CV.
  That forced Format 1 where v3 had chosen analytic.
  - Mean loss gap on dev_s45_48: v3 −0.155 vs fixed −0.082.
- Always preferring analytic when it passes realism ("analytic-if-real") is **refuted**. On P-RTR the TS falls to 75.9
  and binary TRG to −0.489, because analytic is much worse on the cells where Format 1 genuinely wins.
- The guard is only unsound when there is no comparator. **R1b** (commit `964b577a`) makes the guard not apply
  when Format 1 produced no inner-fold rows in either fold. If Format 1 rows exist but a C2ST is missing, it still
  fails closed. `--v8-router` stays opt-in and the default is `margin`.

### Wave 3 (prereg v3, sha `50a517e3…`): R1b on two fresh panels, Holm over 3 candidates

| Panel | Arm | TS (v3 control) | ΔTRG vs v3 [95% CI] | Holm p | dope_kpi | Frozen prereg bar |
|---|---|---|---|---|---|---|
| P-ACT3 `act_train_s53_56` (176 cells) | R1b weight-free | 64.66 (61.22) | +0.0343 [−0.004, +0.108] | 0.64 | HOLD (mlp −0.007) | HOLD |
| P-ACT3 | R1b + v4c | 64.33 | +0.0311 [−0.012, +0.108] | 0.64 | HOLD | HOLD |
| P-ACT3 | R1b + v4b2 | 64.78 | +0.0355 [−0.004, +0.110] | 0.64 | HOLD | HOLD |
| P-DEV3 `dev_s49_52` (108 cells) | R1b weight-free | 81.12 (80.56) | +0.0056 [0.000, +0.012] | 0.057 | HOLD | HOLD |
| P-DEV3 | **R1b + v4c** | **81.66** | **+0.0110 [+0.002, +0.021]** | **0.011** | **PROMOTE** | **HOLD** |
| P-DEV3 | R1b + v4b2 | 81.59 | +0.0103 [0.000, +0.022] | 0.057 | HOLD | HOLD |

- R1b restores binary on P-DEV3: R1 without R1b gave binary −0.251, R1b gives −0.194 (v3 −0.200).
- R1b is neutral on P-ACT3 (identical outputs), where the one-table failure does not occur.
- **The one dope_kpi PROMOTE is not a pre-registered win.** Seed-pooled v4c on P-DEV3 clears the contract's own
  rule (min_delta 0.01, all guards, 3/3 seed signs, mlp_delta +0.001). It misses the frozen bar of ΔTRG ≥ +0.020, and the sign-flip null is
  not acceptable (false-promote rate 0.0655 > 0.05). The effect is also small: v4c adds only about +0.005 over the weight-free arm.
- P-ACT3 had the largest point gains, but the CIs include zero and the mlp guard fails for v4c.

Exposure offset (item 3): not done. The flat arena has no column names or exposure role, so a contract could not be
exercised on DEV. It needs a schema-level `exposure` role or a `--exposure-col` fit option.
