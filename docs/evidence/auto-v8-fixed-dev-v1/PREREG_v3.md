# PREREG: `auto-v8-fixed` DEV evaluation v3 (new, versioned, pre-registered)

- **Schema:** `dope.v4-prereg-auto-v8-fixed/v3`. Follows v2 (sha256 `645b3daa…`), whose result was HOLD on every
  arm (summaries in `runs/summary_w2_{act,rtr}.txt`).
- **Frozen:** 2026-12-01 20:17 ET (01:17Z), before any arm is emitted or scored on the two panels below.
- **Status:** a NEW DEV evaluation. It does not replace the official v4c HOLD (TS 70.46). No merge, tag, lock or
  publish. The shipped routing default is unchanged: `margin`. The change under test is to the R1 realism
  guard on the unmerged PR #433.
- **Scope:** DEV only. `ausprivauto` and `usprivauto` are excluded. `dev_s21_24` is not touched.

## Why (from v2's exploratory router study; those panels are now exposed)

- On both v250 DEV panels, the fix's binary loss comes from one table (`0a64bb31…`, 8 cells per panel).
  - Its Format 1 inner-fold fit or sample fails, so Format 1 has no fold rows (score −1, no C2ST).
  - The new FIT-only realism guard then fails closed and vetoes DSE8 analytic, even though analytic scores
    0.75–1.10. That forces Format 1.
  - v3 chose analytic on those cells. Mean loss gap (l_s − l_a): v3 −0.155 vs fixed −0.082 on dev_s45_48.
- Router `analytic-if-real` (always prefer analytic when realism passes) was refuted on dev_s45_48:
  TS 75.9 vs v3 84.0, with binary at −0.489. It is not carried forward.
- **R1b** (commit `964b577a`, v4c `01528b4c`): when Format 1 produced no inner-fold rows in either fold, the
  realism guard does not apply and the margin rule decides, as it did before R1. Otherwise the guard is
  unchanged: it still fails closed when Format 1 rows exist but a C2ST is missing.

## Panels (fresh data seeds, never planned before)

- **P-ACT3 `act_train_s53_56`.**
  - Arena: `arena_train_only` (official-TRAIN rows only); same 19-family manifest as v2.
  - Tier full, seeds 53–56, sample seed 0. 176 cells.
  - Panel sha `4035dd19…`, schedule sha `d15dbbb9…`.
- **P-DEV3 `dev_s49_52`.**
  - Arena: `s3-v250`, panel `dev-only-v250` (sha `12595920…`).
  - Tier full, seeds 49–52, sample seed 0. 108 cells. Schedule sha `408507ef…`.

## Arms (`runs/arms_w3.json`, margin router everywhere, budget 2048, threads 1)

| Arm | Code |
|---|---|
| `dope-v3.0.0-auto-v8` | signed v3.0.0 (**control**) |
| `afix3-v3-auto-v8` | R1+R2+R3 `93b8a7e9` (reported) |
| `fg-v3-auto-v8` | R1+R1b+R2+R3 `964b577a`, no weights |
| `fg-v4c-s{0,1,2}-auto-v8` | `01528b4c` + v4c-s{1,2,3}-k10000 |
| `fg-v4b2-s{0,1,2}-auto-v8` | `964b577a` + v4b2-s{1,2,3}-k10000 |

## Decision rule (frozen, same as v2)

- **Decision family per panel** (one `compare` call, Holm m = 3): `fg-v3-auto-v8`, seed group `fg-v4c`,
  seed group `fg-v4b2`. Each is compared with `dope-v3.0.0-auto-v8`.
- **PASS-DEV** requires all of the following:
  - ΔTRG ≥ +0.020 and CI lower bound ≥ +0.005;
  - Holm p < 0.05;
  - null false-promote rate ≤ 0.05;
  - realism and privacy coverage deltas ≥ −0.03, with no exact-copy excess;
  - all dope-kpi/v2 guards pass, including mlp_delta ≥ 0 and task_ci_low;
  - seed signs agree for seed groups.
- A **pre-registered v4 DEV win** requires a weighted seed group (fg-v4c or fg-v4b2) to PASS-DEV on P-ACT3 or
  P-DEV3. A weight-free PASS counts as an engine win, not a v4 win.
- Reported, not decided: `fg-v3` vs `afix3-v3` (the R1b increment), per-task TRG, and route counts.
