# PREREG: `auto-v8-fixed` DEV evaluation v2 (new, versioned, pre-registered)

- **Schema:** `dope.v4-prereg-auto-v8-fixed/v2`. Follows v1.2 (sha256 `9fac0273…`, result HOLD on every arm).
- **Frozen:** 2026-12-01 18:59 ET (23:59Z), before any arm is emitted or scored on either panel below.
- **Owner instruction:** Jepson t478u ("get us to a solid win for V4"). The parent's brief asked for three things:
  an actuarial DEV panel built only from official-TRAIN rows, a binary router study on a fresh panel, and the
  exposure offset if it is cheap.
- **Status:** a NEW DEV evaluation. It does not replace the official v4c result
  (official_decision_v1_2: v3.0.0 auto-v8 TS 70.46, v4c = HOLD). No merge, tag, lock or publish of v4.
  No headline or routing-default change: every router variant is opt-in (`--v8-router`), and the default
  stays `margin`.
- **Scope:** DEV only. No CONFIRM / HOLDOUT / SEALED / FMGAP B/C. `ausprivauto` and `usprivauto` are excluded:
  they are not in the panel manifest or the arena. `dev_s21_24` is not touched.

## Panels (both fresh: these data seeds were never planned on any arena; seeds 1–36 are used elsewhere)

- **P-ACT `act_train_s41_44`** decides R3 and the v4 weights on actuarial data.
  - Arena: `~/dope_v4/v4c_official_kpi/arena_train_only` (official-TRAIN rows only, 45 tables; the official
    test rows never enter it).
  - Panel manifest: a copy of official_decision_v1_2's family set (19 families, 42 tables), re-labelled
    `act_train_s41_44`. Panel sha256 `6824a569…`.
  - Plan: tier full, data seeds 41–44, sample seed 0. 176 cells. Schedule sha256 `0167dfb6…`.
- **P-RTR `dev_s45_48`** decides the router rule.
  - Arena: `~/dope-data/flat/s3-v250`, panel `dev-only-v250` (sha `12595920…`, 22 families).
  - Plan: tier full, data seeds 45–48, sample seed 0. 108 cells. Schedule sha256 `649e2adf…`.

## Arms (`runs/arms_w2.json`; `--budget 2048 --threads 1`; v4b2/v4c weights as in v1.1)

| Arm | Code | Router | Weights |
|---|---|---|---|
| `dope-v3.0.0-auto-v8` | signed v3.0.0 | (v3) | none (**control**) |
| `dope-v3.0.0-v8-analytic` | signed v3.0.0 | forced analytic | none (diagnostic) |
| `afix-v3-auto-v8` | R1+R2 `773dd294` | margin | none |
| `afix3-v3-auto-v8` | R1+R2+R3 `93b8a7e9` | margin | none |
| `rtr-v3-auto-v8` | `93b8a7e9` | analytic-if-real | none |
| `rtrb-v3-auto-v8` | `93b8a7e9` | analytic-if-real-binary | none |
| `afix3-{v4b2,v4c}-s{0,1,2}-auto-v8` | `93b8a7e9` / v4c `adabc073` | margin | v4b2 / v4c |
| `rtr-{v4b2,v4c}-s{0,1,2}-auto-v8` | `93b8a7e9` / v4c `adabc073` | analytic-if-real | v4b2 / v4c |

- `93b8a7e9` with `margin` behaves exactly like `83a13cfe`; it only adds fold diagnostics to the router note.
- `analytic-if-real`: when the margin rule keeps Format 1, choose DSE8 analytic instead, provided it fit, was
  scored in inner CV, and passes the FIT-only realism guard (C2ST ≤ Format 1's + 0.08). Neural picks never change.

## Hypotheses and decision rule (frozen)

The control in every comparison is `dope-v3.0.0-auto-v8` on the same panel. Statistics come from dope_kpi
(contract dope-kpi/v2): TRG@4x, TS = 100·(1+TRG), paired bootstrap 95% CI, Holm p, realism / privacy /
exact-copy / mlp guards, and a sign-flip null (2,000 replicates, seed 20261124) for every candidate that passes.

- **P-ACT decision family** (one `compare` call, so Holm runs over all of it):
  `afix3-v3-auto-v8`, `rtr-v3-auto-v8`, seed groups `afix3-v4c`, `afix3-v4b2`, `rtr-v4c`, `rtr-v4b2`.
- **P-RTR decision family:** `rtr-v3-auto-v8`, `rtrb-v3-auto-v8`, `afix3-v3-auto-v8`, seed groups `rtr-v4c`,
  `afix3-v4c`.
- **PASS-DEV** for a candidate on its panel requires all of the following:
  - ΔTRG ≥ +0.020 and 95% CI lower bound ≥ +0.005;
  - Holm p < 0.05;
  - null false-promote rate ≤ 0.05;
  - realism_coverage_delta ≥ −0.03 and privacy_coverage_delta ≥ −0.03, with no exact-copy excess;
  - every other dope-kpi/v2 guard passes, **including mlp_delta ≥ 0** and the task CI guard;
  - for seed groups, seed signs agree.
  Otherwise the candidate is HOLD.
- **"Pre-registered v4 DEV win"** may be claimed only if a **weighted** seed group (v4c or v4b2) is PASS-DEV on
  P-ACT or P-RTR. A weight-free PASS is reported as a DOPE engine win, not a v4 win. Either one only earns a
  replication look and Jepson's review, never an automatic merge, release or default change.
- Reported but not decided: R3 increment (`afix3` vs `afix`), router increment (`rtr` vs `afix3`), per-task TRG,
  and the per-cell router choices (from the auto-v8 reports).

## Router diagnosis (exploratory, not decision-making)

`afix3-v3-auto-v8` (margin, with reports) is re-emitted on the already exposed `dev_s29_32`. The goal is to
read each binary cell's fold scores, C2ST values and no-drop flags, and explain the 8 cells that moved from
analytic to Format 1. That panel stays exposed and cannot decide anything.

## Exposure offset (R3 NegBin / Hurdle)

Not implemented in this wave. The flat KPI arena stores anonymised f32 features with no column names or
exposure role, so no contract could be exercised or scored on DEV. A real contract needs a schema-level
`exposure` role, either in the arena encoder or as a `--exposure-col` fit option. That is deferred.
