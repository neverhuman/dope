# Pre-registration: DOPE v4c actuarial KPI on official-test splits

**Schema:** `dope.v4-prereg-actuarial-official-kpi/v1`  
**Frozen:** 2026-11-30, 11:00 AM MST, before any v4c score is looked at.  
**Owner decision:** Jepson t460u — train on the insurance sets using a fresh random train/test split of each set's official-train rows, and test them on their official test split.  
**Branch:** `grok/v4c-targetdist` (no PR).  
**First use:** the v4c 3-seed 10k run on `arena-v4c-r32k`, scored after training ends. One confirmatory look.  
**Companion registry:** `prereg/v4c_official_split_sources.json` (sha `5a4a6e2de8d2dac165957d7eb89c68c1af385d1a82296af6d92116dea9c38b3e`).

## 1. What changed

Until t460u, the v1.1 / v1.2 actuarial families were held out of the training store and scored with four random data seeds (v1.2: seeds 33–36) drawn from the packed view. v4c trains on official-train rows of those families and scores only on official-test rows.

Official-test rows never enter the training store. Two receipts gate the store:

- **DEV/CONFIRM** (s3-v250 `:nontrain`, 453 tables, index `eb066d8817b02804980605dd0fe6dc49e0daf44b3161a928143c314371760b33`) via the standard near-copy gate (`dope.nearcopy-gate/v1`, rules unchanged so `require()` accepts the receipt). Status: **PASS**. Receipt sha `8422bab97b7fabd306248022ed8aa39fbc507f49321522ddb062afd7135c2df0`.
- **Official-test row near-copy** (sidecar `OFFICIAL_TEST_ROWGATE.json`, schema `dope.official-test-rowgate/v1`): a training table fails when it contains ≥20% and ≥10 official-test (X, y) rows (values rounded to 5 decimals, blake2b-12, same column count — the same row thresholds as `s3_nearcopy_gate` at 11a177b5). Column-signature matching is *not* used, because official-train and official-test of the same view share a schema. Status: **PASS**, leaked_rows 0. Residual below-threshold collisions: 664 (X, y) hashes across 154 table-pairs, recorded, not flagged. Receipt sha `65d76d62c5dffffc55a3534b6a3b0d9c460b5bc6a6bbbfa3e62468d8d03662cb`. Forbidden arena: `arena-official-test-full`, 45 tables, 947,598 rows, index `33c43e7bc2f347bb977c6c99d2a59ff39f39df700c6ce5a30b6cf84e3e14e8a1`.

Official-train CSVs are additionally raw-disjointed (same-view) and family-disjointed (same-schema feature tuples) from official-test *before* packing. Official-test CSVs are never modified. Same-view disjoint dropped 267,582 raw + 52,987 encoded rows from 12 views (`disjoint_receipt.json` sha `2dc373fa5052556f11cd3090928b7834d7dc026d409db9609327ab65457e0b25`). Family disjoint dropped 222,640 raw rows from 33 views (`family_disjoint_receipt.json` sha `da98205effe521eac4b29fa080a222659bb44f84346f11b59a2d3be8ca576dc9`).

## 2. Official splits (per family)

See the frozen registries (also under `xbabe1:/mnt/jope-build-native/dope_v4/v4c/` and `/mnt/jope-archive/dope_v4/v4c_official/`):

- `cas_official_splits.json` (28 v1.2-new views), sha `b4e586574eea9c6a9705e579320a0b9e11d3e46dc7d087f94a7b63cc39dea12f`
- `v11_official_splits.json` (14 v1.1 decision views + 3 descriptive views), sha `0e54a73edb2c4ac38625cf8495d4d37991b66452bfd637823574e6cb95c51760`

| Source of the official split | Families (views) |
|---|---|
| CASdatasets official `group` column (train/valid/test at 70/10/20). Valid is unused. For euhealth, `group` is the split label and is **not** a feature (v1.2 had included it; that is corrected here). | `fam_eumtpl` (2), `fam_euhealth` (2) |
| Existing panel held-out split: `actuarial_dedup_v2` train/test CSVs, `split_seed` 20261129, upstream sha `e463a68b12c9bb3cf181ab6e1a24ce4f30f83e7f` | v1.1 decision: `fam_bemtpl16` (2), `fam_bemtpl97` (4), `fam_danish_fire` (1), `fam_fr_claimdev9207` (3), `fam_norauto` (4). Descriptive (trained, not gated): `fam_aus_nsw_injury` (1), `fam_ctp` (1), `fam_fremotor2sev` (1) |
| Frozen seeded split `dope-v4c-official-split-v1`, seed 20261130, 80/20, duplicate-group aware, stratified (binary/multiclass by label; regression by a zero bin plus quantile bins of group-mean y) | `fam_brvehins` (2), `fam_catelematic` (2), `fam_eudirectlapse` (1), `fam_fremotor1` (3), `fam_frempl` (2), `fam_fretelematic` (1), `fam_pg15` (3), `fam_pg16` (3), `fam_pg17` (3), `fam_swautoins` (1), `fam_usautobi` (1), `fam_uslapse` (2) |

The frozen seeded protocol is used because the CASdatasets "official test" files have **no claim outcomes**: `pg15pricing` (36,311 rows, 15 feature-only columns), `pg16test` (32,772 rows, no ClaimNb/ClaimCharge), `pg17testyear1–4` (100,000 unlabeled policies each). Those files cannot be a supervised official test.

CONFIRM-protected families (`fam_ausprivauto`, `fam_usprivauto`) are never trained on and never scored.

Per-view official-train counts before vs after the two disjoints, and official-test counts (unchanged), are in `prereg/v4c_official_split_sources.json`. After disjoint: 2,963,259 official-train CSV rows and 947,598 official-test CSV rows across 45 views.

## 3. Training store

- Path: `xbabe1:/mnt/jope-build-native/dope_v4/arena-v4c-r32k`
- **22,137 tables, 65,284,844 rows**, index sha `0dc34714722ab61aca25905fd7a0859f796dda5c17049755d7b375af93a2ca38`. `STORE_RECEIPT.json` sha `971b96d98c2b76ab66ea501a9ab09800652ce3db968ca6436e4be169b9702250`, created 2026-11-30T18:00:13Z (11:00:13 AM MST). Marker: `v4c/READY`.
- Base: `arena-v4b2g-r32k` (index sha `1855faf0c595…`, 22,092 tables), left untouched as a snapshot.
- Additions: official-train rows only of the 19 v1.2 decision families plus the 3 v1.1 descriptive families (45 tables), encoded with `MAX_STORE_ROWS=32768` (967,565 encoded rows after the cap), `family_stem=actuarial:fam_*` so the existing `--family-upweight actuarial:=6` applies.
- During training, those tables use the same sampler as every other table: a fresh random train/test (FIT/query) split every episode, drawn only from official-train rows.
- v4c recipe is otherwise unchanged: evidence layout v2, lr 3e-4, clip 1.0, 3 seeds × 10k steps, runtime `417b23ef`.

## 4. Scoring rule (the v4c actuarial KPI)

**Panel:** the v1.2 decision panel, 19 families / 42 views. (v1.1's 5 decision families are included; the 3 descriptive views are reported, not gated.)

**Split:** official-test as defined above. FIT/context rows are drawn only from official-train of the same view. Official-test rows are the query/score set and are never used as FIT. This replaces data seeds 33–36 for the v4c look.

**Comparators (same 42 official-test views, same FIT pool):**

1. signed v3.0.0 auto-v8 (control)
2. v4b2 (the 3-seed 10k run on `arena-v4b2g-r32k`, which did not train on these official-train rows)

**Statistics (same as decision_rule_v1.2 / previous actuarial looks):**

- Primary: robust mean ΔTRG (TRG at the fixed 2,048-byte budget) of v4c vs v3, and of v4c vs v4b2, with a 95% CI and a p-value (Holm-adjusted, sign-flip null), 3 model seeds.
- Report per-family contribution, fraction of families positive, LOFO, and the dope-kpi/v2 guard regressions.
- Descriptive retention on the 3 v1.1 descriptive families is reported, not gated.

**Decision (v4c actuarial clause, one look):** a clear actuarial lift requires ΔTRG vs v3 with 95% CI lower bound > 0 and Holm p < 0.05 on the 19-family official-test panel, no family with a material loss vs v3 on the primary TRG, and no dope-kpi/v2 guard regression. The comparison vs v4b2 is the lift-from-training-on-official-train diagnostic and is reported with the same stats. Promotion of v4 still also requires the 22-family DEV clause in decision_rule_v1.2. No tagging, release, or lock without Jepson's OK.

**Seeds:** v4c model seeds 1–3 (already reserved for the GPU chain). Official-test assignment seeds are frozen (20261129 for dedup_v2; 20261130 for `dope-v4c-official-split-v1`; CASdatasets `group` otherwise). No further peek at official-test labels for training or variant selection.

## 5. What this pre-registration does not do

- It does not un-freeze v1.1 or v1.2. Those looks stay as reported (random-split, training store untouched).
- It does not score CONFIRM-protected families.
- It does not start, lock, tag, or merge v4c.
