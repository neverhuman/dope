# Changelog

## [Unreleased] / 4.0.2 Enterprise Supply-Chain Hygiene

- **Dependency advisory remediation (`serde_json` 1.0.157, `rustix` 1.1.6):** refresh `serde_json` to `1.0.157` (`RUSTSEC-2026-0649`, `RUSTSEC-2026-0650`, `RUSTSEC-2026-0659`) and `rustix` to `1.1.6` (`RUSTSEC-2026-0486`) across `Cargo.lock`, `ops/merge_guard/Cargo.lock`, `engine/Cargo.lock`, and `deploy/Cargo.lock` (updating exact pins in `Cargo.toml` and `ops/merge_guard/Cargo.toml` and refreshing frozen `scripts/native-third-party.NOTICE` + `scripts/native-legal.sha256` under pinned Rust `1.88.0`). All four lockfiles pass `cargo audit --no-fetch`.
- **Supply-chain policy (`deny.toml`):** add root `deny.toml` aligned with VEOX / `JopeDime` license, source, ban, and advisory policy (`cargo deny --locked check advisories bans licenses sources` passes with zero unexplained ignores; documents only the existing `.cargo/audit.toml` MSRV-1.88 mitigation hold for `RUSTSEC-2026-0459` and the informational unmaintained notice `RUSTSEC-2024-0436` on transitive `paste 1.0.15`).
- **CI runner migration:** move `ci.yml`, `jankurai.yml`, `deployment.yml`, `landmarks.yml`, `shared-levels.yml`, and `engine-release.yml` off `neverhuman-lan` self-hosted runners onto GitHub-hosted `ubuntu-24.04` / `ubuntu-24.04-arm` runners (guarding `apt-get install rustup` when `rustup` is already present; `gpu.yml` remains unchanged for GPU hardware).
- **Coordinated disclosure alignment (`SECURITY.md`):** add VEOX security contact (`security@veox.ai`) alongside GitHub private vulnerability reporting while preserving all existing non-certification, no-SLA/no-bounty, empirical-privacy, and fork-PR boundary caveats.
- **Downstream pin & signed-release boundary:** `engine/Cargo.toml` (`4.0.1`) is intentionally unchanged in this hygiene PR so signed-release invariants (`docs/release.md`, `docs/signed-engine-release.md`) remain intact until a signed `dope-engine-v4.0.2` tag is explicitly cut. `neverhuman/JopeDime` remains pinned at `dope-engine-v3.0.0`.

## Engine 4.0.1 - 2026-12-02

- **Supersedes the unreleased 4.0.0 tag.** `dope-engine-v4.0.0` was pushed but never published: its signed-release job failed on `dope-cli` `release_policy::engine_release_preflight_refuses_bad_v8_weights_overrides_before_cargo`, which inherited the job's `ENGINE_RELEASE_TAG` and so saw `override_forbidden_on_tag` instead of `override_missing`.
- **Fix:** the test now removes `ENGINE_RELEASE_TAG` before each preflight run (#432). No engine behavior change.
- **Same model, same weights, same results as 4.0.0:** `models/single-enc-v8/` is unchanged (sha256 `d28ee2361f2ce3d07800ee5cac38d540aeec2c2a804693cb64871b190058b79e`), and the v4.0.0 scoreboard and white-paper sections describe this release. Scientific status stays HOLD under the frozen v4 pre-registration bar.
- Version bump only: `engine/Cargo.toml` and `engine/Cargo.lock`.

## Engine 4.0.0 - 2026-12-02

- **Learned `SingleEncV8` weights ship for the first time.**
  - Package: `models/single-enc-v8/{manifest.json,model.safetensors}`, v4c seed 1, 10,000 updates, evidence layout v2.
  - Digest: sha256 `d28ee2361f2ce3d07800ee5cac38d540aeec2c2a804693cb64871b190058b79e`, 5,709,562 bytes.
  - The signed release packages them as `dope-v8-weights.safetensors`.
  - Use: `dope fit --format auto-v8 --v8-weights …`.
- **auto-v8 fixes.**
  - **R1:** `DSE8` fold rows are scored in raw units. A FIT-only realism guard applies: C2ST margin 0.08, failing closed.
  - **R1b:** the guard does not veto cells where Format 1 has no inner-fold rows.
  - **R2:** a data-free decode prior for omitted multiclass levels.
  - **R3:** optional `TAG_FAMILY` (0x0D, 7 B, regression). It picks a mean-preserving non-negative, negative-binomial or hurdle log-normal family by inner KS on FIT rows. Gaussian packets are byte-identical.
  - Opt-in `--v8-router margin|analytic-if-real|analytic-if-real-binary` for DEV studies. The margin rule stays the default.
- **Evidence layout v2** (`contracts/evidence-layout-v2-targetdist.json`): target-distribution and landmark glob slots.
  - v1 checkpoints keep these slots zeroed.
  - Unknown layouts fail closed.
- **v4.0.0 scoreboard** ([`bench/real-world/results/scoreboard/v4.0.0/`](bench/real-world/results/scoreboard/v4.0.0/README.md)): DEV only, six panels including three actuarial.
  - v4 is at or above v3.0.0 on all six panels, by +0.5 to +3.4 TS.
  - Best pre-registered look `dev_s49_52`: ΔTRG +0.0110 [+0.0020, +0.0212], Holm 0.011, `dope_kpi` PROMOTE.
  - The frozen v4 bar (ΔTRG ≥ 0.020, null ≤ 0.05) is not met, so the scientific outcome is **HOLD**.
  - Losses: multiclass on the actuarial panels, and the MLP guard on two actuarial panels.
- **White paper:** `docs/whitepaper-v3/dope-v3.pdf` gains "Release 4.0.0: results against v3.0.0" and "Actuarial tables".
- Source files kept under the 500-line cap: auto-v8 router and tests, `DSE8` fit options, resid decode.

## Engine 3.0.0 - 2026-11-23

- **Release encoder `dope fit --format auto-v8`**: Format 1 or the calibrated analytic `DSE8` packet
  (or a neural `DSE8` packet with `--v8-weights`), chosen by a stratified two-fold grouped check on
  FIT rows, within `--budget` (default 2048 bytes). `--format 1` stays the CLI default.
- **v3.0.0 scoreboard** ([`bench/real-world/results/scoreboard/v3.0.0/`](bench/real-world/results/scoreboard/v3.0.0/README.md)): one pre-registered DEV look at fresh row splits,
  after DEV-only selection. TRG improves over v2.0.0 `--format auto` with a 95 % interval above zero;
  the `dope-kpi/v2` outcome is HOLD because the regression bound, held-out MLP, realism-coverage and
  privacy-coverage guards fail. The frozen report used fresh DEV row splits. A local static-pie
  build of `3fb802fd` reproduced all 108 scheduled packets byte for byte. Verify the same packet
  hashes with the signed draft binary before publication.
- **Signed asset:** `dope-linux-x86_64` is a dynamic GNU build for Linux x86_64 and needs
  GLIBC 2.39 or newer (Ubuntu 24.04 or later). This release has no macOS, Windows or arm64 asset.
- This is an uncertified engine release (`dope-engine-v3.0.0`). See the
  [release procedure](docs/release.md) for scientific certification.
- **Stable FIT row identity** (`evidence::extract_with_rows`, `RowIdentity`): with distinct physical row ids
  the evidence bank is the same for any row order and cross-fits on duplicate-group folds;
  `extract` keeps the previous bytes. `dope-ffi` ABI 4 passes the ids (`dope_ffi_v8_episode`).
- **Episode factory and V8 training**: every episode is a fresh grouped random split whose DSE8 packet,
  decoder inputs and evidence come from its FIT rows in parallel producers (`s3_v8_feed.py`), with
  gradient accumulation, a width curriculum and exact resume.
- **Independent verification** (`dope_kpi audit`, `docs/plans/v3-major/verification/`) and one keep/reject
  ledger, `docs/plans/v3-major/STATUS.md`.

- **Pure-Rust FIT-Only Evidence Bank (`contracts/evidence-layout-v1.json`, `engine/dope-core/src/evidence/`)**:
  - Frozen `dope.evidence-layout/v1` schema (`COL=128, EDGE=16, CLASS=16, CLASS_COL=4, GROUP=8, GLOB=160`) with strictly FIT-only zero-cache ephemeral extraction across Tiers `T0–T3`, row-permutation invariance given stable row ids, column-permutation equivariance, multiclass relabeling invariance, XOR/XNOR sign resolution, Walsh-Hadamard fANOVA GBDT witness, `k >= 10` support floor, and explicit admission guards (`p <= 256`, `n_classes <= 8`).
- **Pure-Rust Nested-Prefix `DSE8` v1 Codec & `SingleEncV8` Runtime (`engine/dope-core/src/single_encoding/v8/`, `engine/dope-core/src/auto/v8.rs`, `engine/dope-arena/src/bin/dope_v8_emit.rs`)**:
  - Self-contained raw and `normalized_only` modes (`<= 2048 B` headline, `512..65536 B` prefix-truncatable), strict ascending non-duplicate TLV framing with `TAG_WEIGHTS_FP` fail-closed identity check, typed marginals + exact nominal one-hot simplex decoding (`0` illegal rows), multi-regime factor means, Newton-IRLS linear head, 1D spline effects, pairwise interactions, depth-3 oblivious trees, heteroscedastic residual quantiles, nested FSQ codes, pure-Rust row-local `SingleEncV8` inference (`entmax_1.5` Soft-NODE + 2-block affine coupling flow), and 3-way grouped `auto::v8` acceptance guard.
- **FP-0 Loop Repairs & `SingleEncV8` Offline PyTorch Training/Parity Stack (`research/levels/`)**:
  - Fixed V7 training-loop lattice jitter (`float64` regular/shifted lattice detection), per-episode masked marginal/corr/SWD losses, duplicate-group splitting, and unseen-class episode refusal.
  - Added `SingleEncV8` trainer (`s3_v8_trainer.py`, ready for C6 `dope-ffi` episode providers and DiLoCo sync), KPI-aligned differentiable losses (`s3_v8_losses.py`), non-Gaussian/XOR/contrastive priors (`s3_v8_priors.py`), 12-fixture Rust-vs-Python numerical parity suite (`<= 1e-4`), and 20-step launch-gate smoke test.
- Preserves Format 1, `DPK3.2`/v1 receipts, `DSE7`, `DPA1`, and published `v2.0.0` weights bit-identically.

## Engine 2.0.0 - 2026-11-22

- Release encoder, Rust-only V7 inference and the `dope_kpi` scoreboard:
  - **`dope fit --format auto`** (`engine/dope-core/src/auto/`, `engine/dope-cli`): per table,
    fits the Format 1 program and the SingleEncV7 `DSE7` v2 packet within one whole-file byte
    budget (`--budget`, default `2k`, `DPA1` header included), scores both on an internal
    duplicate-grouped split of the input rows, keeps V7 only when its internal retention is
    higher by the fixed selection margin (otherwise Format 1), falls back to whichever
    candidate fits, and stores the candidate fitted on all rows in a `DPA1` container.
    `dope sample` dispatches on the file magic.
  - **Rust-only V7 inference**: the trained SingleEncV7 SafeTensors checkpoint
    (`models/single-enc-v7/`) is compiled into the `dope` binary, so V7 fitting and sampling
    need no Python and no LibTorch; a V7 artifact names its weights' fingerprint and is
    refused by a binary with other weights.
  - **Format 2 budget**: `dope fit --format 2` refuses an artifact larger than the requested
    `--budget` or `--size` instead of writing it.
  - **`dope_kpi` scoreboard** (`engine/dope-arena`): the twin-referenced gap (TRG) of every arm
    on identical cells, a stratified family bootstrap, Holm-adjusted paired comparisons,
    guards (per-task lower bounds, held-out MLP, realism and empirical privacy coverage,
    exact-copy excess, bytes), a sign-flip null, and the README block `DOPE1 SCOREBOARD`
    plus the light and dark v2.0.0 hero, rendered from the receipts committed in
    `bench/real-world/results/scoreboard/v2.0.0/` and hash-bound by `tools/claims/dope1.py`.
  - The promotion outcome against `dope-engine-v1.3.0` (PROMOTE, HOLD or REJECT) is the one
    the pre-registered one-look confirmation measured; the README scoreboard block prints it
    from those receipts, so this entry carries no result number.
- Major DOPE Fidelity Engine 2.0, Compact Single-Encoding Neural Generator, and
  High-Speed Fleet Training / Live Dashboard upgrade:
  - **Rust Fidelity Engine 2.0 Format-2 P0 Fixes (`BUG-R1`–`BUG-R9`)**:
    sequential residual interaction mining (`mine_pairs`), `MainEffectSet`
    `mean_c` residual subtraction, cyclic coordinate Newton `LinearMember` for
    binary/multiclass, class-stratified `K`-fold splits, smooth exponential/Pareto
    tail continuation in `marginal/tails.rs`, stratified discrete CATF latent
    assignment (`u_i ∈ [F_lo, F_hi]`), binary-search `keep_trees` + post-truncation
    temperature refit in `DistilledStudent`, and wired `run_privacy_backoff` in
    `compile/v2/pipeline.rs` (`dcr_share 0.5563 -> 0.5354`, multiclass retention
    `-0.1547 -> +0.5075`, overall Main KPI median `0.6024 -> 0.6393` on unseen S3
    val tables).
  - **Track A — True Zero-Raw-Row Compact Single-Encoding Architecture
    (`DopeSingleEncV6`, `research/levels/v6_single_encoding.py` + `v6_landmarks.py`)**:
    encodes any arbitrary tabular dataset `(X_fit, y_fit, miss_fit)` + 48-dim
    FIT-only landmarks (quartiles, skew, discrete cardinality, pairwise Spearman
    stats, ANOVA `eta^2`, Ridge/IRLS probe coefficients, mutual-info proxy,
    nonlinearity gap, class priors) into a compact single-encoding latent
    `Z = (z_global ∈ R^{64/128}, c_j ∈ R^{16/24})` (`~1.2–2.5 KiB` FP16); decoder
    generates `(X_syn, y_syn)` strictly from `Z` with zero access to raw fit rows
    via a 4-regime Gaussian mixture copula, 2-layer RealNVP coupling flow,
    monotone spline marginal knots, and a hypernetwork conditional target MLP.
  - **Track B — Upgraded `DopeFlowV6` (`research/levels/v5_fidelity_net.py`)**:
    resolves all 4 `v1.3.1` plateau defects (`BUG-V5-1..4`) with 3-step
    differentiable Newton-IRLS for binary/multiclass/multilabel, ANOVA `eta^2`
    multiclass landmarks, top-6 driver-gated pairwise interactions, randomized
    tie-stratified normal scores, RealNVP coupling flow, 64-level discrete STE,
    and multi-bandwidth RBF-MMD realism loss.
  - **100% Unique-Per-Batch RAM-Resident Async Pipeline & 6-Layer Gradient
    Smoothing (`s3_fast_pipeline.py`, `s3_ddp_trainer.py`, `s3_kpi_evaluator.py`)**:
    0 duplicate datasets per batch, fresh Rule A-1 duplicate-grouped split with
    jittered ratio `[0.45, 0.78]`, micro-jitter, synthetic noise/derived columns,
    MCAR/MAR missingness with preserved masks, raw heavy-tail warps, target-swap
    real views, infinite SCM/tree/interaction priors, correlated multi-label,
    3-stage progressive `(N_fit, N_qry, P_max)` ramp, JopeDime regret curriculum,
    O(1)-VRAM MoCo split-invariance InfoNCE, decoupled `AdamW (0.9, 0.98)` +
    warmup cosine LR + BF16/TF32 + adaptive grad-norm spike guard + dual Polyak
    EMA (`0.995`/`0.9995`), dynamic co-host VRAM/CPU watchdog, permanent
    `best_main_kpi.safetensors`, JopeDime `k=3` valley soup
    (`best_soup_k3.safetensors`), and immutable SHA-256 `checkpoints/ledger.jsonl`.
  - **JSR-Parity Live DOPE Dashboard (`tools/dope_dashboard/`, `127.0.0.1:8768`)**:
    HiDPI `<canvas>` crosshair charts, Pause toggle, shared multi-node DDP
    telemetry, and 3 top-level tabs (`Fleet Training`, `Checkpoints & Lineage`,
    `All Metrics & Diagnostics`).
  - **CI & Governance Repairs**: register `contracts/dope-fidelity-v3.json` in
    `agent/generated-zones.toml`, verify bit-identical NC1/DML4 conformance
    exports and refresh `MANIFEST.json` source hashes, and sync
    `PYTHON_EXCEPTIONS.md` + `docs/internal/PYTHON_EXCEPTIONS.md`.
- Preserve Format 1, `DPK3.2`/v1 receipts, `DML2`–`DML4`, `Dope512`/`DopeEncoder629`,
  `nc1-minmax-onehot-v1`, and published `v1.0.0` weights bit-identically.
- This is an uncertified engine release (`dope-engine-v2.0.0`). It makes no new
  formal DP, HIPAA de-identification, or sealed-holdout certification claim;
  `scripts/install.sh` retains `dope-engine-v1.3.0` until signed
  `dope-engine-v2.0.0` release artifacts are built and verified.

## Engine 1.3.1 - 2026-11-22

- Land the DOPE Fidelity Engine 2.0 Rust architecture and end-to-end Format 2
  binary pipeline (`engine/dope-core`, `engine/dope-norm`, `engine/dope-arena`,
  `engine/dope-cli`):
  - Unified Rust Arena (`engine/dope-arena`) and fail-closed `dope-fidelity/v3`
    hard-gate coverage reducers (`dope-core/src/dvs/v3/`), including donor-aware
    paired ratio bootstrap, `real_C` `kappa` threshold calibration, native
    2-fold depth-3 boosted-tree C2ST & `MargAUC`, and twin-`B` exact-copy
    excess empirical privacy checks (explicitly non-DP / non-HIPAA).
  - Stateless SHA-256 row-keyed RNG and `faithful | distill | matched` emission
    contracts with `weight,pair_id` sidecars and true `n_fit`-based `--rows auto`.
  - Phase P3 `ColumnMarginalV2` (support-floor `k=10` atoms, decimal lattice
    + `f32` heritage, heaping, off-grid mixture, W1 DP knots + tails, and
    continuous-vs-discrete support guard), Phase P4 nested `K=5` cross-fitted
    teacher with OOF quality gate & `TeacherExchangeBundle` ingestion +
    soft-Newton `DistilledStudent` (`ModelSize::Max`), Phase P5 zero-byte copula
    calibration + pre-CATF mined `RuleSet` + exact conditional truncated-normal
    CATF with stratified atom latent scores, Phase P6 `P+` damped-Newton moment
    projection + `LearningSignatureV1` + `RidgeCertificate`, and Phase P7
    `Nc2ScaleCard` + zero-JSON `.dope` Format 2 binary section codecs +
    `dope fit --format 2`, Format-2 `dope sample`, and `dope embed`.
- Add S3 `catalog/v250` dynamic per-batch random splitting & tabular
  augmentation (`research/levels/s3_dynamic_augment.py` — fresh Rule A-1
  duplicate-grouped splits every step, random row lengths, synthetic noise &
  derived column insertion, multi-label views), the `DopeFidelityV5`
  cross-column Set-Attention + differentiable Cholesky copula multi-node DDP
  GPU trainer (`v5_fidelity_net.py`, `s3_ddp_trainer.py`), continuous
  unseen-family Main-KPI evaluator (`s3_kpi_evaluator.py`), and the read-only
  live DOPE Fleet & Fidelity KPI Dashboard (`tools/dope_dashboard/`, default
  `127.0.0.1:8768`).
- Preserve Format 1, `DPK3.2`/v1 receipts, `DML2`–`DML4`, `Dope512`/`DopeEncoder629`,
  `nc1-minmax-onehot-v1`, and published `v1.0.0` weights bit-identically.
- This is an uncertified engine release (`dope-engine-v1.3.1`). It makes no new
  formal DP, HIPAA de-identification, or sealed-holdout certification claim;
  `scripts/install.sh` retains `dope-engine-v1.3.0` until the signed
  `dope-engine-v1.3.1` release artifacts are built and verified.
- Switch the default signed binary tag in `scripts/install.sh` and README quickstart
  snippets to `dope-engine-v1.3.0` (`cd35d9d0f0a772bea0e1ae2352eb8eb7d34ad09b`) while
  keeping independent `v1.0.0` model weights (`d0b69603…`) (#381).
- Add pure-Rust transfer training view and counterfactual audit schemas
  (`rust/corpus/transfer_schemas.rs`), coupled FP32 TSTR ridge loss
  (`coupled_tstr_loss`), DOPE-JX nested prefix heads and invariance losses
  (`research/levels/transfer_jx_heads.py`), the 7-case counterfactual sensitivity
  suite (`research/levels/counterfactual_suite.py`), aggregate catalog provenance
  overlap counts in `docs/plans/next-version/exposure_inventory.json`, and
  `docs/plans/next-version/wp10_readiness_manifest.json` (#382).
- Tighten `dope-training-base.json` `DEV` legacy exclusion and rejected-parent view
  admission, `coupled_tstr_loss` autocast/singularity guards and fractional
  `pair_weighted` reductions, frozen-backbone `matryoshka_prefix_loss` and
  single-family `split_invariance_infonce` gradients, batched `transfer_stream`
  checkpoint/CUDA RNG/optimizer-device alignment, `FrozenBackboneConsumer`
  `inventory()` and 256-column `encode()` support, and documentation links.

## Engine 1.3.0 - 2026-11-20

- Bind the WP00–WP09 research contracts to this source line: baseline inventories,
  an identity-bound token cache, the frozen full629 projection instrument, a
  role-aware training manifest, an admitted response panel, analytic decision
  losses, versioned transfer-encoder candidates, a deterministic generator pilot,
  a single-device transfer stream, and landmark-student report separation
  (#363–#379).
- A predicted landmark slot stays predicted when its number matches a measured
  slot, and prediction does not grow measured support. None, partial, and full
  report modes share one table and target. Synthetic retention, embedding cosine,
  and forward-only timing are not a decision. The dropout checkpoint `ecded022…`
  stays unregistered and is not loaded (#379).
- Published model weights remain `v1.0.0`, SHA-256
  `d0b6960328d1955386632ff78b512e3add53a9b0256db7bbf067e2e0be5f0c6c`.
  At tag creation time, `scripts/install.sh` kept the published
  `dope-engine-v1.2.0` default until `dope-engine-v1.3.0` was signed and promoted
  in #381.
- This is an uncertified engine release (`dope-engine-v1.3.0`). It makes no new
  scientific accuracy, performance, formal privacy, or model qualification claim.
  The 1M/10M campaign was not run. The certified holdout gates in
  `docs/release.md` were not run for this tag.

## Engine 1.2.0 - 2026-11-18

- Upgrade research-only `research-encoder-view/v1` across Rust (`dope_core::mlc_v3`)
  and Python (`research/levels/research_encoder_view.py`): enforce explicit
  `conditioning_level` verification on `ultra` (refusing `high`-masked or non-finite
  inputs), deduplicate `noise_scale`, remove raw `y_min`/`y_max` target extrema,
  and add the 196-D scale-invariant, column-permutation-invariant fitted packet
  extractor (`dope.packet-features/v1` and `dope.packet-global/v1`). `DopeEncoder629`,
  v3 goldens, and the weight digest remain unchanged (#357, #358).
- Drop unused `rusqlite`/`libsqlite3-sys` from `deploy/native` (`deploy/Cargo.lock`
  is now SQLite-free), verify sibling `-wal` header magic and page size in
  `CampaignLedger::connection` before SQLite open (`CVE-2026-119375` /
  `RUSTSEC-2026-0459` mitigation), and keep `TMPDIR` isolated inside `target/tmp`
  when `cargo` is already installed (#358).
- Fix `dope mlc-v3 inspect-wire` printing `regression (continuous target)` instead
  of `regression (k_classes = 2)` on regression `.dml3` wire packets, split the
  multi-level vs mechanism/sampling README benchmark tables (`bench/real-world/render_tex.py`),
  clarify `D80` and progressive `High` vs `Ultra` landmarks, and raise the local
  checkpoint fixture worker spawn budget to `30.0s` (#359, #360).
- Add the native SDK facade (`dope-sdk`) and private NC1 FIT-only normalization
  (`dope-norm`), explicit physical-row/target roles, and a bounded private
  target-last consumer view (#356).
- Add opt-in High-required landmark execution, the explicit six-gate DML4
  graph/sampler, and DVS evidence receipts with required caller-declared view
  roles, stable refusals, actual byte accounting and Audit Cards. Historical
  model, preparation, metric v1/v2 and wire readers retain their own identities (#356).
- Sanitize public `LandmarkBundle` coordinates (`[-1, 1]` clamp and unobserved or
  non-finite zeroing) before conditioning (`sanitize_public_landmark_bundle`), and
  validate RFC 3339 timestamps in transfer schema checks using the standard library (#354, #355).
- Add prospective evaluation repair and additive informative rank semantics,
  bounded deep-learning training/resume fixtures, and native frozen-evidence CI
  routing. Preserve legacy compatibility sources and fixture values (#356).
- This is an uncertified engine release (`dope-engine-v1.2.0`; published model
  weights remain `v1.0.0`, SHA-256
  `d0b6960328d1955386632ff78b512e3add53a9b0256db7bbf067e2e0be5f0c6c`). It makes
  no new scientific accuracy, performance, formal privacy or model qualification
  claim. Four campaign criteria are explicitly deferred; the Rust-only
  nontraining migration remains incomplete.
- Add opt-in `dope mlc-v3 encode --encoding-receipt FILE` JSONL snapshot
  companions with a named High629 schema, actual loaded checkpoint identity,
  sanitized landmark coverage, complete FIT-source identity, and effective
  conditioning versions. Preserve the existing primary event contract. See
  [receipt semantics](docs/landmark-encoding-receipts.md).

- Add the Rust `resident_release_check` example: execute six real zero-landmark
  MLC-v3 High629 forwards on an explicit CPU/CUDA device, discard one warm-up,
  and enforce the accepted resident/session maximum overhead (<= 5 ms) and
  median complete latency (<= 30 ms) on a declared fit fixture with <= 1,024
  rows and eight Rayon threads. Verify the local released checkpoint before
  loading; disclose raw timings and checkpoint/executable/source identities.
  Measured failures and unavailable/refused execution have distinct nonzero
  exits. This one-fixture check does not requalify the none/full speedup ratio,
  cold-process latency, training quality or release certification.

- Default `scripts/install.sh` (`DOPE_RELEASE_TAG=dope-engine-v1.1.0`) to the
  signed `dope-engine-v1.1.0` Linux x86-64 engine binary with Sigstore OIDC
  bundle verification (`gh >= 2.102.0` policy flags) while fetching the
  independent `v1.0.0` model inventory (default `v1.0.0`, overridable via
  `--model-tag` / `DOPE_MODEL_TAG`, `--model-from-dir`, or skipped with
  `--no-weights`) and preserving explicit `--tag v1.0.0`
  (`sha256-content-integrity-only`) fallback (#347, #348).
- Parallelize static table preparation and descriptor extraction across columns
  under Rayon (`dope-core::prepare::scaling_par`,
  `dope-core::prepare::descriptors_par`, keeping per-column serial arithmetic,
  column-ordered collection, serial cross-column reductions, and single-column
  `p == 1` `pairwise_sum` branches) and move CSV cells out of `raw.columns`
  without cloning in `dope mlc-v3 encode` after inferring the task on the
  intact table (#349):
  - Verified bitwise-identical encode outputs across thread counts (`0 / 1,221`
    differing encode records across `570 / 570` `285`-table corpus runs at `1`
    and `8` threads and `27 / 27` synthetic tables at `1`, `2`, and `8`
    threads).
  - Update the optional-landmarks latency qualification record
    (`docs/optional-landmarks-qualification.md`) on `29ba3db7` (`taskset -c 32-39`,
    `--threads 8` / `RAYON_NUM_THREADS=8`) across the 40-real-table cohort
    (`30` stratified `registry-real-v1` tables sampled from `n = 32..1,024,
    p = 1..202`, sample range `n = 40..800, p = 2..130`, plus `10`
    `jopedime-test` fixtures `n = 109..1,000`) and the 27-cell synthetic matrix
    (`n = 1,000..50,000, p = 11..201`):
    - **Resident/session CUDA (`landmark_mode_bench`, 5 warm reps) — `40 / 40 >= 5x`
      (accepted evaluation regime for the `>= 5x` gate):** `30 / 30` on
      `registry-real-v1` (geomean `33.9x`, median `35.0x`, range `13.3x–62.9x`,
      warm `--landmark-mode none` `1.7–27.9 ms` vs `--landmark-mode full`
      `48–690 ms`) and `10 / 10` on `jopedime-test` (geomean `41.7x`, median
      `45.9x`, range `27.0x–61.5x`, warm `none` `1.4–6.5 ms` vs `full`
      `38–343 ms`), with accepted resident/session release test bounds
      (`<= 5 ms` resident `none`-mode overhead beyond read + prepare, measured
      max `1.39 ms` and median `1.11 ms`; `<= 30 ms` resident `none`-mode `p50`
      on real tables with `n <= 1,024`, scoped strictly to the resident/session
      regime).
    - **Strict-cold per-process CLI (preserved as separate regime context):**
      Cold CUDA (`dope mlc-v3 encode --device cuda:0`, 15 interleaved A/B reps)
      is `0 / 40 >= 5x` (`registry-real-v1` geomean `1.22x`, median `1.09x`,
      range `0.97x–2.18x`; `jopedime-test` geomean `1.25x`, median `1.25x`,
      range `1.06x–1.66x`) due to the `~550–650 ms` per-process CUDA-context +
      cuBLAS + checkpoint weight-upload startup floor; Cold CPU (`--device cpu
      --threads 8`, 15 reps per mode per binary; patched-vs-main deltas from a
      15-rep interleaved A/B across all 40 tables) is `3 / 40 >= 5x` on the
      real tables (`registry-real-v1` `3 / 30`, geomean `2.24x`, median `1.71x`,
      range `1.37x–6.54x`; `jopedime-test` `0 / 10`, geomean `2.37x`, median
      `2.60x`, range `1.45x–4.40x`; `~100 ms` fixed process floor; interleaved
      A/B `#349` vs `42e5b4f5` is `+3.3%` faster on `none` and `+1.2%` faster
      on `full`), while paired 8-thread Cold CPU on
      the 27-cell synthetic matrix improves from `17 / 27 >= 5x` (geomean
      `5.83x`) to `25 / 27 >= 5x` (geomean `9.32x`, median `8.06x`, range
      `3.84x–22.99x`), passing `9 / 9` `n = 50,000` cells (`5.93x–9.59x`,
      geomean `7.29x`, up from `1 / 9` on `42e5b4f5`).

## Engine 1.1.0 - 2026-10-28

- Add optional and progressive landmarking (`dope-core::landmark`, `dope landmarks`,
  `dope mlc-v3 encode --landmark-mode none|fast|progressive|full`):
  - `LandmarkGroup::{Macro, Larger, Fine}` (`9 -> 18 -> 23` cells),
    `LandmarkBundle` (`landmarks-native-v1`, finite `[-1, 1]` values, explicit
    observation mask, and `source_digest` bound to `source_rows_digest + panel +
    options_digest + subsample`), and `ProgressiveLandmarks` fold-reuse sessions
    that never recompute completed groups.
  - Deterministic `splitmix64` + largest-remainder stratified subsampling
    (`SubsampleSpec`, `N=300` progressive default) with physical `row_ids`
    permutation invariance (`RowSelection::select_with_row_ids`) and typed
    `LandmarkError::SubsampleClassTooSmall` refusal when any class has fewer than
    two rows or `N < 2k`.
- Add pure-Rust static table preparation and MLC-v3 conditioning descriptors
  (`dope-core::prepare`, matching `research/levels/{scaling,descriptors,building_block_landmarks,observed_conditioning}.py`):
  - `FitOnlyTableTransform` -> `PreparedTable` (`prepare_table`, `prepare_table_cells`,
    `prepare_table_mixed`) with explicit `ClassVocabPolicy::{Cap32V1, LosslessV1}`.
    Default `Cap32V1` (`b"dope.prepared-table/v1\0"`) preserves the legacy 32-class
    cap and all released `prepare-v1` goldens; explicit `LosslessV1`
    (`prepare_table_lossless`, `prepare_table_with_policy`,
    `prepare_table_cells_with_policy`, `prepare_table_mixed_with_policy`, bound to
    `b"dope.prepared-table/lossless-v1\0"`) preserves arbitrary `K >= 33` FIT
    vocabularies, `round6` fractional labels, `TargetScaler::transform_strict`
    unseen/non-finite query rejection, and host-independent IEEE-754 `libm` `tanh`
    saturation-tail (`18.0 <= |u| < 20.0`) parity.
  - `OBSERVED_RECIPE` (`observed-only-v1`, zeroed unobserved landmark coordinates,
    `building_block_vec68 = 0`, and cached `TableDescriptors` /
    `observed_target_stats` so progressive updates never rescan or sort training
    columns) and `FULL_REPORT_RECIPE` (`full-report-v1`, renamed from
    `legacy-full-v1` with identical 629-D features and golden digest mapping in
    `docs/evidence/optional-landmarks/recipe-transition.json`).
  - `build_conditioning_sampled` evaluates building-block probes on the exact
    stratified sample positions (`evidence_positions`) while keeping `table_vec24`,
    `target_stats[85..87]`, and `shape[87..91]` on the complete training table.
  - Byte-identical table-preparation, descriptor, and building-block speedups
    (`1.03–1.12x` `dope mlc-v3 encode --landmark-mode none` p50 across 10k–50k-row
    tables, verified `570/570` byte-identical across the 285-table `none`+`full`
    corpus) and `PrepareStageTimings` (`prepare_table_timed`,
    `prepare_table_with_ids_timed`, `prepare_table_cells_timed`,
    `prepare_table_cells_with_ids_timed`), together with Rust/Python `K=36`
    `LosslessV1` sampled-conditioning, mixed-column, `±0`/`NaN`/`±1e9`
    scaling/finiteness, and timed/untimed parity tests (#341, #342).
- Add the optional-landmarks qualification record (`docs/optional-landmarks-qualification.md`,
  `docs/evidence/optional-landmarks/`):
  - Full-path `dope landmarks real --json` byte identity across 285 tables against
    `main` (`245d4f18`).
  - Served-semantics Q3 retention across the 102 width-valid (`p <= 64`)
    `dev_val_ablation` tables of the pinned role manifest (`66d2a63c…`; 10 wide
    `p > 64` multiclass tables marked `protocol_unavailable`; 102/102 zero-arm
    conditioning digests byte-equal to served `dope mlc-v3 encode --landmark-mode none`)
    on both the released pin (`d0b69603`: zero `0.985`, macro `1.003`, `N=300`
    `0.994` on 99 tables) and the landmark-dropout candidate checkpoint
    (`ecded0225fca7c6e13c413b0e39b1040bf95f7694940b2809f1ce2ce2abf7bd9`,
    warm-started from the released pin and trained on `train_gradient` tables only
    with verified training-source custody: zero `0.994` vs candidate full / `1.008`
    vs released full, macro `0.998`, `N=300` `1.008` `[0.989, 1.028]` pooled on 99
    tables and `1.014` on 66 truly subsampled tables) (#340).
  - Cold subprocess and warm resident latency profiles (`latency-public-cold.json`,
    `examples/mlc_v3_device_bench.rs`, `examples/landmark_mode_bench.rs`). Candidate
    `ecded022` remains an unregistered research checkpoint pending owner registration;
    published default weights remain `v1.0.0` (`d0b69603`).
- Add the pinned FP32/High `DopeEncoder629` PyTorch composition interface and
  matching Rust feature methods, preserving Micro's 629-coordinate feature order.
- Add the 512-D resident conditioning and router-latent prefix encoder on
  `MlcV3Model` (`encode_descriptor_512_tensor`, `encode_features_512_tensor`,
  `encode_conditioning_512`, `MLC_V3_FEATURES_512_DIM`) and
  `LandmarkHyperRouter::forward_latents_tensor`, skipping the router
  gate/reconstruction heads and `target_net` column attention while matching the
  `[0..512]` prefix of the 629-D encoder at 0 ULP on CPU and CUDA (#344).
- Verify canonical SafeTensors bytes before parsing, validate the full checkpoint
  schema, and retain only the 40 encoder tensors (353,095 parameters).
- Add released-weight CPU parity/export coverage and CUDA replay checks, plus a
  source-pinned downstream integration guide. Published model weights remain
  `v1.0.0`; no tags or release assets are changed.
- Add the levels and landmark development probes' receipts under `bench/real-world/probes/` and
  the non-shipped Rust tool `engine/dope-probes`: a NumPy-exact input split, a levels-probe
  driver and a replay that regenerates every number the multilevel and landmark plans cite,
  checked in CI. Spearman ties now use average ranks (six landmark-plan cells move by 0.01).
  Development evidence only; no new benchmark or quality claim.
- Add global CPU thread control, fit JSON stdout, runtime identity/digest diagnostics,
  and a documented complete Rust CLI workflow. Exercise commands without helper tools.
- Add a Linux x86-64 CPU release builder, dependency/ELF boundary checks, upstream
  license collection and tag-only GitHub/Sigstore signed provenance with verification
  before draft publication. Python training tools remain outside deployment.
- Add whole-generator parameter caps, explicit decimal/binary byte units and
  small/medium/large engine presets (2/4/16 KiB). Forced plans obey both caps;
  fit and inspect report the versioned scalar-state breakdown.
- Add `dope fit-tiers` for dataset-specific pretrained artifacts with source,
  training and binary digests, checksums and a model card for release review;
  `--anonymize` replaces names and labels with positional codes.
- Add descriptive BTR-AUC/Elo reports, per-dataset rankings and plots, paired
  dataset bootstrap intervals, predeclared schedule/dataset support, and CI
  replay checks. Current reports reuse development evidence; no new sealed-test,
  pretrained foundation-model or certification claim is made.

## 1.0.0 - 2026-10-22 (uncertified research release)

This release publishes the DOPE 1.0 engine (`engine/`, version 1.0.0), its
sixteen-table benchmark and its manuscript, together with every research-kernel
change listed below. It is an uncertified research release: it claims no tier
certification, sealed-holdout result, formal differential privacy, HIPAA
de-identification or other privacy guarantee. The research kernel (root crate,
`dope-kernel`) keeps version 0.3.0-alpha.1, and its `1.0.0-rc.1` identity stays
reserved for a gate-passing `build-rc`. Canonical tasks E03-E06 (development
pilot, signed precommit, sealed confirmation and independent reproduction)
remain open and gate a future certified release.

- Bound engine artifact decoding. Before allocating model arrays, the decoder
  enforces admission limits (64 MiB stored and inflated, a 1 MiB header and
  metadata, at most 64 sections and 4096 features). It checks every size with
  overflow-safe arithmetic and refuses cyclic copula trees. Format version 1
  and the encoder's bytes are unchanged.
- Add the compression frontier: worst-auditor retention (smallest of
  CatBoost, linear and MLP per lineage; a historical diagnostic) against charged
  bytes, and retained lift per KiB, recomputed from the pinned v2 ledgers with
  the panel's nested bootstrap. It is the README hero and Figure 1 of the TDL
  manuscript; its README block and TeX are authenticated by the claims
  firewall. Evidence remains selection-exposed validation.
- Add `examples/quickstart/`: a fit-only table encoder with lossy numeric preprocessing (target-ordered or
  one-hot categoricals, robust scaling, dates, missing values) with a compact
  charged state, transfer-in-the-loop backend selection inside the fit rows,
  a retention helper, an end-to-end quick start on UCI Adult and a five-seed
  ablation on UCI Adult and Abalone. Local engineering evidence only.
- Expand `paper/main.tex` into a full manuscript with a transfer theory
  (retention identities for squared and log loss, two corollaries, a size
  bound) and add `docs/math.md` (theory, byte anatomy, review findings and
  roadmap) and `docs/REPO_MAP.md`.
- Fix `dope-kernel inspect` for mixed artifacts (`DOPMIX01` magic).
- Retain root Python governance authorities and add navigation forwards in
  docs/governance; move the launcher to scripts and add linguist-only attributes.
- Transfer per byte, made measurable. A packed DPK3 value codec (header flag
  bit 1) stores quantization-grid codes, so bits set bytes: programs of the
  headline shape are about half the size and sample bit-identically (shapes with
  copula edges agree to the codec's parameter tolerance). Packed artifacts are
  not yet accepted by the TDL1 qualification bundle. The headline compact
  residual now trains natively in Rust (`--native-target-profile`), matching the
  published GPU profile's retention distribution without libtorch. `fit-table`, `sample-table` and `inspect-table` compile raw
  mixed-type CSVs with an invertible plan (log-scaled skewed numbers, target-
  ordered category codes, dates, missing cells) and decode samples to the
  source schema. An opt-in exact Gaussian copula (dependence family 7) is
  available for research. Defaults and historical artifacts are unchanged.
- Add the equal-byte study (`research/benchmark/equal_bytes`): DOPE programs
  against the most real rows that fit exactly the same bytes (best of three
  lossless codecs, MLP trained on step-matched rows) on the 26 real-world PMLB
  lineages and the full 97-lineage panel, protocol sensitivities, an exact
  Gaussian copula ablation, a scaling study, and a renderer for the new
  first-page figure, paper tables and the README block, authenticated by the
  claims firewall.
- Rewrite the README around transfer per byte with a UCI Adult quick start;
  rewrite `paper/main.tex` as a full manuscript in the ICLR layout with
  propositions and proofs; add `docs/math.md`; move internal planning records
  under `docs/internal/`.
- **DOPE engine 1.0 (`engine/`).** A standalone pure-Rust workspace (`dope-core`, `dope`
  CLI) that compiles a CSV into a byte-budgeted program stored as a standard safetensors
  file and samples it on CPU, CUDA or Metal (candle), with a native row-parallel CPU
  sampler. The program: an ML-ready intake (target-ordered levels, rare-level pooling,
  `log1p` for skewed counts, robust unit scaling; one-hot and `[0, 1]` output on request);
  marginals on a normal-score grid; a regime mixture of Gaussian copulas that keeps every
  marginal exactly; a residual tanh network trained with closed-form readouts plus boosted,
  byte-coded oblivious trees quantized with error feedback; calibrated noise; measured
  rate–distortion bit allocation; and a compile-time self-audit that chooses the byte split
  between dependence and target by retention on held-out training rows. The artifact is a
  standard safetensors file whose one tensor is a brotli stream of the schema and every quantized
  section, so column names, category labels and the tensor table no longer dominate a
  few-kilobyte file. Built-in auditors
  (`dope eval`, `dope frontier`) measure retention and TDL. Python is not needed to fit or
  sample. CI gate: `ops/ci/engine.sh`.
- **Real-world benchmark (`bench/real-world/`).** Sixteen public UCI and PMLB tables, three
  auditor families, the information-compression control (real rows `xz`-compressed to the
  same bytes), SDV and ARF generators, ablations, resumable records, a wall-clock limit per
  fit, and generated README, figures and paper macros authenticated by
  `tools/claims/dope1.py`. The research kernel (`dope-kernel fit-table`) is run on the same panel
  as a comparator.
- **DOPE 1.0 manuscript.** `paper/dope1.tex` (preprint), `paper/dope1-venue.tex` (double-blind
  ICLR layout) and `paper/dope1-supplement.tex` describe the engine and benchmark (theory of
  retention, method, results; every number a generated macro, every setting read from the Rust
  source). `paper/main.tex` and `paper/supplement.tex` stay the TDL manuscript.
- **README.** The landing page leads with the DOPE 1.0 engine (generated hero figure, results
  table, `dope` quick start and a UCI Adult walkthrough); the research kernel's equal-byte study,
  its `dope-kernel` quick start and every historical block are kept verbatim below.

- Add native raw-unit compilation, inspection, sampling, and a restricted
  artifact-only CPU worker. The complete raw-artifact charge includes retained
  fitted transforms and schema, framing, and native payload; historical DPK
  accounting and decoding remain separate. These fixtures do not certify
  learner transfer, tail fidelity, privacy, or a release.
- Rename the Python compatibility console to `dope-kernel-v1`; the native Rust
  executable remains `dope-kernel`. Native installation verifies the supplied
  checksum and identity and refuses to overwrite an existing command.
- Preserve missing fit/sample cells as incomplete estimands, with any
  complete-case summary confined to unqualified sensitivity output. Local and
  hosted CPU gates run the complete offline transfer fixture suite.
- Add a standalone native merge guard with isolated locked dependencies,
  exact-source review and check provenance, required GitHub app bindings, and
  a sole-open-PR constraint. Canonical paper admission retains all four PDF
  builds, independent reducer authentication, and output-drift checks.
- Frame the paper as *DOPE: Generative Compression of Predictive Structure*,
  bind abstract claims to their evidence registry, and show charged bytes
  beside paired auditor contrasts in the first-page figure.

- Block B: TabSyn's scaled arm (200 VAE and at most 1,000 diffusion
  epochs, which the authors' early stop can end sooner) is fit at seeds 23,
  37, 53, and 71 under its seed-11 caps. It is scored by the pinned evaluator,
  which matches bit for bit across fit-machine-1 and fit-machine-3 on 200 seeded cells, and
  it enters the v2 panel under the five-seed design, with missing fits and
  unscored sample cells disclosed. The paper's TabSyn rows,
  intervals, bytes, and seed text follow the panel.
- The pre-declared all-five-fits lineage sensitivity (`v2_all_five.py`) is
  printed for every five-seed arm and DOPE-minus contrast, outside every
  Holm family; CI recomputes it from the pinned ledger.

- Paper v2 (wave 2): a pre-declared v2 analysis contract
  (`research/benchmark/review_fixes/predeclare_v2.json`) committed before any v2
  result; DOPE refit at five fit seeds with the historical binary plus an
  untuned-default arm; a binary-by-seed diagnostic; nested cluster, lineage,
  and fit-seed bootstrap with Hodges-Lehmann contrasts and a robust
  equivalence rule; the full-panel TabSyn comparison, both controls, and the
  privacy panel in the main paper; a utility-per-byte figure; a rewritten
  manuscript and supplement; a README benchmark generated from the same
  ledgers; and guards against orphan tables, figure-text drift, and
  denominator mismatches. On the validation panel the five-seed CatBoost
  retention at 4n is 0.898, against 0.949 for the earlier fit-seed-11
  population: both binaries write identical artifacts, and seed 11, the seed at
  which the profile was chosen, ranks first of five on 47 of 99 lineages.
  The v2 and retained-evidence reducers refuse any undeclared method or
  configuration before grouping, and the statistics text states that the
  Wilcoxon p-values treat lineages as independent. The supplement prints the
  first version's headline contrasts as a labeled traceability table.
  Captions and text now state the loss space, every interval type, and each
  inclusion rule where its count is printed, and the abstract prints the
  interval of every contrast it reports.
  The supplement RMSE table states original target units, as its producer
  computes them, and the compute-cost and publication-row reducers read every
  input through a declared length and digest before decoding it.
  The supplement repeats the source-family sensitivity on the five-seed
  panel (`v2_family.py`): excluding the four simulated families and within
  each family, with fit seeds resampled inside each lineage, as rows outside
  every Holm family; CI recomputes the family file from the pinned ledger.

- Add tiered compact kernels, measured release gates, and versioned MFS-v2
  evidence on the single PR branch. No production release is declared.

## Experimental native landmark and portable-level milestone

- Add the versioned Rust landmark panel, private transfer references, paired uncertainty
  and source-free synthetic signatures.
- Add explicitly allowlisted portable levels, deterministic artifact descriptors, authorized
  concatenation and exact release inventories.
- Add focused native CI and regression coverage. The existing fit defaults and format-1
  decoder remain unchanged. No learned checkpoint or external quality improvement is claimed.
