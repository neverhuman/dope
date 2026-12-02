//! `DSE8` v1 fit options (section ablations, byte budget, optional FIT row ids).

use super::scale_v8::Dse8ColumnMeta;

/// Options controlling `DSE8` v1 fitting, section ablations, and byte budget (`512..65536 B`).
#[derive(Clone, Debug)]
pub struct Dse8FitOptions<'a> {
    pub task_id: u8,
    pub budget_bytes: usize,
    pub normalized_only: bool,
    pub enable_trees: bool,
    pub enable_regimes: bool,
    pub enable_effects: bool,
    pub enable_residual_model: bool,
    /// Opt-in ablation (default `false` per 81-table OpenML evidence!).
    pub enable_skew_t: bool,
    /// Requested nested FSQ neural code tier (`0=off, 1=32B, 2=64B, 3=128B`).
    pub code_tier: u8,
    /// When `true` and `weights` is `None` with `code_tier > 0`, pack a zeroed `TAG_CODE` +
    /// reserved `TAG_WEIGHTS_FP` so training episodes charge exact neural TLV overhead.
    pub reserve_neural_code: bool,
    pub col_meta: Option<&'a [Dse8ColumnMeta]>,
    /// Optional stable physical FIT row ids (used when `active-rank-v1` checkpoint is loaded).
    pub fit_row_ids: Option<&'a [u64]>,
    pub seed: u64,
}

impl Default for Dse8FitOptions<'_> {
    fn default() -> Self {
        Self {
            task_id: 0,
            budget_bytes: 2048,
            normalized_only: false,
            enable_trees: true,
            enable_regimes: true,
            enable_effects: true,
            enable_residual_model: true,
            enable_skew_t: false,
            code_tier: 0,
            reserve_neural_code: false,
            col_meta: None,
            fit_row_ids: None,
            seed: 0,
        }
    }
}
