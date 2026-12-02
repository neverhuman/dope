//! Auto-v8 routing rules and the FIT-only realism guard.

use super::V8Choice;
use serde::Serialize;

/// FIT-only realism guard: a `DSE8` candidate may replace Format 1 only if its inner-fold C2ST
/// AUC (synthetic vs held-out FIT half) is at most this much above Format 1's.
pub const REALISM_C2ST_MARGIN: f64 = 0.08;

/// Opt-in auto-v8 routing rules for DEV studies. `Margin` (the default) is the shipped rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum AutoV8Router {
    /// DSE8 must beat Format 1 by `SELECTION_MARGIN` in inner CV (no-drop + realism guards).
    #[default]
    Margin,
    /// Prefer DSE8 analytic over Format 1 whenever it fit, was scored and passes the FIT-only
    /// realism guard (the inner-CV TRG margin and no-drop veto are not required).
    AnalyticIfReal,
    /// `AnalyticIfReal` for binary targets only; `Margin` otherwise.
    AnalyticIfRealBinary,
}

/// Apply an opt-in router on top of the margin rule's pick. Neural picks are never changed.
pub fn apply_router(
    router: AutoV8Router,
    task_id: u8,
    pick: V8Choice,
    p0_scored_real: bool,
) -> V8Choice {
    let prefer = match router {
        AutoV8Router::Margin => false,
        AutoV8Router::AnalyticIfReal => true,
        AutoV8Router::AnalyticIfRealBinary => task_id == 1,
    };
    if prefer && pick == V8Choice::Format1 && p0_scored_real {
        V8Choice::Dse8Analytic
    } else {
        pick
    }
}

/// FIT-only realism guard for switching away from Format 1. A `DSE8` candidate is admissible
/// only when both inner C2ST AUCs exist and the candidate's is at most `REALISM_C2ST_MARGIN`
/// above Format 1's. Missing realism evidence keeps Format 1 (fail closed).
pub(super) fn realism_gate(
    format1_has_rows: bool,
    c2st_format1: Option<f64>,
    c2st_candidate: Option<f64>,
) -> bool {
    !format1_has_rows || realism_admits(c2st_format1, c2st_candidate)
}

pub(super) fn realism_admits(c2st_format1: Option<f64>, c2st_candidate: Option<f64>) -> bool {
    matches!((c2st_format1, c2st_candidate), (Some(f), Some(c)) if c <= f + REALISM_C2ST_MARGIN)
}
