//! Pure Sans-I/O protocol, deterministic reducer, evaluation waterfall,
//! grading funnel, Harbor task parser, multi-format trace ingestion, cleaning,
//! labeling, blending, and static `ceval1_` export for Corbits Eval.

pub mod blend;
pub mod clean;
pub mod export;
pub mod grade;
pub mod harbor;
pub mod keys;
pub mod label;
pub mod otel;
pub mod protocol;
pub mod suite;
pub mod waterfall;
