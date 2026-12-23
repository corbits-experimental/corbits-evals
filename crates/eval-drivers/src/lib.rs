//! Layer-2 host I/O adapters for Corbits Eval: filesystem JSONL/blob storage,
//! bounded git diff packing, subprocess subject execution, Martian/Triage loaders,
//! Gate 2 System One HTTP adapter, Gate 3 multi-provider `inference` adapters,
//! atomic pair cache, Harbor task importer/verifier, and safe `SaaS` mirror planner.

pub mod git_pack;
pub mod harbor;
pub mod inference;
pub mod martian;
pub mod mirror;
pub mod pair_cache;
pub mod store;
pub mod subject;
pub mod suite;
pub mod system_one;
