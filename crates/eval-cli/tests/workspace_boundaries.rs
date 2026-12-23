//! CI-enforced 4-crate DAG and dependency allowlist boundary test using
//! `cargo metadata --no-deps --format-version 1`.

use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct CargoMetadata {
    packages: Vec<CargoPackage>,
}

#[derive(Debug, Deserialize)]
struct CargoPackage {
    name: String,
    dependencies: Vec<CargoDep>,
}

#[derive(Debug, Deserialize)]
struct CargoDep {
    name: String,
    #[serde(default)]
    kind: Option<String>,
}

const FORBIDDEN_WORKSPACE_DEPS: &[&str] = &[
    "clickhouse",
    "postgres",
    "tokio-postgres",
    "sqlx",
    "redis",
    "diesel",
];

const FORBIDDEN_PURE_WASM_DEPS: &[&str] = &[
    "tokio",
    "reqwest",
    "axum",
    "clap",
    "hyper",
    "eval-drivers",
    "eval-cli",
];

#[test]
fn enforce_four_crate_dag_and_dependency_allowlist() -> Result<(), Box<dyn std::error::Error>> {
    let cargo_bin = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let output = Command::new(cargo_bin)
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }

    let meta: CargoMetadata = serde_json::from_slice(&output.stdout)?;
    let mut by_name: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for pkg in meta.packages {
        let normal_deps: Vec<String> = pkg
            .dependencies
            .into_iter()
            .filter(|dep| dep.kind.is_none())
            .map(|dep| dep.name)
            .collect();
        by_name.insert(pkg.name, normal_deps);
    }

    let expected_crates: BTreeSet<&str> = ["eval-core", "eval-sim", "eval-drivers", "eval-cli"]
        .into_iter()
        .collect();
    let actual_crates: BTreeSet<&str> = by_name.keys().map(String::as_str).collect();
    assert_eq!(
        actual_crates, expected_crates,
        "workspace must contain exactly the 4 layered crates"
    );

    // Enforce exact internal DAG edges.
    let expected_internal: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::from([
        ("eval-core", BTreeSet::new()),
        ("eval-sim", BTreeSet::from(["eval-core"])),
        ("eval-drivers", BTreeSet::from(["eval-core", "eval-sim"])),
        (
            "eval-cli",
            BTreeSet::from(["eval-core", "eval-sim", "eval-drivers"]),
        ),
    ]);

    for (crate_name, deps) in &by_name {
        // Forbidden global deps (no external databases).
        for dep in deps {
            assert!(
                !FORBIDDEN_WORKSPACE_DEPS.contains(&dep.as_str()),
                "crate '{crate_name}' must not depend on forbidden crate '{dep}'"
            );
        }

        // Exact internal DAG check.
        let actual_internal: BTreeSet<&str> = deps
            .iter()
            .map(String::as_str)
            .filter(|name| expected_crates.contains(name))
            .collect();
        let allowed_internal = expected_internal
            .get(crate_name.as_str())
            .ok_or("unexpected crate")?;
        assert_eq!(
            &actual_internal, allowed_internal,
            "crate '{crate_name}' violated the 4-crate DAG"
        );

        // Pure L0+L1 WASM crates must stay free of host I/O & CLI deps.
        if crate_name == "eval-core" || crate_name == "eval-sim" {
            for dep in deps {
                assert!(
                    !FORBIDDEN_PURE_WASM_DEPS.contains(&dep.as_str()),
                    "pure WASM crate '{crate_name}' must not depend on host crate '{dep}'"
                );
            }
        }

        // L2 eval-drivers must not pull in HTTP server or CLI frameworks.
        if crate_name == "eval-drivers" {
            assert!(!deps.iter().any(|d| d == "axum" || d == "clap"));
        }
    }

    Ok(())
}
