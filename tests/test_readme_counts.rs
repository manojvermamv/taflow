//! README.md's indicator count must match the code.
//!
//! Streaming types are found by scanning `src/` for `impl Indicator for X` and for
//! invocations of macros whose body implements `Indicator`. A few types produce more than
//! one indicator; they are listed in `EXTRA_OUTPUTS`, and the test fails if one of them
//! stops existing, so that list cannot silently go stale either.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Types that the README counts as several indicators: (type, extra count, what they are).
const EXTRA_OUTPUTS: &[(&str, usize, &str)] = &[
    ("DirectionalMovement", 2, "+DM and -DM, besides DX"),
    ("BollingerBands", 2, "Bollinger %B and Bandwidth"),
    ("Correlation", 1, "Beta"),
    ("RollingVariance", 1, "Standard Deviation"),
    ("NegativeVolumeIndex", 1, "NVI with EMA"),
    ("PositiveVolumeIndex", 1, "PVI with signal"),
    ("AroonPeriodWindow", 1, "its Aroon Oscillator, a separate original indicator"),
];

fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            if path.file_name().unwrap() != "python" {
                rust_sources(&path, out);
            }
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn ident_at(s: &str) -> String {
    s.trim_start().chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect()
}

fn streaming_types() -> BTreeSet<String> {
    let mut files = Vec::new();
    rust_sources(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
    let texts: Vec<String> = files.iter().map(|f| fs::read_to_string(f).unwrap()).collect();

    let mut types = BTreeSet::new();
    let mut macros = Vec::new();
    for text in &texts {
        for line in text.lines() {
            if let Some(rest) = line.trim_start().strip_prefix("impl Indicator for ") {
                let name = ident_at(rest);
                if !name.is_empty() {
                    types.insert(name);
                }
            }
        }
        // Macros whose body implements `Indicator` for the type they are given.
        for (pos, _) in text.match_indices("macro_rules! ") {
            let name = ident_at(&text[pos + "macro_rules! ".len()..]);
            let body_end = text[pos..].find("\n}\n").map_or(text.len(), |e| pos + e);
            if text[pos..body_end].contains("impl Indicator for $") {
                macros.push(name);
            }
        }
    }
    assert!(!macros.is_empty(), "expected indicator-generating macros");
    for text in &texts {
        for m in &macros {
            for (pos, _) in text.match_indices(&format!("{m}!(")) {
                let name = ident_at(&text[pos + m.len() + 2..]);
                assert!(!name.is_empty(), "could not read the type passed to {m}!");
                assert!(types.insert(name.clone()), "{name} counted twice");
            }
        }
    }
    types
}

fn readme_indicator_count() -> usize {
    let readme = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md")).unwrap();
    let row = readme
        .lines()
        .find(|l| l.starts_with("| Indicators (every one supports streaming"))
        .expect("README indicator row not found");
    let num = row.rsplit("**").nth(1).expect("bold number in README row");
    num.trim().parse().expect("README indicator count is a number")
}

#[test]
fn readme_indicator_count_matches_code() {
    let types = streaming_types();
    for (name, _, what) in EXTRA_OUTPUTS {
        assert!(types.contains(*name), "EXTRA_OUTPUTS lists {name} ({what}), but no such streaming type exists");
    }
    let extras: usize = EXTRA_OUTPUTS.iter().map(|(_, n, _)| n).sum();
    let code_total = types.len() + extras;
    assert_eq!(
        readme_indicator_count(),
        code_total,
        "README says one number, the code has {} streaming types + {extras} extra outputs = {code_total}.\nTypes: {types:?}",
        types.len()
    );
}

fn readme() -> String {
    fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md")).unwrap()
}

/// Bold number in the README table row whose first cell starts with `label`.
fn readme_row(label: &str) -> usize {
    let text = readme();
    let row = text
        .lines()
        .find(|l| l.starts_with(&format!("| {label}")))
        .unwrap_or_else(|| panic!("README table row not found: {label}"));
    row.split('|').nth(2).unwrap().trim().trim_matches('*').parse().unwrap()
}

/// Count in "(N)" and the backticked names on the README bullet "- **{label} (N):** ...".
fn readme_bullet(label: &str) -> (usize, BTreeSet<String>) {
    let text = readme();
    let prefix = format!("- **{label} (");
    let line = text
        .lines()
        .find(|l| l.starts_with(&prefix))
        .unwrap_or_else(|| panic!("README bullet not found: {label}"));
    let count = line[prefix.len()..].split(')').next().unwrap().parse().unwrap();
    let names = line.split('`').skip(1).step_by(2).map(String::from).collect();
    (count, names)
}

/// Top-level `pub fn` names in one source file.
fn top_level_fns(rel: &str) -> BTreeSet<String> {
    let text = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)).unwrap();
    text.lines().filter_map(|l| l.strip_prefix("pub fn ")).map(ident_at).collect()
}

/// `pub struct` names containing "Pivot", across `src/`, that are not streaming indicators
/// (those are counted as indicators, for example `PeriodPivotPoints`).
fn pivot_types() -> BTreeSet<String> {
    let streaming = streaming_types();
    let mut files = Vec::new();
    rust_sources(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
    let mut out = BTreeSet::new();
    for f in files {
        for line in fs::read_to_string(f).unwrap().lines() {
            if let Some(rest) = line.trim_start().strip_prefix("pub struct ") {
                let name = ident_at(rest);
                if name.contains("Pivot") && !streaming.contains(&name) {
                    out.insert(name);
                }
            }
        }
    }
    out
}

#[test]
fn readme_helper_lists_and_counts_match_code() {
    let groups = [
        ("Price transform functions", top_level_fns("src/helpers/price.rs")),
        ("Signal helper functions", top_level_fns("src/helpers/logic.rs")),
        ("Pivot point types", pivot_types()),
    ];
    let mut total = readme_indicator_count();
    for (label, in_code) in &groups {
        let (count, listed) = readme_bullet(label);
        assert_eq!(&listed, in_code, "README list for '{label}' differs from the code");
        assert_eq!(count, in_code.len(), "README bullet count for '{label}'");
        assert_eq!(readme_row(label), in_code.len(), "README table row for '{label}'");
        total += in_code.len();
    }
    assert_eq!(readme_row("**Total**"), total, "README library total");
}
