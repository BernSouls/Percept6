//! Shared helpers for the p6-math parity tests.
#![allow(dead_code)]

use p6_math::population::{AxisUnit, PopAxis};
use serde_json::Value;

pub const SNAPSHOT: &str = include_str!("../fixtures/python_math_snapshot.json");

pub fn snapshot() -> Value {
    serde_json::from_str(SNAPSHOT).expect("math snapshot parses")
}

pub fn pop_axis(v: &Value) -> PopAxis {
    PopAxis::new(
        v["name"].as_str().unwrap(),
        v["n_bins"].as_u64().unwrap() as u32,
        v["circular"].as_bool().unwrap(),
        v["sigma_bins"].as_f64().unwrap(),
        v["weight"].as_f64().unwrap(),
    )
    .expect("valid PopAxis")
}

pub fn axis_unit(v: &Value) -> AxisUnit {
    let mut unit = AxisUnit::new(
        v["name"].as_str().unwrap(),
        v["n_bins"].as_u64().unwrap() as u32,
        v["lo"].as_f64().unwrap(),
        v["hi"].as_f64().unwrap(),
        v["circular"].as_bool().unwrap(),
    );
    unit = unit.with_weight(v["weight"].as_f64().unwrap());
    if v["quantiser"].as_str() == Some("lookup_key") {
        unit = unit.lookup_key();
    }
    unit
}

pub fn hex(v: &Value) -> Vec<u8> {
    let text = v.as_str().expect("hex string");
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex pair"))
        .collect()
}

pub fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn vec_f64(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array of numbers")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

pub fn matrix_f64(v: &Value) -> Vec<Vec<f64>> {
    v.as_array().expect("matrix").iter().map(vec_f64).collect()
}

pub fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "{label}: rust {actual} vs python {expected}"
    );
}

pub fn assert_vec_close(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 1e-12,
            "{label}[{i}]: rust {a} vs python {e}"
        );
    }
}
