//! Golden parity tests for hashing, quantizers and angle helpers.

mod common;

use common::*;
use p6_math::angle::{axial_difference, carrier_to_tangent, theta_to_bin};
use p6_math::hash::{
    hash_128, hash_64, hash_64_signed, serialize_bytes, serialize_float, serialize_i64,
    serialize_set, serialize_tuple, serialize_u64, serialize_value, HashValue,
};
use p6_math::quantize::{q_linear, q_linear_safe, q_signed, q_unsigned, MAX_BINS};
use p6_math::MathError;
use serde_json::Value as Json;

fn hash_value(spec: &Json) -> HashValue {
    match spec["kind"].as_str().unwrap() {
        "bool" => HashValue::Bool(spec["value"].as_bool().unwrap()),
        "int" => HashValue::Int(spec["value"].as_i64().unwrap()),
        "float" => HashValue::Float(spec["value"].as_f64().unwrap()),
        "str" => HashValue::Str(spec["value"].as_str().unwrap().to_string()),
        "bytes" => HashValue::Bytes(hex(&spec["value"])),
        "tuple" => HashValue::Tuple(
            spec["value"]
                .as_array()
                .unwrap()
                .iter()
                .map(hash_value)
                .collect(),
        ),
        "list" => HashValue::List(
            spec["value"]
                .as_array()
                .unwrap()
                .iter()
                .map(hash_value)
                .collect(),
        ),
        "set" => HashValue::Set(
            spec["value"]
                .as_array()
                .unwrap()
                .iter()
                .map(hash_value)
                .collect(),
        ),
        "none" => HashValue::None,
        other => panic!("unhandled value kind {other}"),
    }
}

#[test]
fn serialization_matches_python() {
    let snap = snapshot();
    let h = &snap["hashing"];

    for case in h["serialize_int"].as_array().unwrap() {
        let expected = case["hex"].as_str().unwrap();
        let bytes = if let Some(i) = case["x"].as_i64() {
            serialize_i64(i)
        } else {
            serialize_u64(case["x"].as_u64().unwrap())
        };
        assert_eq!(to_hex(&bytes), expected, "serialize_int({})", case["x"]);
    }

    for case in h["serialize_float"].as_array().unwrap() {
        let x = case["x"].as_f64().unwrap();
        let bytes = serialize_float(x).expect("finite float");
        assert_eq!(to_hex(&bytes), case["hex"].as_str().unwrap(), "float {x}");
    }

    for case in h["serialize_bytes"].as_array().unwrap() {
        let input = hex(&case["in"]);
        let bytes = serialize_bytes(&input);
        assert_eq!(
            to_hex(&bytes),
            case["out"].as_str().unwrap(),
            "bytes {}",
            case["in"]
        );
    }

    for case in h["serialize_tuple"].as_array().unwrap() {
        let elems: Vec<Vec<u8>> = case["in"].as_array().unwrap().iter().map(hex).collect();
        assert_eq!(
            to_hex(&serialize_tuple(&elems)),
            case["out"].as_str().unwrap()
        );
    }

    for case in h["serialize_set"].as_array().unwrap() {
        let elems: Vec<Vec<u8>> = case["in"].as_array().unwrap().iter().map(hex).collect();
        assert_eq!(to_hex(&serialize_set(elems)), case["out"].as_str().unwrap());
    }

    for case in h["serialize_value"].as_array().unwrap() {
        let value = hash_value(&case["spec"]);
        let bytes = serialize_value(&value).expect("valid value");
        assert_eq!(
            to_hex(&bytes),
            case["hex"].as_str().unwrap(),
            "value {}",
            case["spec"]
        );
    }

    for case in h["hashes"].as_array().unwrap() {
        let data = hex(&case["data"]);
        assert_eq!(hash_64(&data), case["hash64"].as_u64().unwrap());
        assert_eq!(
            hash_64_signed(&data),
            case["signed"].as_i64().unwrap(),
            "signed hash of {}",
            case["data"]
        );
        assert_eq!(to_hex(&hash_128(&data)), case["hash128"].as_str().unwrap());
    }
}

#[test]
fn hashing_rejects_invalid_floats() {
    assert!(matches!(
        serialize_float(f64::NAN),
        Err(MathError::NonFiniteFloat(_))
    ));
    assert!(matches!(
        serialize_float(f64::INFINITY),
        Err(MathError::NonFiniteFloat(_))
    ));
    assert!(matches!(
        serialize_float(1e30),
        Err(MathError::FloatOutOfRange(_))
    ));
    assert_eq!(
        serialize_float(-0.0).unwrap(),
        serialize_i64(0),
        "-0.0 hashes as zero"
    );
    assert_eq!(
        serialize_value(&HashValue::Prehashed(vec![1, 2, 3])).unwrap(),
        vec![1, 2, 3]
    );
}

#[test]
fn quantizers_match_python() {
    let snap = snapshot();
    let q = &snap["quantize"];

    for case in q["q_linear"].as_array().unwrap() {
        let out = q_linear(
            case["value"].as_f64().unwrap(),
            case["n_bins"].as_u64().unwrap() as u32,
            case["lo"].as_f64().unwrap(),
            case["hi"].as_f64().unwrap(),
        )
        .unwrap();
        assert_eq!(
            u64::from(out),
            case["out"].as_u64().unwrap(),
            "q_linear({})",
            case
        );
    }

    for case in q["q_unsigned"].as_array().unwrap() {
        let out = q_unsigned(
            case["value"].as_f64().unwrap(),
            case["step"].as_f64().unwrap(),
            case["max_bins"].as_u64().unwrap() as u32,
        )
        .unwrap();
        assert_eq!(
            u64::from(out),
            case["out"].as_u64().unwrap(),
            "q_unsigned({})",
            case
        );
    }

    for case in q["q_signed"].as_array().unwrap() {
        let out = q_signed(
            case["value"].as_f64().unwrap(),
            case["max_bins"].as_u64().unwrap() as u32,
        )
        .unwrap();
        assert_eq!(
            u64::from(out),
            case["out"].as_u64().unwrap(),
            "q_signed({})",
            case
        );
    }

    for case in q["q_linear_safe"].as_array().unwrap() {
        let out = q_linear_safe(
            case["value"].as_f64().unwrap(),
            case["n_bins"].as_u64().unwrap() as u32,
            case["lo"].as_f64().unwrap(),
            case["hi"].as_f64().unwrap(),
        )
        .unwrap();
        assert_eq!(
            u64::from(out),
            case["out"].as_u64().unwrap(),
            "q_linear_safe({})",
            case
        );
    }
}

#[test]
fn quantizers_reject_invalid_inputs() {
    assert_eq!(q_linear(0.5, 0, 0.0, 1.0), Err(MathError::ZeroBins));
    assert!(matches!(
        q_linear(f64::NAN, 4, 0.0, 1.0),
        Err(MathError::NonFiniteQuantize(_))
    ));
    assert_eq!(
        q_linear(0.5, 4, 1.0, 1.0),
        Err(MathError::InvalidRange { lo: 1.0, hi: 1.0 })
    );
    assert_eq!(
        q_linear(0.5, 4, 2.0, 1.0),
        Err(MathError::InvalidRange { lo: 2.0, hi: 1.0 })
    );
    assert!(matches!(
        q_linear(0.5, 4, f64::NAN, 1.0),
        Err(MathError::InvalidRange { .. })
    ));
    assert_eq!(
        q_unsigned(1.0, 0.0, 20),
        Err(MathError::NonPositiveStep(0.0))
    );
    assert_eq!(
        q_unsigned(1.0, -1.0, 20),
        Err(MathError::NonPositiveStep(-1.0))
    );
    assert!(matches!(
        q_unsigned(f64::INFINITY, 1.0, 20),
        Err(MathError::NonFiniteQuantize(_))
    ));
    assert_eq!(q_signed(0.0, 0), Err(MathError::ZeroBins));
    assert!(matches!(
        q_signed(f64::NAN, 4),
        Err(MathError::NonFiniteQuantize(_))
    ));
    assert_eq!(MAX_BINS, 20);
}

#[test]
fn angle_helpers_match_python() {
    let snap = snapshot();
    let a = &snap["angle"];

    for case in a["aang"].as_array().unwrap() {
        let got = axial_difference(case["a"].as_f64().unwrap(), case["b"].as_f64().unwrap());
        assert_close(got, case["out"].as_f64().unwrap(), "aang");
    }

    for case in a["carrier_to_tangent"].as_array().unwrap() {
        let got = carrier_to_tangent(case["theta"].as_f64().unwrap());
        assert_close(got, case["out"].as_f64().unwrap(), "carrier_to_tangent");
    }

    for case in a["theta_to_bin"].as_array().unwrap() {
        let got = theta_to_bin(
            case["it"].as_u64().unwrap() as u32,
            case["nt"].as_u64().unwrap() as u32,
            case["n_theta"].as_u64().unwrap() as u32,
        )
        .unwrap();
        assert_close(got, case["out"].as_f64().unwrap(), "theta_to_bin");
    }

    assert_eq!(theta_to_bin(1, 0, 24), Err(MathError::ZeroDivisor));
}
