//! Golden parity tests for the config layer against the live Python values.
//!
//! `fixtures/python_params_snapshot.json` was exported read-only from
//! `parameters/_text.py` and `core/keypoint_classes.py`. Every test here
//! checks the Rust `Config` against that snapshot.

use std::collections::{BTreeMap, BTreeSet};

use p6_core::config::*;
use serde_json::Value;

const DEFAULTS_TOML: &str = include_str!("../src/config/defaults.toml");
const SNAPSHOT_JSON: &str = include_str!("fixtures/python_params_snapshot.json");

fn snapshot() -> Value {
    serde_json::from_str(SNAPSHOT_JSON).expect("snapshot JSON parses")
}

/// One leaf per parameter field: `params.<section>.<field>`.
/// Nested value structs (depth trust, log-odds weights) stay whole values, as
/// they map to one Python dict parameter.
fn flatten_param_leaves<'a>(params: &'a Value, prefix: &str, out: &mut Vec<(String, &'a Value)>) {
    for (section, fields) in params.as_object().expect("params is an object") {
        let fields = fields
            .as_object()
            .unwrap_or_else(|| panic!("section {section} is not a table"));
        for (field, value) in fields {
            out.push((format!("{prefix}{section}.{field}"), value));
        }
    }
}

fn approx_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => match (x.as_f64(), y.as_f64()) {
            (Some(x), Some(y)) => (x - y).abs() <= 1e-12,
            _ => false,
        },
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| approx_eq(a, b))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(key, value)| y.get(key).is_some_and(|other| approx_eq(value, other)))
        }
        _ => a == b,
    }
}

#[test]
fn defaults_load_and_deny_unknown_fields() {
    let cfg = Config::load_default();
    assert_eq!(cfg.keypoint_profile, KeypointProfile::Disabled);
    assert!(cfg.params.activation.epsilon > 0.0);

    let root_typo = format!("{DEFAULTS_TOML}\nunknown_root_knob = 1\n");
    let err = Config::from_toml_str(&root_typo).unwrap_err().to_string();
    assert!(
        err.contains("unknown field") && err.contains("unknown_root_knob"),
        "{err}"
    );

    let section_typo = DEFAULTS_TOML.replacen(
        "[params.activation]\n",
        "[params.activation]\ntypo_knob = 1.0\n",
        1,
    );
    assert_ne!(section_typo, DEFAULTS_TOML);
    let err = Config::from_toml_str(&section_typo)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("unknown field") && err.contains("typo_knob"),
        "{err}"
    );
}

#[test]
fn enum_typos_are_rejected_and_aliases_accepted() {
    let bad = DEFAULTS_TOML.replacen(
        "similarity_mode = \"gaussian\"",
        "similarity_mode = \"gaussiann\"",
        1,
    );
    assert_ne!(bad, DEFAULTS_TOML);
    let err = Config::from_toml_str(&bad).unwrap_err().to_string();
    assert!(err.contains("unknown variant"), "{err}");

    let lstar = DEFAULTS_TOML.replacen("grey_form = \"linear\"", "grey_form = \"l*\"", 1);
    assert_ne!(lstar, DEFAULTS_TOML);
    let cfg = Config::from_toml_str(&lstar).unwrap();
    assert_eq!(cfg.params.colour.grey_form, GreyForm::Lstar);
}

#[test]
fn every_python_parameter_matches_rust_config() {
    let cfg = Config::load_default();
    let params_json = serde_json::to_value(&cfg.params).unwrap();
    let mut leaves = Vec::new();
    flatten_param_leaves(&params_json, "", &mut leaves);
    let mut by_name: BTreeMap<String, &Value> = BTreeMap::new();
    for (path, value) in &leaves {
        let leaf_name = path.rsplit('.').next().unwrap().to_lowercase();
        assert!(
            by_name.insert(leaf_name, value).is_none(),
            "duplicate leaf field name at {path}"
        );
    }
    assert_eq!(leaves.len(), 292, "expected 292 packed parameters");

    let snap = snapshot();
    let python = snap["params"].as_object().unwrap();
    assert_eq!(python.len(), 294);

    let mut used = BTreeSet::new();
    for (py_name, meta) in python {
        if matches!(
            py_name.as_str(),
            "KP_GRADED_SIMILARITY" | "KP_GRADED_VARIANT"
        ) {
            continue;
        }
        let rust_name = py_name.to_lowercase();
        let rust_value: &Value = by_name
            .get(&rust_name)
            .copied()
            .unwrap_or_else(|| panic!("missing Rust parameter for {py_name}"));
        let py_value = &meta["value"];
        match meta["py_type"].as_str().unwrap() {
            "bool" => assert_eq!(rust_value.as_bool(), py_value.as_bool(), "{py_name}"),
            "int" => assert_eq!(rust_value.as_i64(), py_value.as_i64(), "{py_name}"),
            "float" => {
                let rust_f = rust_value
                    .as_f64()
                    .unwrap_or_else(|| panic!("{py_name}: Rust value is not a number"));
                let py_f = py_value.as_f64().unwrap();
                assert!(
                    (rust_f - py_f).abs() <= 1e-12,
                    "{py_name}: rust {rust_f} vs python {py_f}"
                );
            }
            "str" | "list" | "tuple" | "dict" => assert!(
                approx_eq(rust_value, py_value),
                "{py_name}: rust {rust_value} vs python {py_value}"
            ),
            other => panic!("unhandled Python type {other} for {py_name}"),
        }
        used.insert(rust_name);
    }
    assert_eq!(
        used.len(),
        by_name.len(),
        "Rust config has parameters absent from the Python snapshot"
    );
    assert_eq!(used.len(), 292);
}

#[test]
fn collapsed_keypoint_flag_matches_profile() {
    let cfg = Config::load_default();
    let snap = snapshot();
    let python = &snap["params"];
    let py_active = python["KP_GRADED_SIMILARITY"]["value"].as_bool().unwrap();
    let py_variant = python["KP_GRADED_VARIANT"]["value"].as_str().unwrap();

    assert_eq!(cfg.keypoint_profile.is_active(), py_active);
    assert!(!py_active, "Python default changed: update defaults.toml");
    assert_eq!(cfg.keypoint_profile, KeypointProfile::Disabled);
    assert_eq!(
        KeypointProfile::from_name(py_variant).map(KeypointProfile::name),
        Some(py_variant)
    );
}

#[test]
fn keypoint_profile_specs_match_python() {
    let snap = snapshot();
    let kc = &snap["keypoint_classes"];
    let classes: Vec<&str> = kc["classes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(KEYPOINT_CLASSES.to_vec(), classes);

    assert_eq!(KeypointProfile::Disabled.name(), "disabled");
    assert!(KeypointProfile::Disabled.spec().is_none());

    let variants = kc["variants"].as_object().unwrap();
    assert_eq!(variants.len(), 2);
    for profile in [KeypointProfile::Narrow, KeypointProfile::Wide] {
        let name = profile.name();
        let expected = &variants[name];
        assert!(profile.is_active());
        let spec = profile.spec().expect("active profile has a spec");
        for slot in 0..KEYPOINT_SLOTS {
            let range = expected["ranges"][slot].as_f64().unwrap();
            let weight = expected["weights"][slot].as_f64().unwrap();
            assert!(
                (spec.ranges[slot] - range).abs() <= 1e-12,
                "{name} range {slot}"
            );
            assert!(
                (spec.weights[slot] - weight).abs() <= 1e-12,
                "{name} weight {slot}"
            );
        }
        let cycle = expected["cycle"].as_object().unwrap();
        assert_eq!(cycle.len(), 1);
        assert_eq!(
            spec.circular_cycle,
            Some((0, cycle["0"].as_u64().unwrap() as u32))
        );
        assert_eq!(spec.note, expected["note"].as_str().unwrap());
    }
}

#[test]
fn keypoint_population_specs_match_python() {
    let snap = snapshot();
    let kc = &snap["keypoint_classes"];
    let specs = kc["population_specs"].as_object().unwrap();
    assert_eq!(specs.len(), KeypointPopulationVariant::ALL.len());

    for (name, axes) in specs {
        let variant = KeypointPopulationVariant::from_name(name).expect("known variant");
        assert_eq!(variant.name(), name);
        let axes = axes.as_array().unwrap();
        assert_eq!(axes.len(), 3);
        for (expected, axis) in axes.iter().zip(variant.spec()) {
            let e = expected.as_array().unwrap();
            assert_eq!(axis.name, e[0].as_str().unwrap());
            assert_eq!(u64::from(axis.n_bins), e[1].as_u64().unwrap());
            assert_eq!(axis.circular, e[2].as_bool().unwrap());
            assert!((axis.sigma_bins - e[3].as_f64().unwrap()).abs() <= 1e-12);
            assert!((axis.weight - e[4].as_f64().unwrap()).abs() <= 1e-12);
        }
    }

    let default_name = kc["population_default"].as_str().unwrap();
    let cfg = Config::load_default();
    assert_eq!(
        cfg.params.keypoint.kp_graded_pop_variant,
        KeypointPopulationVariant::from_name(default_name).unwrap()
    );
}

#[test]
fn digest_is_deterministic_and_roundtrips_through_json() {
    let a = Config::load_default();
    let b = Config::load_default();
    assert_eq!(a, b);
    assert_eq!(a.digest(), b.digest());
    assert_eq!(a.digest().len(), 64);
    assert!(a
        .digest()
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    assert_eq!(a.canonical_json(), b.canonical_json());

    let json = serde_json::to_string(&a).unwrap();
    let back: Config = serde_json::from_str(&json).unwrap();
    assert_eq!(back, a);
    assert_eq!(back.digest(), a.digest());

    let pretty = serde_json::to_string_pretty(&a).unwrap();
    let back: Config = serde_json::from_str(&pretty).unwrap();
    assert_eq!(back, a);
    assert_eq!(back.digest(), a.digest());
}

#[test]
fn negative_zero_is_folded_onto_zero() {
    let zero_toml = DEFAULTS_TOML.replacen("epsilon = 1e-09", "epsilon = 0.0", 1);
    let negative_toml = DEFAULTS_TOML.replacen("epsilon = 1e-09", "epsilon = -0.0", 1);
    assert_ne!(zero_toml, DEFAULTS_TOML);
    assert_ne!(negative_toml, DEFAULTS_TOML);

    let zero = Config::from_toml_str(&zero_toml).unwrap();
    let negative = Config::from_toml_str(&negative_toml).unwrap();
    assert!(negative.params.activation.epsilon.is_sign_negative());
    assert_eq!(zero.digest(), negative.digest());
    assert_ne!(zero.digest(), Config::load_default().digest());
    assert!(negative.canonical_json().contains("\"epsilon\":0.0"));
    assert!(!negative.canonical_json().contains("-0.0"));
}

#[test]
fn keypoint_profile_changes_digest() {
    let base = Config::load_default();
    let mut narrow = base.clone();
    narrow.keypoint_profile = KeypointProfile::Narrow;
    let mut wide = base.clone();
    wide.keypoint_profile = KeypointProfile::Wide;
    let digests: BTreeSet<String> = [base.digest(), narrow.digest(), wide.digest()]
        .into_iter()
        .collect();
    assert_eq!(digests.len(), 3);
}

#[test]
fn every_parameter_contributes_to_digest() {
    let base = Config::load_default();
    let base_digest = base.digest();
    let root = serde_json::to_value(&base).unwrap();
    let mut leaves = vec![("keypoint_profile".to_string(), &root["keypoint_profile"])];
    flatten_param_leaves(&root["params"], "params.", &mut leaves);
    assert_eq!(leaves.len(), 293, "expected 292 params + keypoint_profile");

    for (path, _) in &leaves {
        let key = path.rsplit('.').next().unwrap();
        let mut mutated = root.clone();
        mutate_leaf(navigate_mut(&mut mutated, path), key);
        let changed: Config = serde_json::from_value(mutated)
            .unwrap_or_else(|err| panic!("mutating {path} gave an invalid config: {err}"));
        assert_ne!(changed, base, "mutation of {path} did not change the value");
        assert_ne!(
            changed.digest(),
            base_digest,
            "mutation of {path} did not change the digest"
        );
    }
}

fn navigate_mut<'a>(root: &'a mut Value, path: &str) -> &'a mut Value {
    let mut current = root;
    for part in path.split('.') {
        current = current
            .get_mut(part)
            .unwrap_or_else(|| panic!("missing path {path}"));
    }
    current
}

fn mutate_leaf(node: &mut Value, key: &str) {
    match node {
        Value::Bool(flag) => *flag = !*flag,
        Value::Number(number) => {
            if let Some(i) = number.as_i64() {
                *node = Value::from(i + 1);
            } else if let Some(u) = number.as_u64() {
                *node = Value::from(u + 1);
            } else {
                let f = number.as_f64().expect("number leaf");
                *node = Value::from(f + 0.5);
            }
        }
        Value::String(text) => *text = next_enum_value(key, text),
        Value::Array(items) => match key {
            "viewgraph_drop_classes" => {
                assert!(items.is_empty());
                items.push(Value::from("DroppedClass"));
            }
            "orientation_spine_extra" => {
                items.push(Value::Array(vec![
                    Value::from("Orientation"),
                    Value::from("spine"),
                ]));
            }
            "place_layer_lenses" => {
                let next = if items[0] == "Blob" {
                    "Orientation"
                } else {
                    "Blob"
                };
                items[0] = Value::from(next);
            }
            "bo_surround_probes" => {
                let probe = items[0].as_f64().expect("probe leaf");
                items[0] = Value::from(probe + 0.5);
            }
            other => panic!("unexpected array parameter {other}"),
        },
        Value::Object(fields) => {
            let (name, value) = fields
                .iter_mut()
                .next()
                .unwrap_or_else(|| panic!("empty value struct for {key}"));
            let name = name.clone();
            mutate_leaf(value, &name);
        }
        other => panic!("unexpected leaf kind for {key}: {other}"),
    }
}

fn next_enum_value(key: &str, current: &str) -> String {
    let next = match key {
        "keypoint_profile" => match current {
            "disabled" => "narrow",
            "narrow" => "wide",
            _ => "disabled",
        },
        "similarity_mode" => match current {
            "gaussian" => "linear",
            _ => "gaussian",
        },
        "matcher_pop_dist_agg" => match current {
            "mean" => "min",
            _ => "mean",
        },
        "dense_normaliser" => match current {
            "local" => "local_none",
            "local_none" => "global",
            "global" => "none",
            _ => "local",
        },
        "grey_form" => match current {
            "linear" => "lstar",
            _ => "linear",
        },
        "kp_graded_pop_variant" => match current {
            "theta2-balanced" => "theta1-heavy",
            "theta1-heavy" => "theta1-balanced",
            "theta1-balanced" => "theta2-heavy",
            _ => "theta2-balanced",
        },
        other => panic!("unexpected string parameter {other}"),
    };
    next.to_string()
}
