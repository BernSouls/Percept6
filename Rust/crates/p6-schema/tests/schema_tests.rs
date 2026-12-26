//! Golden parity tests for `p6-schema` against the live Python core.

use std::collections::{BTreeMap, BTreeSet};

use p6_core::config::{KeypointPopulationVariant, KeypointProfile};
use p6_core::Config;
use p6_math::population::{AxisUnit, PopAxis};
use p6_model::{EdgeCategory, EdgeKey, EdgeType, NodeId, TypedSignature};
use p6_schema::*;
use serde_json::Value;

fn snapshot() -> Value {
    serde_json::from_str(include_str!("fixtures/python_schema_snapshot.json"))
        .expect("schema fixture must be valid JSON")
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    if a.is_nan() || b.is_nan() {
        return a.is_nan() && b.is_nan();
    }
    (a - b).abs() <= tol
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        close(actual, expected, tol),
        "{label}: actual {actual} != expected {expected} (tol {tol})"
    );
}

fn assert_vec_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_close(*a, *b, tol, &format!("{label}[{index}]"));
    }
}

fn assert_pop_close(actual: &[Vec<f64>], expected: &[Vec<f64>], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: axis count");
    for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_vec_close(a, b, tol, &format!("{label}[{index}]"));
    }
}

fn string_vec(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_str().unwrap().to_string())
        .collect()
}

fn f64_vec(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_f64().unwrap())
        .collect()
}

fn opt_f64(value: &Value) -> Option<f64> {
    if value.is_null() {
        None
    } else {
        Some(value.as_f64().unwrap())
    }
}

fn parse_slot_spec(value: &Value) -> SlotSpec {
    serde_json::from_value(value.clone()).expect("slot spec")
}

fn parse_pop_axis(value: &Value) -> PopAxis {
    serde_json::from_value(value.clone()).expect("pop axis")
}

fn parse_axis_unit(value: &Value) -> AxisUnit {
    serde_json::from_value(value.clone()).expect("axis unit")
}

fn parse_schema(value: &Value) -> ClassSchema {
    serde_json::from_value(value.clone()).expect("class schema")
}

fn parse_edge_params(value: &Value) -> EdgeParams {
    serde_json::from_value(value.clone()).expect("edge params")
}

fn parse_mixture(value: &Value) -> EdgeParamsMixture {
    serde_json::from_value(value.clone()).expect("edge mixture")
}

fn values_map(value: &Value) -> BTreeMap<String, Option<f64>> {
    value
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, entry)| (key.clone(), entry.as_f64()))
        .collect()
}

fn edge_params_close(actual: &EdgeParams, expected: &EdgeParams, label: &str) {
    assert_eq!(actual.class_, expected.class_, "{label}: class_");
    assert_vec_close(
        &actual.quantized,
        &expected.quantized,
        1.0e-10,
        &format!("{label}: quantized"),
    );
    assert_eq!(actual.sign, expected.sign, "{label}: sign");
    assert_close(
        actual.confidence,
        expected.confidence,
        1.0e-12,
        &format!("{label}: confidence"),
    );
    assert_eq!(
        actual.identity_slots, expected.identity_slots,
        "{label}: identity_slots"
    );
    assert_pop_close(
        &actual.population,
        &expected.population,
        1.0e-10,
        &format!("{label}: population"),
    );
    assert_eq!(actual.ontology, expected.ontology, "{label}: ontology");
    assert_eq!(
        actual.provenance, expected.provenance,
        "{label}: provenance"
    );
    assert_eq!(actual.origin, expected.origin, "{label}: origin");
    match (actual.ordinal, expected.ordinal) {
        (None, None) => {}
        (Some(a), Some(b)) => assert_close(a, b, 1.0e-12, &format!("{label}: ordinal")),
        other => panic!("{label}: ordinal mismatch {other:?}"),
    }
}

fn mixture_close(actual: &EdgeParamsMixture, expected: &EdgeParamsMixture, label: &str) {
    assert_eq!(
        actual.protos.len(),
        expected.protos.len(),
        "{label}: protos"
    );
    for (index, (a, b)) in actual.protos.iter().zip(&expected.protos).enumerate() {
        edge_params_close(a, b, &format!("{label}.proto[{index}]"));
    }
    assert_vec_close(
        &actual.mass,
        &expected.mass,
        1.0e-10,
        &format!("{label}: mass"),
    );
    assert_eq!(actual.t_last, expected.t_last, "{label}: t_last");
}

fn parse_edge_slot(value: &Value) -> EdgeSlot {
    let domain = match value["domain"].as_str().unwrap() {
        "linear" => EdgeSlotDomain::Linear,
        "circular" => EdgeSlotDomain::Circular,
        "ordinal" => EdgeSlotDomain::Ordinal,
        "categorical" => EdgeSlotDomain::Categorical,
        other => panic!("unknown domain {other}"),
    };
    let reversal = match &value["reversal"] {
        Value::String(text) => match text.as_str() {
            "same" => EdgeReversal::Same,
            "reflect_linear" => EdgeReversal::ReflectLinear,
            "reflect_circular" => EdgeReversal::ReflectCircular,
            other => panic!("unknown reversal {other}"),
        },
        Value::Array(parts) => {
            let kind = parts[0].as_str().unwrap();
            let argument = parts[1].as_i64().unwrap();
            match kind {
                "swap" => EdgeReversal::Swap(argument as usize),
                "rotate" => EdgeReversal::Rotate(argument as i32),
                other => panic!("unknown reversal kind {other}"),
            }
        }
        other => panic!("bad reversal payload {other}"),
    };
    EdgeSlot {
        tag: value["tag"].as_str().unwrap().to_string(),
        domain,
        n_bins: value["n_bins"].as_f64().unwrap(),
        reversal,
        is_identity: value["is_identity"].as_bool().unwrap(),
    }
}

fn parse_cycles(value: &Value) -> BTreeMap<usize, i64> {
    value
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, entry)| (key.parse::<usize>().unwrap(), entry.as_i64().unwrap()))
        .collect()
}

fn parse_rotation(value: &Value) -> BTreeMap<usize, i32> {
    value
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, entry)| {
            (
                key.parse::<usize>().unwrap(),
                entry.as_i64().unwrap() as i32,
            )
        })
        .collect()
}

#[test]
fn lens_schemas_and_registry_match_python() {
    let snap = snapshot();
    let config = Config::load_default();
    let expected_classes = string_vec(&snap["registered_classes"]);
    assert_eq!(registered_classes(&config), expected_classes);

    let schemas = snap["schemas"].as_object().unwrap();
    assert_eq!(schemas.len(), expected_classes.len());
    for (name, payload) in schemas {
        let expected = parse_schema(payload);
        let actual = schema_of(name, &config);
        assert_eq!(actual, expected, "schema mismatch for {name}");
        assert!(
            actual.problems().is_empty(),
            "{name}: structural problems {:?}",
            actual.problems()
        );
        assert_eq!(actual.slot_count(), expected.slot_count());
        assert_eq!(actual.graded_subset(), expected.graded_subset());
        assert_eq!(actual.bins(), expected.bins());
        assert_eq!(actual.circular(), expected.circular());
        assert_eq!(actual.n_axes(), expected.n_axes());
        let _ = actual.range_notes();
    }

    assert!(snap["registry_drift"].as_object().unwrap().is_empty());
    let mut drift = BTreeMap::new();
    for name in registered_classes(&config) {
        let problems = schema_of(&name, &config).problems();
        if !problems.is_empty() {
            drift.insert(name, problems);
        }
    }
    assert!(drift.is_empty(), "registry drift: {drift:?}");

    assert!(snap["underived"].as_object().unwrap().is_empty());
    let mut underived = BTreeMap::new();
    for name in registered_classes(&config) {
        if bins_only_reason(&name).is_some()
            || not_population_reason(&name).is_some()
            || get_population_axes(&name, &config).is_some()
        {
            continue;
        }
        underived.insert(
            name.clone(),
            underived_reason(&name)
                .unwrap_or("no slot declaration in core/slots.py")
                .to_string(),
        );
    }
    assert!(underived.is_empty(), "underived axes: {underived:?}");

    let bins_only = snap["bins_only"].as_object().unwrap();
    let not_populations = snap["not_populations"].as_object().unwrap();
    for name in registered_classes(&config) {
        assert_eq!(
            bins_only_reason(&name),
            bins_only.get(&name).map(|value| value.as_str().unwrap())
        );
        assert_eq!(
            not_population_reason(&name),
            not_populations
                .get(&name)
                .map(|value| value.as_str().unwrap())
        );
    }
    let graded_subsets = snap["graded_subsets"].as_object().unwrap();
    for (name, payload) in graded_subsets {
        let expected: Vec<usize> = payload
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(schema_of(name, &config).graded_subset(), expected);
    }

    for (name, payload) in snap["slot_weights"].as_object().unwrap() {
        let expected = f64_vec(payload);
        let actual = get_slot_weights(name, None, None, &config).unwrap();
        assert_vec_close(&actual, &expected, 0.0, &format!("weights {name}"));
        let resolved = resolve_slot_weights(name, actual.len(), None, &config).unwrap();
        assert_vec_close(&resolved, &expected, 0.0, &format!("resolved {name}"));
    }
}

#[test]
fn slot_names_and_accessors_match_python() {
    let snap = snapshot();
    let config = Config::load_default();
    for (class_name, payload) in snap["slot_names"].as_object().unwrap() {
        let expected = string_vec(payload);
        assert_eq!(slot_names(class_name), expected, "slot names {class_name}");
        assert_eq!(has_slot_names(class_name), !expected.is_empty());
        for (index, name) in expected.iter().enumerate() {
            assert_eq!(slot_index(class_name, name).unwrap(), index);
        }
        assert!(matches!(
            slot_index(class_name, "__missing_slot__"),
            Err(SchemaError::UnknownSlot { .. }) | Err(SchemaError::NoSlotNames(_))
        ));
    }
    assert_eq!(
        slot_index("__unknown_class__", "theta"),
        Err(SchemaError::NoSlotNames("__unknown_class__".to_string()))
    );

    for case in snap["slot_access"].as_array().unwrap() {
        let class_name = case["class"].as_str().unwrap();
        let quantized = f64_vec(&case["quantized"]);
        let sig = TypedSignature::canonical(class_name, "", quantized.clone());
        assert_eq!(
            slot_index(class_name, case["first"].as_str().unwrap()).unwrap() as i64,
            case["index_first"].as_i64().unwrap()
        );
        assert_eq!(
            slot_index(class_name, case["last"].as_str().unwrap()).unwrap() as i64,
            case["index_last"].as_i64().unwrap()
        );
        let first = case["first"].as_str().unwrap();
        let last = case["last"].as_str().unwrap();
        let expected_values = f64_vec(&case["values"]);
        let names: Vec<&str> = if first == last && expected_values.len() == 1 {
            vec![first]
        } else {
            vec![first, last]
        };
        let values = slot_values(&sig, class_name, &names).unwrap();
        assert_vec_close(&values, &expected_values, 0.0, "slot_values");
        let slice_names = string_vec(&case["slice_names"]);
        let slice_refs: Vec<&str> = slice_names.iter().map(String::as_str).collect();
        let sliced = slot_slice(&sig, class_name, &slice_refs).unwrap();
        assert_vec_close(&sliced, &f64_vec(&case["slice"]), 0.0, "slot_slice");
        let default_slot = case["value_default_slot"].as_str().unwrap();
        assert_close(
            slot_value(&sig, class_name, default_slot, Some(7.5)).unwrap(),
            case["value_default"].as_f64().unwrap(),
            1.0e-12,
            "slot_value default",
        );
    }

    let short = TypedSignature::canonical("COLOR", "", vec![1.0]);
    assert_eq!(
        slot_value(&short, "COLOR", "hue", None),
        Err(SchemaError::SlotOutOfRange {
            class: "COLOR".to_string(),
            slot: "hue".to_string(),
            index: 4,
            got: 1,
        })
    );
    assert_eq!(
        slot_index("COLOR", "__nope__"),
        Err(SchemaError::UnknownSlot {
            class: "COLOR".to_string(),
            slot: "__nope__".to_string(),
        })
    );
    let _ = slot_specs("COLOR", &config);
}

#[test]
fn class_slot_rules_and_orientation_match_python() {
    let snap = snapshot();
    let config = Config::load_default();
    for case in snap["class_slot_rules"].as_array().unwrap() {
        let class_name = case["class"].as_str().unwrap();
        let sig_a = TypedSignature::canonical(class_name, "", f64_vec(&case["qa"]));
        let sig_b = TypedSignature::canonical(class_name, "", f64_vec(&case["qb"]));
        let actual = class_slot_distance(
            class_name,
            case["index"].as_u64().unwrap() as usize,
            case["a"].as_f64().unwrap(),
            case["b"].as_f64().unwrap(),
            &sig_a,
            &sig_b,
        );
        match opt_f64(&case["result"]) {
            None => assert!(actual.is_none()),
            Some(expected) => assert_close(actual.unwrap(), expected, 1.0e-12, "class slot rule"),
        }
    }
    let _ = class_slot_distance(
        "COLOR",
        0,
        0.0,
        1.0,
        &TypedSignature::canonical("COLOR", "", vec![]),
        &TypedSignature::canonical("COLOR", "", vec![]),
    );

    for case in snap["orientation_cases"].as_array().unwrap() {
        let class_name = case["class"].as_str().unwrap();
        let sig = TypedSignature::canonical(class_name, "", f64_vec(&case["quantized"]));
        assert_eq!(
            orientation_class(&sig),
            case["orientation_class"].as_str().unwrap()
        );
        let default = case["default"].as_f64().unwrap();
        assert_close(
            orientation_theta(&sig, default).unwrap(),
            case["theta"].as_f64().unwrap(),
            1.0e-12,
            "orientation_theta",
        );
        let radians = orientation_theta_radians(&sig, default, &config).unwrap_or(default);
        assert_close(
            radians,
            case["theta_radians"].as_f64().unwrap(),
            1.0e-12,
            "orientation_theta_radians",
        );
    }
    assert_eq!(
        ORIENTATION_CLASSES,
        ["ORIENTATION", "ORIENTATION_POL", "ORIENTATION_SEGMENT"]
    );
}

#[test]
fn b1_b4_layouts_match_python() {
    let snap = snapshot();
    for case in snap["b1_b4"].as_array().unwrap() {
        let nt = case["nt"].as_u64().unwrap() as u32;
        let nsf = case["nsf"].as_u64().unwrap() as u32;
        assert_eq!(b1_class_name(nt, nsf), case["b1_class"].as_str().unwrap());
        assert_eq!(b4_class_name(nt, nsf), case["b4_class"].as_str().unwrap());
        assert_eq!(
            compute_b1_arity(nt, nsf) as i64,
            case["b1_arity"].as_i64().unwrap()
        );
        assert_eq!(
            compute_b4_arity(nt, nsf) as i64,
            case["b4_arity"].as_i64().unwrap()
        );
        let b1 = b1_slot_layout(nt, nsf);
        assert_eq!(b1.len(), case["b1"].as_array().unwrap().len());
        for (actual, expected) in b1.iter().zip(case["b1"].as_array().unwrap()) {
            assert_eq!(actual.name, expected[0].as_str().unwrap());
            assert_close(actual.lo, expected[1].as_f64().unwrap(), 0.0, "b1 lo");
            assert_close(actual.hi, expected[2].as_f64().unwrap(), 0.0, "b1 hi");
            match (&actual.period, opt_f64(&expected[3])) {
                (None, None) => {}
                (Some(a), Some(b)) => assert_close(*a, b, 0.0, "b1 period"),
                other => panic!("b1 period mismatch {other:?}"),
            }
            let block = serde_json::to_value(actual.weight_block).unwrap();
            assert_eq!(block.as_str().unwrap(), expected[4].as_str().unwrap());
        }
        let b4 = b4_slot_layout(nt, nsf);
        assert_eq!(b4.len(), case["b4"].as_array().unwrap().len());
        for (actual, expected) in b4.iter().zip(case["b4"].as_array().unwrap()) {
            assert_eq!(actual.name, expected[0].as_str().unwrap());
            assert_close(actual.lo, expected[1].as_f64().unwrap(), 0.0, "b4 lo");
            assert_close(actual.hi, expected[2].as_f64().unwrap(), 0.0, "b4 hi");
            match (&actual.period, opt_f64(&expected[3])) {
                (None, None) => {}
                (Some(a), Some(b)) => assert_close(*a, b, 0.0, "b4 period"),
                other => panic!("b4 period mismatch {other:?}"),
            }
        }
    }
    let layout = b1_slot_layout(12, 5);
    assert_eq!(layout.len(), compute_b1_arity(12, 5));
    assert_eq!(b4_slot_layout(12, 5).len(), compute_b4_arity(12, 5));
}

#[test]
fn keypoint_profiles_and_population_overlays_match_python() {
    let snap = snapshot();
    let base = Config::load_default();
    for variant in ["narrow", "wide"] {
        let profile = match variant {
            "narrow" => KeypointProfile::Narrow,
            "wide" => KeypointProfile::Wide,
            other => panic!("unexpected keypoint variant {other}"),
        };
        let mut config = base.clone();
        config.keypoint_profile = profile;
        config.params.keypoint.kp_graded_population = false;
        let entry = &snap["keypoint"][variant];
        assert_eq!(
            registered_classes(&config),
            string_vec(&entry["registered_classes"])
        );
        for (class_name, payload) in entry["classes"].as_object().unwrap() {
            let expected = parse_schema(&payload["schema"]);
            assert_eq!(schema_of(class_name, &config), expected);
            let weights = f64_vec(&payload["weights"]);
            assert_vec_close(
                &get_slot_weights(class_name, None, None, &config).unwrap(),
                &weights,
                0.0,
                "keypoint weights",
            );
        }
        for (variant_name, class_map) in entry["population_axes"].as_object().unwrap() {
            let population_variant =
                KeypointPopulationVariant::from_name(variant_name).expect("population variant");
            let mut pop_config = config.clone();
            pop_config.params.keypoint.kp_graded_population = true;
            pop_config.params.keypoint.kp_graded_pop_variant = population_variant;
            for (class_name, axes_payload) in class_map.as_object().unwrap() {
                let expected_axes: Vec<PopAxis> =
                    serde_json::from_value(axes_payload.clone()).unwrap();
                let mut expected = parse_schema(&entry["classes"][class_name]["schema"]);
                expected.axes = expected_axes.clone();
                assert_eq!(schema_of(class_name, &pop_config), expected);
                assert_eq!(
                    get_population_axes(class_name, &pop_config),
                    Some(expected_axes)
                );
            }
        }
    }
    let mut disabled = base;
    disabled.keypoint_profile = KeypointProfile::Disabled;
    disabled.params.keypoint.kp_graded_population = true;
    assert!(get_population_axes("Blob", &disabled).is_none());
    assert!(constitutional_ranges("Blob", &disabled).is_none());
    assert!(!registered_classes(&disabled).contains(&"Blob".to_string()));
    assert!(schema_of("Blob", &disabled).problems().is_empty());
}

#[test]
fn population_helpers_match_python() {
    let snap = snapshot();
    let config = Config::load_default();
    for (class_name, payload) in snap["slot_axes"].as_object().unwrap() {
        let expected: Vec<(SlotSpec, PopAxis)> = payload
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| {
                (
                    parse_slot_spec(&entry["slot"]),
                    parse_pop_axis(&entry["axis"]),
                )
            })
            .collect();
        let actual = slot_axes(class_name, &config);
        assert_eq!(
            actual.len(),
            expected.len(),
            "slot_axes length {class_name}"
        );
        for ((slot, axis), (expected_slot, expected_axis)) in actual.iter().zip(&expected) {
            assert_eq!(slot, expected_slot, "slot_axes slot {class_name}");
            assert_eq!(axis, expected_axis, "slot_axes axis {class_name}");
        }
    }
    for (class_name, payload) in snap["population_axis_map"].as_object().unwrap() {
        let expected: Option<Vec<PopAxis>> = if payload.is_null() {
            None
        } else {
            Some(serde_json::from_value(payload.clone()).unwrap())
        };
        assert_eq!(
            get_population_axes(class_name, &config),
            expected,
            "population axes {class_name}"
        );
    }
    for (class_name, payload) in snap["population_axis_map"].as_object().unwrap() {
        if let Some(axes) = serde_json::from_value::<Option<Vec<PopAxis>>>(payload.clone()).unwrap()
        {
            for axis in axes {
                assert_eq!(
                    population_axis(class_name, &axis.name, &config),
                    Some(axis.clone()),
                    "population_axis {class_name}.{}",
                    axis.name
                );
            }
        }
    }

    for case in snap["population_cases"].as_array().unwrap() {
        let class_name = case["class"].as_str().unwrap();
        let values_mid: Vec<Option<f64>> =
            f64_vec(&case["values_mid"]).into_iter().map(Some).collect();
        let pop_mid = population_from_values(class_name, &values_mid, &config);
        assert_pop_close(
            &pop_mid,
            &case["pop_mid"]
                .as_array()
                .unwrap()
                .iter()
                .map(f64_vec)
                .collect::<Vec<_>>(),
            1.0e-10,
            &format!("pop_mid {class_name}"),
        );
        let values_alt: Vec<Option<f64>> = case["values_alt"]
            .as_array()
            .unwrap()
            .iter()
            .map(opt_f64)
            .collect();
        let pop_alt = population_from_values(class_name, &values_alt, &config);
        assert_pop_close(
            &pop_alt,
            &case["pop_alt"]
                .as_array()
                .unwrap()
                .iter()
                .map(f64_vec)
                .collect::<Vec<_>>(),
            1.0e-10,
            &format!("pop_alt {class_name}"),
        );
        let values_oob: Vec<Option<f64>> = case["values_oob"]
            .as_array()
            .unwrap()
            .iter()
            .map(opt_f64)
            .collect();
        let in_span = population_values_in_span(class_name, &values_oob);
        let expected_span: Vec<Option<f64>> = case["in_span"]
            .as_array()
            .unwrap()
            .iter()
            .map(opt_f64)
            .collect();
        assert_eq!(
            in_span.len(),
            expected_span.len(),
            "in_span len {class_name}"
        );
        for (index, (actual, expected)) in in_span.iter().zip(&expected_span).enumerate() {
            match (actual, expected) {
                (None, None) => {}
                (Some(a), Some(b)) => {
                    assert_close(*a, *b, 1.0e-12, &format!("in_span {class_name}[{index}]"))
                }
                other => panic!("in_span mismatch {class_name}[{index}]: {other:?}"),
            }
        }
        for per_slot in case["per_slot"].as_array().unwrap() {
            let slot_name = per_slot["slot"].as_str().unwrap();
            let value = per_slot["value"].as_f64().unwrap();
            let vector = population_for_slot_value(class_name, slot_name, Some(value), &config);
            assert_vec_close(
                &vector,
                &f64_vec(&per_slot["vector"]),
                1.0e-10,
                &format!("slot vector {class_name}.{slot_name}"),
            );
            let none = population_for_slot_value(class_name, slot_name, None, &config);
            assert_vec_close(
                &none,
                &f64_vec(&per_slot["none"]),
                0.0,
                &format!("slot none {class_name}.{slot_name}"),
            );
        }
        let pairs = slot_axes(class_name, &config);
        let mut named = BTreeMap::new();
        for (slot, axis) in &pairs {
            named.insert(
                slot.name.clone(),
                vec![1.0 / f64::from(axis.n_bins); axis.n_bins as usize],
            );
        }
        let named_vec = population_from_named_vectors(class_name, &named, &config);
        assert_pop_close(
            &named_vec,
            &case["named"]
                .as_array()
                .unwrap()
                .iter()
                .map(f64_vec)
                .collect::<Vec<_>>(),
            0.0,
            &format!("named {class_name}"),
        );
        let slot_vector = if let Some((slot, _)) = pairs.first() {
            population_slot_vector(&pop_mid, class_name, &slot.name)
        } else {
            Vec::new()
        };
        assert_vec_close(
            &slot_vector,
            &f64_vec(&case["slot_vector"]),
            1.0e-10,
            &format!("slot_vector {class_name}"),
        );
    }

    let _ = population_for_slot_value("COLOR", "hue", Some(f64::NAN), &config);
    let bad = BTreeMap::new();
    assert!(population_from_named_vectors("COLOR", &bad, &config).is_empty());
    assert!(population_from_values("COLOR", &[None], &config).is_empty());
    assert!(population_values_in_span("COLOR", &[None]).is_empty());
    assert!(population_slot_vector(&[], "COLOR", "hue").is_empty());
}

#[test]
fn edge_classes_and_types_match_python() {
    let snap = snapshot();
    let classes = snap["edge_classes"].as_object().unwrap();
    let edge_types = snap["edge_types"].as_array().unwrap();
    assert_eq!(edge_types.len(), EdgeType::ALL.len());
    let mut mapped = BTreeSet::new();
    for entry in edge_types {
        let name = entry["name"].as_str().unwrap();
        let edge_type = EdgeType::from_name(name).expect("edge type name");
        assert_eq!(edge_type.value() as i64, entry["value"].as_i64().unwrap());
        let class_name = edge_type_class_name(edge_type);
        assert_eq!(class_name, entry["class"].as_str().unwrap());
        mapped.insert(class_name.to_string());
    }
    assert_eq!(mapped.len(), EdgeType::ALL.len());
    for class_name in &mapped {
        assert!(
            classes.contains_key(class_name),
            "missing edge class {class_name}"
        );
    }

    for (class_name, payload) in classes {
        let expected_unit: Vec<SlotSpec> = payload["unit"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_slot_spec)
            .collect();
        assert_eq!(
            edge_slot_specs(class_name),
            expected_unit,
            "edge unit {class_name}"
        );
        for spec in &expected_unit {
            assert_eq!(
                edge_slot_spec(class_name, &spec.name),
                Some(spec.clone()),
                "edge_slot_spec {class_name}.{}",
                spec.name
            );
            assert_eq!(
                edge_slot(class_name, &spec.name).unwrap(),
                expected_unit
                    .iter()
                    .position(|s| s.name == spec.name)
                    .unwrap()
            );
        }
        let expected_slots: Vec<EdgeSlot> = payload["schema"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_edge_slot)
            .collect();
        match edge_slot_schemas(class_name) {
            None => assert!(expected_slots.is_empty(), "schema missing {class_name}"),
            Some(slots) => assert_eq!(slots, expected_slots, "edge schema {class_name}"),
        }
        let expected_ranges: Option<Vec<f64>> = if payload["ranges"].is_null() {
            None
        } else {
            Some(f64_vec(&payload["ranges"]))
        };
        assert_eq!(
            get_edge_similarity_ranges(class_name),
            expected_ranges,
            "edge ranges {class_name}"
        );
        assert_eq!(
            edge_circular_cycles(class_name),
            parse_cycles(&payload["cycles"]),
            "edge cycles {class_name}"
        );
        let expected_identity: Vec<usize> = payload["identity_slots"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(
            edge_identity_slots(class_name),
            expected_identity,
            "edge identity {class_name}"
        );
        let expected_reversal = EdgeReversalSpec {
            swaps: payload["reversal"]["swaps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|pair| {
                    (
                        pair[0].as_u64().unwrap() as usize,
                        pair[1].as_u64().unwrap() as usize,
                    )
                })
                .collect(),
            reflects: payload["reversal"]["reflects"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as usize)
                .collect(),
        };
        assert_eq!(
            edge_reversal_spec(class_name),
            expected_reversal,
            "edge reversal {class_name}"
        );
        assert_eq!(
            edge_rotation_table(class_name),
            parse_rotation(&payload["rotation"]),
            "edge rotation {class_name}"
        );
        let expected_compatible: BTreeSet<String> =
            string_vec(&payload["compatible"]).into_iter().collect();
        assert_eq!(
            get_compatible_types(class_name),
            expected_compatible,
            "compatible {class_name}"
        );
        assert_eq!(
            edge_index_only_reason(class_name),
            payload["index_only"].as_str(),
            "index only {class_name}"
        );
        match opt_f64(&payload["specificity"]) {
            None => assert!(edge_specificity(class_name).is_none()),
            Some(expected) => assert_close(
                edge_specificity(class_name).unwrap(),
                expected,
                0.0,
                &format!("specificity {class_name}"),
            ),
        }
        assert_close(
            edge_match_weight(class_name),
            payload["match_weight"].as_f64().unwrap(),
            0.0,
            &format!("match_weight {class_name}"),
        );
        let expected_axes: Vec<PopAxis> = payload["population_axes"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_pop_axis)
            .collect();
        match edge_population_axes(class_name) {
            None => assert!(expected_axes.is_empty(), "pop axes missing {class_name}"),
            Some(axes) => assert_eq!(axes, expected_axes, "edge pop axes {class_name}"),
        }
    }

    let shared = snap["shared_subspaces"].as_object().unwrap();
    for class_a in classes.keys() {
        for class_b in classes.keys() {
            let key = format!("{class_a}|{class_b}");
            let expected: Vec<(usize, usize, String)> = shared
                .get(&key)
                .map(|entries| {
                    entries
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|triple| {
                            (
                                triple[0].as_u64().unwrap() as usize,
                                triple[1].as_u64().unwrap() as usize,
                                triple[2].as_str().unwrap().to_string(),
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            assert_eq!(
                get_shared_subspace(class_a, class_b),
                expected,
                "shared subspace {key}"
            );
        }
    }

    let misc = &snap["edge_misc"];
    let generic: Vec<String> = generic_proximity_edges()
        .into_iter()
        .map(str::to_string)
        .collect();
    assert_eq!(generic, string_vec(&misc["generic_proximity_edges"]));
    assert_close(
        EDGE_SPECIFICITY_FLOOR,
        misc["specificity_floor"].as_f64().unwrap(),
        0.0,
        "specificity floor",
    );
    for (class_name, expected) in misc["index_only"].as_object().unwrap() {
        assert_eq!(
            edge_index_only_reason(class_name),
            Some(expected.as_str().unwrap())
        );
    }
    for (class_name, expected) in misc["specificity"].as_object().unwrap() {
        assert_close(
            edge_specificity(class_name).unwrap(),
            expected.as_f64().unwrap(),
            0.0,
            "specificity map",
        );
    }
    for (class_name, expected) in misc["family_compatibility"].as_object().unwrap() {
        let expected_set: BTreeSet<String> = string_vec(expected).into_iter().collect();
        assert_eq!(get_compatible_types(class_name), expected_set);
    }
}

#[test]
fn u30_axis_units_and_categories_match_python() {
    let snap = snapshot();
    for (class_name, payload) in snap["u30_axis_units"].as_object().unwrap() {
        let expected: Vec<AxisUnit> = payload
            .as_array()
            .unwrap()
            .iter()
            .map(parse_axis_unit)
            .collect();
        assert_eq!(
            u30_axis_units(class_name),
            expected,
            "u30 units {class_name}"
        );
    }
    for (category_name, payload) in snap["category_axis_units"].as_object().unwrap() {
        let category = EdgeCategory::from_name(category_name).expect("category name");
        let expected: Vec<AxisUnit> = payload
            .as_array()
            .unwrap()
            .iter()
            .map(parse_axis_unit)
            .collect();
        assert_eq!(
            category_axis_units(category),
            expected,
            "category units {category_name}"
        );
        assert_eq!(
            category_axis_units(category),
            u30_axis_units(edge_category_class_name(category))
        );
    }
    assert_eq!(
        EdgeCategory::ALL.len(),
        snap["category_axis_units"].as_object().unwrap().len()
    );
}

#[test]
fn edge_slot_values_and_builders_match_python() {
    let snap = snapshot();
    for case in snap["edge_slot_value_cases"].as_array().unwrap() {
        let class_name = case["class"].as_str().unwrap();
        let slot_name = case["slot"].as_str().unwrap();
        let b = case["b"].as_f64().unwrap();
        let actual = edge_slot_value(class_name, slot_name, b).unwrap();
        if case["expected"].is_null() {
            assert!(
                actual.is_nan(),
                "expected NaN for {class_name}.{slot_name}@{b}"
            );
        } else {
            assert_close(
                actual,
                case["expected"].as_f64().unwrap(),
                1.0e-12,
                &format!("slot value {class_name}.{slot_name}@{b}"),
            );
        }
    }
    assert_eq!(
        edge_slot_value("COLOR", "hue", 0.0),
        Err(SchemaError::UnknownSlot {
            class: "COLOR".to_string(),
            slot: "hue".to_string(),
        })
    );

    for case in snap["edge_build_cases"].as_array().unwrap() {
        let table = case["table"].as_str().unwrap();
        let class_name = case["class"].as_str().unwrap();
        let values = values_map(&case["values"]);
        let values_none = values_map(&case["values_none"]);
        if table == "legacy" {
            let quantized = edge_quantise(class_name, &values).unwrap();
            let quantized_none = edge_quantise(class_name, &values_none).unwrap();
            assert_vec_close(
                &quantized,
                &f64_vec(&case["quantized"]),
                0.0,
                "edge quantise",
            );
            assert_vec_close(
                &quantized_none,
                &f64_vec(&case["quantized_none"]),
                0.0,
                "edge quantise none",
            );
            let population = edge_population(class_name, &values);
            assert_pop_close(
                &population,
                &case["population"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(f64_vec)
                    .collect::<Vec<_>>(),
                1.0e-10,
                &format!("edge population {class_name}"),
            );
            let population_none = edge_population(class_name, &values_none);
            assert_pop_close(
                &population_none,
                &case["population_none"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(f64_vec)
                    .collect::<Vec<_>>(),
                1.0e-10,
                &format!("edge population none {class_name}"),
            );
            let params = edge_params(class_name, &values, -1, 0.73, "", "native").unwrap();
            edge_params_close(
                &params,
                &parse_edge_params(&case["params"]),
                &format!("edge params {class_name}"),
            );
            let params_none =
                edge_params(class_name, &values_none, 1, 0.91, "legacy", "legacy").unwrap();
            edge_params_close(
                &params_none,
                &parse_edge_params(&case["params_none"]),
                &format!("edge params none {class_name}"),
            );
            let for_bins = edge_population_for_bins(class_name, &quantized);
            assert_pop_close(
                &for_bins,
                &case["population_for_bins"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(f64_vec)
                    .collect::<Vec<_>>(),
                1.0e-10,
                &format!("edge population_for_bins {class_name}"),
            );
            assert!(edge_population_for_bins(class_name, &[-999.0; 0]).is_empty());
            assert!(
                edge_population_for_bins(class_name, &vec![-999.0; quantized.len()]).is_empty()
            );
            let actual_specs = edge_slot_specs(class_name);
            let actual_axes = edge_population_axes(class_name).unwrap();
            let slot_axes_fixture = case["slot_axes"].as_array().unwrap();
            assert_eq!(actual_specs.len(), slot_axes_fixture.len());
            assert_eq!(actual_axes.len(), slot_axes_fixture.len());
            for (index, entry) in slot_axes_fixture.iter().enumerate() {
                assert_eq!(actual_specs[index], parse_slot_spec(&entry["slot"]));
                assert_eq!(actual_axes[index], parse_pop_axis(&entry["axis"]));
            }
        } else {
            let quantized = u30_edge_quantise(class_name, &values).unwrap();
            let quantized_none = u30_edge_quantise(class_name, &values_none).unwrap();
            assert_vec_close(
                &quantized,
                &f64_vec(&case["quantized"]),
                0.0,
                "u30 quantise",
            );
            assert_vec_close(
                &quantized_none,
                &f64_vec(&case["quantized_none"]),
                0.0,
                "u30 quantise none",
            );
            let population = u30_edge_population(class_name, &values);
            assert_pop_close(
                &population,
                &case["population"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(f64_vec)
                    .collect::<Vec<_>>(),
                1.0e-10,
                &format!("u30 population {class_name}"),
            );
            let population_none = u30_edge_population(class_name, &values_none);
            assert_pop_close(
                &population_none,
                &case["population_none"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(f64_vec)
                    .collect::<Vec<_>>(),
                1.0e-10,
                &format!("u30 population none {class_name}"),
            );
            let params = u30_edge_params(class_name, &values, 1, 0.91).unwrap();
            edge_params_close(
                &params,
                &parse_edge_params(&case["params"]),
                &format!("u30 params {class_name}"),
            );
            let params_none = u30_edge_params(class_name, &values_none, -1, 0.55).unwrap();
            edge_params_close(
                &params_none,
                &parse_edge_params(&case["params_none"]),
                &format!("u30 params none {class_name}"),
            );
            let actual_specs = u30_edge_slot_specs(class_name);
            let actual_axes = u30_edge_population_axes(class_name).unwrap();
            let slot_axes_fixture = case["slot_axes"].as_array().unwrap();
            assert_eq!(actual_specs.len(), slot_axes_fixture.len());
            assert_eq!(actual_axes.len(), slot_axes_fixture.len());
            for (index, entry) in slot_axes_fixture.iter().enumerate() {
                assert_eq!(actual_specs[index], parse_slot_spec(&entry["slot"]));
                assert_eq!(actual_axes[index], parse_pop_axis(&entry["axis"]));
            }
        }
    }

    let values = BTreeMap::from([("dist".to_string(), Some(1.0))]);
    assert!(matches!(
        edge_quantise("EDGE_CONTACT", &values),
        Err(SchemaError::MissingEdgeSlots { .. })
    ));
    let values = BTreeMap::from([("__bad__".to_string(), Some(1.0))]);
    assert!(matches!(
        edge_quantise("EDGE_CONTACT", &values),
        Err(SchemaError::UnknownEdgeSlots { .. })
    ));
    assert_eq!(
        edge_quantise("__no_table__", &BTreeMap::new()),
        Err(SchemaError::NoUnitTable("__no_table__".to_string()))
    );
}

#[test]
fn reverse_edge_params_match_python() {
    let snap = snapshot();
    for case in snap["reverse_cases"].as_array().unwrap() {
        let input = parse_edge_params(&case["input"]);
        let expected = parse_edge_params(&case["expected"]);
        let actual = reverse_edge_params(&input);
        edge_params_close(&actual, &expected, "reverse");
        if !case["input_unknown"].is_null() {
            let input_unknown = parse_edge_params(&case["input_unknown"]);
            let expected_unknown = parse_edge_params(&case["expected_unknown"]);
            let actual_unknown = reverse_edge_params(&input_unknown);
            edge_params_close(&actual_unknown, &expected_unknown, "reverse unknown");
        }
    }
}

#[test]
fn edge_similarity_cases_match_python() {
    let snap = snapshot();
    let config = Config::load_default();
    for case in snap["similarity_cases"].as_array().unwrap() {
        let a = parse_edge_params(&case["a"]);
        let b = if case["b"].is_null() {
            None
        } else {
            Some(parse_edge_params(&case["b"]))
        };
        let use_confidence = case["use_confidence"].as_bool().unwrap();
        let actual = a.similarity(b.as_ref(), use_confidence, &config);
        assert_close(
            actual,
            case["expected"].as_f64().unwrap(),
            1.0e-10,
            "edge similarity",
        );
    }
    for case in snap["edge_population_distance_cases"].as_array().unwrap() {
        let a = if case["a"].is_null() {
            None
        } else {
            Some(parse_edge_params(&case["a"]))
        };
        let b = if case["b"].is_null() {
            None
        } else {
            Some(parse_edge_params(&case["b"]))
        };
        let units: Option<Vec<AxisUnit>> = if case["units"].is_null() {
            None
        } else {
            Some(
                case["units"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(parse_axis_unit)
                    .collect(),
            )
        };
        let (similarity, coverage) = edge_population_distance(
            a.as_ref(),
            b.as_ref(),
            case["class_name"].as_str(),
            units.as_deref(),
        )
        .unwrap();
        match (similarity, opt_f64(&case["similarity"])) {
            (None, None) => {}
            (Some(actual), Some(expected)) => {
                assert_close(actual, expected, 1.0e-10, "edge population similarity")
            }
            other => panic!("edge population similarity mismatch: {other:?}"),
        }
        assert_close(
            coverage,
            case["coverage"].as_f64().unwrap(),
            1.0e-10,
            "edge population coverage",
        );
    }
    for case in snap["polymorphic_cases"].as_array().unwrap() {
        let a = if case["a"].is_null() {
            None
        } else {
            Some(parse_edge_params(&case["a"]))
        };
        let b = if case["b"].is_null() {
            None
        } else {
            Some(parse_edge_params(&case["b"]))
        };
        let edge_types = if case["edge_types"].is_null() {
            None
        } else {
            let names = &case["edge_types"];
            let left = names[0]
                .as_str()
                .map(|name| EdgeType::from_name(name).unwrap());
            let right = names[1]
                .as_str()
                .map(|name| EdgeType::from_name(name).unwrap());
            match (left, right) {
                (Some(l), Some(r)) => Some((l, r)),
                _ => None,
            }
        };
        let actual = polymorphic_edge_similarity(
            a.as_ref(),
            b.as_ref(),
            case["use_confidence"].as_bool().unwrap(),
            edge_types,
            case["return_none"].as_bool().unwrap(),
            &config,
        );
        match (actual, opt_f64(&case["expected"])) {
            (None, None) => {}
            (Some(actual), Some(expected)) => {
                assert_close(actual, expected, 1.0e-10, "polymorphic similarity")
            }
            other => panic!("polymorphic similarity mismatch: {other:?}"),
        }
    }
    for case in snap["axes_count_cases"].as_array().unwrap() {
        let a = parse_edge_params(&case["a"]);
        let b = parse_edge_params(&case["b"]);
        assert_eq!(
            edge_measured_axes(Some(&a), Some(&b)) as i64,
            case["measured"].as_i64().unwrap()
        );
        assert_eq!(
            edge_categorical_axes(Some(&a), Some(&b)) as i64,
            case["categorical"].as_i64().unwrap()
        );
        assert_eq!(
            edge_graded_axes(Some(&a), Some(&b)) as i64,
            case["graded"].as_i64().unwrap()
        );
    }
    for case in snap["mixture_axes_count_cases"].as_array().unwrap() {
        let a_kind = if case["a_is_mixture"].as_bool().unwrap() {
            Probe::Mix(parse_mixture(&case["a"]))
        } else {
            Probe::Single(parse_edge_params(&case["a"]))
        };
        let b_kind = if case["b_is_mixture"].as_bool().unwrap() {
            Probe::Mix(parse_mixture(&case["b"]))
        } else {
            Probe::Single(parse_edge_params(&case["b"]))
        };
        assert_eq!(
            edge_categorical_axes(Some(&a_kind), Some(&b_kind)) as i64,
            case["categorical"].as_i64().unwrap()
        );
        assert_eq!(
            edge_graded_axes(Some(&a_kind), Some(&b_kind)) as i64,
            case["graded"].as_i64().unwrap()
        );
    }
}

enum Probe {
    Single(EdgeParams),
    Mix(EdgeParamsMixture),
}

impl EdgeParamsCarrier for Probe {
    fn edge_prototypes(&self) -> &[EdgeParams] {
        match self {
            Self::Single(params) => std::slice::from_ref(params),
            Self::Mix(mixture) => &mixture.protos,
        }
    }
}

#[test]
fn edge_mixture_and_params_for_match_python() {
    let snap = snapshot();
    let config = Config::load_default();
    let mixture_fixture = &snap["mixture"];
    for case in mixture_fixture["from_point"].as_array().unwrap() {
        let ep = parse_edge_params(&case["ep"]);
        let actual = EdgeParamsMixture::from_point(
            ep,
            case["t"].as_i64().unwrap(),
            case["mass"].as_f64().unwrap(),
        );
        mixture_close(&actual, &parse_mixture(&case["expected"]), "from_point");
    }
    for case in mixture_fixture["observe"].as_array().unwrap() {
        let mut mixture = parse_mixture(&case["initial"]);
        for obs in case["observations"].as_array().unwrap() {
            mixture.observe(
                parse_edge_params(&obs["ep"]),
                obs["t"].as_i64().unwrap(),
                obs["weight"].as_f64().unwrap(),
                &config,
            );
        }
        mixture_close(&mixture, &parse_mixture(&case["expected"]), "observe");
    }
    for case in mixture_fixture["props"].as_array().unwrap() {
        let mixture = parse_mixture(&case["mixture"]);
        assert_eq!(
            mixture.class_(),
            Some(case["class_"].as_str().unwrap()),
            "mixture class_"
        );
        assert_eq!(
            mixture.quantized().unwrap(),
            f64_vec(&case["quantized"]).as_slice()
        );
        let expected_identity = if case["identity_slots"].is_null() {
            None
        } else {
            Some(
                case["identity_slots"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|value| value.as_u64().unwrap() as usize)
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(mixture.identity_slots(), expected_identity);
        assert_eq!(
            mixture.dominant_index().map(|index| index as i64),
            case["dominant_index"].as_i64()
        );
        assert_eq!(mixture.sign().map(i64::from), case["sign"].as_i64());
        assert_close(
            mixture.confidence(),
            case["confidence"].as_f64().unwrap(),
            1.0e-12,
            "mixture confidence",
        );
    }
    for case in mixture_fixture["flipped"].as_array().unwrap() {
        let mixture = parse_mixture(&case["input"]);
        mixture_close(
            &mixture.flipped_copy(),
            &parse_mixture(&case["expected"]),
            "flipped",
        );
    }
    for case in mixture_fixture["similarity"].as_array().unwrap() {
        let a = parse_mixture(&case["a"]);
        let use_confidence = case["use_confidence"].as_bool().unwrap();
        let actual = if case["other_is_params"].as_bool().unwrap() {
            a.similarity_to_params(&parse_edge_params(&case["b"]), use_confidence, &config)
        } else {
            let b = parse_mixture(&case["b"]);
            a.similarity(Some(&b), use_confidence, &config)
        };
        assert_close(
            actual,
            case["expected"].as_f64().unwrap(),
            1.0e-10,
            "mixture similarity",
        );
    }
    for case in mixture_fixture["inner"].as_array().unwrap() {
        let a = parse_mixture(&case["a"]);
        let b = parse_mixture(&case["b"]);
        assert_close(
            a.inner(&b, case["use_confidence"].as_bool().unwrap(), &config),
            case["expected"].as_f64().unwrap(),
            1.0e-10,
            "mixture inner",
        );
    }

    for case in snap["edge_params_for_cases"].as_array().unwrap() {
        let mut edges = BTreeSet::new();
        for entry in case["edges"].as_array().unwrap() {
            edges.insert(EdgeKey::new(
                NodeId(entry[0].as_u64().unwrap()),
                NodeId(entry[1].as_u64().unwrap()),
                EdgeType::from_name(entry[2].as_str().unwrap()).unwrap(),
            ));
        }
        let mut store = BTreeMap::new();
        for entry in case["store"].as_array().unwrap() {
            if !entry["params"].is_null() {
                store.insert(
                    EdgeKey::new(
                        NodeId(entry["src"].as_u64().unwrap()),
                        NodeId(entry["dst"].as_u64().unwrap()),
                        EdgeType::from_name(entry["type"].as_str().unwrap()).unwrap(),
                    ),
                    parse_edge_params(&entry["params"]),
                );
            }
        }
        let actual = edge_params_for(&edges, &store);
        let mut expected = BTreeMap::new();
        for entry in case["expected"].as_array().unwrap() {
            expected.insert(
                EdgeKey::new(
                    NodeId(entry["src"].as_u64().unwrap()),
                    NodeId(entry["dst"].as_u64().unwrap()),
                    EdgeType::from_name(entry["type"].as_str().unwrap()).unwrap(),
                ),
                parse_edge_params(&entry["params"]),
            );
        }
        assert_eq!(actual.len(), expected.len());
        for (key, expected_params) in &expected {
            let actual_params = actual.get(key).expect("expected key present");
            edge_params_close(actual_params, expected_params, "edge_params_for");
        }
    }
    let _ = edge_key(1, 2, EdgeType::Contact);
}

#[test]
fn serde_roundtrips() {
    let snap = snapshot();
    let schema_value = &snap["schemas"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap();
    let schema = parse_schema(schema_value);
    let encoded = serde_json::to_string(&schema).unwrap();
    assert_eq!(
        serde_json::from_str::<ClassSchema>(&encoded).unwrap(),
        schema
    );
    let slot = schema.slots[0].clone();
    let encoded = serde_json::to_string(&slot).unwrap();
    assert_eq!(serde_json::from_str::<SlotSpec>(&encoded).unwrap(), slot);
    for spec_value in snap["schemas"]
        .as_object()
        .unwrap()
        .values()
        .flat_map(|value| value["slots"].as_array().unwrap())
    {
        let spec = parse_slot_spec(spec_value);
        let encoded = serde_json::to_string(&spec).unwrap();
        assert_eq!(serde_json::from_str::<SlotSpec>(&encoded).unwrap(), spec);
    }
    let params = parse_edge_params(&snap["edge_build_cases"][0]["params"]);
    let encoded = serde_json::to_string(&params).unwrap();
    assert_eq!(
        serde_json::from_str::<EdgeParams>(&encoded).unwrap(),
        params
    );
    let mixture = parse_mixture(&snap["mixture"]["props"][0]["mixture"]);
    let encoded = serde_json::to_string(&mixture).unwrap();
    assert_eq!(
        serde_json::from_str::<EdgeParamsMixture>(&encoded).unwrap(),
        mixture
    );
}

fn edge_table_disagreements() -> Vec<(String, String, String)> {
    let classes: BTreeSet<String> = edge_schema_classes()
        .into_iter()
        .chain(edge_unit_classes())
        .collect();
    let mut out = Vec::new();
    for class_name in classes {
        let slots = edge_slot_schemas(&class_name);
        let specs = if edge_slot_specs(&class_name).is_empty() {
            None
        } else {
            Some(edge_slot_specs(&class_name))
        };
        match (slots, specs) {
            (None, _) | (_, None) => out.push((
                class_name,
                "*".to_string(),
                "class is in only one of the two tables".to_string(),
            )),
            (Some(slots), Some(specs)) => {
                if slots.len() != specs.len() {
                    out.push((
                        class_name,
                        "*".to_string(),
                        format!("arity {} != {}", slots.len(), specs.len()),
                    ));
                    continue;
                }
                for (slot, spec) in slots.iter().zip(&specs) {
                    if slot.tag != spec.name {
                        out.push((
                            class_name.clone(),
                            slot.tag.clone(),
                            format!("name {:?} != {:?}", slot.tag, spec.name),
                        ));
                        continue;
                    }
                    let is_cat = slot.domain == EdgeSlotDomain::Categorical;
                    let is_key = spec.quantiser == p6_math::population::Quantiser::LookupKey;
                    if is_cat != is_key {
                        out.push((
                            class_name.clone(),
                            slot.tag.clone(),
                            format!(
                                "schema domain {:?} but unit-table quantiser {:?}",
                                slot.domain, spec.quantiser
                            ),
                        ));
                    }
                }
            }
        }
    }
    out
}

#[test]
fn consistency_invariants() {
    let snap = snapshot();
    let config = Config::load_default();
    let verify = &snap["verify"];

    // registry_drift(): every class schema coherent.
    let mut drift = BTreeMap::new();
    for class_name in registered_classes(&config) {
        let problems = schema_of(&class_name, &config).problems();
        if !problems.is_empty() {
            drift.insert(class_name, problems);
        }
    }
    assert!(drift.is_empty(), "registry drift: {drift:?}");
    assert!(verify["registry_drift"].as_object().unwrap().is_empty());

    // underived_classes(): every undeclared class is explicitly recorded.
    let mut underived = BTreeMap::new();
    for class_name in registered_classes(&config) {
        if bins_only_reason(&class_name).is_some()
            || not_population_reason(&class_name).is_some()
            || get_population_axes(&class_name, &config).is_some()
        {
            continue;
        }
        underived.insert(
            class_name.clone(),
            underived_reason(&class_name)
                .unwrap_or("no slot declaration in core/slots.py")
                .to_string(),
        );
    }
    assert!(underived.is_empty(), "underived axes: {underived:?}");
    assert!(verify["underived"].as_object().unwrap().is_empty());

    // Lens N/2 circular rule (Python `_verify_circular_ranges`).
    for class_name in registered_classes(&config) {
        let ranges = constitutional_ranges(&class_name, &config).unwrap_or_default();
        let cycles = circular_cycles(&class_name, &config);
        let radian_period =
            class_name.starts_with("ORIENTATION_RICH") || class_name.starts_with("TEXTURE_RICH");
        for (slot, cycle) in cycles {
            assert!(
                slot < ranges.len(),
                "{class_name}: cycle slot {slot} out of arity {}",
                ranges.len()
            );
            let actual = ranges[slot];
            let expected = if radian_period { cycle } else { cycle / 2.0 };
            assert!(
                (actual - expected).abs() <= 1.0e-9,
                "{class_name} slot {slot}: range {actual} != expected {expected}"
            );
        }
    }

    // Edge table disagreements, pinned to the live Python result.
    let expected_disagreements: Vec<(String, String, String)> = verify["edge_table_disagreements"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            (
                entry[0].as_str().unwrap().to_string(),
                entry[1].as_str().unwrap().to_string(),
                entry[2].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(edge_table_disagreements(), expected_disagreements);
    assert_eq!(
        expected_disagreements,
        vec![(
            "EDGE_DENSE_PLACEMENT".to_string(),
            "*".to_string(),
            "class is in only one of the two tables".to_string()
        )]
    );

    // verify_schema_consistency(): derived ranges/cycles and compatibility symmetry.
    for class_name in edge_schema_classes() {
        let slots = edge_slot_schemas(&class_name).unwrap();
        let mut derived_ranges = Vec::new();
        let mut derived_cycles: BTreeMap<usize, i64> = BTreeMap::new();
        for (index, slot) in slots.iter().enumerate() {
            if slot.domain == EdgeSlotDomain::Circular {
                derived_ranges.push(slot.n_bins / 2.0);
                derived_cycles.insert(index, slot.n_bins.round() as i64);
            } else {
                derived_ranges.push(slot.n_bins);
            }
        }
        assert_eq!(
            get_edge_similarity_ranges(&class_name),
            Some(derived_ranges),
            "derived edge ranges {class_name}"
        );
        assert_eq!(
            edge_circular_cycles(&class_name),
            derived_cycles,
            "derived edge cycles {class_name}"
        );
        for (slot, cycle) in &derived_cycles {
            let ranges = get_edge_similarity_ranges(&class_name).unwrap();
            let actual = ranges[*slot];
            let expected = *cycle as f64 / 2.0;
            assert!(
                (actual - expected).abs() < 1.0e-9,
                "{class_name} slot {slot}: range {actual} != cycle {cycle}/2 = {expected}"
            );
        }
    }
    for class_name in edge_classes_union() {
        let ranges = get_edge_similarity_ranges(&class_name);
        let cycles = edge_circular_cycles(&class_name);
        if let Some(ranges) = ranges {
            for (slot, cycle) in cycles {
                assert!(
                    slot < ranges.len(),
                    "{class_name}: circular slot {slot} out of range"
                );
                let expected = cycle as f64 / 2.0;
                assert!(
                    (ranges[slot] - expected).abs() <= 1.0e-9,
                    "{class_name} slot {slot}: range {} != cycle {cycle}/2 = {expected}",
                    ranges[slot]
                );
            }
        }
    }
    let compatibility = snap["edge_misc"]["family_compatibility"]
        .as_object()
        .unwrap();
    for (class_a, compatible) in compatibility {
        let expected: BTreeSet<String> = string_vec(compatible).into_iter().collect();
        assert_eq!(get_compatible_types(class_a), expected);
        for class_b in &expected {
            assert!(
                compatibility.contains_key(class_b),
                "missing compatibility entry for {class_b}"
            );
            let reciprocal: BTreeSet<String> =
                string_vec(&compatibility[class_b]).into_iter().collect();
            assert!(
                reciprocal.contains(class_a),
                "asymmetric compatibility: {class_b} in {class_a}, but {class_a} not in {class_b}"
            );
        }
    }

    // Keep the edge class union function exercised for all 48 mapped edge types.
    for edge_type in EdgeType::ALL {
        let class_name = edge_type_class_name(edge_type);
        assert!(
            edge_classes_union().contains(&class_name.to_string())
                || edge_slot_specs(class_name).is_empty()
        );
    }
}
