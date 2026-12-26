//! Golden parity tests for `p6-model` and `p6-math::assignment` against the
//! Python core snapshot in `tests/fixtures/python_model_snapshot.json`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;

use p6_math::assignment::{linear_sum_assignment, linear_sum_assignment_maximize};
use p6_math::MathError;
use p6_model::*;
use serde::de::DeserializeOwned;
use serde_json::Value;

fn snapshot() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/python_model_snapshot.json"
    );
    let text = fs::read_to_string(path).expect("read fixture");
    serde_json::from_str(&text).expect("parse fixture JSON")
}

fn parse<T: DeserializeOwned>(value: &Value) -> T {
    serde_json::from_value(value.clone()).expect("parse fixture value")
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn from_hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&text[index..index + 2], 16).unwrap())
        .collect()
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_str().unwrap().to_string())
        .collect()
}

fn parse_features(value: &Value) -> Vec<NamedFeature> {
    parse(value)
}

#[test]
fn edge_vocabulary_matches_python() {
    let snap = snapshot();
    let rows = snap["edge_types"].as_array().unwrap();
    assert_eq!(rows.len(), 48);
    assert_eq!(EdgeType::ALL.len(), 48);
    let mut mapped = 0;
    for (index, row) in rows.iter().enumerate() {
        let edge = EdgeType::ALL[index];
        assert_eq!(edge.name(), row["name"].as_str().unwrap());
        assert_eq!(u64::from(edge.value()), row["value"].as_u64().unwrap());
        assert_eq!(EdgeType::from_name(edge.name()), Some(edge));
        assert_eq!(EdgeType::from_value(edge.value()), Some(edge));
        let expected_category = row["category"]
            .as_str()
            .map(|name| EdgeCategory::from_name(name).unwrap());
        assert_eq!(edge.legacy_to_category(), expected_category);
        if expected_category.is_some() {
            mapped += 1;
        }
        assert_eq!(edge.is_undirected(), row["undirected"].as_bool().unwrap());
        assert_eq!(
            edge.is_reproducible(),
            row["reproducible"].as_bool().unwrap()
        );
        assert_eq!(
            edge.is_hebbian_boost(),
            row["hebbian_boost"].as_bool().unwrap()
        );
        assert_eq!(
            serde_json::to_value(edge).unwrap(),
            Value::String(edge.name().to_string())
        );
    }
    assert_eq!(mapped, 38);
    assert_eq!(EdgeType::from_value(10), None);
    assert_eq!(EdgeType::from_value(26), None);
    assert_eq!(EdgeType::from_value(58), None);
    assert_eq!(EdgeType::from_name("NOT_A_TYPE"), None);

    let cats = snap["edge_categories"].as_array().unwrap();
    assert_eq!(cats.len(), 8);
    assert_eq!(EdgeCategory::ALL.len(), 8);
    for (index, row) in cats.iter().enumerate() {
        let category = EdgeCategory::ALL[index];
        assert_eq!(category.name(), row["name"].as_str().unwrap());
        assert_eq!(u64::from(category.value()), row["value"].as_u64().unwrap());
        assert_eq!(EdgeCategory::from_name(category.name()), Some(category));
        assert_eq!(EdgeCategory::from_value(category.value()), Some(category));
        assert_eq!(u64::from(category.tier()), row["tier"].as_u64().unwrap());
        assert_eq!(
            category.is_undirected(),
            row["undirected"].as_bool().unwrap()
        );
        assert_eq!(category.is_directed(), !category.is_undirected());
        assert_eq!(
            serde_json::to_value(category).unwrap(),
            Value::String(category.name().to_string())
        );
    }

    let junction = &snap["junction_families"];
    let base: Vec<String> = JUNCTION_FAMILY_KINDS
        .iter()
        .map(|kind| kind.name().to_string())
        .collect();
    let extensions: Vec<String> = JUNCTION_FAMILY_EXTENSIONS
        .iter()
        .map(|kind| kind.name().to_string())
        .collect();
    let emitted: Vec<String> = JunctionFamily::ALL
        .iter()
        .map(|kind| kind.name().to_string())
        .collect();
    assert_eq!(base, strings(&junction["base_kinds"]));
    assert_eq!(extensions, strings(&junction["extensions"]));
    assert_eq!(
        JunctionFamily::Junction.name(),
        junction["residual"].as_str().unwrap()
    );
    assert_eq!(emitted, strings(&junction["emitted_kinds"]));
    for kind in JunctionFamily::ALL {
        assert_eq!(JunctionFamily::from_name(kind.name()), Some(kind));
        assert_eq!(kind.is_residual(), kind == JunctionFamily::Junction);
        assert_eq!(kind.is_base_family(), JUNCTION_FAMILY_KINDS.contains(&kind));
        assert_eq!(
            kind.is_extension(),
            JUNCTION_FAMILY_EXTENSIONS.contains(&kind)
        );
        assert_eq!(
            serde_json::to_value(kind).unwrap(),
            Value::String(kind.name().to_string())
        );
    }
}

#[test]
fn assignment_matches_scipy() {
    let snap = snapshot();
    let cases = snap["assignment"].as_array().unwrap();
    assert!(cases.len() >= 23);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let cost: Vec<Vec<f64>> = case["cost"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|value| value.as_f64().unwrap())
                    .collect()
            })
            .collect();
        let maximize = case["maximize"].as_bool().unwrap();
        let pairs = if maximize {
            linear_sum_assignment_maximize(&cost).unwrap()
        } else {
            linear_sum_assignment(&cost).unwrap()
        };
        let n_rows = cost.len();
        let n_cols = cost.first().map_or(0, Vec::len);
        assert_eq!(pairs.len(), n_rows.min(n_cols), "{name}");
        let mut seen_cols = BTreeSet::new();
        let mut last_row: Option<usize> = None;
        for &(row, col) in &pairs {
            assert!(row < n_rows && col < n_cols, "{name}");
            assert!(last_row.is_none_or(|previous| previous < row), "{name}");
            last_row = Some(row);
            assert!(seen_cols.insert(col), "{name}");
        }
        let total: f64 = pairs.iter().map(|&(row, col)| cost[row][col]).sum();
        let expected_total = case["total"].as_f64().unwrap();
        let tolerance = 1e-9 * expected_total.abs().max(1.0);
        assert!(
            (total - expected_total).abs() <= tolerance,
            "{name}: total {total} vs {expected_total}"
        );
        if case["unique"].as_bool().unwrap() {
            let rows: Vec<usize> = case["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as usize)
                .collect();
            let cols: Vec<usize> = case["cols"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as usize)
                .collect();
            let expected: Vec<(usize, usize)> = rows.into_iter().zip(cols).collect();
            assert_eq!(pairs, expected, "{name}");
        }
    }
    assert!(matches!(
        linear_sum_assignment(&[vec![1.0], vec![1.0, 2.0]]),
        Err(MathError::RaggedMatrix {
            row: 1,
            got: 2,
            expected: 1
        })
    ));
    assert!(matches!(
        linear_sum_assignment_maximize(&[vec![0.0, f64::NAN]]),
        Err(MathError::NonFiniteMatrixValue { row: 0, col: 1, .. })
    ));
    assert_eq!(linear_sum_assignment(&[]).unwrap(), vec![]);
    assert_eq!(linear_sum_assignment(&[vec![], vec![]]).unwrap(), vec![]);
}

#[test]
fn signatures_match_python() {
    let snap = snapshot();
    let entries = snap["signatures"].as_array().unwrap();
    let signatures: Vec<TypedSignature> =
        entries.iter().map(|entry| parse(&entry["spec"])).collect();
    for (signature, entry) in signatures.iter().zip(entries) {
        assert_eq!(
            to_hex(&signature.serialize().unwrap()),
            entry["serialized_hex"].as_str().unwrap()
        );
        assert_eq!(
            signature.hash_signed().unwrap(),
            entry["hash64_signed"].as_i64().unwrap()
        );
        assert_eq!(
            to_hex(&signature.node_hash().unwrap()),
            entry["node_hash_hex"].as_str().unwrap()
        );
        assert_eq!(
            signature.digest_128().unwrap().to_hex(),
            entry["digest128_hex"].as_str().unwrap()
        );
    }
    assert_eq!(
        TypedSignature::opaque("Keypoint", 12345678901234567890),
        signatures[5]
    );
    assert_eq!(
        TypedSignature::canonical(
            "Orientation",
            "M",
            vec![0.0, 1.0, -2.5, 0.0000005, 12.3456789]
        ),
        signatures[0]
    );
    for pair in snap["signature_compat"].as_array().unwrap() {
        let left = pair["a"].as_u64().unwrap() as usize;
        let right = pair["b"].as_u64().unwrap() as usize;
        assert_eq!(
            signatures[left].compatible(&signatures[right]),
            pair["compatible"].as_bool().unwrap()
        );
    }
    let with_population = &signatures[3];
    let without_population = TypedSignature::canonical("JUNCTION", "T", vec![0.5, 1.0]);
    assert_eq!(
        with_population.serialize().unwrap(),
        without_population.serialize().unwrap()
    );
    let mut bad = signatures[0].clone();
    bad.quantized.push(f64::NAN);
    assert!(matches!(
        bad.serialize(),
        Err(ModelError::Math(MathError::NonFiniteFloat(_)))
    ));
}

#[test]
fn detections_match_python() {
    let snap = snapshot();
    let entries = snap["detections"].as_array().unwrap();
    let detections: Vec<Detection> = entries.iter().map(|entry| parse(&entry["spec"])).collect();
    for (detection, entry) in detections.iter().zip(entries) {
        assert_eq!(
            to_hex(&serialize_detection(detection).unwrap()),
            entry["serialized_hex"].as_str().unwrap()
        );
        assert_eq!(
            to_hex(&detection.serialize().unwrap()),
            entry["serialized_hex"].as_str().unwrap()
        );
        assert_eq!(
            detection.hash_signed().unwrap(),
            entry["hash64_signed"].as_i64().unwrap()
        );
    }
    let sigma = TypedSignature::canonical(
        "Orientation",
        "M",
        vec![0.0, 1.0, -2.5, 0.0000005, 12.3456789],
    );
    let simple = Detection::new("Orientation", 0, 0, sigma, DetectionValue::Int(4), 1.0, 0);
    assert_eq!(simple, detections[0]);

    let mut bad = detections[0].clone();
    bad.z = f64::INFINITY;
    assert!(matches!(
        serialize_detection(&bad),
        Err(ModelError::Math(MathError::NonFiniteFloat(_)))
    ));
}

#[test]
fn place_key_matches_python() {
    let snap = snapshot();
    let place = &snap["place_key"];
    let default_lenses: Vec<String> = DEFAULT_PLACE_LENSES
        .iter()
        .map(|lens| lens.to_string())
        .collect();
    assert_eq!(default_lenses, strings(&place["default_place_lenses"]));
    assert_eq!(place_lenses(&[]), DEFAULT_PLACE_LENSES.to_vec());

    for row in place["configs"].as_array().unwrap() {
        let config: PlaceKeyConfig = parse(&row["config"]);
        assert_eq!(
            config.place_layer_on(),
            row["place_layer_on"].as_bool().unwrap()
        );
        let expected_lenses = strings(&row["place_lenses"]);
        assert_eq!(
            config
                .place_lenses()
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>(),
            expected_lenses
        );
        assert_eq!(place_lenses(&config.place_lenses), config.place_lenses());
        for (lens, expected) in row["is_place_lens"].as_object().unwrap() {
            assert_eq!(
                config.is_place_lens(lens),
                expected.as_bool().unwrap(),
                "config {:?} lens {lens}",
                config.place_lenses
            );
            assert_eq!(
                is_place_lens(lens, &config.place_lenses),
                config.is_place_lens(lens)
            );
        }
    }

    for row in place["salted"].as_array().unwrap() {
        let config: PlaceKeyConfig = parse(&row["config"]);
        let anchor: PlaceAnchor = parse(&row["anchor"]);
        let sig_hash = from_hex(row["sig_hash_hex"].as_str().unwrap());
        let lens = row["lens"].as_str().unwrap();
        assert_eq!(
            to_hex(&anchor.anchor_bytes()),
            row["anchor_bytes_hex"].as_str().unwrap()
        );
        let salted = salted_sig_hash(lens, &sig_hash, &anchor, &config);
        assert_eq!(to_hex(&salted), row["salted_hex"].as_str().unwrap());
        let (key_lens, key_hash) = node_key(lens, &sig_hash, &anchor, &config);
        assert_eq!(key_lens, row["node_key_lens"].as_str().unwrap());
        assert_eq!(to_hex(&key_hash), row["node_key_hex"].as_str().unwrap());
    }

    for row in place["sig_hash_of"].as_array().unwrap() {
        let detection: Detection = parse(&row["detection"]);
        let config: PlaceKeyConfig = parse(&row["config"]);
        assert_eq!(
            to_hex(&sig_hash_of(&detection, &config).unwrap()),
            row["result_hex"].as_str().unwrap()
        );
    }

    let signature_detection = snap["detections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| parse::<Detection>(&entry["spec"]))
        .find(|detection| matches!(detection.alpha, DetectionValue::Signature(_)))
        .expect("fixture has a signature alpha");
    let config = PlaceKeyConfig::new(true, Vec::new());
    assert_eq!(
        sig_hash_of(&signature_detection, &config),
        Err(ModelError::UnsupportedAnchor)
    );
}

fn python_stub_similarity(a: &TypedSignature, b: &TypedSignature) -> f64 {
    match (a.kind, b.kind) {
        (SignatureKind::Opaque, SignatureKind::Opaque)
            if a.type_tag == b.type_tag && a.hash_value == b.hash_value =>
        {
            1.0
        }
        (SignatureKind::Canonical, SignatureKind::Canonical)
            if a.class_ == b.class_ && a.relation == b.relation && a.quantized == b.quantized =>
        {
            1.0
        }
        _ => 0.0,
    }
}

#[test]
fn features_match_python() {
    let snap = snapshot();
    let features = &snap["features"];
    for row in features["payloads"].as_array().unwrap() {
        let parsed = parse_features(&row["features"]);
        assert_eq!(
            to_hex(&serialize_feature_payload(&parsed).unwrap()),
            row["hex"].as_str().unwrap()
        );
    }
    for row in features["with_features"].as_array().unwrap() {
        let base: TypedSignature = parse(&row["base"]);
        let new_features = parse_features(&row["new"]);
        let result = with_features(base.clone(), &new_features);
        let expected_features = parse_features(&row["result_features"]);
        assert_eq!(result.named_features, expected_features);
        assert_eq!(
            to_hex(&serialize_feature_payload(&result.named_features).unwrap()),
            row["result_payload_hex"].as_str().unwrap()
        );
        assert_eq!(
            to_hex(&result.serialize().unwrap()),
            row["result_sig_hex"].as_str().unwrap()
        );
        assert_eq!(result.serialize().unwrap(), base.serialize().unwrap());
    }
    for row in features["pair_similarity"].as_array().unwrap() {
        let left: TypedSignature = parse(&row["a"]);
        let right: TypedSignature = parse(&row["b"]);
        assert_eq!(
            python_stub_similarity(&left, &right),
            row["expected"].as_f64().unwrap(),
            "pair {}",
            row["name"].as_str().unwrap()
        );
    }
    for row in features["similarity"].as_array().unwrap() {
        let left: TypedSignature = parse(&row["a"]);
        let right: TypedSignature = parse(&row["b"]);
        let base = row["base"].as_f64().unwrap();
        let expected = row["expected"].as_f64().unwrap();
        let actual = feature_similarity(&left, &right, base, python_stub_similarity).unwrap();
        assert!(
            (actual - expected).abs() <= 1e-12,
            "{}: {actual} vs {expected}",
            row["name"].as_str().unwrap()
        );
    }

    let mut bad_feature = parse_features(&features["payloads"][2]["features"])
        .into_iter()
        .next()
        .unwrap();
    bad_feature
        .attachment
        .push(("nan".to_string(), FeatureValue::Float(f64::NAN)));
    assert!(matches!(
        serialize_feature_payload(&[bad_feature]),
        Err(ModelError::NonFiniteFeatureFloat(_))
    ));

    let multi = features["similarity"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["name"].as_str() == Some("two_vs_three"))
        .unwrap();
    let left: TypedSignature = parse(&multi["a"]);
    let right: TypedSignature = parse(&multi["b"]);
    assert!(matches!(
        feature_similarity(&left, &right, 0.5, |_, _| f64::NAN),
        Err(ModelError::Math(MathError::NonFiniteMatrixValue { .. }))
    ));
}

#[test]
fn subgraph_matches_python() {
    let snap = snapshot();
    let subgraph = &snap["subgraph"];

    let key_rows = subgraph["edge_keys"].as_array().unwrap();
    assert_eq!(key_rows.len(), 48);
    for row in key_rows {
        let edge_type = EdgeType::from_name(row["edge_type"].as_str().unwrap()).unwrap();
        let src = NodeId(row["src"].as_u64().unwrap());
        let dst = NodeId(row["dst"].as_u64().unwrap());
        let mut expected = EdgeKey::new(
            NodeId(row["canonical_src"].as_u64().unwrap()),
            NodeId(row["canonical_dst"].as_u64().unwrap()),
            edge_type,
        );
        let canonical = canonical_edge_key(src, dst, edge_type);
        assert_eq!(canonical, expected);
        if edge_type.is_undirected() {
            assert_eq!(canonical, canonical_edge_key(dst, src, edge_type));
        } else {
            assert_eq!(
                canonical_edge_key(dst, src, edge_type),
                EdgeKey::new(dst, src, edge_type)
            );
        }
        assert_eq!(canonical.canonical(), canonical);
        expected = EdgeKey::new(canonical.src, canonical.dst, edge_type);
        assert_eq!(
            canonical.sort_key(),
            (
                expected.src.0.min(expected.dst.0),
                expected.src.0.max(expected.dst.0),
                edge_type.value()
            )
        );
    }

    let mixed = [
        EdgeKey::new(NodeId(5), NodeId(2), EdgeType::OrientationContinuity),
        EdgeKey::new(NodeId(2), NodeId(5), EdgeType::OrientationContinuity),
        EdgeKey::new(NodeId(9), NodeId(1), EdgeType::JunctionContour),
        EdgeKey::new(NodeId(1), NodeId(9), EdgeType::JunctionContour),
        EdgeKey::new(NodeId(4), NodeId(4), EdgeType::Degree),
        EdgeKey::new(NodeId(3), NodeId(7), EdgeType::CoActivation),
        EdgeKey::new(NodeId(6), NodeId(1), EdgeType::CoActivation),
        EdgeKey::new(NodeId(8), NodeId(2), EdgeType::TextureBoundaryEdge),
    ];
    let mut ordered: Vec<EdgeKey> = mixed.iter().map(|key| key.canonical()).collect();
    ordered.sort_unstable_by_key(|key| key.sort_key());
    let expected_sorted = subgraph["sorted_edges"].as_array().unwrap();
    assert_eq!(ordered.len(), expected_sorted.len());
    for (key, row) in ordered.iter().zip(expected_sorted) {
        assert_eq!(key.edge_type.name(), row["edge_type"].as_str().unwrap());
        assert_eq!(key.src.0, row["canonical_src"].as_u64().unwrap());
        assert_eq!(key.dst.0, row["canonical_dst"].as_u64().unwrap());
    }
    let unique: BTreeSet<EdgeKey> = ordered.iter().copied().collect();
    assert_eq!(unique.len() + 1, ordered.len());

    for case in subgraph["anchor_positions"].as_array().unwrap() {
        let raw_nodes: Vec<NodeId> = case["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| NodeId(value.as_u64().unwrap()))
            .collect();
        let nodes: BTreeSet<NodeId> = raw_nodes.into_iter().collect();
        let mut owned: Vec<Box<dyn AnchorSource>> = Vec::new();
        for source in case["sources"].as_array().unwrap() {
            let mut values: HashMap<NodeId, [f64; 2]> = HashMap::new();
            for (key, position) in source["values"].as_object().unwrap() {
                let node = NodeId(key.parse::<u64>().unwrap());
                let pair = position.as_array().unwrap();
                values.insert(node, [pair[0].as_f64().unwrap(), pair[1].as_f64().unwrap()]);
            }
            match source["kind"].as_str().unwrap() {
                "map" => {
                    let map: BTreeMap<NodeId, [f64; 2]> = values.into_iter().collect();
                    owned.push(Box::new(map));
                }
                "lookup" => {
                    owned.push(Box::new(LookupSource(move |node: NodeId| {
                        values.get(&node).copied()
                    })));
                }
                other => panic!("unknown source kind: {other}"),
            }
        }
        let refs: Vec<&dyn AnchorSource> = owned.iter().map(|source| source.as_ref()).collect();
        let actual = anchor_positions_for(&nodes, &refs);
        let mut expected = BTreeMap::new();
        if let Some(result) = case["result"].as_object() {
            for (key, position) in result {
                let node = NodeId(key.parse::<u64>().unwrap());
                let pair = position.as_array().unwrap();
                expected.insert(node, [pair[0].as_f64().unwrap(), pair[1].as_f64().unwrap()]);
            }
        }
        assert_eq!(actual, expected);
    }

    let mut map = BTreeMap::new();
    map.insert(NodeId(1), [1.0, 2.0]);
    let sub = Subgraph {
        anchor_of_node: map,
        ..Subgraph::default()
    };
    let nodes: BTreeSet<NodeId> = [NodeId(1), NodeId(2)].into_iter().collect();
    let result = anchor_positions_for(&nodes, &[&sub]);
    assert_eq!(result.len(), 1);
    assert_eq!(result.get(&NodeId(1)), Some(&[1.0, 2.0]));
}

#[test]
fn serde_roundtrip_all_public_structs() {
    let snap = snapshot();
    for entry in snap["signatures"].as_array().unwrap() {
        let sig: TypedSignature = parse(&entry["spec"]);
        let json = serde_json::to_value(&sig).unwrap();
        let back: TypedSignature = parse(&json);
        assert_eq!(back, sig);
    }
    for entry in snap["detections"].as_array().unwrap() {
        let det: Detection = parse(&entry["spec"]);
        let json = serde_json::to_value(&det).unwrap();
        let back: Detection = parse(&json);
        assert_eq!(back, det);
    }
    for row in snap["features"]["payloads"].as_array().unwrap() {
        for feature in parse_features(&row["features"]) {
            let json = serde_json::to_value(&feature).unwrap();
            let back: NamedFeature = parse(&json);
            assert_eq!(back, feature);
        }
    }
    for row in snap["features"]["similarity"].as_array().unwrap() {
        for key in ["a", "b"] {
            let sig: TypedSignature = parse(&row[key]);
            let json = serde_json::to_value(&sig).unwrap();
            let back: TypedSignature = parse(&json);
            assert_eq!(back, sig);
        }
    }
    for row in snap["place_key"]["configs"].as_array().unwrap() {
        let config: PlaceKeyConfig = parse(&row["config"]);
        let back: PlaceKeyConfig = parse(&serde_json::to_value(&config).unwrap());
        assert_eq!(back, config);
    }
    for row in snap["place_key"]["salted"].as_array().unwrap() {
        let anchor: PlaceAnchor = parse(&row["anchor"]);
        let back: PlaceAnchor = parse(&serde_json::to_value(&anchor).unwrap());
        assert_eq!(back, anchor);
    }
    for edge in EdgeType::ALL {
        let back: EdgeType = parse(&serde_json::to_value(edge).unwrap());
        assert_eq!(back, edge);
    }
    for category in EdgeCategory::ALL {
        let back: EdgeCategory = parse(&serde_json::to_value(category).unwrap());
        assert_eq!(back, category);
    }
    for kind in JunctionFamily::ALL {
        let back: JunctionFamily = parse(&serde_json::to_value(kind).unwrap());
        assert_eq!(back, kind);
    }

    let mut sub = Subgraph::default();
    assert!(sub.is_empty());
    sub.nodes.extend([NodeId(1), NodeId(2)]);
    sub.edges
        .insert(EdgeKey::new(NodeId(2), NodeId(1), EdgeType::Degree).canonical());
    sub.weights
        .insert(EdgeKey::new(NodeId(1), NodeId(2), EdgeType::Degree), 0.5);
    sub.node_weights.insert(NodeId(1), 0.75);
    sub.anchor_of_node.insert(NodeId(1), [1.0, 2.0]);
    sub.perceptual_prepared = true;
    assert!(!sub.is_empty());
    let json = serde_json::to_string(&sub).unwrap();
    let back: Subgraph = serde_json::from_str(&json).unwrap();
    assert_eq!(back, sub);
    assert_eq!(back.weights, sub.weights);
    assert_eq!(back.node_weights, sub.node_weights);
    assert_eq!(back.anchor_of_node, sub.anchor_of_node);
    assert!(back.perceptual_prepared);
    let mut other = sub.clone();
    other.weights.clear();
    other.node_weights.clear();
    other.anchor_of_node.clear();
    other.perceptual_prepared = false;
    assert_eq!(sub, other);
    other.nodes.remove(&NodeId(2));
    assert_ne!(sub, other);

    let ids = (NodeId(7), PlaceId(9), EdgeId(11));
    assert_eq!(
        parse::<NodeId>(&serde_json::to_value(ids.0).unwrap()),
        NodeId(7)
    );
    assert_eq!(
        parse::<PlaceId>(&serde_json::to_value(ids.1).unwrap()),
        PlaceId(9)
    );
    assert_eq!(
        parse::<EdgeId>(&serde_json::to_value(ids.2).unwrap()),
        EdgeId(11)
    );
    let digest: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
        0xff,
    ];
    let sig_hash = SigHash::from_bytes(digest);
    assert_eq!(sig_hash.to_bytes(), digest);
    assert_eq!(sig_hash.to_hex(), "00112233445566778899aabbccddeeff");
    assert_eq!(
        parse::<SigHash>(&serde_json::to_value(sig_hash).unwrap()),
        sig_hash
    );
}
