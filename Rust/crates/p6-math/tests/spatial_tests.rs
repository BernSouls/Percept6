//! Golden parity tests for the spatial hash, boxes, tangents and distances.

mod common;

use common::*;
use p6_math::spatial::{anchor_in_boxes, pos_dist, tangent_at, SpatialHash};

fn point(v: &serde_json::Value) -> [f64; 2] {
    let p = vec_f64(v);
    [p[0], p[1]]
}

fn anchors(v: &serde_json::Value) -> Vec<(u64, [f64; 2])> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            let pair = entry.as_array().unwrap();
            (pair[0].as_u64().unwrap(), point(&pair[1]))
        })
        .collect()
}

#[test]
fn spatial_hash_matches_python() {
    let snap = snapshot();
    let h = &snap["spatial"]["hash"];
    let positions = anchors(&h["positions"]);
    let cell_size = h["cell_size"].as_f64().unwrap();
    let grid = SpatialHash::new(positions, cell_size);
    assert_close(grid.cell_size(), cell_size, "cell_size");

    for query in h["queries"].as_array().unwrap() {
        let center = point(&query["pos"]);
        let radius = query["radius"].as_f64().unwrap();
        let got = grid.neighbors(center, radius);
        let expected = anchors(&query["out"]);
        assert_eq!(
            got.len(),
            expected.len(),
            "neighbor count at {center:?} r={radius}"
        );
        for ((got_anchor, got_pos), (want_anchor, want_pos)) in got.iter().zip(&expected) {
            assert_eq!(got_anchor, want_anchor, "anchor order at {center:?}");
            assert_close(got_pos[0], want_pos[0], "neighbor x");
            assert_close(got_pos[1], want_pos[1], "neighbor y");
        }
    }
}

#[test]
fn spatial_hash_cell_size_is_floored() {
    let grid = SpatialHash::new([], 0.0);
    assert_close(grid.cell_size(), 1e-9, "floored cell size");
    assert!(grid.neighbors([0.0, 0.0], 0.0).is_empty());
}

#[test]
fn boxes_match_python() {
    let snap = snapshot();
    for case in snap["spatial"]["anchor_in_boxes"].as_array().unwrap() {
        let boxes: Vec<[f64; 4]> = case["boxes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| {
                let values = vec_f64(b);
                [values[0], values[1], values[2], values[3]]
            })
            .collect();
        let got = anchor_in_boxes(point(&case["point"]), &boxes);
        assert_eq!(got, case["out"].as_bool().unwrap(), "box case {case}");
    }
    assert!(anchor_in_boxes([1e9, -1e9], &[]));
}

#[test]
fn tangents_match_python() {
    let snap = snapshot();
    for case in snap["spatial"]["tangent_at"].as_array().unwrap() {
        let polyline: Vec<[f64; 2]> = case["polyline"]
            .as_array()
            .unwrap()
            .iter()
            .map(point)
            .collect();
        let got = tangent_at(
            &polyline,
            case["at_start"].as_bool().unwrap(),
            case["span"].as_u64().unwrap() as usize,
        );
        assert_close(got, case["out"].as_f64().unwrap(), "tangent_at");
    }
    assert_eq!(tangent_at(&[[0.0, 0.0]], true, 3), 0.0);
}

#[test]
fn distances_match_python() {
    let snap = snapshot();
    for case in snap["spatial"]["pos_dist"].as_array().unwrap() {
        let got = pos_dist(&vec_f64(&case["a"]), &vec_f64(&case["b"]));
        assert_close(got, case["out"].as_f64().unwrap(), "pos_dist");
    }
}
