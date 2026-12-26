//! Golden parity tests for population coding and graded mover's distance.

mod common;

use common::*;
use p6_math::population::*;
use p6_math::MathError;
use serde_json::Value;

fn population(v: &Value) -> Vec<Vec<f64>> {
    v.as_array()
        .expect("population array")
        .iter()
        .map(vec_f64)
        .collect()
}

fn optional_f64(v: &Value) -> Option<f64> {
    v.as_f64()
}

fn assert_opt_close(got: Option<f64>, expected: Option<f64>, label: &str) {
    match (got, expected) {
        (Some(a), Some(e)) => assert_close(a, e, label),
        (None, None) => {}
        other => panic!("{label}: option mismatch {other:?}"),
    }
}

fn axes(v: &Value) -> Vec<PopAxis> {
    v.as_array().unwrap().iter().map(pop_axis).collect()
}

fn units(v: &Value) -> Vec<AxisUnit> {
    v.as_array().unwrap().iter().map(axis_unit).collect()
}

#[test]
fn tuning_curves_match_python() {
    let snap = snapshot();
    let p = &snap["population"];

    for case in p["soft_bump_bins"].as_array().unwrap() {
        let axis = pop_axis(&case["axis"]);
        let got = soft_bump_bins(case["center_bins"].as_f64().unwrap(), &axis);
        assert_vec_close(&got, &vec_f64(&case["out"]), "soft_bump_bins");
    }

    for case in p["soft_bump_from_value"].as_array().unwrap() {
        let axis = pop_axis(&case["axis"]);
        let got = soft_bump_from_value(
            case["value"].as_f64().unwrap(),
            case["lo"].as_f64().unwrap(),
            case["hi"].as_f64().unwrap(),
            &axis,
        );
        assert_vec_close(&got, &vec_f64(&case["out"]), "soft_bump_from_value");
    }

    for case in p["population_centre_bins"].as_array().unwrap() {
        let axis = pop_axis(&case["axis"]);
        let got = population_centre_bins(&vec_f64(&case["vec"]), &axis).unwrap();
        assert_close(got, case["out"].as_f64().unwrap(), "population_centre_bins");
    }

    for case in p["merge_populations"].as_array().unwrap() {
        let axis_list = axes(&case["axes"]);
        let got = merge_populations(
            &population(&case["pop_a"]),
            case["n_a"].as_f64().unwrap(),
            &population(&case["pop_b"]),
            case["n_b"].as_f64().unwrap(),
            &axis_list,
        );
        let expected = population(&case["out"]);
        assert_eq!(got.len(), expected.len(), "merge axis count");
        for (g, e) in got.iter().zip(&expected) {
            assert_vec_close(g, e, "merge_populations");
        }
    }

    for case in p["mixture_bins"].as_array().unwrap() {
        let axis = pop_axis(&case["axis"]);
        let centers = vec_f64(&case["centers"]);
        let weights: Option<Vec<f64>> = case["weights"]
            .as_array()
            .map(|a| vec_f64(&Value::Array(a.clone())));
        let got = mixture_bins(&centers, &axis, weights.as_deref()).unwrap();
        assert_vec_close(&got, &vec_f64(&case["out"]), "mixture_bins");
    }
}

#[test]
fn overlap_similarity_matches_python() {
    let snap = snapshot();
    let p = &snap["population"];

    for case in p["centered_cosine"].as_array().unwrap() {
        let got = centered_cosine(&vec_f64(&case["a"]), &vec_f64(&case["b"]));
        assert_close(got, case["out"].as_f64().unwrap(), "centered_cosine");
    }

    for case in p["informative"].as_array().unwrap() {
        let got = informative(&vec_f64(&case["vec"]));
        assert_eq!(got, case["out"].as_bool().unwrap(), "informative");
    }

    for case in p["axis_similarity"].as_array().unwrap() {
        let a = vec_f64(&case["a"]);
        let b = vec_f64(&case["b"]);
        assert_opt_close(
            axis_similarity_measured(&a, &b),
            optional_f64(&case["measured"]),
            "axis_similarity_measured",
        );
        assert_close(
            axis_similarity(&a, &b),
            case["scalar"].as_f64().unwrap(),
            "axis_similarity",
        );
    }

    for case in p["population_similarity"].as_array().unwrap() {
        let pop_a = population(&case["pop_a"]);
        let pop_b = population(&case["pop_b"]);
        let axis_list = axes(&case["axes"]);
        let (sim, cov) = population_similarity_measured(&pop_a, &pop_b, &axis_list);
        let expected_sim = optional_f64(&case["measured"][0]);
        assert_opt_close(sim, expected_sim, "population_similarity_measured sim");
        assert_close(
            cov,
            case["measured"][1].as_f64().unwrap(),
            "population_similarity_measured cov",
        );
        assert_opt_close(
            population_similarity(&pop_a, &pop_b, &axis_list),
            optional_f64(&case["scalar"]),
            "population_similarity",
        );
    }

    for case in p["aligned_population_similarity"].as_array().unwrap() {
        let got = aligned_population_similarity(
            &population(&case["pop_a"]),
            &population(&case["pop_b"]),
            &axes(&case["axes"]),
        );
        assert_opt_close(
            got,
            optional_f64(&case["out"]),
            "aligned_population_similarity",
        );
    }

    for case in p["overlap_matrix"].as_array().unwrap() {
        let pop_a: Vec<Vec<Vec<f64>>> = case["pop_a"]
            .as_array()
            .unwrap()
            .iter()
            .map(population)
            .collect();
        let pop_b: Vec<Vec<Vec<f64>>> = case["pop_b"]
            .as_array()
            .unwrap()
            .iter()
            .map(population)
            .collect();
        let got = population_overlap_matrix(&pop_a, &pop_b, &axes(&case["axes"]));
        let expected = matrix_f64(&case["out"]);
        assert_eq!(got.len(), expected.len(), "matrix rows");
        for (got_row, expected_row) in got.iter().zip(&expected) {
            assert_eq!(got_row.len(), expected_row.len(), "matrix cols");
            for (g, e) in got_row.iter().zip(expected_row) {
                assert!((g - e).abs() <= 1e-9, "matrix cell rust {g} vs python {e}");
            }
        }
    }
}

#[test]
fn axis_units_match_python() {
    let snap = snapshot();
    for case in snap["distance"]["axis_units"].as_array().unwrap() {
        let unit = axis_unit(&case["unit"]);
        assert_close(unit.span(), case["span"].as_f64().unwrap(), "span");
        assert_eq!(unit.is_key(), case["is_key"].as_bool().unwrap(), "is_key");
        assert_close(
            unit.default_sigma(),
            case["default_sigma"].as_f64().unwrap(),
            "default_sigma",
        );
        assert_close(unit.max_w1(), case["max_w1"].as_f64().unwrap(), "max_w1");
    }
}

#[test]
fn population_distance_matches_python() {
    let snap = snapshot();
    let d = &snap["distance"];

    for case in d["population_distance"].as_array().unwrap() {
        let unit = axis_unit(&case["unit"]);
        let vec_a = case["vec_a"].as_array().map(|_| vec_f64(&case["vec_a"]));
        let vec_b = case["vec_b"].as_array().map(|_| vec_f64(&case["vec_b"]));
        let got = population_distance(vec_a.as_deref(), vec_b.as_deref(), &unit);
        assert_opt_close(got, optional_f64(&case["out"]), "population_distance");
    }

    for case in d["axes_opposed"].as_array().unwrap() {
        let got = axes_opposed(
            &vec_f64(&case["vec_a"]),
            &vec_f64(&case["vec_b"]),
            &axis_unit(&case["unit"]),
        );
        assert_eq!(got, case["out"].as_bool().unwrap(), "axes_opposed");
    }

    for case in d["axis_similarity_from_distance"].as_array().unwrap() {
        let sigma = case["sigma"].as_f64().unwrap_or(DEFAULT_SIGMA);
        let got = axis_similarity_from_distance(case["distance"].as_f64().unwrap(), sigma).unwrap();
        assert_close(
            got,
            case["out"].as_f64().unwrap(),
            "axis_similarity_from_distance",
        );
    }
}

#[test]
fn masked_similarity_matches_python() {
    let snap = snapshot();
    let d = &snap["distance"];

    for case in d["population_similarity_masked"].as_array().unwrap() {
        let pop_a = case["pop_a"].as_array().map(|_| population(&case["pop_a"]));
        let pop_b = case["pop_b"].as_array().map(|_| population(&case["pop_b"]));
        let unit_list = units(&case["units"]);
        let agg = match case["agg"].as_str().unwrap() {
            "mean" => Aggregation::Mean,
            "min" => Aggregation::Min,
            other => panic!("unexpected aggregation {other}"),
        };
        let (sim, cov) = population_similarity_masked(
            pop_a.as_deref(),
            pop_b.as_deref(),
            &unit_list,
            case["sigma"].as_f64(),
            agg,
            case["coverage_floor"].as_f64().unwrap(),
            case["veto"].as_bool().unwrap(),
        )
        .unwrap();
        assert_opt_close(sim, optional_f64(&case["out"][0]), "masked sim");
        assert_close(cov, case["out"][1].as_f64().unwrap(), "masked coverage");
    }

    for case in d["per_axis_distances"].as_array().unwrap() {
        let pop_a = case["pop_a"].as_array().map(|_| population(&case["pop_a"]));
        let pop_b = case["pop_b"].as_array().map(|_| population(&case["pop_b"]));
        let (got, cov) =
            per_axis_distances(pop_a.as_deref(), pop_b.as_deref(), &units(&case["units"]));
        let expected_names: Vec<&str> = case["names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let got_names: Vec<&str> = got.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(got_names, expected_names, "axis names");
        let expected_dist = case["distances"].as_array().unwrap();
        for ((_, got_d), expected_d) in got.iter().zip(expected_dist) {
            assert_opt_close(*got_d, optional_f64(expected_d), "per-axis distance");
        }
        assert_close(cov, case["coverage"].as_f64().unwrap(), "per-axis coverage");
    }

    let unknown = d["unknown"].as_f64().unwrap();
    let quantized = |v: &Value| -> Vec<Option<f64>> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| {
                let f = x.as_f64().unwrap();
                if f == unknown {
                    None
                } else {
                    Some(f)
                }
            })
            .collect()
    };
    for case in d["identity_mismatch"].as_array().unwrap() {
        let got = identity_mismatch(
            &quantized(&case["a"]),
            &quantized(&case["b"]),
            &units(&case["units"]),
        );
        assert_eq!(got, case["out"].as_bool().unwrap(), "identity_mismatch");
    }
}

#[test]
fn population_rejects_invalid_inputs() {
    assert!(PopAxis::new("bad", 0, false, 1.0, 1.0).is_err());
    assert!(PopAxis::new("bad", 4, false, 0.0, 1.0).is_err());
    assert!(PopAxis::new("bad", 4, false, -1.0, 1.0).is_err());
    assert!(PopAxis::new("bad", 4, false, f64::NAN, 1.0).is_err());
    assert!(PopAxis::new("bad", 4, false, 1.0, -0.1).is_err());

    let axis = PopAxis::with_defaults("lin", 4, false).unwrap();
    assert_eq!(
        population_centre_bins(&[0.1, 0.2], &axis),
        Err(MathError::VectorLength {
            axis: "lin".into(),
            got: 2,
            expected: 4,
        })
    );
    assert!(matches!(
        mixture_bins(&[1.0, 2.0], &axis, Some(&[1.0])),
        Err(MathError::WeightLengthMismatch { .. })
    ));
    assert!(validate_population(&[vec![0.25; 4]], std::slice::from_ref(&axis)).is_ok());
    assert!(matches!(
        validate_population(&[vec![1.0, -0.1, 0.0, 0.0]], std::slice::from_ref(&axis)),
        Err(MathError::InvalidActivity { .. })
    ));
    assert!(matches!(
        validate_population(&[vec![0.25; 3]], std::slice::from_ref(&axis)),
        Err(MathError::VectorLength { .. })
    ));
    assert!(matches!(
        validate_population(&[], std::slice::from_ref(&axis)),
        Err(MathError::PopulationArity { .. })
    ));
    assert!(matches!(
        axis_similarity_from_distance(0.5, 0.0),
        Err(MathError::NonPositiveSigma(_))
    ));
    assert!(matches!(
        axis_similarity_from_distance(0.5, -1.0),
        Err(MathError::NonPositiveSigma(_))
    ));

    let unit = AxisUnit::new("lin", 8, 0.0, 8.0, false);
    let pop = PopAxis::with_defaults("lin", 8, false).unwrap();
    let bump = soft_bump_bins(2.0, &pop);
    assert!(matches!(
        population_similarity_masked(
            Some(std::slice::from_ref(&bump)),
            Some(std::slice::from_ref(&bump)),
            std::slice::from_ref(&unit),
            Some(0.0),
            Aggregation::Mean,
            1.0,
            true,
        ),
        Err(MathError::NonPositiveSigma(_))
    ));
    assert!(mode_bin(&[]).is_none());
    assert_eq!(mode_bin(&[0.1, 0.5, 0.5, 0.2]), Some(1));

    let key = AxisUnit::new("topo", 4, 0.0, 4.0, false).lookup_key();
    let units = std::slice::from_ref(&key);
    assert!(!identity_mismatch(&[None], &[Some(0.0)], units));
    assert!(!identity_mismatch(&[Some(f64::NAN)], &[Some(0.0)], units));
    assert!(identity_mismatch(&[Some(1.0)], &[Some(1.5)], units));
    assert!(!identity_mismatch(&[Some(1.0)], &[Some(1.4)], units));
}
