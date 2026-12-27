//! Golden parity tests against the live Python front end (`647ddbe`).

use std::collections::BTreeMap;

use p6_core::config::{Config, DenseNormaliser, FrontEndParams, GreyForm};
use p6_features::*;
use serde_json::Value;

const FIXTURE: &str = include_str!("fixtures/python_features_snapshot.json");

fn fixture() -> Value {
    serde_json::from_str(FIXTURE).expect("fixture JSON parses")
}

// ---------------------------------------------------------------- decoding

fn b64_decode(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' => continue,
            other => panic!("invalid base64 byte {other}"),
        };
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
            buf &= (1u32 << bits) - 1;
        }
    }
    out
}

fn hex_decode(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0);
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex"))
        .collect()
}

fn grid_f32_from(v: &Value) -> Grid2D<f32> {
    let h = v["h"].as_u64().expect("h") as usize;
    let w = v["w"].as_u64().expect("w") as usize;
    let bytes = b64_decode(v["b64"].as_str().expect("b64"));
    assert_eq!(bytes.len(), h * w * 4);
    let data: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Grid2D::new(h, w, data).unwrap()
}

fn grid_f64_from(v: &Value) -> Grid2D<f64> {
    let h = v["h"].as_u64().expect("h") as usize;
    let w = v["w"].as_u64().expect("w") as usize;
    let bytes = b64_decode(v["b64"].as_str().expect("b64"));
    assert_eq!(bytes.len(), h * w * 8);
    let data: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Grid2D::new(h, w, data).unwrap()
}

fn mask_from(v: &Value) -> Grid2D<bool> {
    let h = v["h"].as_u64().expect("h") as usize;
    let w = v["w"].as_u64().expect("w") as usize;
    let bytes = hex_decode(v["bits"].as_str().expect("bits"));
    let mut data = vec![false; h * w];
    for (i, cell) in data.iter_mut().enumerate() {
        *cell = (bytes[i / 8] >> (i % 8)) & 1 != 0;
    }
    Grid2D::new(h, w, data).unwrap()
}

fn rgb8_from(v: &Value) -> RgbImage {
    let h = v["h"].as_u64().expect("h") as usize;
    let w = v["w"].as_u64().expect("w") as usize;
    let bytes = hex_decode(v["rgb8"].as_str().expect("rgb8"));
    assert_eq!(bytes.len(), h * w * 3);
    RgbImage::from_rgb8(h, w, &bytes).unwrap()
}

fn rgb_from_planes(v: &Value) -> RgbImage {
    let r = grid_f32_from(&v["r"]);
    let g = grid_f32_from(&v["g"]);
    let b = grid_f32_from(&v["b"]);
    let data: Vec<[f32; 3]> = (0..r.len())
        .map(|i| [r.data()[i], g.data()[i], b.data()[i]])
        .collect();
    RgbImage::new(r.height(), r.width(), data).unwrap()
}

fn crop_image(fx: &Value, name: &str, crop: [usize; 4]) -> RgbImage {
    let v = &fx["images"][name];
    let h = v["h"].as_u64().expect("h") as usize;
    let w = v["w"].as_u64().expect("w") as usize;
    let bytes = hex_decode(v["rgb8"].as_str().expect("rgb8"));
    let [y0, x0, ch, cw] = crop;
    assert!(y0 + ch <= h && x0 + cw <= w);
    let mut out = Vec::with_capacity(ch * cw * 3);
    for y in 0..ch {
        let start = ((y0 + y) * w + x0) * 3;
        out.extend_from_slice(&bytes[start..start + cw * 3]);
    }
    RgbImage::from_rgb8(ch, cw, &out).unwrap()
}

// ---------------------------------------------------------------- assertions

fn assert_close_scalar(label: &str, actual: f64, expected: f64, tol: f64) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual {actual} expected {expected} diff {diff} tol {tol}"
    );
}

fn assert_close_f32(label: &str, actual: &Grid2D<f32>, expected: &Grid2D<f32>, tol: f64) {
    assert_eq!(
        (actual.height(), actual.width()),
        (expected.height(), expected.width()),
        "{label}: shape"
    );
    for i in 0..actual.len() {
        let a = f64::from(actual.data()[i]);
        let e = f64::from(expected.data()[i]);
        let d = (a - e).abs();
        assert!(
            d <= tol,
            "{label}: mismatch at index {i} actual {a} expected {e} diff {d} tol {tol}"
        );
    }
}

fn assert_close_f64(label: &str, actual: &Grid2D<f64>, expected: &Grid2D<f64>, tol: f64) {
    assert_eq!(
        (actual.height(), actual.width()),
        (expected.height(), expected.width()),
        "{label}: shape"
    );
    for i in 0..actual.len() {
        let a = actual.data()[i];
        let e = expected.data()[i];
        let d = (a - e).abs();
        assert!(
            d <= tol,
            "{label}: mismatch at index {i} actual {a} expected {e} diff {d} tol {tol}"
        );
    }
}

fn assert_close_grid_rgb(label: &str, actual: &RgbImage, expected: &RgbImage, tol: f64) {
    assert_eq!(
        (actual.height(), actual.width()),
        (expected.height(), expected.width())
    );
    for i in 0..actual.data().len() {
        for k in 0..3 {
            let a = f64::from(actual.data()[i][k]);
            let e = f64::from(expected.data()[i][k]);
            assert!(
                (a - e).abs() <= tol,
                "{label}: pixel {i} ch {k} actual {a} expected {e}"
            );
        }
    }
}

// ---------------------------------------------------------------- errors

#[test]
fn checked_errors_and_basics() {
    assert!(matches!(
        Grid2D::<f32>::new(0, 3, vec![]),
        Err(FeatureError::EmptyDimensions)
    ));
    assert!(matches!(
        Grid2D::<f32>::new(3, 0, vec![]),
        Err(FeatureError::EmptyDimensions)
    ));
    assert!(matches!(
        Grid2D::<f32>::new(2, 2, vec![0.0; 3]),
        Err(FeatureError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        Grid2D::<f64>::from_fn(0, 2, |_, _| 0.0),
        Err(FeatureError::EmptyDimensions)
    ));
    let g = Grid2D::<f32>::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(g.height(), 2);
    assert_eq!(g.width(), 2);
    assert_eq!(g.len(), 4);
    assert!(!g.is_empty());
    assert_eq!(g.get(1, 1), Some(&4.0));
    assert_eq!(g.get(2, 0), None);
    assert_eq!(g.row(2), None);
    assert_eq!(g.row(1), Some(&[3.0, 4.0][..]));
    assert_eq!(g.map(|v| v * 2.0).data(), &[2.0, 4.0, 6.0, 8.0]);

    assert!(matches!(
        RgbImage::new(0, 1, vec![]),
        Err(FeatureError::EmptyDimensions)
    ));
    assert!(matches!(
        RgbImage::new(2, 2, vec![[0.0; 3]; 3]),
        Err(FeatureError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        RgbImage::from_rgb8(2, 2, &[0u8; 5]),
        Err(FeatureError::ShapeMismatch { .. })
    ));
    let img = RgbImage::from_rgb8(1, 1, &[0, 255, 128]).unwrap();
    assert_eq!(img.height(), 1);
    assert_eq!(img.width(), 1);
    assert_eq!(img.get(0, 0), Some(&[0.0, 1.0, 128.0_f32 / 255.0]));
    assert_eq!(img.get(1, 0), None);
    assert_eq!(img.max_value(), 1.0);
    assert!(img.channel(3).is_err());
    assert_eq!(img.channel(1).unwrap().data(), &[1.0_f32]);

    assert_eq!(srgb_to_linear_f32_value(0.0), 0.0);
    assert_eq!(srgb_to_linear_f64_value(0.0), 0.0);
    assert_eq!(srgb_to_linear_f32_value(1.0), 1.0);
    assert_eq!(srgb_to_linear_f64_value(1.0), 1.0);
    let v = srgb_to_linear_f64_value(0.5);
    assert_close_scalar(
        "linear_to_srgb inverse",
        linear_to_srgb_f64_value(v),
        0.5,
        1e-12,
    );

    assert!(matches!(
        gaussian_filter_f32(&g, -1.0, BorderMode::Reflect),
        Err(FeatureError::InvalidSigma(_))
    ));
    assert!(matches!(
        gaussian_filter_f32(&g, f64::NAN, BorderMode::Reflect),
        Err(FeatureError::InvalidSigma(_))
    ));
    assert!(matches!(
        gaussian_filter_f32(&g, f64::INFINITY, BorderMode::Reflect),
        Err(FeatureError::InvalidSigma(_))
    ));
    let g64 = Grid2D::<f64>::new(1, 2, vec![0.5, 1.5]).unwrap();
    assert!(matches!(
        gaussian_filter_f64(&g64, -0.5, BorderMode::Reflect),
        Err(FeatureError::InvalidSigma(_))
    ));
    assert_eq!(
        gaussian_filter_f32(&g, 0.0, BorderMode::Reflect).unwrap(),
        g
    );
    assert_eq!(
        gaussian_filter_f64(&g64, 0.0, BorderMode::Nearest).unwrap(),
        g64
    );

    let k_even = Grid2D::<f32>::new(2, 2, vec![0.0; 4]).unwrap();
    assert!(matches!(
        convolve2d_reflect(&g, &k_even),
        Err(FeatureError::InvalidKernel(_))
    ));
    assert!(matches!(
        convolve2d_fft_reflect(&g, &k_even),
        Err(FeatureError::InvalidKernel(_))
    ));
    let k_rect = Grid2D::<f32>::new(1, 3, vec![0.0; 3]).unwrap();
    assert!(matches!(
        convolve2d_reflect(&g, &k_rect),
        Err(FeatureError::InvalidKernel(_))
    ));

    let cfg = Config::load_default();
    let bank = GaborBank::build_default(0.125, &cfg.params.frontend).unwrap();
    assert!(bank_sigma(&bank, 99, &cfg.params.frontend).is_err());
    assert!(bank.kernel(99, 0, 0).is_err());
    assert!(matches!(
        quantise_slots(&[0.0; 3]),
        Err(FeatureError::ShapeMismatch { .. })
    ));
    let n = DenseNode {
        x: 1.0,
        y: 2.0,
        scale_index: 0,
        sigma_px: 1.0,
        support_px: 1.5,
        activity: 0.5,
        slots: vec![0.0; 7],
        values: vec![0.1; 7],
        chroma: None,
    };
    assert_eq!(n.anchor(), (1.0, 2.0, 0.0));
    assert_eq!(n.theta(), 0.1);
    assert_eq!(n.coh(), 0.1);
    assert_eq!(n.energy(), 0.1);
    assert_eq!(n.slot("sigma").unwrap(), 0.1);
    assert!(matches!(
        n.slot("missing"),
        Err(FeatureError::UnknownSlot(_))
    ));
}

// ---------------------------------------------------------------- image ops

#[test]
fn image_ops_parity() {
    let fx = fixture();
    let ops = &fx["ops"];
    let cfg = Config::load_default();
    let lens = &cfg.params.lens;

    let step = rgb8_from(&fx["images"]["step_edge"]);
    let lum = linear_grey(&step, cfg.params.colour.grey_form).unwrap();
    let exp_lum = grid_f32_from(&ops["lum_f32"]);
    assert_close_f32("lum_f32", &lum, &exp_lum, 1e-9);

    let resp = grid_f32_from(&ops["response_f32"]);
    let norm = normalize_2d(&resp, None, None, lens).unwrap();
    assert_close_f32(
        "normalize_2d",
        &norm,
        &grid_f32_from(&ops["normalize_2d"]),
        1e-10,
    );
    let norm_custom = normalize_2d(&resp, Some(0.25), Some(1.5), lens).unwrap();
    assert_close_f32(
        "normalize_2d_custom",
        &norm_custom,
        &grid_f32_from(&ops["normalize_2d_custom"]),
        1e-10,
    );

    let blurred = blur_2x(&lum).unwrap();
    assert_close_f32("blur_2x", &blurred, &grid_f32_from(&ops["blur_2x"]), 1e-10);

    let pyramid = build_pyramid(&lum, None, lens).unwrap();
    let exp_pyr = ops["pyramid"].as_array().unwrap();
    assert_eq!(pyramid.len(), exp_pyr.len());
    assert_eq!(pyramid.len(), 4);
    for (i, (level, exp)) in pyramid.iter().zip(exp_pyr).enumerate() {
        assert_close_f32(
            &format!("pyramid level {i}"),
            level,
            &grid_f32_from(exp),
            1e-10,
        );
    }
    let pyr2 = build_pyramid(&lum, Some(2), lens).unwrap();
    let exp_pyr2 = ops["pyramid_2"].as_array().unwrap();
    assert_eq!(pyr2.len(), 2);
    for (i, (level, exp)) in pyr2.iter().zip(exp_pyr2).enumerate() {
        assert_close_f32(
            &format!("pyramid_2 level {i}"),
            level,
            &grid_f32_from(exp),
            1e-10,
        );
    }

    // Serde round trips for Grid2D<f64> and Grid2D<f32>.
    let g64 = grid_f64_from(&ops["grid_f64"]);
    let s = serde_json::to_string(&g64).unwrap();
    let back: Grid2D<f64> = serde_json::from_str(&s).unwrap();
    assert_eq!(back, g64);
    let s32 = serde_json::to_string(&lum).unwrap();
    let back32: Grid2D<f32> = serde_json::from_str(&s32).unwrap();
    assert_eq!(back32, lum);
}

// ---------------------------------------------------------------- filters

#[test]
fn filters_parity() {
    let fx = fixture();
    let filters = &fx["filters"];
    let cfg = Config::load_default();
    let frontend = &cfg.params.frontend;
    let colour = &cfg.params.colour;

    let crop = crop_image(&fx, "coloured_disc", [4, 4, 16, 16]);
    let step = rgb8_from(&fx["images"]["step_edge"]);
    let lum = linear_grey(&step, colour.grey_form).unwrap();
    assert_close_f32(
        "step lum",
        &lum,
        &grid_f32_from(&fx["ops"]["lum_f32"]),
        1e-9,
    );

    // opponent channels, linear and encoded chroma
    let opp = opponent_channels(&crop, true, colour).unwrap();
    let exp = &filters["opponent_linear"];
    assert_close_f32(
        "opponent_linear lum",
        &opp.lum,
        &grid_f32_from(&exp["lum"]),
        1e-9,
    );
    assert_close_f32(
        "opponent_linear rg",
        &opp.rg,
        &grid_f32_from(&exp["rg"]),
        1e-9,
    );
    assert_close_f32(
        "opponent_linear by",
        &opp.by,
        &grid_f32_from(&exp["by"]),
        1e-9,
    );
    let opp_enc = opponent_channels(&crop, false, colour).unwrap();
    let exp = &filters["opponent_encoded"];
    assert_close_f32(
        "opponent_encoded lum",
        &opp_enc.lum,
        &grid_f32_from(&exp["lum"]),
        1e-9,
    );
    assert_close_f32(
        "opponent_encoded rg",
        &opp_enc.rg,
        &grid_f32_from(&exp["rg"]),
        1e-9,
    );
    assert_close_f32(
        "opponent_encoded by",
        &opp_enc.by,
        &grid_f32_from(&exp["by"]),
        1e-9,
    );

    // linear_grey with L*
    let lstar = linear_grey(&crop, GreyForm::Lstar).unwrap();
    assert_close_f32(
        "linear_grey lstar",
        &lstar,
        &grid_f32_from(&filters["linear_grey_lstar"]),
        1e-9,
    );

    // planes_from_rgb uses the adapted luminance and raw signed chroma
    let planes = planes_from_rgb(&crop, true, frontend, colour).unwrap();
    let adapted = luminance_adapt(&opp.lum, frontend).unwrap();
    assert_close_f32("planes lum", &planes.lum, &adapted, 1e-9);
    assert_close_f32("planes rg", &planes.rg, &opp.rg, 1e-9);
    assert_close_f32("planes by", &planes.by, &opp.by, 1e-9);

    // luminance adaptation
    let adapt = luminance_adapt(&lum, frontend).unwrap();
    assert_close_f32(
        "luminance_adapt",
        &adapt,
        &grid_f32_from(&filters["luminance_adapt"]),
        1e-9,
    );

    // retinal centre-surround and ON/OFF split
    let small_lum = linear_grey(&crop, colour.grey_form).unwrap();
    assert_close_f32(
        "small_lum",
        &small_lum,
        &grid_f32_from(&fx["ops"]["small_lum_f32"]),
        1e-9,
    );
    let dog = center_surround(&small_lum, None, None, frontend).unwrap();
    assert_close_f32(
        "center_surround",
        &dog,
        &grid_f32_from(&filters["center_surround"]),
        1e-9,
    );
    let (on, off) = split_on_off(&small_lum, None, frontend).unwrap();
    assert_close_f32("on", &on, &grid_f32_from(&filters["on"]), 1e-9);
    assert_close_f32("off", &off, &grid_f32_from(&filters["off"]), 1e-9);
    let dog_custom = center_surround(&small_lum, Some(2.0), Some(5.0), frontend).unwrap();
    assert_eq!(dog_custom.height(), small_lum.height());

    let contrast = color_contrast(&small_lum, f64::from(colour.color_contrast_radius)).unwrap();
    assert_close_f32(
        "color_contrast",
        &contrast,
        &grid_f32_from(&filters["color_contrast"]),
        1e-9,
    );

    // illuminant estimate and colour constancy
    let disc = rgb8_from(&fx["images"]["coloured_disc"]);
    let illum = illuminant_estimate(&disc, colour.illuminant_top_frac).unwrap();
    let exp_illum = filters["illuminant"].as_array().unwrap();
    for c in 0..3 {
        assert_close_scalar(
            &format!("illuminant[{c}]"),
            f64::from(illum[c]),
            exp_illum[c].as_f64().unwrap(),
            1e-9,
        );
    }
    let corrected = color_constancy(&crop, colour.illuminant_top_frac).unwrap();
    assert_close_grid_rgb(
        "color_constancy",
        &corrected,
        &rgb_from_planes(&filters["color_constancy"]),
        1e-9,
    );

    // opponent retinex
    let ret = compute_opponent_retinex(&crop, 5.0, colour).unwrap();
    let exp = &filters["retinex"];
    assert_close_f64(
        "retinex lum_comp",
        &ret.lum_comp,
        &grid_f64_from(&exp["lum_comp"]),
        1e-9,
    );
    assert_close_f64(
        "retinex rg_comp",
        &ret.rg_comp,
        &grid_f64_from(&exp["rg_comp"]),
        1e-9,
    );
    assert_close_f64(
        "retinex by_comp",
        &ret.by_comp,
        &grid_f64_from(&exp["by_comp"]),
        1e-9,
    );
    assert_close_f64(
        "retinex sat_norm",
        &ret.sat_norm,
        &grid_f64_from(&exp["sat_norm"]),
        1e-9,
    );
    assert_close_f64("retinex hue", &ret.hue, &grid_f64_from(&exp["hue"]), 1e-9);

    // robust noise floor
    let normal_case = filters["noise_floor"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "normal")
        .unwrap();
    for case in filters["noise_floor"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let x: Vec<f64> = case["x"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| match v.as_str() {
                Some("NaN") => f64::NAN,
                Some("inf") => f64::INFINITY,
                Some("-inf") => f64::NEG_INFINITY,
                Some(other) => panic!("unexpected number string {other}"),
                None => v.as_f64().unwrap(),
            })
            .collect();
        let k = case["k"].as_f64().unwrap();
        let (med, mad, floor) = measured_floor(&x, k);
        assert_close_scalar(
            &format!("noise_floor {name} med"),
            med,
            case["med"].as_f64().unwrap(),
            1e-12,
        );
        assert_close_scalar(
            &format!("noise_floor {name} mad"),
            mad,
            case["mad"].as_f64().unwrap(),
            1e-12,
        );
        assert_close_scalar(
            &format!("noise_floor {name} floor"),
            floor,
            case["floor"].as_f64().unwrap(),
            1e-12,
        );
        if name == "empty" || name == "all_nonfinite" {
            assert_eq!((med, mad, floor), (0.0, 0.0, 0.0));
        }
    }
    {
        let x: Vec<f64> = normal_case["x"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let a = measured_floor(&x, 3.0);
        let b = measured_floor_k3(&x);
        assert_eq!(a, b);
    }
}

// ---------------------------------------------------------------- Gabor bank

fn check_bank(fx_bank: &Value, scale: f64, frontend: &FrontEndParams) -> GaborBank {
    let bank = GaborBank::build_default(scale, frontend).unwrap();
    assert_eq!(
        bank.n_theta(),
        fx_bank["n_theta"].as_u64().unwrap() as usize
    );
    assert_eq!(bank.n_sf(), fx_bank["n_sf"].as_u64().unwrap() as usize);
    assert_eq!(
        bank.max_size(),
        fx_bank["max_size"].as_u64().unwrap() as usize
    );
    let exp_theta = fx_bank["theta"].as_array().unwrap();
    assert_eq!(bank.theta().len(), exp_theta.len());
    for (i, v) in exp_theta.iter().enumerate() {
        assert_eq!(bank.theta()[i], v.as_f64().unwrap() as f32, "theta[{i}]");
    }
    let exp_sf = fx_bank["sf"].as_array().unwrap();
    assert_eq!(bank.sf().len(), exp_sf.len());
    for (i, v) in exp_sf.iter().enumerate() {
        assert_eq!(bank.sf()[i], v.as_f64().unwrap() as f32, "sf[{i}]");
    }
    assert_eq!(
        bank.kernels_data().len(),
        bank.n_theta() * bank.n_sf() * bank.n_phases() * bank.max_size() * bank.max_size()
    );
    for k in fx_bank["kernels"].as_array().unwrap() {
        let it = k["it"].as_u64().unwrap() as usize;
        let isf = k["isf"].as_u64().unwrap() as usize;
        let ip = k["ip"].as_u64().unwrap() as usize;
        let got = bank.kernel(it, isf, ip).unwrap();
        let exp = grid_f32_from(&k["grid"]);
        assert_close_f32(&format!("kernel {it},{isf},{ip}"), &got, &exp, 1e-9);
    }
    bank
}

#[test]
fn gabor_parity() {
    let fx = fixture();
    let cfg = Config::load_default();
    let frontend = &cfg.params.frontend;
    let filters = &fx["filters"];

    check_bank(&filters["gabor_a"], 0.125, frontend);
    let bank_b = check_bank(&filters["gabor_b"], 0.03125, frontend);

    let rb = &filters["responses_b"];
    let lum8 = grid_f32_from(&rb["lum8"]);
    // The 8x8 crop's luminance matches the fixture input.
    let step_crop = crop_image(&fx, "step_edge", [0, 0, 8, 8]);
    let lum8_rust = linear_grey(&step_crop, cfg.params.colour.grey_form).unwrap();
    assert_close_f32("lum8", &lum8_rust, &lum8, 1e-9);

    let resp = compute_responses(&bank_b, &lum8, frontend).unwrap();
    assert_eq!(resp.n_theta(), 12);
    assert_eq!(resp.n_sf(), 5);
    assert_eq!(resp.n_phases(), 2);
    assert_eq!((resp.height(), resp.width()), (8, 8));
    let check_slice = |label: &str, got: &[f32], exp_key: &str| {
        let exp = grid_f32_from(&rb[exp_key]);
        assert_eq!(got.len(), exp.len());
        for (i, &gv) in got.iter().enumerate() {
            let a = f64::from(gv);
            let e = f64::from(exp.data()[i]);
            assert!(
                (a - e).abs() <= 1e-9,
                "{label}: mismatch at {i} actual {a} expected {e}"
            );
        }
    };
    check_slice(
        "simple 0,0,0",
        resp.simple_at(0, 0, 0).unwrap(),
        "simple_0_0_0",
    );
    check_slice(
        "simple 3,2,1",
        resp.simple_at(3, 2, 1).unwrap(),
        "simple_3_2_1",
    );
    check_slice("complex 0,0", resp.complex_at(0, 0).unwrap(), "complex_0_0");
    check_slice("complex 3,2", resp.complex_at(3, 2).unwrap(), "complex_3_2");
    check_slice("complex 7,4", resp.complex_at(7, 4).unwrap(), "complex_7_4");
    check_slice("phase 0,0", resp.phase_at(0, 0).unwrap(), "phase_0_0");
    let cg = resp.complex_grid(0, 0).unwrap();
    assert_eq!(cg.data(), resp.complex_at(0, 0).unwrap());

    // FFT path against the Python reflect-padded fftconvolve reference.
    let fft = &filters["fft"];
    let size = fft["size"].as_u64().unwrap() as usize;
    let sigma = fft["sigma"].as_f64().unwrap();
    let sf = fft["sf"].as_f64().unwrap();
    let mut kdata = vec![0.0_f32; size * size];
    for y in 0..size {
        for x in 0..size {
            let dy = y as f64 - 16.0;
            let dx = x as f64 - 16.0;
            let val = (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp()
                * (2.0 * std::f64::consts::PI * sf * dx).cos();
            kdata[y * size + x] = val as f32;
        }
    }
    let kernel = Grid2D::new(size, size, kdata).unwrap();
    let fft_out = convolve2d_fft_reflect(&lum8, &kernel).unwrap();
    let fft_exp = grid_f32_from(&fft["expected"]);
    let mut max_diff = 0.0_f64;
    for i in 0..fft_out.len() {
        let d = (f64::from(fft_out.data()[i]) - f64::from(fft_exp.data()[i])).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    eprintln!("fft vs scipy max diff = {max_diff}");
    assert_close_f32("fft vs scipy", &fft_out, &fft_exp, 1e-4);

    // The same kernel through the direct path agrees with the FFT path.
    let direct = convolve2d_reflect(&lum8, &kernel).unwrap();
    assert_close_f32("direct vs fft", &direct, &fft_out, 3e-5);
    let choose_fft = convolve_same_f32(&lum8, &kernel, 32).unwrap();
    assert_eq!(choose_fft, fft_out);
    let choose_direct = convolve_same_f32(&lum8, &kernel, 33).unwrap();
    assert_eq!(choose_direct, direct);
}

// ---------------------------------------------------------------- polar

fn parse_contours(v: &Value) -> Vec<ContourInput> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let polyline = if c["polyline"].is_null() {
                None
            } else {
                Some(
                    c["polyline"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()])
                        .collect(),
                )
            };
            ContourInput {
                polyline,
                is_closed: c["is_closed"].as_bool().unwrap(),
            }
        })
        .collect()
}

fn parse_polar_options(v: &Value) -> PolarOptions {
    let mut o = PolarOptions::default();
    if let Some(x) = v.get("frag_frac").and_then(Value::as_f64) {
        o.frag_frac = x;
    }
    if let Some(x) = v.get("kappa_cap").and_then(Value::as_f64) {
        o.kappa_cap = x;
    }
    if let Some(x) = v.get("min_points").and_then(Value::as_u64) {
        o.min_points = x as usize;
    }
    if let Some(c) = v.get("center") {
        if c.is_array() {
            o.center = Some([c[0].as_f64().unwrap(), c[1].as_f64().unwrap()]);
        }
    }
    o
}

#[test]
fn polar_parity() {
    let fx = fixture();
    let polar_fx = &fx["polar"];
    for (ci, case) in polar_fx["cases"].as_array().unwrap().iter().enumerate() {
        let contours = parse_contours(&case["contours"]);
        let opts = parse_polar_options(&case["opts"]);
        let (frags, summary) = polar_boundary_fragments(&contours, &opts);
        let exp_frags = case["frags"].as_array().unwrap();
        assert_eq!(frags.len(), exp_frags.len(), "polar case {ci}: frag count");
        for (fi, (f, e)) in frags.iter().zip(exp_frags).enumerate() {
            let ev = |j: usize| e[j].as_f64().unwrap();
            assert_eq!(
                f.contour,
                e[0].as_u64().unwrap() as usize,
                "case {ci} frag {fi} contour"
            );
            assert_eq!(
                f.frag,
                e[1].as_u64().unwrap() as usize,
                "case {ci} frag {fi} index"
            );
            let label = format!("polar case {ci} frag {fi}");
            for (j, actual) in [
                (2, f.mid[0]),
                (3, f.mid[1]),
                (4, f.arc),
                (5, f.kappa_n),
                (6, f.tangent),
                (7, f.theta),
                (8, f.r),
                (13, f.kappa_c),
                (14, f.theta_c),
                (15, f.r_c),
                (16, f.tvr_c),
                (17, f.host_arc_start),
                (18, f.host_arc_end),
            ] {
                assert_close_scalar(&format!("{label} field {j}"), actual, ev(j), 1e-10);
            }
            for (j, idx) in [(9, 0), (10, 1), (11, 2), (12, 3)] {
                assert_eq!(f.bins[idx], ev(j), "{label} bin {idx}");
            }
        }
        if case["summary"].is_null() {
            assert!(summary.is_none(), "polar case {ci}: expected no summary");
        } else {
            let s = summary.expect("summary");
            let e = case["summary"].as_array().unwrap();
            assert_close_scalar(
                &format!("case {ci} center x"),
                s.center[0],
                e[0].as_f64().unwrap(),
                1e-10,
            );
            assert_close_scalar(
                &format!("case {ci} center y"),
                s.center[1],
                e[1].as_f64().unwrap(),
                1e-10,
            );
            assert_close_scalar(&format!("case {ci} R"), s.r, e[2].as_f64().unwrap(), 1e-10);
            assert_close_scalar(
                &format!("case {ci} target"),
                s.target_len,
                e[3].as_f64().unwrap(),
                1e-10,
            );
        }
    }

    for case in polar_fx["arc_split"].as_array().unwrap() {
        let poly: Vec<[f64; 2]> = case["poly"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()])
            .collect();
        let target = case["target"].as_f64().unwrap();
        let got = arc_split(&poly, target);
        let exp = case["frags"].as_array().unwrap();
        assert_eq!(got.len(), exp.len(), "arc_split count target {target}");
        for (fi, (fr, efr)) in got.iter().zip(exp).enumerate() {
            let efr = efr.as_array().unwrap();
            assert_eq!(fr.len(), efr.len(), "arc_split frag {fi} len");
            for (pi, (p, ep)) in fr.iter().zip(efr).enumerate() {
                assert_close_scalar(
                    &format!("arc_split {target} {fi} {pi} x"),
                    p[0],
                    ep[0].as_f64().unwrap(),
                    1e-12,
                );
                assert_close_scalar(
                    &format!("arc_split {target} {fi} {pi} y"),
                    p[1],
                    ep[1].as_f64().unwrap(),
                    1e-12,
                );
            }
        }
    }
    for case in polar_fx["arc_mid"].as_array().unwrap() {
        let fr: Vec<[f64; 2]> = case["fr"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()])
            .collect();
        let (mid, total) = arc_mid(&fr);
        assert_close_scalar("arc_mid x", mid[0], case["mid"][0].as_f64().unwrap(), 1e-12);
        assert_close_scalar("arc_mid y", mid[1], case["mid"][1].as_f64().unwrap(), 1e-12);
        assert_close_scalar(
            "arc_mid total",
            total,
            case["total"].as_f64().unwrap(),
            1e-12,
        );
    }
    for case in polar_fx["axial_wrap"].as_array().unwrap() {
        let x = case["x"].as_f64().unwrap();
        assert_close_scalar(
            "axial_wrap_sf",
            axial_wrap_sf(x),
            case["out"].as_f64().unwrap(),
            1e-12,
        );
    }
    for case in polar_fx["menger"].as_array().unwrap() {
        let pt = |k: &str| [case[k][0].as_f64().unwrap(), case[k][1].as_f64().unwrap()];
        let out = signed_menger(pt("p1"), pt("p2"), pt("p3"), pt("c"));
        assert_close_scalar("signed_menger", out, case["out"].as_f64().unwrap(), 1e-12);
    }
    for case in polar_fx["angle_diff"].as_array().unwrap() {
        let a = case["a"].as_f64().unwrap();
        let b = case["b"].as_f64().unwrap();
        assert_close_scalar(
            "angle_diff",
            angle_diff(a, b),
            case["out"].as_f64().unwrap(),
            1e-12,
        );
    }
    for case in polar_fx["axial_angle_diff"].as_array().unwrap() {
        let a = case["a"].as_f64().unwrap();
        let b = case["b"].as_f64().unwrap();
        assert_close_scalar(
            "axial_angle_diff",
            axial_angle_diff(a, b),
            case["out"].as_f64().unwrap(),
            1e-12,
        );
    }
    assert_eq!(arc_split(&[[0.0, 0.0]], 1.0).len(), 0);
    assert_eq!(arc_split(&[[0.0, 0.0], [1.0, 0.0]], 0.0).len(), 0);
    assert_eq!(arc_mid(&[[1.0, 2.0]]), ([1.0, 2.0], 0.0));
}

// ---------------------------------------------------------------- anchors

#[derive(Debug, Clone)]
struct TestDet {
    id: String,
    alpha: Option<Anchor>,
    rho: Vec<(String, Anchor)>,
}

impl AnchorDetection for TestDet {
    fn alpha(&self) -> Option<&Anchor> {
        self.alpha.as_ref()
    }
    fn rho(&self) -> &[(String, Anchor)] {
        &self.rho
    }
}

fn parse_anchor(v: &Value) -> Anchor {
    match v["t"].as_str().expect("anchor tag") {
        "int" => Anchor::Int(v["v"].as_i64().unwrap()),
        "typed" => Anchor::Typed {
            id: v["id"].as_i64().unwrap(),
            surface: v["surface"].as_i64().unwrap(),
            region: v["region"].as_i64().unwrap(),
            label: v["label"].as_i64().unwrap(),
        },
        "kp" => Anchor::Keypoint(
            v["s"].as_str().unwrap().to_string(),
            v["a"].as_i64().unwrap(),
            v["b"].as_i64().unwrap(),
        ),
        "seg" => Anchor::Segment(v["u"].as_i64().unwrap(), v["idx"].as_i64().unwrap()),
        other => panic!("unknown anchor tag {other}"),
    }
}

fn parse_opt_anchor(v: &Value) -> Option<Anchor> {
    if v.is_null() {
        None
    } else {
        Some(parse_anchor(v))
    }
}

fn parse_positions(v: &Value) -> AnchorPositions {
    let mut map = AnchorPositions::new();
    for item in v.as_array().expect("positions array") {
        let key = parse_anchor(&item[0]);
        let x = item[1][0].as_f64().unwrap();
        let y = item[1][1].as_f64().unwrap();
        map.insert(key, [x, y]);
    }
    map
}

fn parse_det(v: &Value) -> TestDet {
    let rho = v
        .get("rho")
        .and_then(Value::as_array)
        .map(|roles| {
            roles
                .iter()
                .map(|pair| {
                    (
                        pair[0].as_str().unwrap().to_string(),
                        parse_anchor(&pair[1]),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    TestDet {
        id: v["id"].as_str().unwrap().to_string(),
        alpha: parse_opt_anchor(&v["alpha"]),
        rho,
    }
}

fn parse_pos(v: &Value) -> Option<[f64; 2]> {
    if v.is_null() {
        None
    } else {
        Some([v[0].as_f64().unwrap(), v[1].as_f64().unwrap()])
    }
}

fn assert_counts(label: &str, res: &AnchorResolution, expected: &Value) {
    let mut exp: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for (k, v) in expected.as_object().expect("counts object") {
        exp.insert(
            k.clone(),
            (v["hit"].as_u64().unwrap(), v["miss"].as_u64().unwrap()),
        );
    }
    let got: BTreeMap<String, (u64, u64)> = res
        .counts
        .iter()
        .map(|(k, v)| (k.clone(), (v.hit as u64, v.miss as u64)))
        .collect();
    assert_eq!(got, exp, "{label}: counts");
}

#[test]
fn anchors_parity() {
    let fx = fixture();
    let anchors_fx = &fx["anchors"];
    let cfg = Config::load_default();
    let features = &cfg.params.features;

    for case in anchors_fx["bands"].as_array().unwrap() {
        let v = case["v"].as_i64().unwrap();
        let a = Anchor::Int(v);
        assert_eq!(
            peak_band(&a, features),
            case["peak"].as_bool().unwrap(),
            "peak {v}"
        );
        assert_eq!(
            chain_band(&a, features),
            case["chain"].as_bool().unwrap(),
            "chain {v}"
        );
        assert_eq!(
            region_band(&a, features),
            case["region"].as_bool().unwrap(),
            "region {v}"
        );
    }
    for case in anchors_fx["non_int_bands"].as_array().unwrap() {
        let a = parse_anchor(&case["anchor"]);
        assert!(!peak_band(&a, features));
        assert!(!chain_band(&a, features));
        assert!(!region_band(&a, features));
    }
    for case in anchors_fx["typed_key"].as_array().unwrap() {
        let input = parse_anchor(&case["in"]);
        let out = parse_anchor(&case["out"]);
        assert_eq!(typed_anchor_key(&input), out);
    }

    for case in anchors_fx["nearest"].as_array().unwrap() {
        let dets: Vec<TestDet> = case["dets"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_det)
            .collect();
        let positions = parse_positions(&case["positions"]);
        let pos = parse_pos(&case["pos"]);
        let name = case["name"].as_str().unwrap();
        let mut table = AnchorResolution::new();
        let res = nearest(&dets, pos, Some(&positions), name, &mut table);
        let got_index = res.map(|d| dets.iter().position(|x| std::ptr::eq(x, d)).unwrap());
        let exp_index = case["expected_index"].as_u64().map(|v| v as usize);
        assert_eq!(got_index, exp_index, "nearest {name}: chosen index");
        assert_counts(name, &table, &case["counts"]);
    }

    for case in anchors_fx["nearest_all"].as_array().unwrap() {
        let dets: Vec<TestDet> = case["dets"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_det)
            .collect();
        let positions = parse_positions(&case["positions"]);
        let pos = parse_pos(&case["pos"]);
        let name = case["name"].as_str().unwrap();
        let mut table = AnchorResolution::new();
        let res = nearest_all(&dets, pos, Some(&positions), name, &mut table);
        let got_ids: Vec<&str> = res.iter().map(|d| d.id.as_str()).collect();
        let exp_ids: Vec<&str> = case["expected_indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| dets[v.as_u64().unwrap() as usize].id.as_str())
            .collect();
        assert_eq!(got_ids, exp_ids, "nearest_all {name}: chosen ids");
        assert_counts(name, &table, &case["counts"]);
    }

    for case in anchors_fx["chain_member_peaks"].as_array().unwrap() {
        let det = parse_det(&case["det"]);
        let got = chain_member_peaks(&det, features);
        let exp: Vec<i64> = case["expected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(got, exp, "chain_member_peaks {}", det.id);
    }

    let rows: Vec<TestDet> = anchors_fx["bo_rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(parse_det)
        .collect();
    let row_index: BTreeMap<String, usize> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| (r.id.clone(), i))
        .collect();
    let mut bo_by: BTreeMap<i64, Vec<TestDet>> = BTreeMap::new();
    for pair in anchors_fx["bo_by"].as_array().unwrap() {
        let peak = pair[0].as_i64().unwrap();
        let list: Vec<TestDet> = pair[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|idv| rows[row_index[idv.as_str().unwrap()]].clone())
            .collect();
        bo_by.insert(peak, list);
    }
    let bo_positions = parse_positions(&anchors_fx["bo_positions"]);

    for case in anchors_fx["bo_chain"].as_array().unwrap() {
        let det = parse_det(&case["det"]);
        let expected = &case["expected"];
        let extra: Vec<TestDet> = if expected["bo_dets"].is_null() {
            Vec::new()
        } else {
            expected["bo_dets"]
                .as_array()
                .unwrap()
                .iter()
                .map(parse_det)
                .collect()
        };
        let extra_refs: Vec<&TestDet> = extra.iter().collect();
        let bo_dets = if expected["bo_dets"].is_null() {
            None
        } else {
            Some(extra_refs.as_slice())
        };
        let mut table = AnchorResolution::new();
        let res = bo_for_chain(
            &det,
            &bo_by,
            Some(&bo_positions),
            bo_dets,
            features,
            &mut table,
        );
        let got_ids: Vec<&str> = res.iter().map(|d| d.id.as_str()).collect();
        let exp_ids: Vec<&str> = expected["expected_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(got_ids, exp_ids, "bo_for_chain {}", case["name"]);
        assert_counts(
            &format!("bo_for_chain {}", case["name"]),
            &table,
            &expected["counts"],
        );
    }

    for case in anchors_fx["bo_region"].as_array().unwrap() {
        let dets: Vec<TestDet> = case["dets"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_det)
            .collect();
        let positions = parse_positions(&case["positions"]);
        let region_anchor = parse_opt_anchor(&case["region_anchor"]);
        let mut table = AnchorResolution::new();
        let res = bo_for_region(
            region_anchor.as_ref(),
            &dets,
            Some(&positions),
            "contour.bo",
            &mut table,
        );
        assert_eq!(
            res.map(|d| d.id.as_str()),
            case["expected_id"].as_str(),
            "bo_for_region {}",
            case["name"]
        );
        assert_counts(
            &format!("bo_for_region {}", case["name"]),
            &table,
            &case["counts"],
        );
    }

    let mut table = AnchorResolution::new();
    table.count("x", true);
    table.count("x", false);
    assert_eq!(table.get("x").unwrap().hit, 1);
    assert_eq!(table.get("x").unwrap().miss, 1);
    table.clear();
    assert!(table.get("x").is_none());
    assert_eq!(AnchorResolution::new(), AnchorResolution::default());
}

// ---------------------------------------------------------------- dense field

struct DecodedNode {
    x: u8,
    y: u8,
    scale: u8,
    activity: f32,
    theta: f64,
    coh: f64,
    energy: f32,
    lum: f32,
    rg: f32,
    by: f32,
    sigma: f64,
    slots: [u8; 7],
    chroma: Option<(f64, f64)>,
}

fn decode_nodes(s: &str) -> Vec<DecodedNode> {
    let bytes = b64_decode(s);
    let mut pos = 0usize;
    let mut out = Vec::new();
    let read_f32 = |bytes: &[u8], pos: &mut usize| -> f32 {
        let v = f32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    };
    let read_f64 = |bytes: &[u8], pos: &mut usize| -> f64 {
        let v = f64::from_le_bytes(bytes[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        v
    };
    while pos < bytes.len() {
        let x = bytes[pos];
        let y = bytes[pos + 1];
        let scale = bytes[pos + 2];
        pos += 3;
        let activity = read_f32(&bytes, &mut pos);
        let theta = read_f64(&bytes, &mut pos);
        let coh = read_f64(&bytes, &mut pos);
        let energy = read_f32(&bytes, &mut pos);
        let lum = read_f32(&bytes, &mut pos);
        let rg = read_f32(&bytes, &mut pos);
        let by = read_f32(&bytes, &mut pos);
        let sigma = read_f64(&bytes, &mut pos);
        let mut slots = [0u8; 7];
        slots.copy_from_slice(&bytes[pos..pos + 7]);
        pos += 7;
        let flag = bytes[pos];
        pos += 1;
        let chroma = if flag == 0 {
            None
        } else {
            let tc = read_f64(&bytes, &mut pos);
            let cc = read_f64(&bytes, &mut pos);
            Some((tc, cc))
        };
        out.push(DecodedNode {
            x,
            y,
            scale,
            activity,
            theta,
            coh,
            energy,
            lum,
            rg,
            by,
            sigma,
            slots,
            chroma,
        });
    }
    out
}

fn normaliser_from(s: &str) -> DenseNormaliser {
    match s {
        "local" => DenseNormaliser::Local,
        "local_none" => DenseNormaliser::LocalNone,
        "global" => DenseNormaliser::Global,
        "none" => DenseNormaliser::None,
        other => panic!("unknown normaliser {other}"),
    }
}

fn border_from(s: &str) -> BorderMode {
    match s {
        "reflect" => BorderMode::Reflect,
        "nearest" => BorderMode::Nearest,
        other => panic!("unknown border mode {other}"),
    }
}

fn check_maps(label: &str, expected: &Value, got: &BTreeMap<usize, Grid2D<f32>>) {
    let obj = expected.as_object().expect("map object");
    assert_eq!(obj.len(), got.len(), "{label}: map count");
    for (k, v) in obj {
        let isf: usize = k.parse().expect("scale key");
        let exp = grid_f32_from(v);
        let act = got
            .get(&isf)
            .unwrap_or_else(|| panic!("{label}: missing scale {isf}"));
        assert_close_f32(&format!("{label} scale {isf}"), act, &exp, 1e-8);
    }
}

#[test]
fn dense_field_parity() {
    let fx = fixture();
    let dense_fx = &fx["dense"];
    let mut mask_diffs_total = 0usize;
    let mut max_activity_diff = 0.0_f64;
    for case in dense_fx["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let source = case["source"].as_str().unwrap();
        let crop_arr = case["crop"].as_array().unwrap();
        let crop = [
            crop_arr[0].as_u64().unwrap() as usize,
            crop_arr[1].as_u64().unwrap() as usize,
            crop_arr[2].as_u64().unwrap() as usize,
            crop_arr[3].as_u64().unwrap() as usize,
        ];
        let img = crop_image(&fx, source, crop);
        let mut cfg = Config::load_default();
        cfg.params.matching.dense_normaliser =
            normaliser_from(case["config"]["dense_normaliser"].as_str().unwrap());
        cfg.params.colour.chromatic_oriented_bank =
            case["config"]["chromatic_oriented_bank"].as_bool().unwrap();
        let scales: Vec<usize> = case["options"]["scales"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let tau = if case["options"]["tau"].is_null() {
            None
        } else {
            Some(case["options"]["tau"].as_f64().unwrap())
        };
        let opts = DenseFieldOptions {
            scales,
            tau,
            border_mode: border_from(case["options"]["border_mode"].as_str().unwrap()),
            linear_chroma: case["options"]["linear_chroma"].as_bool().unwrap(),
        };
        let field = dense_field(&img, &opts, &cfg).unwrap();

        let n_nodes = case["n_nodes"].as_u64().unwrap() as usize;
        assert_eq!(field.nodes.len(), n_nodes, "{name}: node count");
        assert_eq!(field.stats.n_nodes, n_nodes, "{name}: stats node count");

        // Activity maps, luminance and chromatic.
        check_maps(
            &format!("{name} activity"),
            &case["activity"],
            &field.activity,
        );
        check_maps(
            &format!("{name} activity_lum"),
            &case["activity_lum"],
            &field.activity_lum,
        );
        check_maps(
            &format!("{name} activity_col"),
            &case["activity_col"],
            &field.activity_col,
        );
        for (&isf, got_map) in &field.activity {
            let obj = case["activity"].as_object().unwrap();
            let exp = grid_f32_from(&obj[&isf.to_string()]);
            for i in 0..got_map.len() {
                let d = (f64::from(got_map.data()[i]) - f64::from(exp.data()[i])).abs();
                if d > max_activity_diff {
                    max_activity_diff = d;
                }
            }
        }

        // Masks: exact, with mismatched cell count and activity diff recorded.
        let mask_obj = case["masks"].as_object().unwrap();
        assert_eq!(mask_obj.len(), field.masks.len(), "{name}: mask count");
        for (k, v) in mask_obj {
            let isf: usize = k.parse().unwrap();
            let exp_mask = mask_from(v);
            let got_mask = field.masks.get(&isf).expect("mask present");
            let exp_act = grid_f32_from(&case["activity"][k]);
            let got_act = field.activity.get(&isf).expect("activity present");
            let mut diffs = 0usize;
            let mut local_max = 0.0_f64;
            for i in 0..got_mask.len() {
                if got_mask.data()[i] != exp_mask.data()[i] {
                    diffs += 1;
                    let d = (f64::from(got_act.data()[i]) - f64::from(exp_act.data()[i])).abs();
                    if d > local_max {
                        local_max = d;
                    }
                }
            }
            mask_diffs_total += diffs;
            assert_eq!(
                diffs, 0,
                "{name} mask scale {isf}: {diffs} differing cells, max activity diff {local_max}"
            );
        }

        // Stats.
        let stats = &case["stats"];
        assert_eq!(
            field.stats.tau,
            stats["tau"].as_f64().unwrap(),
            "{name}: tau"
        );
        assert_eq!(
            field.stats.n_theta,
            stats["n_theta"].as_u64().unwrap() as usize,
            "{name}: n_theta"
        );
        let exp_scales = stats["scales"].as_array().unwrap();
        assert_eq!(
            field.stats.scales.len(),
            exp_scales.len(),
            "{name}: scale stats count"
        );
        let bank_scale = (img.height().min(img.width()) as f64 / 256.0).max(1e-6);
        let bank = GaborBank::build_default(bank_scale, &cfg.params.frontend).unwrap();
        for (got, exp) in field.stats.scales.iter().zip(exp_scales) {
            assert_eq!(
                got.scale_index,
                exp["scale_index"].as_u64().unwrap() as usize
            );
            assert_eq!(
                got.sigma_px,
                exp["sigma_px"].as_f64().unwrap(),
                "{name} sigma stats"
            );
            assert_eq!(got.n_nodes, exp["n_nodes"].as_u64().unwrap() as usize);
            assert_eq!(
                got.activity_mean,
                exp["activity_mean"].as_f64().unwrap(),
                "{name} activity_mean"
            );
            assert_eq!(
                got.activity_max,
                exp["activity_max"].as_f64().unwrap(),
                "{name} activity_max"
            );
            assert_eq!(
                got.mask_frac,
                exp["mask_frac"].as_f64().unwrap(),
                "{name} mask_frac"
            );
        }

        // Nodes.
        let decoded = decode_nodes(case["nodes_b64"].as_str().unwrap());
        assert_eq!(
            decoded.len(),
            field.nodes.len(),
            "{name}: decoded node count"
        );
        for (ni, (node, d)) in field.nodes.iter().zip(&decoded).enumerate() {
            let label = format!("{name} node {ni}");
            assert_eq!(node.x, f64::from(d.x), "{label}: x");
            assert_eq!(node.y, f64::from(d.y), "{label}: y");
            assert_eq!(node.scale_index, d.scale as usize, "{label}: scale");
            let exp_sigma = bank_sigma(&bank, node.scale_index, &cfg.params.frontend).unwrap();
            assert_close_scalar(
                &format!("{label}: sigma_px"),
                node.sigma_px,
                exp_sigma,
                1e-12,
            );
            assert_close_scalar(
                &format!("{label}: support_px"),
                node.support_px,
                (1.5 * exp_sigma).max(1.5),
                1e-12,
            );
            assert_eq!(node.activity, f64::from(d.activity), "{label}: activity");
            assert_close_scalar(&format!("{label}: theta"), node.values[0], d.theta, 1e-8);
            assert_close_scalar(&format!("{label}: coh"), node.values[1], d.coh, 1e-8);
            assert_eq!(node.values[2], f64::from(d.energy), "{label}: energy value");
            assert_eq!(node.values[3], f64::from(d.lum), "{label}: lum value");
            assert_eq!(node.values[4], f64::from(d.rg), "{label}: rg value");
            assert_eq!(node.values[5], f64::from(d.by), "{label}: by value");
            assert_close_scalar(
                &format!("{label}: sigma value"),
                node.values[6],
                d.sigma,
                1e-8,
            );
            assert_eq!(node.slots.len(), 7);
            for s in 0..7 {
                assert_eq!(node.slots[s], f64::from(d.slots[s]), "{label}: slot {s}");
            }
            match (node.chroma, d.chroma) {
                (None, None) => {}
                (Some((t, c)), Some((dt, dc))) => {
                    assert_close_scalar(&format!("{label}: chroma theta"), t, dt, 1e-8);
                    assert_close_scalar(&format!("{label}: chroma coh"), c, dc, 1e-8);
                }
                other => panic!("{label}: chroma presence mismatch {other:?}"),
            }
            assert_eq!(
                node.anchor(),
                (f64::from(d.x), f64::from(d.y), f64::from(d.scale)),
                "{label}: anchor"
            );
            assert_eq!(node.theta(), node.values[0]);
            assert_eq!(node.coh(), node.values[1]);
            assert_eq!(node.energy(), node.values[2]);
            for (idx, spec) in DENSE_FIELD_SLOTS.iter().enumerate() {
                assert_eq!(node.slot(spec.name).unwrap(), node.values[idx]);
            }
            assert!(matches!(
                node.slot("unknown"),
                Err(FeatureError::UnknownSlot(_))
            ));
        }

        // Serde JSON round trip.
        let json = serde_json::to_string(&field).unwrap();
        let back: DenseField = serde_json::from_str(&json).unwrap();
        assert_eq!(back, field, "{name}: DenseField serde roundtrip");
    }
    eprintln!(
        "dense mask differing cells = {mask_diffs_total}, max activity diff = {max_activity_diff}"
    );
    assert_eq!(mask_diffs_total, 0);
    assert!(max_activity_diff <= 1e-8);
}

#[test]
fn dense_field_skips_out_of_range_scales() {
    let fx = fixture();
    let cfg = Config::load_default();
    let img = crop_image(&fx, "flat_grey", [0, 0, 8, 8]);
    let opts = DenseFieldOptions {
        scales: vec![99],
        ..DenseFieldOptions::default()
    };
    let field = dense_field(&img, &opts, &cfg).unwrap();
    assert!(field.nodes.is_empty());
    assert!(field.activity.is_empty());
    assert!(field.masks.is_empty());
    assert!(field.stats.scales.is_empty());
    assert_eq!(field.stats.n_nodes, 0);
    assert_eq!(field.stats.n_theta, 12);
    assert_eq!(field.stats.tau, DENSE_TAU);
    let json = serde_json::to_string(&field).unwrap();
    let back: DenseField = serde_json::from_str(&json).unwrap();
    assert_eq!(back, field);
}
