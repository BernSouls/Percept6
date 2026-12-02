"""M53 PART A — Instrument repairs: D1/D2 isoluminant interior field, D3 flat abstention, -GATED differs."""
from __future__ import annotations

import os
import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "ETH-80-master")
QA = os.path.join(DATA, "1/1/apple1-035-045.png")
QB = os.path.join(DATA, "1/1/apple1-022-000.png")


def _isoluminant_red_green_disc(size: int = 64) -> np.ndarray:
    """Red disc on green background with equal linear BT.709 luminance."""
    # Linear Y = 0.2126*R + 0.7152*G + 0.0722*B = 0.2126
    # Red: linear (1.0, 0.0, 0.0) -> sRGB (255, 0, 0)
    # Green: linear (0.0, 0.2126/0.7152, 0.0) = (0.0, 0.29726, 0.0) -> sRGB ~ (0, 148, 0)
    g_lin = 0.2126 / 0.7152
    g_srgb = int(round((1.055 * (g_lin ** (1.0 / 2.4)) - 0.055) * 255.0))
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 1] = g_srgb
    yy, xx = np.ogrid[:size, :size]
    mask = (xx - size / 2.0) ** 2 + (yy - size / 2.0) ** 2 <= (size / 4.0) ** 2
    img[mask] = (255, 0, 0)
    return img


def test_a2_isoluminant_probe_chroma_vs_no_chroma():
    from perception.filters import luminance_adapt, opponent_channels
    from perception.interior_field import interior_field, interior_field_for

    rgb = _isoluminant_red_green_disc(64)
    # With chroma (D1 fix: interior_field_for preserves opponent chroma from RGB)
    res_with = interior_field_for(None, luminance=rgb)
    assert res_with is not None and "edge" in res_with
    edge_with = float(res_with["edge"].max())

    # Without chroma (luminance-only)
    opp = opponent_channels(rgb.astype(np.float32))
    lum = luminance_adapt(opp[..., 0])
    res_no = interior_field(lum, chroma=None)
    edge_no = float(res_no["edge"].max())

    print(f"\n[A2 ISOLUMINANT PROBE] edge.max() with_chroma={edge_with:.6f} without_chroma={edge_no:.6f}")
    assert edge_with > 0.05, f"expected strong isoluminant barrier with chroma, got {edge_with}"
    assert edge_no < 0.05 and edge_with > 5.0 * max(edge_no, 1e-6)


def test_a4_surface_population_abstains_when_unmeasured():
    from lenses.v4 import _surface_population

    # Final else branch (no measurement at all) -> flat lum, sat, hue (never bin 0)
    pop = _surface_population(shape_c=0.5, color_pop=(), flank=None, has_color=False,
                              tex=0.2, grad_side_bin=0.0, best_bo=None, pooled=None)
    assert len(pop) == 7
    for idx, name in ((1, "lum"), (2, "hue"), (3, "sat")):
        vec = np.asarray(pop[idx], dtype=np.float64)
        assert np.max(np.abs(vec - 1.0 / len(vec))) < 1e-9, f"{name} not flat: {vec}"

    # Pooled branch with lum=None, sat=None -> flat lum and sat
    pop2 = _surface_population(shape_c=0.5, color_pop=(), flank=None, has_color=False,
                               tex=0.2, grad_side_bin=0.0, best_bo=None,
                               pooled={"lum": None, "sat": None, "hue": 1.5})
    assert len(pop2) == 7
    for idx, name in ((1, "lum"), (3, "sat")):
        vec = np.asarray(pop2[idx], dtype=np.float64)
        assert np.max(np.abs(vec - 1.0 / len(vec))) < 1e-9, f"pooled None {name} not flat: {vec}"


@pytest.mark.skipif(not os.path.exists(QA), reason="ETH-80 corpus not present")
def test_a2_gated_differs_from_ungated_on_real_pair():
    from Topology.m52_c1_pins_and_ablation import _score_pair

    r_full = _score_pair(QA, QB, {"PLACEMENT_PLACE_SIG": True, "PLACEMENT_POOL_SEED": True,
                                  "PLACEMENT_PLACE_SIG_GATED": True})
    r_ung = _score_pair(QA, QB, {"PLACEMENT_PLACE_SIG": True, "PLACEMENT_POOL_SEED": True,
                                 "PLACEMENT_PLACE_SIG_GATED": False})
    print(f"\n[A2 -GATED CHECK] FULL={r_full['score']:.10f} -GATED={r_ung['score']:.10f} "
          f"delta={r_full['score'] - r_ung['score']:+.10f}")
    assert r_full["score"] != r_ung["score"], "-GATED is still identical to FULL!"


def test_c2_c3_flags_and_flip():
    import parameters as P
    import eth80_frontend as E
    base = E.switch_suffix()
    for fl in ("OBSERVATION_RETINEX_ON_SPARSE", "INTERIOR_TEXTURE_BARRIER"):
        assert hasattr(P, fl) and fl in E._FRONTEND_SWITCHES
        orig = getattr(P, fl)
        try:
            setattr(P, fl, not bool(orig))
            assert E.switch_suffix() != base
        finally:
            setattr(P, fl, orig)


@pytest.mark.skipif(not os.path.exists(QA), reason="ETH-80 corpus not present")
def test_c2_retinex_on_sparse_populates_color_nodes():
    import parameters as P
    from matching import placement_frontend as FE
    from eth80_frontend import build_graph

    img = FE.load_image(QA)
    P.OBSERVATION_RETINEX_ON_SPARSE = False
    g_off = build_graph(img)
    c_off = [ts for (_tag, ts) in g_off.sigs.values() if _tag == "Color"]
    n_opp_off = sum(1 for ts in c_off if getattr(ts, "class_", None) == "COLOR")

    P.OBSERVATION_RETINEX_ON_SPARSE = True
    try:
        g_on = build_graph(img)
    finally:
        P.OBSERVATION_RETINEX_ON_SPARSE = False
    c_on = [ts for (_tag, ts) in g_on.sigs.values() if _tag == "Color"]
    n_opp_on = sum(1 for ts in c_on if getattr(ts, "class_", None) == "COLOR")
    print(f"\n[C2 RETINEX_ON_SPARSE] opponent COLOR nodes (vs COLOR_LEGACY): "
          f"OFF={n_opp_off}/{len(c_off)} ON={n_opp_on}/{len(c_on)}")
    assert n_opp_off == 0 and n_opp_on > 0


def test_c3_texture_barrier_separates_orthogonal_gratings():
    import parameters as P
    from perception.interior_field import interior_field

    size = 64
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    # Two adjacent orthogonal gratings of equal mean luminance (0.5) and amplitude (0.2)
    g_horiz = 0.5 + 0.2 * np.sin(2.0 * np.pi * yy / 6.0)
    g_vert = 0.5 + 0.2 * np.sin(2.0 * np.pi * xx / 6.0)
    img = g_horiz.copy()
    mask = (xx - size / 2.0) ** 2 + (yy - size / 2.0) ** 2 <= (size / 4.0) ** 2
    img[mask] = g_vert[mask]

    P.INTERIOR_TEXTURE_BARRIER = False
    res_off = interior_field(img, chroma=None)
    P.INTERIOR_TEXTURE_BARRIER = True
    try:
        res_on = interior_field(img, chroma=None)
    finally:
        P.INTERIOR_TEXTURE_BARRIER = False
    # Seam ring around radius 16
    r = np.hypot(xx - size / 2.0, yy - size / 2.0)
    seam = (r >= 14.0) & (r <= 18.0)
    seam_off = float(res_off["edge"][seam].mean())
    seam_on = float(res_on["edge"][seam].mean())
    print(f"\n[C3 TEXTURE BARRIER] seam mean edge: OFF={seam_off:.4f} ON={seam_on:.4f}")
    assert seam_on > seam_off + 0.05

