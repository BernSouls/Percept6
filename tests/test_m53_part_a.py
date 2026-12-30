"""M53 PART A — Instrument repairs: D1/D2 isoluminant interior field, D3 flat abstention, -GATED differs."""
from __future__ import annotations

import os
import numpy as np
import pytest


def _isoluminant_red_green_disc(size: int = 64) -> np.ndarray:
    """Red disc on green background with equal linear BT.709 luminance."""
    # Linear Y = 0.2126*R + 0.7152*G + 0.0722*B = 0.2126
    # Use floating-point sRGB so rounding to 8 bits cannot create a luminance edge.
    g_lin = 0.2126 / 0.7152
    g_srgb = 1.055 * (g_lin ** (1.0 / 2.4)) - 0.055
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[:, :, 1] = g_srgb
    yy, xx = np.ogrid[:size, :size]
    mask = (xx - size / 2.0) ** 2 + (yy - size / 2.0) ** 2 <= (size / 4.0) ** 2
    img[mask] = (1.0, 0, 0)
    return img


def test_a2_isoluminant_probe_chroma_vs_no_chroma():
    from mechanisms.fixed_features.filters import luminance_adapt, opponent_channels
    from mechanisms.enclosure.interior_field import interior_field, interior_field_for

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
    from mechanisms.fixed_features.v4 import _surface_population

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


def test_c3_texture_barrier_separates_orthogonal_gratings():
    import mechanisms.contracts._text as P
    from mechanisms.enclosure.interior_field import interior_field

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
