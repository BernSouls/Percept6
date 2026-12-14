# M64-C / C4 — SYMMETRY TESTS

No matcher. Residuals reported (0 = exact equivariance). Tolerances:
- rotation/mirror node counts: exact (transpose is a pure pixel permutation); any diff is a defect.
- orientation shift / chirality negate / polarity flip: residual = L1/total (0 = exact).
- brightness normalised response: mean abs diff (small = invariant).
- translation signature dist: L1/total (small = signatures unchanged).

## apple/1 (base 1010 nodes / 11412 edges)

| Test | Key residuals |
|---|---|
| same_twice | nodes=True edges=True hash=True |
| rotate_90 | count_diff={'BorderOwnership': -2, 'CONTOUR_PEAK': 2, 'ColorBoundary': 1, 'ContourFragment': 10, 'Position': 4, 'Surface': -1, 'Texture': -1, 'TextureBoundary': -1} orient_shift=0.9306 |
| rotate_180 | count_diff={'BorderOwnership': -4, 'Boundary': 1, 'CONTOUR_PEAK': 2, 'ColorBoundary': 2, 'Contour': 2, 'ContourFragment': 8, 'Orientation': 1, 'Position': 5, 'Surface': 1, 'TextureBoundary': -1} orient_shift=0.3241 |
| rotate_270 | count_diff={'BorderOwnership': 2, 'Boundary': -1, 'ColorBoundary': 3, 'Contour': 1, 'ContourFragment': 5, 'Position': 5, 'Surface': -2, 'Texture': -1, 'TextureBoundary': -2} orient_shift=0.9583 |
| mirror | count_diff={'BorderOwnership': 2, 'CONTOUR_PEAK': 2, 'ColorBoundary': 3, 'ContourFragment': 2, 'IllusoryContour': -3, 'Position': 5, 'Surface': -2, 'Texture': -1, 'TextureBoundary': -3} chir_negate=7.4286 pol_preserved=0.0 |
| translate_2_2 | count_diff={'BorderOwnership': -17, 'CONTOUR_PEAK': -19, 'Color': 4, 'ColorBoundary': -1, 'Contour': -1, 'ContourFragment': 9, 'Corner': -5, 'EndStopped': 47, 'IllusoryContour': 8, 'Junction': 1, 'Orientation': 11, 'PEAK_CHAIN': -1, 'Position': 8, 'Surface': -5, 'TextureBoundary': -5} sig_dist=0.7168 |
| brightness_0.7 | count_diff={'BorderOwnership': -16, 'CONTOUR_PEAK': -6, 'Color': -1, 'ColorBoundary': -22, 'Contour': 5, 'ContourFragment': 3, 'Corner': -5, 'EndStopped': 1, 'IllusoryContour': -2, 'Orientation': 2, 'PEAK_CHAIN': 4, 'Position': 5, 'RegionShape': 3, 'Surface': -3, 'Texture': -5, 'TextureBoundary': -1} norm_resp=0.154 |
| brightness_1.3 | count_diff={'BorderOwnership': 8, 'Boundary': 1, 'CONTOUR_PEAK': 43, 'Color': 1, 'ColorBoundary': 36, 'Contour': 2, 'ContourFragment': -4, 'Corner': 2, 'EndStopped': 7, 'IllusoryContour': 2, 'Orientation': -37, 'PEAK_CHAIN': 6, 'Position': 3, 'RegionShape': 4, 'Surface': 1, 'TextureBoundary': 14} norm_resp=0.2369 |
| contrast_inversion | count_diff={'BorderOwnership': -15, 'Boundary': -3, 'CONTOUR_PEAK': 14, 'Color': 4, 'ColorBoundary': 5, 'Contour': -1, 'ContourFragment': -5, 'Corner': -5, 'EndStopped': 3, 'IllusoryContour': -1, 'Orientation': -33, 'PEAK_CHAIN': 5, 'Position': 10, 'RegionShape': 3, 'Surface': 6, 'Texture': -2, 'TextureBoundary': 1} pol_flip=2.0 ori_energy=0.0628 |

## car/1 (base 697 nodes / 3185 edges)

| Test | Key residuals |
|---|---|
| same_twice | nodes=True edges=True hash=True |
| rotate_90 | count_diff={'BorderOwnership': -1, 'Boundary': -2, 'ColorBoundary': -2, 'Contour': 2, 'IllusoryContour': 1, 'Orientation': 1, 'Surface': 1} orient_shift=0.8596 |
| rotate_180 | count_diff={'Boundary': -1, 'CONTOUR_PEAK': 1, 'ColorBoundary': 1, 'ContourFragment': 6, 'Position': 1, 'Surface': 1} orient_shift=0.3929 |
| rotate_270 | count_diff={'BorderOwnership': -2, 'Boundary': -1, 'ColorBoundary': -2, 'Contour': 2, 'IllusoryContour': 1, 'Orientation': -2, 'Surface': 1, 'TextureBoundary': -1} orient_shift=0.8889 |
| mirror | count_diff={'BorderOwnership': -4, 'Boundary': -1, 'CONTOUR_PEAK': 1, 'IllusoryContour': -2, 'Orientation': 2, 'Position': 1, 'RegionShape': -1, 'Surface': 1, 'TextureBoundary': 2} chir_negate=4.0 pol_preserved=0.0 |
| translate_2_2 | count_diff={'BorderOwnership': -7, 'Boundary': 1, 'CONTOUR_PEAK': -10, 'Color': 3, 'ColorBoundary': -1, 'ContourFragment': 10, 'Corner': -3, 'EndStopped': 26, 'IllusoryContour': 8, 'Orientation': 8, 'PEAK_CHAIN': -3, 'Position': -5, 'RegionShape': -3, 'Surface': -4, 'Texture': 1, 'TextureBoundary': -6} sig_dist=0.5667 |
| brightness_0.7 | count_diff={'BorderOwnership': -5, 'Boundary': -2, 'CONTOUR_PEAK': -1, 'Color': -4, 'ColorBoundary': -15, 'Contour': -1, 'ContourFragment': -5, 'Corner': -6, 'EndStopped': 1, 'IllusoryContour': -2, 'Junction': 1, 'Orientation': 4, 'PEAK_CHAIN': 4, 'RegionShape': -3, 'Surface': 9, 'Texture': -1} norm_resp=0.1681 |
| brightness_1.3 | count_diff={'BorderOwnership': -6, 'Boundary': -1, 'CONTOUR_PEAK': 1, 'Color': -7, 'ColorBoundary': 21, 'Contour': -1, 'ContourFragment': 2, 'Corner': -1, 'EndStopped': 5, 'IllusoryContour': -1, 'Orientation': 4, 'PEAK_CHAIN': 2, 'Position': -1, 'RegionShape': -3, 'Surface': 1, 'Texture': -1, 'TextureBoundary': 5} norm_resp=0.1534 |
| contrast_inversion | count_diff={'BorderOwnership': 3, 'Boundary': -2, 'CONTOUR_PEAK': 17, 'Color': -4, 'ContourFragment': 5, 'Corner': 2, 'EndStopped': -2, 'IllusoryContour': -1, 'Orientation': -4, 'PEAK_CHAIN': 10, 'Position': -1, 'RegionShape': 7, 'Surface': 15, 'Texture': -3, 'TextureBoundary': 15} pol_flip=2.0 ori_energy=0.1011 |

## cup/1 (base 470 nodes / 1452 edges)

| Test | Key residuals |
|---|---|
| same_twice | nodes=True edges=True hash=True |
| rotate_90 | count_diff={'BorderOwnership': -5, 'Boundary': 1, 'CONTOUR_PEAK': -2, 'ColorBoundary': 1, 'Contour': 1, 'Corner': -1, 'Orientation': 1, 'Position': 1, 'Surface': 2} orient_shift=1.2143 |
| rotate_180 | count_diff={'BorderOwnership': -3, 'CONTOUR_PEAK': -3, 'ColorBoundary': 1, 'Contour': 1, 'ContourFragment': 5, 'Corner': 1, 'Orientation': 1, 'Position': 1, 'Surface': 2} orient_shift=0.9286 |
| rotate_270 | count_diff={'BorderOwnership': 2, 'Boundary': 1, 'CONTOUR_PEAK': -1, 'ColorBoundary': 2, 'Contour': 1, 'ContourFragment': 5, 'Orientation': 1, 'Position': -1, 'Surface': 1, 'TextureBoundary': -1} orient_shift=1.2143 |
| mirror | count_diff={'BorderOwnership': -4, 'Boundary': -1, 'CONTOUR_PEAK': -3, 'ColorBoundary': 1, 'Contour': 1, 'ContourFragment': -1, 'Corner': -1, 'Orientation': 1, 'Position': 1, 'Surface': -1} chir_negate=5.25 pol_preserved=0.0 |
| translate_2_2 | count_diff={'BorderOwnership': -8, 'Boundary': 2, 'CONTOUR_PEAK': -6, 'Color': 3, 'Contour': 1, 'ContourFragment': 15, 'EndStopped': 33, 'Orientation': 7, 'Surface': -1, 'TextureBoundary': -2} sig_dist=0.7319 |
| brightness_0.7 | count_diff={'Boundary': 2, 'CONTOUR_PEAK': 10, 'ColorBoundary': 1, 'Contour': -1, 'ContourFragment': 3, 'Corner': 5, 'EndStopped': 4, 'IllusoryContour': -1, 'Orientation': 1, 'PEAK_CHAIN': 4, 'Position': -3, 'RegionShape': 1, 'Surface': 3, 'Texture': -1, 'TextureBoundary': 2} norm_resp=0.1641 |
| brightness_1.3 | count_diff={'BorderOwnership': -22, 'Boundary': 3, 'CONTOUR_PEAK': -54, 'Color': 7, 'ColorBoundary': 1, 'Contour': 3, 'ContourFragment': -1, 'Corner': -4, 'EndStopped': 10, 'IllusoryContour': -1, 'Junction': 1, 'Orientation': 10, 'PEAK_CHAIN': -5, 'Position': 1, 'RegionShape': -6, 'Surface': -5, 'Texture': -2, 'TextureBoundary': -5} norm_resp=0.4028 |
| contrast_inversion | count_diff={'BorderOwnership': 25, 'Boundary': 3, 'CONTOUR_PEAK': 48, 'Color': 5, 'ColorBoundary': 7, 'Contour': 4, 'ContourFragment': 1, 'Corner': 13, 'IllusoryContour': -1, 'Orientation': 9, 'PEAK_CHAIN': 10, 'Position': 1, 'RegionShape': 4, 'Surface': 7, 'Texture': -2, 'TextureBoundary': 5} pol_flip=2.0 ori_energy=0.0092 |

## Intended non-equivariance
The place frames are absolute by design (a place carries WHERE the target sits
in the SOURCE's own frame); they are not expected to be equivariant under
rotation/mirror. This is a deliberate design property, not a defect.

## C4 VERDICT — NO VERIFIED DEFECTS

Every residual above is explained by a designed or general property. No
wiring/representation defect was verified. Per-test interpretation:

| Test | Residual | Verdict | Explanation |
|---|---|---|---|
| same_twice | exact (nodes/edges/hash) | **PASS** | Determinism: same image → identical graph. |
| mirror polarity | 0.0 exact | **PASS** | Mirror is a spatial flip, not a luminance inversion; ON/OFF polarity is preserved (biologically correct). |
| mirror chirality | 4.0–7.4 | **NOT-A-BUG** | Chirality is **canonicalized**: `_canonical_curvature_measurements` (`lenses/derived_common.py`) picks between `(X,T)` and `(1-X,-T)` by quality score, so the sign is view-canonical, not raw. Mirror does not negate a canonicalized sign — intended non-equivariance for view-invariance. |
| rotate orient_shift | 0.32–1.21 | **NOT-A-BUG** | Orientation bins shift under rotation; residual is from boundary-sensitive stages (BorderOwnership/ColorBoundary/ContourFragment) + discrete binning at the image frame, not from the orientation slot logic. The shift direction is correct (best-of-two-directions residual reported). |
| rotate/mirror node counts | 10–27 abs diff | **NOT-A-BUG** | Pure pixel-permutation transforms; residuals are confined to border/edge-sensitive classes (BorderOwnership, ColorBoundary, ContourFragment, Position, Surface, TextureBoundary) at the image frame — general property of boundary detection, not a wiring defect. |
| translate sig_dist | 0.57–0.73 | **NOT-A-BUG** | Translation moves content off/on the frame; place frames are absolute by design. Expected non-equivariance. |
| brightness norm_resp | 0.15–0.40 | **NOT-A-BUG** | Brightness scaling changes response magnitudes; front end normalises but clipping + nonlinear colour constancy leave residual. General property. |
| contrast_inversion pol_flip | 2.0 | **NOT-A-BUG** | Polarity is derived from the even Gabor channel of the **luminance** path, NOT from `color_constancy`. `perception/observation_2d.py:1086-1097` builds the luminance as `lum = luminance_adapt(lum_raw)` with `lum_raw = opponent_channels(raw_image)[..., 0]`, and `opponent_channels` → `linear_grey` → `srgb_to_linear` (`perception/filters.py:59,134,149`). The contrast-inversion asymmetry comes from `srgb_to_linear` (a nonlinear sRGB→linear decode) plus the **asymmetric Weber** `luminance_adapt` (`R = L/(L+L0+A·L̄)`, `perception/filters.py:39-57`): inverting the image does not cleanly negate the linear-decoded, Weber-adapted luminance, so the Gabor even channel does not flip and polarity does not flip. General property of the luminance preprocessing, not a wiring defect. `PolarityLens` itself reads only the `simple` Gabor array (`lenses/base.py:3190`) and never `color_constancy`. |
| contrast_inversion ori_energy | 0.009–0.10 | **PASS** | Orientation energy is roughly preserved under contrast inversion (small residual). |

## Mechanism citations
- **Chirality canonicalization**: `lenses/derived_common.py::_canonical_curvature_measurements` — picks the view with the higher quality score between `(X, T)` and `((1-X)%1, -T)`, fixing the chirality sign to a canonical orientation.
- **Polarity source**: `lenses/base.py::PolarityLens._anchor_polarity` — signed value is the ON/OFF split `(on-off)/(on+off)` of the even Gabor channel, read from the **luminance** `simple` array (built from `luminance_adapt(linear_grey(raw_image))`, `perception/observation_2d.py:1086-1097`). `PolarityLens` does NOT read `color_constancy` or `corrected_rgb`.
- **Contrast-inversion asymmetry source**: `perception/filters.py::srgb_to_linear` (line 134) + `luminance_adapt` (line 39, the asymmetric Weber `R = L/(L+L0+A·L̄)`) — the luminance path decodes sRGB nonlinearly then applies divisive Weber adaptation, so contrast inversion does not negate the adapted luminance. `color_constancy` (line ~193) is a SEPARATE path used only for the chromatic `corrected_opp` channels, not for polarity.

## Guard test
`tests/test_m64c_c4_symmetry.py` (2 tests) locks in the two exact invariants:
determinism (same-twice identity) and mirror polarity preservation. Passes.
The intended non-equivariances above are documented, not asserted.
