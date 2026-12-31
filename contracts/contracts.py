"""[M70] Typed immutable contracts: Place, PlaceReadouts, GeometryEdge,
ChannelGeometry, SharedAlignment, Evidence.

Every type is a frozen dataclass with tuple-coerced, finite-float fields, a
``schema`` version string, JSON-safe ``to_dict()`` / ``from_dict()`` round-trips
(typed: wrong/missing schema refuses), and the Directed Frame Rule baked into
construction: every angle is normalized to canonical ``[0, 2*pi)`` at build time,
so a frame bearing can never silently become an undirected mod-pi axis.

Storage contract (Item 2 reads these fields, never pixel-grid internals):
  * ``Place.anchor`` / ``Place.centroid`` are pixels of the view image and come
    strictly from the graph and dense-field measurements (never masks);
  * ``Place.r_norm`` (r/extent) and ``Place.theta`` are the scale-normalized
    object-centered polar coordinates in the Place's DIRECTED frame;
  * ``Place.curvature_norm`` is the scale-normalized curvature of the supporting
    contour/ridge at the anchor;
  * readouts are four separable slots per Place (``PlaceReadouts``), one per
    channel, with no cross-channel mixing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")  # was matching/m70/__init__

TWO_PI = 2.0 * math.pi

#: Schema keys -- bump the suffix on any field change; ``from_dict`` refuses others.
SCHEMA_PLACE = "m70-place-v3"        #: [v2.1] signed isophote curvature_norm
SCHEMA_READOUTS = "m70-readouts-v7"   #: [1D.5a] COLOUR edge-sided slot 60 (was v6 58/60/33/29; v5 39/57/33/7)
SCHEMA_EDGE = "m70-geometry-edge-v2"   #: [M3] scale_ratio field removed
SCHEMA_GEOMETRY = "m70-channel-geometry-v4"  #: [v2.2] channel-distinct selection
SCHEMA_ALIGNMENT = "m70-shared-alignment-v1"
SCHEMA_EVIDENCE = "m70-evidence-v1"
SCHEMA_PLACEMAP = "m70-place-map-v6"   #: [1D.5a] COLOUR dim 60->61
COLOUR_CONSTANCY_MODES = ("none", "grey_world", "retinex", "border_illuminant")

#: [v2.1] Fixed-mode agreement kernel selectable in every entry point.
#: ``per_dim`` (DEFAULT): mean_d exp(-dz_d^2 / T_ch) -- one outlier
#: dimension can no longer collapse the whole channel to 0; identical to
#: variable_similarity's kernel.  ``legacy``: exp(-mean_d dz_d^2 / T_ch) --
#: kept only for ablation / old-number comparison.
KERNEL_MODES: Tuple[str, ...] = ("per_dim", "legacy")
KERNEL_MODE: str = "per_dim"

#: [AUDIT 2/3] The canonical readout layout: 3 polar rings x 8 sectors = 24
#: sector cells per channel vector.  READOUT_DIMS lives here (the contract,
#: not the builder): BOUNDARY 24 + corner/junction/border-own/curvature +
#: T-junction occlusion / 3D-vertex (Y/L/ARROW) presence + contour
#: termination presence + 8 axial oriented-energy bins; COLOUR 48
#: (a*, b*) pairs + 3 circular chroma (cos 2theta, sin 2theta, coh) +
#: anchor (L, a*, b*) + 3 coarse low-frequency dims (L* mean, L*
#: contrast, coarse chroma mean); SURFACE 24 + roughness/isotropy/mean
#: activity/mean coh/cos2phi/sin2phi + 3 smooth-shading gradient dims;
#: STRUCTURE (radius, axial canonical cos/sin, local landmark density,
#: elongation, directional dispersion, radial alignment) = 7.
#: [Part 4 extended representations] append-only modules (old slots
#: bit-identical): BOUNDARY 39->58 (chroma-only axial hist8 +
#: log(E_chroma/E_lum) + weighted isophote-curvature moments +
#: orientation entropy + 2nd-harmonic tensor energy + signed normal
#: polarity + normal-profile phase: detrended lag-1 autocorrelation
#: and Gabor energies at lambda=4/8px); COLOUR 57->61 (inner-outer
#: ΔL*, inner-outer Δchroma, chroma_share = dAB/(dL+dAB), and
#: [1D.5a] edge-sided oriented Lab contrast across the dominant
#: gradient normal at slot 60);
#: STRUCTURE 7->29 (contour-tangent orientation hist 3 rings x 4
#: axial bins + chromatic contour hists for opponents o1/o2 (4+4) +
#: annulus valid-pixel fraction + annulus gradient energy).
#: Ablation gate for FIT splits: list any appended slot in
#: FEATURE_META_DIMS_V1 to exclude it from every channel distance
#: without touching readout construction.
READOUT_DIMS_V1: Dict[str, int] = {
    "BOUNDARY": 58, "COLOUR": 61, "SURFACE": 33, "STRUCTURE": 29,
}
#: [Part 3] the compact v2 descriptor (READOUT_DIMS_V2 etc.) is DELETED:
#: superseded by the atoms v3 basis for learned scoring and by this v1
#: contract for m70 place readouts.  ``descriptor_version`` plumbing is
#: kept (public API) but only "v1" is valid.
DESCRIPTOR_VERSIONS: Tuple[str, ...] = ("v1",)
DEFAULT_DESCRIPTOR_VERSION: str = "v1"
_DESCRIPTOR_DIMS: Dict[str, Dict[str, int]] = {
    "v1": READOUT_DIMS_V1,
}
READOUT_DIMS: Dict[str, int] = READOUT_DIMS_V1
#: [Commit G2/F33] STRUCTURE reflection-invariant slots: (r_norm,
#: local landmark density, elongation) -- the only slots bilateral
#: symmetry may compare slotwise (the extended histograms mirror-
#: reverse under reflection, so they abstain from the symmetry gate).
STRUCTURE_SYM_SLOTS: Tuple[int, ...] = (0, 3, 4)


def readout_dims_for(version: str = DEFAULT_DESCRIPTOR_VERSION) -> Dict[str, int]:
    """Readout dimensions for a descriptor version (fail loud on unknown)."""
    if version not in _DESCRIPTOR_DIMS:
        raise ValueError("unknown descriptor_version %r" % (version,))
    return dict(_DESCRIPTOR_DIMS[version])


def descriptor_version_for_dims(dims: Mapping[str, int]) -> str:
    """Recover the descriptor version from an exact four-channel dim map."""
    got = {ch: int(dims.get(ch, -1)) for ch in CHANNELS}
    for version, ref in _DESCRIPTOR_DIMS.items():
        if got == ref:
            return version
    raise ValueError("readout dims do not match any descriptor version: %r"
                     % (got,))


def descriptor_version_of_readouts(readouts) -> str:
    """Recover descriptor version from PlaceReadouts (never guesses)."""
    seq = tuple(readouts)
    if not seq:
        raise ValueError("cannot infer descriptor version from empty readouts")
    dims = {ch: len(getattr(seq[0], ch.lower())) for ch in CHANNELS}
    return descriptor_version_for_dims(dims)


def descriptor_version_of_map(pm) -> str:
    """Recover descriptor version from a PlaceMap's readouts."""
    return descriptor_version_of_readouts(pm.readouts)

#: [AUDIT 2] FIXED cross-image scales for readout comparison -- division
#: only, NO per-view mean/std subtraction (a per-view z-score erases
#: absolute colour/texture identity: red vs green becomes "both average").
#:
#: These are the per-dim population standard deviations of the ETH-80 FIT split
#: readouts (all 32 FIT objects, stored 000-000 + query 090-022 views,
#: n = 9600 Places, label-free -- no outcomes/chance/null involved), derived
#: once and hardcoded; SD_FLOOR 0.05 guards near-constant dims.
#: [2026-12-20 re-fit] recomputed by work/tools/m70_fit_readouts.py:
#: pool_mode=point, frame_mode=radial, all_places=True, n_per_view=all,
#: views=(090-022, 000-000, 045-000), n_total=14400 (96 views), kernel=per_dim
#: (T solved for random-pair mean per-dim agreement == e^-1).
#: [Commit F] ONE-TIME REFIT of the whole table under CURRENT readout
#: definitions (the table was a patchwork: Part-4 extended slots were
#: hand-set PLACEHOLDERs [1D.4], BOUNDARY/SURFACE sector scales predated
#: the Commit-B F14 per-place rescaling -- stale ~4.6x/~2.3x -- and
#: SURFACE[26] predated F11).  Estimator = the original C4 fit
#: (deleted fit_structure.py): per-slot population SD pooled over the
#: ETH-80 FIT split (folder 1 of categories 1..8; base/090-022/warm
#: views at 128px, 24 views, 3600 places), floored at
#: READOUT_SCALE_FLOORS.  Protocol check: STRUCTURE fitted slots
#: 0,1,2,4,5,6 reproduce their C4 literals within 0.5-5.5% and the
#: old 7-dim STRUCTURE temperature reproduces within 4.2% under the
#: identical protocol.  READOUT_TEMPERATURE below was refit with the
#: same seeded protocol (rng 0, 400 base-vs-rot90 pairs/object,
#: feature dims only, mean per-dim agreement = e^-1); the same-object
#: vs cross-object agreement gap was measured before/after (kept:
#: preserved-or-better in all four channels).
#: [Post-F9/U4 refit] the single scheduled refit after the
#: F9 validity abstention + Upgrade #4 (disk pooling, soft
#: binning) redistribution of slot values: identical ETH-80
#: FIT estimator/protocol, gaps preserved (same-object
#: agreement re-centred to e^-1 in all four channels).
#: [R4 refit] hist8_soft centre alignment (R4-1) shifted
#: BOUNDARY[31:39] SDs by up to 22% (slot 38) at unchanged
#: temperature (proto ratio 0.9987); full protocol re-run
#: under R4 code, BOUNDARY slots 31-33/36-38 + BOUNDARY
#: temperature updated, all other literals bit-identical.
READOUT_SCALES: Dict[str, Tuple[float, ...]] = {
    "BOUNDARY": (13.273838537465773, 13.732387303732152, 13.803923966363538, 13.738879005395482, 13.538541047519619, 13.524501759387732, 13.768513129642631, 13.294419951308473, 11.615548394607583, 12.196434220664624, 13.295436401001139, 13.766555574428173, 14.095297424514408, 12.925528776485052, 12.663143363217443, 11.541314833751546, 10.801103164678134, 11.293601461993026, 13.02032593079412, 14.029131976824434, 14.140451051122875, 13.057760462554267, 11.568951909063642, 10.604981491307377, 0.33488060639020867, 0.25, 0.5, 1.7172817615996394, 0.25, 0.25, 0.28860850319070136, 0.17308406901162826, 0.11580615014749801, 0.1050638629115845, 0.1, 0.1, 0.11200460963653472, 0.12234153304727985, 0.16314198573764277, 0.20659641289694003, 0.1262648320595738, 0.12014540718616083, 0.10551047407341498, 0.1016613110372295, 0.1220466692243269, 0.13941491270977446, 0.20065502707860874, 1.352043248717239, 0.9219986945820484, 1.4409611331867094, 0.25, 0.5, 0.25, 0.25, 0.5, 0.5, 0.25, 0.25),
    "COLOUR": (11.03696914216386, 35.91359452328967, 11.028883763815266, 36.20207643966836, 11.275157824279368, 36.729935486002795, 11.523217351988372, 36.990290801673, 11.516556174812743, 37.053902976990635, 11.337995454607363, 36.835847917324486, 10.996435456060162, 36.29491451276831, 10.975472194456003, 35.873876666604424, 10.770126707369885, 34.38515510905428, 11.08549283784287, 35.88088028579057, 11.664590622682232, 37.133936732619865, 12.249618987749145, 37.47579249585982, 12.260462173571407, 37.50446272857247, 11.777651910134217, 37.35538669077425, 11.047807830254413, 35.8494831936784, 10.845355032751812, 34.44070865509479, 10.406904657384022, 32.44536067602078, 11.073492094866815, 34.762658301435884, 12.048351472465267, 37.46502579774124, 12.546271141411697, 37.66622909517433, 12.544278557999137, 37.88753864779394, 12.102022476637307, 37.584657144987005, 11.002401621219803, 34.94380369712394, 10.428540115148833, 32.724957446923874, 0.6936536142758163, 0.628121656025176, 0.27369948171678016, 26.42020708260127, 10.942164692797006, 36.26876827310955, 19.577191250522105, 5.617542545872803, 24.92510176569919, 0.07472498333601424, 0.07362234141158033, 0.3050328711762739, 0.15759701838998544),
    "SURFACE": (0.3585964876973973, 0.3605811705873004, 0.37037687143038034, 0.3826525525476853, 0.38343645062210907, 0.3741894646926412, 0.3608525264324598, 0.3583248517151696, 0.3493177004101249, 0.36341610227492016, 0.3823460771802333, 0.411388946697225, 0.4068204080167378, 0.3920129590474516, 0.3516226778211122, 0.34256620460869364, 0.32404767757500086, 0.3505933868493726, 0.38415876855155245, 0.4189364656210868, 0.43147364203263633, 0.3855306229945503, 0.33623151796210865, 0.32119801556890176, 0.2235317307579561, 0.2604141555759669, 0.2733153610977179, 0.26041415557596687, 0.5287925637599077, 0.4555865603014745, 68.78948212962425, 0.8173382614431625, 0.5555126870425816),
    "STRUCTURE": (0.13833864379125035, 0.701976120791498, 0.70694132655574, 0.25, 0.30547504955429033, 0.271526784527773, 0.24565398917862363, 0.23916383867422789, 0.321381836593798, 0.3277008900937983, 0.23047734653175694, 0.23052149649985104, 0.32728986675328453, 0.3367999011428902, 0.22555455704439975, 0.23036885960383183, 0.3096926080409234, 0.3161024670617861, 0.2267849217093854, 0.29788678518562905, 0.21775188843942445, 0.2123829780570925, 0.29828363031363775, 0.3109798593542962, 0.22436673648806169, 0.2223604762218545, 0.3135798646291555, 0.25, 6.99725059440936),
}
#: [v2.1] Physical minimum scale per (channel, slot).  Sparse / bounded
#: flag slots must NEVER collapse to the old 0.05 generic floor: a 0.05
#: scale on a [0, 1] corner fraction turns a single flag mismatch into
#: dz = 20 (exp(-400/T) = 0).  Floors: [0, 1] corner/junction fractions
#: -> 0.25; [-1, 1] signed border ownership -> 0.5; mean activity and
#: local landmark density (bounded physical quantities) -> 0.25; orientation
#: energy bins -> 0.10; shading direction cos/sin -> 0.5.  The 0.05 floor is
#: kept ONLY for genuinely continuous small-scale dims.  m70_fit_readouts
#: applies these floors and m70_patch_contracts validates them.
READOUT_SCALE_FLOORS: Dict[str, Dict[int, float]] = {
    "BOUNDARY": {24: 0.25, 25: 0.25, 26: 0.50, 28: 0.25, 29: 0.25,
                 30: 0.25, 31: 0.10, 32: 0.10, 33: 0.10, 34: 0.10,
                 35: 0.10, 36: 0.10, 37: 0.10, 38: 0.10,
                 #: [1D.4] extended slots 39..57: chroma hist8 bins are
                 #: orientation-energy bins (0.10, like 31..38); frac /
                 #: entropy / harmonic / Gabor are [0,1] -> 0.25;
                 #: imbalance / polarity / autocorr are signed [-1,1]
                 #: -> 0.50.  Log-ratio (47) and curvature moments
                 #: (48, 49) are continuous: SD_FLOOR regime.
                 39: 0.10, 40: 0.10, 41: 0.10, 42: 0.10, 43: 0.10,
                 44: 0.10, 45: 0.10, 46: 0.10, 50: 0.25, 51: 0.50,
                 52: 0.25, 53: 0.25, 54: 0.50, 55: 0.50, 56: 0.25,
                 57: 0.25},
    #: [1D.4] slot 59 chroma_share is a [0,1] fraction -> 0.25;
    #: 57 (signed dL/100) and 58 (dAB/100) are continuous.
    "COLOUR": {59: 0.25},
    "SURFACE": {26: 0.25, 30: 0.25, 31: 0.50, 32: 0.50},
    #: [1D.4] extended tangent/chroma hist bins 7..26 are [0,1]
    #: orientation fractions -> 0.10 bin floor; annulus valid
    #: fraction (27) -> 0.25 (its 0.20 placeholder was below the
    #: physical floor and is raised by the application below);
    #: annulus energy (28) is continuous.
    "STRUCTURE": {3: 0.25, 5: 0.10, 6: 0.10,
                  **{s: 0.10 for s in range(7, 27)}, 27: 0.25},
}
SD_FLOOR: float = 0.05
#: [v2.1] slots above carry their physical floor (not the old 0.05).
for _ch, _dims in READOUT_SCALE_FLOORS.items():
    _vals = list(READOUT_SCALES[_ch])
    for _slot, _floor in _dims.items():
        #: [v2.3 Block A] non-destructive floor: never overwrite a fitted
        #: scale that is already above its physical floor.
        _vals[_slot] = max(float(_vals[_slot]), float(_floor))
    READOUT_SCALES[_ch] = tuple(_vals)

#: [v2.3 Block A] import-time invariant: every live scale is finite, > 0
#: and >= its declared physical floor.
for _ch, _dims in READOUT_SCALE_FLOORS.items():
    for _slot, _floor in _dims.items():
        _v = float(READOUT_SCALES[_ch][_slot])
        if (not math.isfinite(_v)) or _v < float(_floor) - 1e-12:
            raise ImportError(
                "READOUT_SCALES[%s][%d] = %r below physical floor %r"
                % (_ch, _slot, _v, _floor))
for _ch, _vals in READOUT_SCALES.items():
    for _slot, _v in enumerate(_vals):
        if (not math.isfinite(float(_v))) or float(_v) <= 0.0:
            raise ImportError(
                "READOUT_SCALES[%s][%d] must be finite > 0, got %r"
                % (_ch, _slot, _v))

for _ch, _dim in READOUT_DIMS.items():                # fail loud, not -O-able
    if len(READOUT_SCALES.get(_ch, ())) != _dim:
        raise ImportError("READOUT_SCALES[%s] length %d != READOUT_DIMS %d"
                          % (_ch, len(READOUT_SCALES.get(_ch, ())), _dim))
#: [AUDIT 2 / root-cause fix] per-channel similarity TEMPERATURE.
#: [v2.1] Calibrated for the DEFAULT per-dim kernel
#: mean_d exp(-dz_d^2 / T_ch): m70_fit_readouts solves T_ch by bisection
#: so the mean random-pair per-dim agreement equals e^-1 (the legacy
#: exp(-mean dz^2/T) has the same e^-1 target at T = mean random-pair
#: dz^2).  [Commit F] refit label-free on the ETH-80 FIT split
#: (folder 1 of categories 1..8, 8 objects x 400 seeded random
#: cross-view pairs each, base 000-000 vs 090-022, rng 0, over the
#: channel's FEATURE dims with the refit scales above; the pre-F
#: fit32 literals predated the F14 rescaling / F16 saturation /
#: extended dims and no longer solved the e^-1 equation under
#: current readout definitions -- measured miss: BOUNDARY 0.0771
#: vs 0.375 solved, SURFACE 0.4415 vs 1.083).  No outcomes/chance/
#: null involved -- pure distance statistics of the FIT split.
READOUT_TEMPERATURE: Dict[str, float] = {
    "BOUNDARY": 0.17905144484792646, "COLOUR": 0.1546289687832384, "SURFACE": 0.2819568149177333, "STRUCTURE": 0.10430189379913782,
}


for _ch in READOUT_DIMS:
    if READOUT_TEMPERATURE.get(_ch, 0.0) <= 0.0:
        raise ImportError("READOUT_TEMPERATURE[%s] must be > 0" % _ch)


def readout_scales_for(version: str = DEFAULT_DESCRIPTOR_VERSION
                       ) -> Dict[str, Tuple[float, ...]]:
    """Readout scales (v1 fitted; the v2 tables were deleted in Part 3)."""
    if version == "v1":
        return READOUT_SCALES
    raise ValueError("unknown descriptor_version %r" % (version,))


def readout_temperature_for(version: str = DEFAULT_DESCRIPTOR_VERSION
                            ) -> Dict[str, float]:
    """Similarity temperatures (fit-only; never shared across versions)."""
    if version == "v1":
        return READOUT_TEMPERATURE
    raise ValueError("unknown descriptor_version %r" % (version,))


def readout_scale_floors_for(version: str = DEFAULT_DESCRIPTOR_VERSION
                             ) -> Dict[str, Dict[int, float]]:
    """Physical scale floors (v1; v2 floors deleted in Part 3)."""
    if version == "v1":
        return READOUT_SCALE_FLOORS
    raise ValueError("unknown descriptor_version %r" % (version,))

#: Landmark families the master map may declare (Item 2 fills the extractor).
#: [Part 2C-IND] v1 readout slots that are METADATA, not features:
#: BOUNDARY slot 16 (strength) is an energy scalar used as a gate, not
#: a feature dim; COLOUR slots 51..53 are the anchor LAB re-encoding of
#: slots 0..5's a*/b* content (using them double-counts anchor chroma in
#: every COLOUR distance), and slot 56 (coarse chroma mean) is a
#: low-frequency duplicate of the 48 sector cells.  STRUCTURE has no
#: metadata slot (all 7 dims are orientation/position features).
FEATURE_META_DIMS_V1 = {
    "BOUNDARY": (16,),
    "COLOUR": (51, 52, 53, 56),
    #: [Commit C/F11] SURFACE 25 (isotropy = 1-strength) and 27
    #: (strength / mean coherence) retired from features: on the
    #: production lum-only path they are one tensor number written
    #: twice (strength and 1-strength), double-counting orientation
    #: coherence in every SURFACE distance.  Both slots are still
    #: WRITTEN (metadata readings; extract_form_cues reads [27]
    #: directly as its coherence gate).
    "SURFACE": (25, 27),
}


def feature_dims(channel: str):
    """[Part 2C-IND] indices of the FEATURE dims of a channel's v1
    readout (all dims minus FEATURE_META_DIMS_V1).  Channel
    distance/agreement math must run over exactly these dims --
    metadata slots (strength gates, anchor re-encodings,
    coarse duplicates) otherwise dominate or double-count in
    distances."""
    _all = READOUT_DIMS_V1[channel]
    _meta = FEATURE_META_DIMS_V1.get(channel, ())
    return tuple(d for d in range(int(_all)) if d not in _meta)


LANDMARK_FAMILIES = ("corner", "junction", "blob", "peak", "sample")


def _finite(x: Any, name: str) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("%s must be finite, got %r" % (name, x))
    return v


def _mod2pi(x: Any, name: str) -> float:
    """Directed-angle normalization: canonical [0, 2*pi). Never fold to pi."""
    return _finite(x, name) % TWO_PI


def _f2(v: Any, name: str) -> Tuple[float, float]:
    seq = tuple(v)
    if len(seq) != 2:
        raise ValueError("%s must be a 2-vector, got %r" % (name, v))
    return (_finite(seq[0], name), _finite(seq[1], name))


def _flist(v: Any, name: str) -> Tuple[float, ...]:
    if v is None:
        return ()
    if isinstance(v, (str, bytes)):
        raise ValueError("%s must be a sequence of floats, got %r" % (name, type(v)))
    return tuple(_finite(x, name) for x in v)


def _schema(d: Mapping[str, Any], want: str) -> None:
    got = d.get("schema")
    if got != want:
        raise ValueError("schema mismatch: expected %r, got %r" % (want, got))


@dataclass(frozen=True)
class Place:
    """One local Patch-Place in one view (Item 2's unit of shared identity)."""
    place_id: str
    view_id: str                    # f"{object_id}:{view_index}"
    object_id: str
    landmark: str                   # one of LANDMARK_FAMILIES
    anchor: Tuple[float, float]     # pixel (x, y) in the view image
    centroid: Tuple[float, float]   # perception-derived object centroid (pixel)
    extent: float                   # active-object extent scale (px), > 0
    frame_angle: float              # DIRECTED frame axis, canonical [0, 2*pi)
    r_norm: float                   # object-centered radius, r/extent, >= 0
    theta: float                    # object-centered angle in the directed frame, [0, 2*pi)
    curvature_norm: float           # scale-normalized supporting curvature
    n_rings: int                    # polar rings in the patch support
    n_sectors: int                  # angular sectors per ring
    #: [v2 / future fovea+3D hook] optional depth slot for the planned
    #: motion-grouped sparse constellation (x, y, z, sigma_z).  Defaults are
    #: inert 0.0: no 2D readout reads them yet, and no 3D machinery exists.
    #:
    #: [M70 Pack 1] ``observable_z`` is the observability gate for those
    #: slots.  HAZARD: ``z = 0.0`` alone is a SENTINEL for "never lifted",
    #: never a measurement of zero depth -- a reader MUST gate on
    #: ``observable_z`` (set True only by a lift whose Depth.observable was
    #: True) before trusting ``z`` / ``sigma_z``.  The default False keeps
    #: every pre-Pack-1 dict / JSON / frozen artifact loading unchanged
    #: (``from_dict`` reads the key with a False fallback, schema unchanged).
    z: float = 0.0
    sigma_z: float = 0.0
    observable_z: bool = False
    #: [Build A2] mask-free soft figure-ground weight in [0, 1].  1.0 means
    #: the figure gate abstained (cluttered / non-uniform backdrop) or the
    #: Place is fully figure; 0.0 means backdrop. Never a hard delete.
    figure_weight: float = 1.0
    #: [Build F2] boundary side-car flags carried on the Place for v2 edges
    #: (corner/junction/border_own/t_junction/vertex_junction/termination).
    #: Empty for v1 so the v1 serialized schema is byte-identical.
    edge_flags: Tuple[Tuple[str, float], ...] = ()
    #: [Commit E/F21] mean border-ownership OWNER-DIRECTION vector
    #: (unit-ish; magnitude = strength-weighted coherence, (0,0) =
    #: absent).  The scalar BOUNDARY[26] keeps its legacy slot; this
    #: vector is the geometric quantity the chord tests consume.
    #: Serialized with a (0,0) fallback for older artifacts.
    border_own_vec: Tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        for name in ("place_id", "view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        if self.landmark not in LANDMARK_FAMILIES:
            raise ValueError("landmark %r not in %r" % (self.landmark, LANDMARK_FAMILIES))
        object.__setattr__(self, "anchor", _f2(self.anchor, "anchor"))
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        object.__setattr__(self, "border_own_vec",
                           _f2(self.border_own_vec, "border_own_vec"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        object.__setattr__(self, "frame_angle", _mod2pi(self.frame_angle, "frame_angle"))
        r = _finite(self.r_norm, "r_norm")
        if r < 0.0:
            raise ValueError("r_norm must be >= 0, got %r" % (r,))
        object.__setattr__(self, "r_norm", r)
        object.__setattr__(self, "theta", _mod2pi(self.theta, "theta"))
        object.__setattr__(self, "curvature_norm", _finite(self.curvature_norm,
                                                           "curvature_norm"))
        z = _finite(self.z, "z")
        sz = _finite(self.sigma_z, "sigma_z")
        if sz < 0.0:
            raise ValueError("sigma_z must be >= 0, got %r" % (sz,))
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "sigma_z", sz)
        if not isinstance(self.observable_z, bool):
            raise ValueError("observable_z must be a JSON boolean")
        if self.observable_z and (not math.isfinite(z) or not math.isfinite(sz)
                                  or sz <= 0.0):
            raise ValueError("observable depth requires finite z and sigma_z > 0")
        fw = _finite(self.figure_weight, "figure_weight")
        if fw < 0.0 or fw > 1.0:
            raise ValueError("figure_weight must be in [0, 1], got %r" % (fw,))
        object.__setattr__(self, "figure_weight", fw)
        flags = tuple((str(k), _finite(v, "edge_flags"))
                      for k, v in (self.edge_flags or ()))
        object.__setattr__(self, "edge_flags", flags)
        for name in ("n_rings", "n_sectors"):
            n = int(getattr(self, name))
            if n < 1:
                raise ValueError("%s must be >= 1, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, n)

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "schema": SCHEMA_PLACE, "place_id": self.place_id, "view_id": self.view_id,
            "object_id": self.object_id, "landmark": self.landmark,
            "anchor": list(self.anchor), "centroid": list(self.centroid),
            "extent": self.extent, "frame_angle": self.frame_angle,
            "r_norm": self.r_norm, "theta": self.theta,
            "curvature_norm": self.curvature_norm,
            "n_rings": self.n_rings, "n_sectors": self.n_sectors,
            "z": self.z, "sigma_z": self.sigma_z,
            "observable_z": self.observable_z,
            "figure_weight": self.figure_weight,
            "border_own_vec": list(self.border_own_vec),
        }
        #: v1 keeps the exact old serialization; v2 side-car flags are added
        #: only when present (atomic v2 metadata, no v1 schema break).
        if self.edge_flags:
            out["edge_flags"] = [[k, float(v)] for k, v in self.edge_flags]
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Place":
        _schema(d, SCHEMA_PLACE)
        return cls(place_id=d["place_id"], view_id=d["view_id"], object_id=d["object_id"],
                   landmark=d["landmark"], anchor=tuple(d["anchor"]),
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   frame_angle=d["frame_angle"], r_norm=d["r_norm"], theta=d["theta"],
                   curvature_norm=d["curvature_norm"], n_rings=int(d["n_rings"]),
                   n_sectors=int(d["n_sectors"]), z=float(d.get("z", 0.0)),
                   sigma_z=float(d.get("sigma_z", 0.0)),
                   #: Older schema-v3 artifacts may omit this field.
                   observable_z=(d.get("observable_z", False)
                                 if isinstance(d.get("observable_z", False), bool)
                                 else (_ for _ in ()).throw(ValueError(
                                     "observable_z must be a JSON boolean"))),
                   figure_weight=float(d.get("figure_weight", 1.0)),
                   edge_flags=tuple((str(k), float(v)) for k, v in
                                    (d.get("edge_flags") or ())),
                   border_own_vec=tuple(d.get("border_own_vec")
                                        or (0.0, 0.0)))


@dataclass(frozen=True)
class PlaceReadouts:
    """The four separable per-Place channel readout vectors (Item 2 defines dims)."""
    place_id: str
    boundary: Tuple[float, ...]
    colour: Tuple[float, ...]
    surface: Tuple[float, ...]
    structure: Tuple[float, ...]
    #: [Commit F/F9] per-slot validity masks aligned to the channel
    #: vectors above: True = measured, False = abstained (clipped /
    #: missing / low-support / zero-energy -- never conflated with a
    #: measured 0.0).  None = legacy/unmasked readout; agreement
    #: consumers treat None rows as all-valid.
    boundary_valid: Optional[Tuple[bool, ...]] = None
    colour_valid: Optional[Tuple[bool, ...]] = None
    surface_valid: Optional[Tuple[bool, ...]] = None
    structure_valid: Optional[Tuple[bool, ...]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.place_id, str) or not self.place_id:
            raise ValueError("place_id must be a non-empty string")
        object.__setattr__(self, "boundary", _flist(self.boundary, "boundary"))
        object.__setattr__(self, "colour", _flist(self.colour, "colour"))
        object.__setattr__(self, "surface", _flist(self.surface, "surface"))
        object.__setattr__(self, "structure", _flist(self.structure, "structure"))
        for _mn in ("boundary_valid", "colour_valid", "surface_valid",
                    "structure_valid"):
            _mv = getattr(self, _mn)
            if _mv is not None:
                object.__setattr__(self, _mn,
                                   tuple(bool(_x) for _x in _mv))

    def channel(self, name: str) -> Tuple[float, ...]:
        """The one separable readout vector for ``name`` (no cross-channel view)."""
        if name not in CHANNELS:
            raise KeyError("unknown channel %r" % (name,))
        return getattr(self, name.lower())

    @property
    def dims(self) -> Dict[str, int]:
        return {c: len(getattr(self, c.lower())) for c in CHANNELS}

    def to_dict(self) -> Dict[str, Any]:
        #: [Commit F/F9] validity masks serialize alongside their
        #: vectors when present (absent key = legacy unmasked readout).
        _d: Dict[str, Any] = {"schema": SCHEMA_READOUTS,
                              "place_id": self.place_id,
                              **{c.lower(): list(getattr(self, c.lower()))
                                 for c in CHANNELS}}
        for _c in CHANNELS:
            _mv = getattr(self, _c.lower() + "_valid")
            if _mv is not None:
                _d[_c.lower() + "_valid"] = list(_mv)
        return _d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceReadouts":
        _schema(d, SCHEMA_READOUTS)
        def _mask(_ch: str):
            _mv = d.get(_ch.lower() + "_valid")
            if _mv is None:
                return None
            _vec = d.get(_ch.lower(), ())
            if len(_mv) != len(_vec):
                raise ValueError(
                    "PlaceReadouts %s_valid length %d != %s length %d"
                    % (_ch.lower(), len(_mv), _ch.lower(), len(_vec)))
            return tuple(bool(_x) for _x in _mv)

        out = cls(place_id=d["place_id"], boundary=tuple(d.get("boundary", ())),
                  colour=tuple(d.get("colour", ())), surface=tuple(d.get("surface", ())),
                  structure=tuple(d.get("structure", ())),
                  boundary_valid=_mask("BOUNDARY"),
                  colour_valid=_mask("COLOUR"),
                  surface_valid=_mask("SURFACE"),
                  structure_valid=_mask("STRUCTURE"))
        #: [Finding B] deserialization must not silently default missing /
        #: short vectors to (): the channel contract is READOUT_DIMS and
        #: [Build F] also accepts the clean v2 descriptor layout.
        dims = {ch: len(getattr(out, ch.lower())) for ch in CHANNELS}
        try:
            descriptor_version_for_dims(dims)
        except ValueError:
            bad = {ch: dims[ch] for ch in CHANNELS
                   if dims[ch] != READOUT_DIMS[ch]}
            raise ValueError("PlaceReadouts dims violate v1/v2 contracts: %r "
                             "(v1 expected %r)" % (bad, READOUT_DIMS))
        return out


@dataclass(frozen=True)
class GeometryEdge:
    """One typed continuity relation between two Places of the SAME view.

    All frame-to-frame quantities obey the Directed Frame Rule: ``bearing`` is
    the signed mod-2pi bearing of ``b`` measured in ``a``'s directed frame
    (canonical [0, 2*pi)), ``distance`` is a continuous normalized length
    (r/extent, never floored).  [M3] ``scale_ratio`` was removed (schema v2):
    within a single view's map it could only ever be the dead constant 0.0.
    """
    a: str
    b: str
    kind: str                      # channel-specific typed relation (see ChannelGeometry)
    weight: float                  # graded, continuous in [0, 1]
    bearing: float                 # signed mod-2pi bearing of b in a's frame
    distance: float                # continuous normalized distance, >= 0
    extra: Tuple[Tuple[str, float], ...] = ()   # kind-specific scalars

    def __post_init__(self) -> None:
        for name in ("a", "b", "kind"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        w = _finite(self.weight, "weight")
        if not (0.0 <= w <= 1.0):
            raise ValueError("weight must be in [0, 1], got %r" % (w,))
        object.__setattr__(self, "weight", w)
        object.__setattr__(self, "bearing", _mod2pi(self.bearing, "bearing"))
        d = _finite(self.distance, "distance")
        if d < 0.0:
            raise ValueError("distance must be >= 0, got %r" % (d,))
        object.__setattr__(self, "distance", d)
        extra = tuple(self.extra or ())
        for pair in extra:
            if len(pair) != 2 or not isinstance(pair[0], str) or not pair[0]:
                raise ValueError("extra entries must be (name, float): %r" % (pair,))
        object.__setattr__(self, "extra",
                           tuple((str(k), _finite(v, "extra.%s" % k))
                                 for k, v in extra))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_EDGE, "a": self.a, "b": self.b, "kind": self.kind,
                "weight": self.weight, "bearing": self.bearing,
                "distance": self.distance,
                "extra": [list(p) for p in self.extra]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GeometryEdge":
        _schema(d, SCHEMA_EDGE)
        return cls(a=d["a"], b=d["b"], kind=d["kind"], weight=d["weight"],
                   bearing=d["bearing"], distance=d["distance"],
                   extra=tuple(tuple(p) for p in d.get("extra", ())))


@dataclass(frozen=True)
class ChannelGeometry:
    """One channel's continuity graph over a view's shared Place IDs.

    The four graphs built for a view MUST carry byte-identical ``place_ids``
    sets (the Item-3 gate -- see :func:`assert_shared_place_ids`) while keeping
    distinct typed edges.
    """
    channel: str
    view_id: str
    place_ids: Tuple[str, ...]      # canonical: sorted, unique
    edges: Tuple[GeometryEdge, ...]

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError("channel %r not in %r" % (self.channel, CHANNELS))
        if not isinstance(self.view_id, str) or not self.view_id:
            raise ValueError("view_id must be a non-empty string")
        ids = tuple(sorted(set(self.place_ids)))
        if not ids:
            raise ValueError("place_ids must be non-empty")
        object.__setattr__(self, "place_ids", ids)
        edges = tuple(self.edges)
        known = set(ids)
        for e in edges:
            if not isinstance(e, GeometryEdge):
                raise ValueError("edges must be GeometryEdge instances: %r" % (e,))
            if e.a not in known or e.b not in known:
                raise ValueError(
                    "edge %s->%s references a Place outside place_ids (%s)"
                    % (e.a, e.b, self.channel))
        object.__setattr__(self, "edges", edges)

    @property
    def edge_types(self) -> Tuple[str, ...]:
        return tuple(sorted({e.kind for e in self.edges}))

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_GEOMETRY, "channel": self.channel,
                "view_id": self.view_id, "place_ids": list(self.place_ids),
                "edges": [e.to_dict() for e in self.edges]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ChannelGeometry":
        _schema(d, SCHEMA_GEOMETRY)
        return cls(channel=d["channel"], view_id=d["view_id"],
                   place_ids=tuple(d["place_ids"]),
                   edges=tuple(GeometryEdge.from_dict(e) for e in d.get("edges", ())))


def assert_shared_place_ids(geoms: Mapping[str, ChannelGeometry]) -> None:
    """The Item-3 gate: four channel graphs over one identical Place-ID set."""
    if set(geoms) != set(CHANNELS):
        raise ValueError("expected geometries for exactly %r, got %r"
                         % (CHANNELS, sorted(geoms)))
    ref = None
    ref_ch = None
    for ch in CHANNELS:
        g = geoms[ch]
        if g.channel != ch:
            raise ValueError("geometry %r filed under key %r" % (g.channel, ch))
        if ref is None:
            ref, ref_ch = g.place_ids, ch
        elif g.place_ids != ref:
            only_here = set(g.place_ids) - set(ref)
            only_ref = set(ref) - set(g.place_ids)
            raise ValueError(
                "Place-ID sets differ: %s vs %s (only in %s: %s; only in %s: %s)"
                % (ref_ch, ch, ch, sorted(only_here), ref_ch, sorted(only_ref)))


@dataclass(frozen=True)
class SharedAlignment:
    """THE one shared Place A -> Place B correspondence for a view pair.

    Pose carries anisotropic x/y scale and bounded tilt so 45-90 degree
    out-of-plane ETH-80 views are representable without a rigid-2D rejection.
    ``channel_scores`` are evaluated at THIS SAME pair (per channel, no
    per-channel re-alignment).
    """
    query_view: str
    stored_view: str
    pairs: Tuple[Tuple[str, str], ...]      # (place_a, place_b), sorted by a, one-to-one
    rotation: float                         # canonical [0, 2*pi)
    scale_x: float                          # > 0
    scale_y: float                          # > 0
    translation: Tuple[float, float]
    tilt_deg: float                         # out-of-plane tilt, [-90, 90]
    combined_score: float                   # shared-reference score, finite
    channel_scores: Tuple[Tuple[str, float], ...]   # sorted by channel, finite

    def __post_init__(self) -> None:
        for name in ("query_view", "stored_view"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        pairs = tuple(tuple(p) for p in self.pairs)
        seen = set()
        seen_b = set()
        last = None
        for p in pairs:
            if len(p) != 2 or not all(isinstance(s, str) and s for s in p):
                raise ValueError("pairs entries must be (place_id, place_id): %r" % (p,))
            if p[0] in seen:
                raise ValueError("duplicate query place in shared pairs: %r" % (p[0],))
            #: [Finding A] one-to-one means BOTH sides: a duplicate stored
            #: place would silently alias two query Places onto one target.
            if p[1] in seen_b:
                raise ValueError("duplicate stored place in shared pairs: %r" % (p[1],))
            seen.add(p[0])
            seen_b.add(p[1])
            if last is not None and p[0] < last:
                raise ValueError("pairs must be sorted by query place")
            last = p[0]
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "rotation", _mod2pi(self.rotation, "rotation"))
        for name in ("scale_x", "scale_y"):
            s = _finite(getattr(self, name), name)
            if s <= 0.0:
                raise ValueError("%s must be > 0, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, s)
        object.__setattr__(self, "translation", _f2(self.translation, "translation"))
        tilt = _finite(self.tilt_deg, "tilt_deg")
        if not (-90.0 <= tilt <= 90.0):
            raise ValueError("tilt_deg must be in [-90, 90], got %r" % (tilt,))
        object.__setattr__(self, "tilt_deg", tilt)
        object.__setattr__(self, "combined_score", _finite(self.combined_score,
                                                           "combined_score"))
        scores = tuple((str(c), _finite(s, "channel_score")) for c, s in
                       tuple(self.channel_scores or ()))
        got = [c for c, _ in scores]
        if len(set(got)) != len(got) or any(c not in CHANNELS for c in got):
            raise ValueError("channel_scores must be unique M70 channels: %r" % (got,))
        object.__setattr__(self, "channel_scores", tuple(sorted(scores)))

    @property
    def place_pairs(self) -> Tuple[Tuple[str, str], ...]:
        return self.pairs

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_ALIGNMENT, "query_view": self.query_view,
                "stored_view": self.stored_view,
                "pairs": [list(p) for p in self.pairs],
                "rotation": self.rotation, "scale_x": self.scale_x,
                "scale_y": self.scale_y, "translation": list(self.translation),
                "tilt_deg": self.tilt_deg, "combined_score": self.combined_score,
                "channel_scores": [list(s) for s in self.channel_scores]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SharedAlignment":
        _schema(d, SCHEMA_ALIGNMENT)
        return cls(query_view=d["query_view"], stored_view=d["stored_view"],
                   pairs=tuple(tuple(p) for p in d["pairs"]),
                   rotation=d["rotation"], scale_x=d["scale_x"], scale_y=d["scale_y"],
                   translation=tuple(d["translation"]), tilt_deg=d["tilt_deg"],
                   combined_score=d["combined_score"],
                   channel_scores=tuple(tuple(s) for s in d.get("channel_scores", ())))


@dataclass(frozen=True)
class Evidence:
    """One calibrated per-(channel, class, relation) log-likelihood-ratio entry.

    ``support`` is the count of DISTINCT FIT objects backing the curve (the
    >= 4 gate); ``chance`` is the res16-calibrated zero-signal LLR (== 0.0 at
    chance) that divisive normalization and weak-channel protection read.
    """
    channel: str
    class_: str                       # broad lens/node class the curve covers
    relation: str                     # "" for pure readout/node relations
    log_lr: float                     # calibrated LLR, finite
    chance: float                     # res16 zero-signal LLR, == 0.0 at chance
    support: int                      # distinct FIT objects backing this entry, >= 0
    curve_digest: str                 # digest of the calibration curve of origin

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError("channel %r not in %r" % (self.channel, CHANNELS))
        for name in ("class_", "relation", "curve_digest"):
            v = getattr(self, name)
            if not isinstance(v, str):
                raise ValueError("%s must be a string" % name)
        if not self.class_:
            raise ValueError("class_ must be non-empty")
        object.__setattr__(self, "log_lr", _finite(self.log_lr, "log_lr"))
        chance = _finite(self.chance, "chance")
        if chance != 0.0:
            raise ValueError("chance must be exactly 0.0 (res16 zero-signal), got %r"
                             % (chance,))
        object.__setattr__(self, "chance", chance)
        support = int(self.support)
        if support < 0:
            raise ValueError("support must be >= 0, got %r" % (self.support,))
        object.__setattr__(self, "support", support)

    @property
    def calibrated(self) -> bool:
        """The >= 4 distinct-FIT-objects floor before departing neutral."""
        return self.support >= 4

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_EVIDENCE, "channel": self.channel,
                "class_": self.class_, "relation": self.relation,
                "log_lr": self.log_lr, "chance": self.chance,
                "support": self.support, "curve_digest": self.curve_digest}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Evidence":
        _schema(d, SCHEMA_EVIDENCE)
        return cls(channel=d["channel"], class_=d["class_"], relation=d.get("relation", ""),
                   log_lr=d["log_lr"], chance=d["chance"], support=int(d["support"]),
                   curve_digest=d["curve_digest"])


@dataclass(frozen=True)
class PlaceMap:
    """One view's shared Place map: Places + their four-slot readouts.

    ``centroid``/``extent`` are the perception-derived object frame the
    scale-normalized storage is measured against; ``support_radius`` is the
    patch disk (10-15% of the active object extent) every readout was pooled
    in.  ``places`` and ``readouts`` are parallel, canonical (sorted by
    place_id), and length-matched -- the shared identity Item 3's four
    geometries are keyed by.
    """
    view_id: str
    object_id: str
    centroid: Tuple[float, float]
    extent: float
    support_radius: float
    places: Tuple[Place, ...]
    readouts: Tuple[PlaceReadouts, ...]
    colour_constancy: str = "none"
    #: [Commit D/F17] frame PROVENANCE report: which estimator produced
    #: (centroid, extent, seed_orientation) -- "pixel" / "weighted" /
    #: "graph" / "objectness" / "objectness-graph" ("" = unreported,
    #: legacy constructions).  Distinct from build_place_map's
    #: frame_source PARAMETER ("anchors"/"objectness" selector).
    frame_origin: str = ""
    #: [Commit D/F17] moment anisotropy of the frame cloud in [0, 1]
    #: (0 = isotropic: seed orientation is meaningless; -1 = unreported).
    frame_anisotropy: float = -1.0
    #: [Commit D/F24] the uniform-border verdict this map was built
    #: under (hysteresis input for the tracked lane; False = cluttered
    #: or unreported).
    border_uniform: bool = False

    def __post_init__(self) -> None:
        if self.colour_constancy not in COLOUR_CONSTANCY_MODES:
            raise ValueError(f"unknown colour_constancy {self.colour_constancy!r}")
        for name in ("view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        sr = _finite(self.support_radius, "support_radius")
        if sr <= 0.0:
            raise ValueError("support_radius must be > 0, got %r" % (sr,))
        object.__setattr__(self, "support_radius", sr)
        places = tuple(self.places)
        reads = tuple(self.readouts)
        if not places:
            raise ValueError("places must be non-empty")
        if len(places) != len(reads):
            raise ValueError("places/readouts length mismatch: %d vs %d"
                             % (len(places), len(reads)))
        order = sorted(range(len(places)), key=lambda i: places[i].place_id)
        p2 = tuple(places[i] for i in order)
        r2 = tuple(reads[i] for i in order)
        seen = set()
        for p, r in zip(p2, r2):
            if p.place_id in seen:
                raise ValueError("duplicate place_id %r" % (p.place_id,))
            seen.add(p.place_id)
            if r.place_id != p.place_id:
                raise ValueError("readouts %r misaligned with place %r"
                                 % (r.place_id, p.place_id))
            if p.view_id != self.view_id:
                raise ValueError("place %r belongs to %r, not this map's %r"
                                 % (p.place_id, p.view_id, self.view_id))
        object.__setattr__(self, "places", p2)
        object.__setattr__(self, "readouts", r2)

    @property
    def place_ids(self) -> Tuple[str, ...]:
        return tuple(p.place_id for p in self.places)

    @property
    def by_id(self) -> Dict[str, Place]:
        return {p.place_id: p for p in self.places}

    def readout_by_id(self) -> Dict[str, PlaceReadouts]:
        return {r.place_id: r for r in self.readouts}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_PLACEMAP, "view_id": self.view_id,
                "object_id": self.object_id, "centroid": list(self.centroid),
                "extent": self.extent, "support_radius": self.support_radius,
                "places": [p.to_dict() for p in self.places],
                "readouts": [r.to_dict() for r in self.readouts],
                "colour_constancy": self.colour_constancy,
                #: [Remediation R2] Commit-D provenance/verdict fields
                #: (were dropped on round-trip, resetting
                #: border_uniform hysteresis input to False).
                "frame_origin": self.frame_origin,
                "frame_anisotropy": self.frame_anisotropy,
                "border_uniform": bool(self.border_uniform)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceMap":
        _schema(d, SCHEMA_PLACEMAP)
        return cls(view_id=d["view_id"], object_id=d["object_id"],
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   support_radius=d["support_radius"],
                   places=tuple(Place.from_dict(p) for p in d["places"]),
                   readouts=tuple(PlaceReadouts.from_dict(r) for r in d["readouts"]),
                   colour_constancy=d.get("colour_constancy", "none"),
                   #: [Remediation R2] fallbacks = dataclass defaults
                   #: for pre-R2 artifacts.
                   frame_origin=str(d.get("frame_origin", "") or ""),
                   frame_anisotropy=float(d.get("frame_anisotropy", -1.0)),
                   border_uniform=bool(d.get("border_uniform", False)))
