"""
content.py — Position-invariant content tier for Blueprint v32.

The pattern graph's identity model (§1.11) is (lens_type, signature_hash),
where the signature includes an anchor-class slot for lenses that need to
distinguish anchors for spatial binders. This makes cross-image alignment
impossible for those lenses: the same content at different anchors has
different identities and cannot be matched by neighborhood context.

The content tier defines a second, position-invariant identity for each
lens type that has anchor-free content. Content nodes are keyed by
(lens_type, content_signature_hash) where the content signature strips
the anchor-class slot. Binders continue to operate on instance nodes;
structural_intersection operates on content nodes.

Determinism: content node IDs are derived from content-signature hashes,
masked to 63 bits, with the high bit forced on. Content IDs live in
[2^63, 2^64); instance IDs are small monotonic integers. Disjoint by
construction. Same input → byte-identical content subgraphs.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, FrozenSet, Optional, Set, Tuple

from core.hashing import (  # noqa: F401
    hash_64_signed,
    serialize_bytes,
    serialize_tuple,
)
from core.registries import (  # noqa: F401
    CIRCULAR_CYCLE_LENGTHS,
    CONSTITUTIONAL_RANGES,
    get_population_axes,
    population_for_bins,
)
from core.population import merge_populations
from core.slots import (  # noqa: F401
    slot_names,
    slot_slice,
    slot_value,
    slot_values,
)
from core.schema import EdgeParams  # noqa: F401
from sensory_floor import TypedSignature
from core.quantize import _q_linear_safe  # noqa: F401
from core.types import (
    EdgeType,
    UNDIRECTED_EDGE_TYPES,
)
from core.graph_types import Subgraph, anchor_positions_for
import parameters as P

# [U20 LEAD 3] The junction FAMILIES are the same content feature as the
# generic Junction: each carries a JUNCTION signature (same class, same
# quantized layout), so the content projection is identical and the families
# must not fall out of the content tier when the node kind is renamed.
#
# Typed here rather than imported: `lenses.derived_common` imports
# `memory.cores` at module level, which imports this module, so importing it
# back would close a cycle.  Drift is pinned instead --
# `tests/perception/test_junction_family_u20.py` asserts this tuple equals
# `lenses.derived_common.JUNCTION_FAMILY_KINDS`.
_JUNCTION_FAMILY_KINDS: Tuple[str, ...] = ("Corner", "T", "Y")
from core.junction_families import JUNCTION_FAMILY_EXTENSIONS

SignatureProvider = Callable[[int], Optional[Tuple[str, TypedSignature]]]

# [K.1 fix] Content tier is the position-invariant projection of the
# detection set — nodes whose signatures are anchor-free and can
# therefore be compared across images. All higher-tier lens signatures
# (Contour, Junction, CurveComplex) are already
# anchor-free — their quantized tuple carries no anchor-class slot, same
# as Color/Texture/Size. Their exclusion was an omission: the list was
# written before the higher-tier lenses existed. Including them lets the
# discriminative core be built over the full hierarchy, which is the
# substrate Phase K's absorption mechanism requires.
#
# [PHASE F] "Size" removed: the Size lens no longer emits (uniform-grid
# tautology), so it has no content-tier presence.
# [K.0 fix] "Elongation" is vestigial: its only producer was the legacy
# _multicat_real_probe.py Orientation split, which the harness no longer
# imports. Retained rather than removed — nothing emits it, so the entry
# is inert either way, and binder.INFORMATIVE_LENS_TYPES still lists it
# (that file is out of scope for this commit).
# [O2] THE CONTENT PROJECTIONS' SLOT NAMES.
#
# Each content class is a NAMED subset of its source class' slots.  The
# names live here, next to the projection that uses them, so a reader can
# see WHICH slots the content tier kept and which it dropped.
_JUNCTION_CONTENT_NAMES: Tuple[str, ...] = (
    "degree", "topo", "spread", "arm_sharp_mean",
) + tuple(f"arm_angle{k}" for k in range(8))

_CONTOUR_CONTENT_SUMMARY_NAMES: Tuple[str, ...] = (
    "length", "closure", "total_turn", "corner_count", "chirality",
)

_REGION_SHAPE_CONTENT_NAMES: Tuple[str, ...] = (
    tuple(f"curv{k}" for k in range(16))
    + ("elong", "sym", "fold")
)

CONTENT_LENS_TYPES: FrozenSet[str] = frozenset({
    "Boundary", "Color", "Texture", "Orientation",
    "Contour", "Junction", "CurveComplex", "CONTOUR_PEAK", "PEAK_CHAIN",
    "Motion", "EndStopped", "Surface", "RegionShape", "IllusoryContour",
    "TextureBoundary", "ColorBoundary",
})

CONTENT_LENS_TYPES = frozenset(set(CONTENT_LENS_TYPES) | set(_JUNCTION_FAMILY_KINDS) | set(JUNCTION_FAMILY_EXTENSIONS))

CONTENT_ID_HIGH_BIT: int = 0x8000000000000000


def _project_population(sigma: TypedSignature, idxs: Tuple[int, ...]):
    """Project a source detection's graded population onto the content slots.

    Returns the selected axis-vectors (the SAME graded evidence, no averaging),
    or () when the source carries no population for that layout — in which case
    the content signature falls back to its bins, never a silent drop.
    """
    src_pop = getattr(sigma, "population", ())
    if not src_pop:
        return ()
    out = []
    for i in idxs:
        if i < 0 or i >= len(src_pop):
            return ()
        out.append(tuple(float(v) for v in src_pop[i]))
    return tuple(out)


def _content_population(content_class: str, sigma: TypedSignature,
                        idxs: Tuple[int, ...], bins: Tuple[float, ...]):
    """Content population: project the source population when available, else
    build the graded bump from the content bins (so every content signature
    carries a population consistent with its registered axes)."""
    proj = _project_population(sigma, idxs)
    if proj:
        return proj
    return population_for_bins(content_class, bins)


def content_signature(
    lens_type: str, sigma: TypedSignature
) -> Optional[TypedSignature]:
    """Return the position-invariant content signature for `sigma`,
    or None if the detection is not eligible for content tier.

    Anchor-stripping rules:
      - BOUNDARY and BOUNDARY_ANCHORED both keep quantized[:2].
      - ORIENTATION keeps quantized[:2] (theta, e_b).
      - ELONGATION keeps quantized[:1] (e_b).
      - Color, Size, Texture pass through unchanged.
      - ORIENTATION_SEGMENT returns None (segmenter-only).
    """
    # [U20 LEAD 3] A junction family IS a junction for content: the projection
    # reads the signature (class JUNCTION), never the node kind, so the family
    # name is normalised here and the content identity cannot move.
    if lens_type in _JUNCTION_FAMILY_KINDS or lens_type in JUNCTION_FAMILY_EXTENSIONS:
        lens_type = "Junction"
    if sigma.kind != "CANONICAL":
        return None
    if lens_type not in CONTENT_LENS_TYPES:
        return None

    if lens_type == "Boundary":
        if sigma.class_ not in ("BOUNDARY", "BOUNDARY_ANCHORED"):
            return None
        if len(sigma.quantized) < 2:
            return None
        # [O2] The projection is "the boundary's shape, without the anchor
        # class", stated by NAME.  It used to be `quantized[:2]`, a
        # position that said nothing about WHICH two slots were kept.
        return TypedSignature(
            kind="CANONICAL",
            class_="BOUNDARY_CONTENT",
            relation=sigma.relation,
            quantized=slot_slice(
                sigma, sigma.class_, ("circularity", "complexity")),
        )
    if lens_type == "Orientation":
# [PASS 27] B1 ORIENTATION_RICH projection (V1 Hypercolumn Invariant Marginals)
        if (
            sigma.class_.startswith("ORIENTATION_RICH")
            and not sigma.class_.endswith("_CONTENT")
        ):
            n_marginals = getattr(P, "ORIENTATION_RICH_MARGINAL_BINS", 60)
            if len(sigma.quantized) < n_marginals:
                return None
            # [O2] The first n_marginals slots OF THE RICH CLASS, named.
            names = slot_names(sigma.class_)[:n_marginals]
            return TypedSignature(
                kind="CANONICAL",
                class_="ORIENTATION_RICH_CONTENT",
                relation=sigma.relation,
                quantized=slot_slice(sigma, sigma.class_, names),
            )
        if sigma.class_ == "ORIENTATION":
            if len(sigma.quantized) < 2:
                return None
            return TypedSignature(
                kind="CANONICAL",
                class_="ORIENTATION_CONTENT",
                relation=sigma.relation,
                quantized=slot_slice(sigma, "ORIENTATION", ("theta", "elongation")),
            )
        if sigma.class_ == "ORIENTATION_GABOR":
            if len(sigma.quantized) < 2:
                return None
            return TypedSignature(
                kind="CANONICAL",
                class_="ORIENTATION_GABOR_CONTENT",
                relation=sigma.relation,
                quantized=slot_slice(sigma, "ORIENTATION_GABOR",
                                     ("theta_idx", "sf_idx")),
            )
        return None
    if lens_type == "EndStopped":
        if sigma.class_ != "ENDSTOPPED":
            return None
        if len(sigma.quantized) < 2:
            return None
        bins = slot_values(sigma, "ENDSTOPPED", ("theta", "sf"))
        return TypedSignature(
            kind="CANONICAL",
            class_="ENDSTOPPED_CONTENT",
            relation=sigma.relation,
            quantized=bins,
            population=_content_population(
                "ENDSTOPPED_CONTENT", sigma, (0, 1), bins),
        )
    if lens_type == "Motion":
        if sigma.class_ == "MOTION_POPULATION":
            if len(sigma.quantized) < 13:
                return None
            # [O2] The two dominant directions and the transparency, BY
            # NAME and in the CONTENT class' own order (the content class
            # declares (dir_primary, dir_secondary, transparency)).
            bins = slot_values(sigma, "MOTION_POPULATION",
                               ("dir_primary", "dir_secondary", "transparency"))
            return TypedSignature(
                kind="CANONICAL",
                class_="MOTION_CONTENT",
                relation=sigma.relation,
                quantized=bins,
            )
        if sigma.class_ == "MOTION":
            if len(sigma.quantized) < 2:
                return None
            return TypedSignature(
                kind="CANONICAL",
                class_="MOTION_CONTENT",
                relation=sigma.relation,
                quantized=slot_slice(sigma, "MOTION", ("vx", "vy")),
            )
        return None
    if lens_type == "Junction":
        if sigma.class_ != "JUNCTION":
            return None
        if len(sigma.quantized) < 19:
            return None
        # [O2] The rotation-invariant junction subset, BY NAME: the degree,
        # the topology class, the gap spread, the mean arm sharpness and
        # the eight pairwise arm angles.  `ref_theta` and `arm_sharp_min`
        # are dropped (the former is 0 for symmetric topologies, the
        # latter duplicates the mean).
        bins = slot_values(sigma, "JUNCTION", _JUNCTION_CONTENT_NAMES)
        return TypedSignature(
            kind="CANONICAL",
            class_="JUNCTION_CONTENT",
            relation=sigma.relation,
            quantized=bins,
            population=_content_population(
                "JUNCTION_CONTENT", sigma,
                (0, 2, 3, 9, 11, 12, 13, 14, 15, 16, 17, 18), bins),
        )
    if lens_type == "Color":
        if sigma.class_ == "COLOR":
            if len(sigma.quantized) < 5:
                return None
            hue_bin = slot_value(sigma, "COLOR", "hue", default=0.0)
            sat_bin = slot_value(sigma, "COLOR", "sat", default=0.0)
            bins = (float(hue_bin), float(sat_bin))
            return TypedSignature(
                kind="CANONICAL",
                class_="COLOR_CONTENT",
                relation=sigma.relation,
                quantized=bins,
                population=_content_population(
                    "COLOR_CONTENT", sigma, (4, 3), bins),
            )
        elif sigma.class_ in ("COLOR_LEGACY", "COLOR"):
            if len(sigma.quantized) < 3:
                return None
            r, g, b = slot_values(sigma, "COLOR_LEGACY", ("r", "g", "b"))
            max_c = max(r, g, b)
            min_c = min(r, g, b)
            chroma = max_c - min_c
            if max_c > 0 and chroma > 0:
                if max_c == r:
                    hue = (g - b) / chroma
                elif max_c == g:
                    hue = 2.0 + (b - r) / chroma
                else:
                    hue = 4.0 + (r - g) / chroma
                hue_rad = (hue * math.pi / 3.0) % (2 * math.pi)
                sat = chroma / max_c
            else:
                hue_rad = 0.0
                sat = 0.0
            hue_bin = _q_linear_safe(hue_rad, P.COLOR_HUE_BINS, 0.0, 2 * math.pi)
            sat_bin = _q_linear_safe(sat, P.COLOR_SAT_BINS, 0.0, 1.0)
            bins = (float(hue_bin), float(sat_bin))
            return TypedSignature(
                kind="CANONICAL",
                class_="COLOR_LEGACY_CONTENT",
                relation=sigma.relation,
                quantized=bins,
                population=_content_population(
                    "COLOR_LEGACY_CONTENT", sigma, (), bins),
            )
        return None
    if lens_type == "Surface":
        if sigma.class_ != "SURFACE_PATCH":
            return None
        if len(sigma.quantized) < 7:
            return None
        bins = slot_slice(sigma, "SURFACE_PATCH",
                          ("shape", "lum", "hue", "sat", "tex", "grad_mag"))
        return TypedSignature(
            kind="CANONICAL",
            class_="SURFACE_PATCH_CONTENT",
            relation=sigma.relation,
            quantized=bins,
            population=_content_population(
                "SURFACE_PATCH_CONTENT", sigma, (0, 1, 2, 3, 4, 5), bins),
        )
    if lens_type == "CurveComplex":
        if sigma.class_ != "CURVE_COMPLEX":
            return None
        if len(sigma.quantized) < 24:
            return None
        # [O2] The curve-complex WITHOUT its two counts, by name.
        return TypedSignature(
            kind="CANONICAL",
            class_="CURVE_COMPLEX_CONTENT",
            relation=sigma.relation,
            quantized=slot_slice(sigma, "CURVE_COMPLEX",
                                 slot_names("CURVE_COMPLEX")[2:]),
        )
    if lens_type == "RegionShape":
        if sigma.class_ != "REGION_SHAPE":
            return None
        if len(sigma.quantized) < 21:
            return None
        # [O2] The curvature histogram plus elongation, symmetry and fold,
        # by name (the symmetry AXIS is dropped: it is a direction, and a
        # direction does not survive a viewpoint change).
        return TypedSignature(
            kind="CANONICAL",
            class_="REGION_SHAPE_CONTENT",
            relation=sigma.relation,
            quantized=slot_values(sigma, "REGION_SHAPE",
                                  _REGION_SHAPE_CONTENT_NAMES),
        )
    if lens_type == "IllusoryContour":
        if sigma.class_ != "ILLUSORY_CONTOUR":
            return None
        if len(sigma.quantized) < 3:
            return None
        return TypedSignature(
            kind="CANONICAL",
            class_="ILLUSORY_CONTOUR_CONTENT",
            relation=sigma.relation,
            quantized=slot_values(sigma, "ILLUSORY_CONTOUR", ("theta",)),
        )
    if lens_type == "Contour":
        # [B5] Already anchor-free. Keep the whole curvature sequence: it is
        # the information B5 adds, and the content-tier cluster threshold
        # (THETA_CLUSTER_CONTENT) already supplies tolerance between near-equal
        # shapes. Arity guard rejects stale pre-B5 (arity-7) signatures.
        if sigma.class_ != "CONTOUR":
            return None
        if len(sigma.quantized) != 7 + getattr(P, "CONTOUR_N_SEQ", 20):
            return None
        if getattr(P, "CONTOUR_CONTENT_MODE", 'summary') == "summary":
            return TypedSignature(
                kind="CANONICAL",
                class_="CONTOUR_CONTENT",
                relation=sigma.relation,
                quantized=slot_values(sigma, "CONTOUR",
                                      _CONTOUR_CONTENT_SUMMARY_NAMES),
            )
        return sigma
    if lens_type == "ColorBoundary":
        # [M57 / B3.3] the colour role's content is its own seven measured divergences, read
        # through its own unit table (same layout as the texture role, different class).
        if sigma.class_ != "COLOR_BOUNDARY" or len(sigma.quantized) < 8:
            return None
        bins = slot_slice(sigma, "COLOR_BOUNDARY",
                          slot_names("COLOR_BOUNDARY")[1:])
        return TypedSignature(
            kind="CANONICAL",
            class_="COLOR_BOUNDARY_CONTENT",
            relation=sigma.relation,
            quantized=bins,
            population=_content_population(
                "COLOR_BOUNDARY_CONTENT", sigma,
                (1, 2, 3, 4, 5, 6, 7), bins),
        )
    if lens_type == "TextureBoundary":
        if sigma.class_ != "TEXTURE_BOUNDARY" or len(sigma.quantized) < 8:
            return None
        bins = slot_slice(sigma, "TEXTURE_BOUNDARY",
                          slot_names("TEXTURE_BOUNDARY")[1:])
        return TypedSignature(
            kind="CANONICAL",
            class_="TEXTURE_BOUNDARY_CONTENT",
            relation=sigma.relation,
            quantized=bins,
            population=_content_population(
                "TEXTURE_BOUNDARY_CONTENT", sigma,
                (1, 2, 3, 4, 5, 6, 7), bins),
        )
# [PASS 27] Inserted immediately before '# Size, Texture pass through.'
    if lens_type == "Texture":
        if (
            sigma.class_.startswith("TEXTURE_RICH")
            and not sigma.class_.endswith("_CONTENT")
        ):
            if len(sigma.quantized) < 4:
                return None
            # [O2] The four invariant globals of TEXTURE_RICH, by name.
            return TypedSignature(
                kind="CANONICAL",
                class_="TEXTURE_RICH_CONTENT",
                relation=sigma.relation,
                quantized=slot_slice(sigma, sigma.class_,
                                     ("orient_conc", "sf_centroid", "roughness",
                                      "contrast_energy")),
            )
        # Basic TEXTURE falls through to return sigma below

    # Size, Texture pass through.
    return sigma


def content_node_id(lens_type: str, content_sig: TypedSignature) -> int:
    """Stable content node ID. Always in [2^63, 2^64)."""
    key = serialize_tuple([
        serialize_bytes(lens_type.encode("utf-8")),
        serialize_bytes(content_sig.serialize()),
    ])
    return (hash_64_signed(key) & 0x7FFFFFFFFFFFFFFF) | CONTENT_ID_HIGH_BIT


def feature_node_id(lens_type: str, content_sig: TypedSignature) -> int:
    """Feature-aware content node ID using the SAME encoding as the guard.

    The signature's coarse form and the feature payload are both serialized
    once here. The collision guard recomputes this exact function on the
    stored signature, so an alias cannot be introduced on only one side.
    """
    from core.graded_features import serialize_feature_payload
    key = serialize_tuple([
        serialize_bytes(lens_type.encode("utf-8")),
        serialize_bytes(content_sig.serialize()),
        serialize_bytes(serialize_feature_payload(
            getattr(content_sig, "_named_features", ()))),
    ])
    return (hash_64_signed(key) & 0x7FFFFFFFFFFFFFFF) | CONTENT_ID_HIGH_BIT


def is_content_id(nid: int) -> bool:
    return nid >= (1 << 63)


def _circular_mean(a: float, b: float, n: int, cycle: float) -> float:
    diff = (b - a) % cycle
    if diff > cycle / 2:
        diff -= cycle
    return (a + diff / (n + 1)) % cycle


class ContentSignatureStore:
    """Maps content node IDs to (lens_type, TypedSignature) and resolves
    incoming signatures to the nearest existing cluster within a lens type.

    [v32.3] Two signatures with similarity ≥ THETA_CLUSTER_CONTENT merge
    into one cluster. Cluster identity is created deterministically from
    the seed signature (content_node_id) and never changes; the centroid
    drifts toward the running mean of members.

    Raises on hash-fault collision (astronomically unlikely at 63 bits).
    """

    __slots__ = ("_sigs", "_clusters_by_lens", "_cluster_sizes")

    def __init__(self) -> None:
        self._sigs: Dict[int, Tuple[str, TypedSignature]] = {}
        self._clusters_by_lens: Dict[str, List[int]] = {}
        self._cluster_sizes: Dict[int, int] = {}

    def register(
        self, cnid: int, lens_type: str, content_sig: TypedSignature
    ) -> None:
        existing = self._sigs.get(cnid)
        if existing is None:
            self._sigs[cnid] = (lens_type, content_sig)
            return
        if existing[0] != lens_type or existing[1] != content_sig:
            raise RuntimeError(
                f"[CONTENT HASH FAULT] content node ID {cnid:#x} collision"
            )

    def get(self, cnid: int) -> Optional[Tuple[str, TypedSignature]]:
        return self._sigs.get(cnid)

    def has(self, cnid: int) -> bool:
        return cnid in self._sigs

    def size(self) -> int:
        return len(self._sigs)

    def resolve(self, lens_type: str, content_sig: TypedSignature) -> int:
        """Return cluster ID for content_sig, joining an existing cluster
        if similarity >= THETA_CLUSTER_CONTENT, else creating a new cluster."""
        theta = float(P.THETA_CLUSTER_CONTENT)
        best_id: Optional[int] = None
        best_sim = theta
        sig_len = len(content_sig.quantized)
        from core.frontend_contract import frontend_contract_active
        live = frontend_contract_active()
        feature_keys = tuple(f.key() for f in getattr(content_sig, "_named_features", ()))

        for cid in self._clusters_by_lens.get(lens_type, ()):
            centroid = self._sigs[cid][1]
            # Never let another window or label rewrite this one's attached
            # measurements. Only merge a cluster with the same full feature
            # bundle; coarse physical centroiding otherwise remains unchanged.
            if live and feature_keys != tuple(f.key() for f in getattr(centroid, "_named_features", ())):
                continue
            # Fast bypass: mismatched arities cannot merge
            if len(centroid.quantized) != sig_len:
                continue
            s = content_sig.similarity(centroid)
            if s > best_sim:
                best_sim = s
                best_id = cid

        if best_id is not None:
            old_sig = self._sigs[best_id][1]
            n = self._cluster_sizes[best_id]
            cycle_map = CIRCULAR_CYCLE_LENGTHS.get(old_sig.class_, {})
            new_quantized = tuple(
                _circular_mean(a, b, n, cycle_map[i])
                if i in cycle_map
                else (a * n + b) / (n + 1)
                for i, (a, b) in enumerate(
                    zip(old_sig.quantized, content_sig.quantized)
                )
            )
            # [ROUND 10 / A] Merge the graded populations too: the cluster
            # centroid's population is the weighted mixture of its members'
            # populations (weights = member counts), so the graded evidence a
            # core reads is the cluster's, not the last member's.
            _axes = get_population_axes(old_sig.class_)
            new_pop = ()
            if _axes:
                new_pop = merge_populations(
                    old_sig.population, float(n),
                    content_sig.population, 1.0, _axes,
                )
            new_centroid = TypedSignature(
                kind="CANONICAL",
                class_=old_sig.class_,
                relation=old_sig.relation,
                quantized=new_quantized,
                population=new_pop,
            )
            features = (tuple(getattr(old_sig, "_named_features", ()))
                        if live else
                        tuple(getattr(old_sig, "_named_features", ()))
                        + tuple(getattr(content_sig, "_named_features", ())))
            if features:
                from core.graded_features import with_features
                new_centroid = with_features(new_centroid, features)
            self._sigs[best_id] = (lens_type, new_centroid)
            self._cluster_sizes[best_id] = n + 1
            return best_id

        new_id = content_node_id(lens_type, content_sig)
        if live and feature_keys:
            new_id = feature_node_id(lens_type, content_sig)
        existing = self._sigs.get(new_id)
        if live and feature_keys and existing is not None:
            if feature_node_id(existing[0], existing[1]) != new_id:
                raise RuntimeError("[CONTENT HASH FAULT] feature-aware content ID collision")
            # Same canonical identity, even when an uninformative population
            # cannot exceed the clustering threshold. Do not add it twice.
            return new_id
        self._sigs[new_id] = (lens_type, content_sig)
        self._clusters_by_lens.setdefault(lens_type, []).append(new_id)
        self._cluster_sizes[new_id] = 1
        return new_id


def build_content_subgraph(
    instance_subgraph: Subgraph,
    sig_provider: SignatureProvider,
    content_store: ContentSignatureStore,
    diagnostics: Optional[Dict[str, int]] = None,
) -> Subgraph:
    if diagnostics is None:
        diagnostics = {}
    instance_to_content: Dict[int, int] = {}
    content_nodes: Set[int] = set()
    dropped_nodes = 0

    for nid in sorted(instance_subgraph.nodes):
        info = sig_provider(nid)
        if info is None:
            dropped_nodes += 1
            continue
        lens_type, sigma = info
        if lens_type not in CONTENT_LENS_TYPES:
            dropped_nodes += 1
            continue
        overlay = instance_subgraph.signature_overrides.get(nid)
        if overlay is not None:
            lens_type, sigma = overlay
        csig = content_signature(lens_type, sigma)
        if csig is None:
            dropped_nodes += 1
            continue
        features = getattr(sigma, "_named_features", ())
        if features:
            from core.graded_features import with_features
            csig = with_features(csig, features)
        cnid = content_store.resolve(lens_type, csig)
        instance_to_content[nid] = cnid
        content_nodes.add(cnid)

    content_edge_weights: Dict[Tuple[int, int, EdgeType], float] = {}
    dropped_edges = 0
    instance_weights = getattr(instance_subgraph, "weights", None)
    for (src, dst, et) in sorted(
        instance_subgraph.edges, key=lambda e: (e[0], e[1], e[2].value)
    ):
        cs = instance_to_content.get(src)
        cd = instance_to_content.get(dst)
        if cs is None or cd is None:
            dropped_edges += 1
            continue
        if et in UNDIRECTED_EDGE_TYPES:
            a, b = (cs, cd) if cs < cd else (cd, cs)
            key = (a, b, et)
        else:
            key = (cs, cd, et)
        src_weight = 1.0
        if instance_weights:
            src_weight = float(instance_weights.get((src, dst, et), 1.0))
        content_edge_weights[key] = (
            content_edge_weights.get(key, 0.0) + src_weight
        )

    content_self_adjacency_mass: Dict[int, float] = {}
    for (a, b, et), w in content_edge_weights.items():
        if a == b:
            content_self_adjacency_mass[a] = (
                content_self_adjacency_mass.get(a, 0.0) + w
            )
    diagnostics["content_self_adjacency_nodes"] = (
        diagnostics.get("content_self_adjacency_nodes", 0)
        + len(content_self_adjacency_mass)
    )
    diagnostics["content_self_adjacency_mass_total"] = (
        diagnostics.get("content_self_adjacency_mass_total", 0.0)
        + sum(content_self_adjacency_mass.values())
    )

    diagnostics["content_nodes_dropped_off_tier"] = (
        diagnostics.get("content_nodes_dropped_off_tier", 0) + dropped_nodes
    )
    diagnostics["content_edges_dropped_off_tier"] = (
        diagnostics.get("content_edges_dropped_off_tier", 0) + dropped_edges
    )
    # [G.1.5] Per-call node/edge budget, so the source-vs-built dropout can
    # be read directly. Diagnostic only; no behaviour change.
    diagnostics["content_build_calls"] = (
        diagnostics.get("content_build_calls", 0) + 1
    )
    diagnostics["content_nodes_built"] = (
        diagnostics.get("content_nodes_built", 0) + len(content_nodes)
    )
    diagnostics["content_edges_built"] = (
        diagnostics.get("content_edges_built", 0) + len(content_edge_weights)
    )
    diagnostics["content_nodes_in_source"] = (
        diagnostics.get("content_nodes_in_source", 0)
        + len(instance_subgraph.nodes)
    )
    diagnostics["content_edges_in_source"] = (
        diagnostics.get("content_edges_in_source", 0)
        + len(instance_subgraph.edges)
    )

    # [Pass 17.1] Pool edge_params from instance edges to content edges, so
    # _mcs_accumulate / graded edge matching actually sees relational
    # parameters on content-tier subgraphs (previously defaulted to {}).
    content_edge_params: Dict[Tuple[int, int, EdgeType], EdgeParams] = {}
    instance_edge_params = getattr(instance_subgraph, "edge_params", None) or {}
    if instance_edge_params:
        for (src, dst, et) in instance_subgraph.edges:
            cs = instance_to_content.get(src)
            cd = instance_to_content.get(dst)
            if cs is None or cd is None:
                continue
            if et in UNDIRECTED_EDGE_TYPES:
                key = (min(cs, cd), max(cs, cd), et)
                inst_key = (min(src, dst), max(src, dst), et)
            else:
                key = (cs, cd, et)
                inst_key = (src, dst, et)
            ep = instance_edge_params.get((src, dst, et)) or instance_edge_params.get(inst_key)
            if ep is not None and key not in content_edge_params:
                content_edge_params[key] = ep
    diagnostics["content_edge_params_pooled"] = (
        diagnostics.get("content_edge_params_pooled", 0) + len(content_edge_params)
    )

    # [V9 Track 2 - B.26] Content node ids are in [2^63, 2^64), so the
    # instance subgraph's occupancy map cannot be inherited: the id
    # spaces are disjoint, and a lookup would silently resolve nothing.
    # Resolve through instance_to_content instead -- each content node
    # takes the anchor of the FIRST instance node that produced it, in
    # ascending instance-id order, the same first-wins rule the
    # registry itself uses.
    anchor_of_node: Dict[int, Tuple[float, float]] = {}
    for nid in sorted(instance_to_content):
        cnid = instance_to_content[nid]
        if cnid in anchor_of_node:
            continue
        p = instance_subgraph.anchor_of_node.get(nid)
        if p is not None:
            anchor_of_node[cnid] = p

    return Subgraph(
        nodes=frozenset(content_nodes),
        edges=frozenset(content_edge_weights.keys()),
        weights=content_edge_weights,
        edge_params=content_edge_params,
        anchor_of_node=anchor_of_node,
    )

