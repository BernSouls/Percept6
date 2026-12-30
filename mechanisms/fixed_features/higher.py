"""Dispatch for the declared higher perceptual lens tier."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from mechanisms.contracts.types import Detection
from mechanisms.fixed_features.observation import make_signature_provider
from mechanisms.fixed_features.derived_common import LENS_DECLARATION_BY_NAME
from mechanisms.fixed_features.v2 import BorderOwnershipLens, ContourLens, JunctionLens, TextureBoundaryLens
from mechanisms.fixed_features.v4 import CurveComplexLens, IllusoryContourLens, RegionShapeLens, SurfaceLens
from lenses.derived_base import EndStoppedLens


# [P0-1] HOW EACH LENS'S OUTPUT ENTERS THE SHARED DETECTION DICT.
#
# The canonical order every reader of the dict sees is the detection sort
# key. The V1/V2 lenses' outputs are sorted before they enter the dict; the
# ONE-ROUTE group (EndStopped, RegionShape, Polarity, TextureBoundary)
# enters in the lens's own order, which is what it always did. The
# declaration table says what each lens READS; this table says how its
# output is ORDERED, and the two are different facts.
_HIGHER_LENS_OUTPUT_SORTED: Dict[str, bool] = {
    "Peak": True,
    "Chain": True,
    "BorderOwnership": True,
    "Surface": True,
    "Contour": True,
    "Junction": True,
    "Corner": True,
    "EndStopped": False,
    "RegionShape": False,
    "Polarity": False,
    "TextureBoundary": False,
    "IllusoryContour": True,
    "CurveComplex": False,
}


class HigherLensRunner:
    """Shared dispatch for the episode pipeline and the single-view builder."""

    def _run_higher_lens(
        self,
        name: str,
        t: int,
        cg: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        current_detections_by_k: Dict[str, List[Detection]],
        extraction_scale: float,
        observation: Any,
    ) -> List[Detection]:
        """Run ONE higher lens with the arguments it has always been given.

        The dispatch is per lens because the CALLS differ (some lenses take
        the whole detection dict, some a named subset; some read the
        observation, some do not; the V1/V2 lenses take the providers'
        signature provider and the field lenses the floor's). The ORDER of
        the calls is NOT decided here: it is derived from the declared
        inputs (see `declared_lens_order`).
        """
        lens = getattr(self, LENS_DECLARATION_BY_NAME[name].attribute)
        by_k = current_detections_by_k
        if name == "Peak":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None, {},
                extraction_scale=extraction_scale,
                observation=observation,
            )
        if name == "Chain":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {"Orientation": by_k.get("Orientation", [])},
                extraction_scale=extraction_scale,
                observation=observation,
            )
        if name == "BorderOwnership":
            return lens.step(
                t, cg, sig_provider, anchor_positions, None,
                dict(by_k), extraction_scale,
                observation=observation,
            )
        if name == "Surface":
            return lens.step(
                t, cg, sig_provider, anchor_positions, None,
                {
                    "Boundary": by_k.get("Boundary", []),
                    "BorderOwnership": by_k.get("BorderOwnership", []),
                    "Color": by_k.get("Color", []),
                    "Texture": by_k.get("Texture", []),
                    # [A] the surface is a property of a FRAGMENT, so the
                    # lens must see the chains.
                    "PEAK_CHAIN": by_k.get("PEAK_CHAIN", []),
                },
                extraction_scale=extraction_scale,
                # [A] without the observation the lens has no image plane,
                # so every material slot falls back to the emitter's
                # constant zero.
                observation=observation,
            )
        if name == "Contour":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {
                    "Orientation": by_k.get("Orientation", []),
                    # [U21 LEAD 1] the family the continuity edges join
                    "OrientationPol": by_k.get("OrientationPol", []),
                    "BorderOwnership": by_k.get("BorderOwnership", []),
                    # [U20 LEAD 2] the field spine, for the identity mapping
                    "PEAK_CHAIN": by_k.get("PEAK_CHAIN", []),
                },
                extraction_scale=extraction_scale,
            )
        if name == "Junction":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {
                    "Orientation": by_k.get("Orientation", []),
                    # [U21 LEAD 1] the family its pattern edges join
                    "OrientationPol": by_k.get("OrientationPol", []),
                },
                extraction_scale=extraction_scale,
            )
        if name == "Corner":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {"PEAK_CHAIN": list(by_k.get("PEAK_CHAIN", []))},
                extraction_scale=extraction_scale,
                observation=observation,
            )
        if name in ("EndStopped", "RegionShape", "Polarity",
                    "TextureBoundary"):   # (its ColorBoundary role steps with it)
            return lens.step(
                t, cg, sig_provider, anchor_positions, None,
                dict(by_k),
                extraction_scale=extraction_scale,
                envelope_mask=None,
                observation=observation,
            )
        if name == "IllusoryContour":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {
                    "EndStopped": by_k.get("EndStopped", []),
                    "Termination": by_k.get("Termination", []),
                },
                extraction_scale=extraction_scale,
            )
        if name == "CurveComplex":
            return lens.step(
                t, self.concept_graph, self.signature_provider,
                anchor_positions, None,
                {
                    "Contour": by_k.get("Contour", []),
                    "Junction": by_k.get("Junction", []),
                },
                extraction_scale=extraction_scale,
            )
        raise ValueError(f"unknown higher lens {name!r}")


class HigherLensTier(HigherLensRunner):
    """Own the lenses for an independent view graph."""

    def __init__(self, cg):
        from mechanisms.fixed_features.base import PolarityLens
        from mechanisms.fixed_features.chain_lens import ChainLens
        from lenses.corner_lens import CornerLens
        from mechanisms.fixed_features.peak_lens import PeakLens

        self.concept_graph = cg
        self.signature_provider = make_signature_provider(cg)
        self.border_ownership_lens = BorderOwnershipLens()
        self.surface_lens = SurfaceLens()
        self.contour_lens = ContourLens()
        self.junction_lens = JunctionLens()
        self.peak_lens = PeakLens()
        self.chain_lens = ChainLens()
        self.corner_lens = CornerLens()
        self.illusory_contour_lens = IllusoryContourLens()
        self.curve_complex_lens = CurveComplexLens()
        self.region_shape_lens = RegionShapeLens()
        self.polarity_lens = PolarityLens()
        self.endstopped_lens = EndStoppedLens()
        self.texture_boundary_lens = TextureBoundaryLens()
