"""Default switches for the graph writer, shared across image entry points."""

GRAPH_RECIPE = {
    "FE_KEYPOINTS": True,
    "FE_PLACE_LAYER": True,
    "FE_SUBPIXEL_PEAK_POS": True,
    "FE_SUBPIXEL_GABOR_ANCHOR": True,
    "KP_GRADED_SIMILARITY": True,
}
RECIPE_EXTRA = {"KP_GRADED_POPULATION": True}
RECIPE_KEYPOINT_CLASS = "wide"

_RECIPE_COOKED = False


def apply_recipe() -> None:
    """Set and register perception defaults, without setting matcher flags."""
    import mechanisms.contracts._text as P
    import mechanisms.contracts.keypoint_classes as KPC

    global _RECIPE_COOKED
    for name, value in (GRAPH_RECIPE | RECIPE_EXTRA).items():
        setattr(P, name, value)
    KPC.unregister()
    KPC.register(RECIPE_KEYPOINT_CLASS)
    KPC.register_population()
    _RECIPE_COOKED = True


def ensure_recipe() -> None:
    """Initialize once; do not overwrite a harness's subsequent overrides."""
    if not _RECIPE_COOKED:
        apply_recipe()
