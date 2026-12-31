"""Default switches for the graph writer, shared across image entry points."""
import os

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


def _text_init_default(name: str):
    """The value contracts._text assigned at import (env-driven flags,
    FE_SUBPIXEL_PEAK_POS a literal False) -- anything else present at
    first ensure_recipe() time is an explicit harness override."""
    if name == "FE_SUBPIXEL_PEAK_POS":
        return False
    return os.environ.get(name, "0") != "0"


def apply_recipe(force: bool = True) -> None:
    """Set and register perception defaults, without setting matcher flags.

    [A3] force=False (the ensure_recipe path) preserves any recipe key
    a harness explicitly overrode before the first ensure: key_for()
    calls ensure_recipe(), which previously clobbered such overrides
    silently whenever _RECIPE_COOKED was still False."""
    import contracts._text as P
    import contracts.keypoint_classes as KPC

    global _RECIPE_COOKED
    for name, value in (GRAPH_RECIPE | RECIPE_EXTRA).items():
        if not force and getattr(P, name, None) != _text_init_default(name):
            continue
        setattr(P, name, value)
    KPC.unregister()
    KPC.register(RECIPE_KEYPOINT_CLASS)
    KPC.register_population()
    _RECIPE_COOKED = True


def ensure_recipe() -> None:
    """Initialize once; do not overwrite a harness's subsequent overrides."""
    if not _RECIPE_COOKED:
        apply_recipe(force=False)
