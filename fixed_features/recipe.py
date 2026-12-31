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
    """The value contracts._text assigned at import -- anything else
    present at first ensure_recipe() time is an explicit harness
    override.  [R3] Read from _text's import-time snapshot
    (_INIT_FLAG_VALUES) when available: the env pattern is not
    uniform (default-True flags and float flags exist), so
    re-deriving from os.environ guesses wrong on such keys.  The env
    recomputation remains only as a fallback for names the snapshot
    does not carry (non-bool flags)."""
    import contracts._text as P
    snap = getattr(P, "_INIT_FLAG_VALUES", None)
    if snap is not None and name in snap:
        return snap[name]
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
    #: [R3] force=False must not clobber an explicit KPC variant
    #: registration: once any variant (key != "population") is in
    #: REGISTRATIONS the harness owns that choice.  Population install
    #: is orthogonal and idempotent, so it always runs.
    if force or not any(k != "population" for k in KPC.REGISTRATIONS):
        KPC.unregister()
        KPC.register(RECIPE_KEYPOINT_CLASS)
    KPC.register_population()
    _RECIPE_COOKED = True


def ensure_recipe() -> None:
    """Initialize once; do not overwrite a harness's subsequent overrides."""
    if not _RECIPE_COOKED:
        apply_recipe(force=False)
