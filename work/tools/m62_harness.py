"""M62 -- ONE SHARED HARNESS for every read tool.

Every M62 read (M1 pilot, M4 DEV re-measure, M5 CONFIRM) scores pairs through THIS module, so the
dense wiring, the matcher arm, and the flag restore are identical everywhere and cannot drift
between tools.

What it fixes (M62 / F1): the M61 harnesses called `joint_mcs` WITHOUT `dense_wiring`, so the place
channel was None on every pair. This harness passes `dense_wiring=(qg.subgraph, cg.subgraph)` when
`PJ.join_on()`, keeps the places-only graphs for the aligner, and applies `FE.MATCHER_FLAGS` as a
STATED arm (recorded in every row), restoring every flag it changes.

The harness version and the exact configuration are written into every row file by the caller via
`config_block()`.
"""
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple

HARNESS_VERSION = "m62-harness-1"

#: every flag this harness may touch, so the restore is complete
_FLAG_NAMES = ("MATCH_CORRESPONDENCE", "MATCH_CORRESPONDENCE_CHARGE",
               "PLACEMENT_SCORE_EVIDENCE", "PLACEMENT_SCORE_WEIGHT",
               "PLACEMENT_MATCHER_ENABLED", "PLACEMENT_MATCHER_STRICT",
               "MATCH_KEEP_DISTINCT", "MATCH_DISTINCT_MARGIN_UNITS",
               "MATCH_DISTINCT_SPREAD_FLOOR", "MATERIAL_CLIQUE_KNN_K",
               "MATERIAL_DIVERGENCE_FLOOR")


def _free_mb() -> int:
    try:
        with open("/proc/meminfo") as fh:
            for ln in fh:
                if ln.startswith("MemAvailable"):
                    return int(ln.split()[1]) // 1024
    except OSError:
        pass
    return 0


def config_block(matcher: str, charge: str, dense_wiring: bool,
                 matcher_flags_applied: Dict[str, Any]) -> Dict[str, Any]:
    """The configuration stamp into every row file."""
    return {"harness_version": HARNESS_VERSION, "mass_version": "M62 (place wired)",
            "matcher_arm": matcher, "charge_arm": charge,
            "dense_wiring": bool(dense_wiring),
            "matcher_flags_applied": matcher_flags_applied}


class M62Harness:
    """One shared scorer. Import once; call `score_pair` per (query, candidate)."""

    def __init__(self, matcher: str = "on", charge: str = "off", clique_k: int = 0):
        #: `on` applies FE.MATCHER_FLAGS (the shipped M19 matcher); `off` leaves them default.
        self.matcher = matcher
        self.charge = charge
        #: [D5] the material-clique KNN K, set AND restored INSIDE the harness so the
        #: tool never mutates P.MATERIAL_CLIQUE_KNN_K outside the snapshot/restore lifecycle.
        self.clique_k = int(clique_k)
        self._mods: Dict[str, Any] = {}

    def _apply_flags(self) -> Dict[str, Any]:
        import parameters as P
        from matching import placement_frontend as FE
        #: [D4] SNAPSHOT THE PRE-CALL FLAG STATE FIRST.  The previous order mutated P
        #: (and called FE.matcher_flags, which mutates P further) BEFORE capturing
        #: self._mods, so _restore() "restored" the already-mutated values and the
        #: harness leaked its flags into subsequent calls.  Capture the pristine state
        #: before any mutation so _restore() returns the process to exactly where it
        #: was before this call.
        self._mods = {n: getattr(P, n, None) for n in _FLAG_NAMES}
        applied = {}
        #: the charge arm (STEP 5b): correspondence on, charge selected
        P.MATCH_CORRESPONDENCE = True
        P.MATCH_CORRESPONDENCE_CHARGE = self.charge
        P.PLACEMENT_SCORE_EVIDENCE = True
        P.PLACEMENT_SCORE_WEIGHT = 0.0
        applied["MATCH_CORRESPONDENCE"] = True
        applied["MATCH_CORRESPONDENCE_CHARGE"] = self.charge
        #: [D5] the clique K is a harness-owned flag: set it here (after the pre-call
        #: snapshot) so _restore returns it to the caller's value, not the armed value.
        P.MATERIAL_CLIQUE_KNN_K = self.clique_k
        applied["MATERIAL_CLIQUE_KNN_K"] = self.clique_k
        if self.matcher == "on":
            from matching.placement_bundle import shipped_weight
            w = float(shipped_weight())
            fl = FE.matcher_flags(w)
            for k, v in fl.items():
                setattr(P, k, v)
                applied[k] = v
        return applied

    def _restore(self) -> None:
        import parameters as P
        for n, v in self._mods.items():
            try:
                setattr(P, n, v)
            except Exception:
                pass
        self._mods = {}

    def score_pair(self, qpath: str, cpath: str) -> Dict[str, Any]:
        """Score one (query, candidate) pair. Returns a record with the shipped score, the four
        terms, the mapping, the charge variants (from the one alignment), and the config."""
        import os
        import parameters as P
        from matching import placement_frontend as FE
        from matching import placement_join as PJ
        from matching import joint_mcs as J

        if os.path.realpath(qpath) == os.path.realpath(cpath):
            return {"rejected": "identical_image"}

        applied = self._apply_flags()
        dense_wiring_on = bool(PJ.join_on())
        try:
            FE.apply_recipe()
            FE.clear_cells()
            qimg, qg, _ = FE.cell(qpath, "m62pair")
            cimg, cg, _ = FE.cell(cpath, "m62pair")
            #: the aligner works on the PLACES-ONLY view; the place channel needs the JOINED graph
            a, b = PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph)
            wiring = None
            if dense_wiring_on:
                qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
                cj = getattr(PJ.places_only(cg.subgraph), "pre_join", None) or cg.subgraph
                wiring = (qj, cj)
            res = J.joint_mcs(a, b, qg.sigs, cg.sigs,
                              placement_images=(qimg, cimg), dense_wiring=wiring)
            cr = getattr(res, "charge_record", None) or {}
            var = cr.get("variants") or {}
            tr = (getattr(res, "scorer_record", None) or {}).get("terms") or {}
            rec = {
                "score": float(res.score_shipped),
                "score_off": var.get("off"), "score_delete": var.get("delete"),
                "score_keep_zero": var.get("keep_zero"), "score_exclude": var.get("exclude"),
                "n_mapped": len(res.mapping),
                "node_query": tr.get("node_query"), "node_stored": tr.get("node_stored"),
                "edge": tr.get("edge"), "place": tr.get("place"),
                #: [D3] record the ACTUAL abstained counts. The charge_record carries
                #: "abstained_nodes"/"abstained_kept" (not "abstained"), so the old read
                #: always returned None even when abstentions existed.
                "abstained": cr.get("abstained_nodes"),
                "abstained_kept": cr.get("abstained_kept"),
                "matcher_changed_mapping": bool(getattr(res, "matcher_used", False)),
            }
            rec.update(config_block(self.matcher, self.charge, dense_wiring_on, applied))
            return rec
        except Exception as e:
            return {"error": "%s: %s" % (type(e).__name__, e),
                    **config_block(self.matcher, self.charge, dense_wiring_on, applied)}
        finally:
            self._restore()
            try:
                FE.clear_cells()
            except Exception:
                pass
