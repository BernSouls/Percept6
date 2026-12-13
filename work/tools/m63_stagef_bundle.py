"""M63-B / STAGE F -- RE-FREEZE BUNDLE (LAST).

After all M63-B stages (A/B/C/D/E) and the bug-fixing/audit work, this tool recomputes the
SHA256 of every config-bearing file and artifact, writes the frozen bundle, and records the
full D1-D23 register with each arm's disposition. It is the LAST step: nothing after it
changes the config.

The final config decision is read from the M4/M5/Stage-D/Stage-E analysis artifacts. The
bundle is the authoritative record of what shipped after the M63-B corrections.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


#: the config-bearing files whose SHA defines the frozen config (M62 + M63-B additions)
CONFIG_FILES = [
    "parameters/_text.py",
    "matching/objective.py",
    "matching/placement_kernel.py",
    "matching/joint_mcs.py",
    "matching/correspondence.py",
    "matching/placement_join.py",
    "orchestration/binder.py",
    "lenses/v4.py",
    "lenses/derived_common.py",
    "lenses/v2.py",
    "lenses/base.py",
    "perception/observation_2d.py",
    "work/tools/m62_harness.py",
    "work/tools/m62_metrics.py",
]

#: the artifacts that carry the M62 + M63-B measurements
ARTIFACTS = [
    # M62
    "Topology/m62_pilot.json",
    "Topology/m62_m4_dev.json",
    "Topology/m62_m4_analysis.json",
    "Topology/m62_m5_confirm.json",
    "Topology/m62_m5_analysis.json",
    "Topology/m62_m5_stageb_a.json",
    "Topology/m62_m5_stageb_analysis.json",
    "Topology/m61_r1g_slots.json",
    "Topology/m61_r2_views.json",
    "Topology/m61_r2_views_confirm.json",
    # M63-B Stage C pilot
    "Topology/m63_stagec_pilot.json",
    # M63-B Stage D
    "Topology/m63_staged_dev.json",
    "Topology/m63_staged_analysis.json",
    "Topology/m63_staged_d3_nodecounts.json",
    # M63-B Stage E
    "Topology/m63_stagee_confirm.json",
    "Topology/m63_stagee_analysis.json",
    # M63-B B3 bit-identity
    "Topology/m63_b3_d14_bitidentity.json",
]

#: the full D1-D23 register with each arm's disposition after M63-B
D_REGISTER = {
    "D1":  "Stage D: fixed baseline vs old M4; clique K=6 accuracy+speed arm. DONE.",
    "D2":  "Stage D: per-(query,bin) top-1 both denominators, within-query AUC, channel AUCs, "
           "place mass, object-clustered CIs, mapped-count baseline. DONE (corrected).",
    "D3":  "Stage D: each Stage 2 arm paired (D14/D18/D21/D23); node counts per class; "
           "recalibrate nulls when kernel moves. DONE (node-counts + scoring-delta).",
    "D4":  "Harness restore ordering: _apply_flags snapshots pre-call state BEFORE mutating P. "
           "FIXED + TESTED (test_m63_audit_defects).",
    "D5":  "Clique K is harness-owned (snapshot/restore lifecycle). PRESENT.",
    "D7":  "Absent-truth query-bins recorded (door recall both denominators). DONE.",
    "D8":  "Object-clustered CI on the overall AUC (full object id). DONE (B2 fix).",
    "D10": "keep_zero must differ from off when abstentions exist. TESTED (test_m63_d10_keep_zero).",
    "D11": "T-junction handling. TESTED (test_m63_d11_tjunction).",
    "D12": "Place-frame rotation: each side rotated into ITS OWN place frame. FIXED.",
    "D14": "ORIENTATION_ELONG_ABSENT_EMIT arm. FIXED + B3 bit-identity verified (value-only, "
           "node counts identical to baseline).",
    "D15": "CurveComplex edge_association_strength vs edge.weight. SHIPPED (forms real complexes).",
    "D16": "IllusoryContourLens. SHIPPED.",
    "D17": "PolarityLens.step / Heeger divisive norm. SHIPPED.",
    "D18": "Chromatic Gabor bank (CHROMATIC_OPPONENT_LINEARIZED + CHROMATIC_COMBINED_SIMPLE_RETAINED). "
           "Gamma-linearization FIXED; constancy DEFERRED.",
    "D19": "Per-node front-end work. SHIPPED.",
    "D21": "GRAPH_STAGE6_RELATIONS + DENSE_FIELD_CHROMA_EMIT. STRUCTURAL change (node counts "
           "42030->41511, -519); null recalibration REQUIRED if shipped ON. Currently OFF.",
    "D22": "Objective node-null profiles (D22 nulls). RE-STAMPED (B3 validates D14 bit-identity).",
    "D23": "CHROMATIC_WINNER_SYMMETRIC arm. Value-only (node counts identical to baseline).",
    "A1":  "D21 restored to original subject; chromatic-mask work -> NEW ID D23. DONE.",
    "A2":  "D18 split: gamma-linearization FIXED, constancy DEFERRED. DONE.",
    "A3":  "D8 colour baseline (door's own colour ranking). DELIVERED in Stage E (place AUC 0.6552).",
    "B1":  "Door-recall both denominators. DONE (rankable 87/87=1.0, all 96 query-bins).",
    "B2":  "CI cluster unit + count. FIXED (ci_object clusters by full object id, not class).",
    "B3":  "D14 runtime-bit-identity by measurement. PASS.",
    "B4":  "Contour/CurveComplex null movement. DONE.",
}


def main() -> int:
    sha_table = {}
    for f in CONFIG_FILES + ARTIFACTS:
        p = ROOT / f
        if p.exists():
            sha_table[f] = _sha(p)
        else:
            sha_table[f] = None

    #: the final config decision (place wired, clique OFF, charge off -- M62 frozen)
    final_config = {"place_wired": True, "charge": "off", "harness": "m62-harness-1",
                    "clique_k": 0, "clique_verdict": "RETIRE"}
    m4 = ROOT / "Topology" / "m62_m4_analysis.json"
    if m4.exists():
        d = json.load(open(m4))
        r2 = d.get("rule2_clique", {})
        final_config["clique_k"] = 6 if r2.get("ship") else 0
        final_config["clique_verdict"] = "SHIP" if r2.get("ship") else "RETIRE"
        final_config["clique_auc_delta"] = r2.get("auc_delta")
        final_config["clique_ci"] = r2.get("ci")
        final_config["clique_speedup"] = r2.get("speedup")

    #: M63-B Stage E second-look numbers
    se = ROOT / "Topology" / "m63_stagee_analysis.json"
    if se.exists():
        sd = json.load(open(se))
        final_config["stagee_confirm_auc"] = sd.get("overall", {}).get("auc_mean")
        dr = sd.get("door_recall", {})
        s8 = dr.get("8") or dr.get(8) or {}
        final_config["stagee_door_recall_rankable"] = s8.get("rate")
        final_config["stagee_a3_colour_auc"] = sd.get("place_auc_a3")
        final_config["stagee_object_ci"] = sd.get("object_clustered_ci")
        final_config["stagee_paired_delta_vs_old_m5"] = sd.get("paired_delta_vs_old_m5")

    #: M63-B Stage D numbers
    sd_an = ROOT / "Topology" / "m63_staged_analysis.json"
    if sd_an.exists():
        sda = json.load(open(sd_an))
        d2 = sda.get("d2_baseline", {})
        final_config["staged_top1_all"] = d2.get("top1_all")
        final_config["staged_top1_rankable"] = d2.get("top1_rankable")
        final_config["staged_within_query_auc"] = d2.get("auc_mean_within_query")

    bundle = {
        "final_config": final_config,
        "sha256": sha_table,
        "d_register": D_REGISTER,
        "note": "M63-B Stage F re-freeze bundle -- authoritative frozen config + artifact ledger + D1-D23 register",
    }
    json.dump(bundle, open(str(ROOT / "Topology" / "m63_stagef_bundle.json"), "w"), indent=1)
    print("M63-B Stage F re-freeze bundle written to Topology/m63_stagef_bundle.json")
    print("  final config:", final_config)
    print("  %d files hashed (%d config, %d artifacts)"
          % (len(sha_table), len(CONFIG_FILES), len(ARTIFACTS)))
    missing = [f for f, s in sha_table.items() if s is None]
    if missing:
        print("  MISSING:", missing)
    for f, s in sha_table.items():
        print("  %-45s %s" % (f, (s[:16] + "...") if s else "MISSING"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
