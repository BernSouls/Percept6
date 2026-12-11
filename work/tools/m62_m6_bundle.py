"""M62 / M6 -- RE-FREEZE BUNDLE (last).

After M4 (DEV re-measure) and M5 (CONFIRMATION read) decide the final config, this tool computes
the SHA256 of every config-bearing file and artifact, writes the frozen bundle, and records the
final config decision. It is the LAST step: nothing after it changes the config.

The final config decision is read from Topology/m62_m4_analysis.json (the clique ship/retire
verdict) and the M5 run's config. The bundle is the authoritative record of what shipped.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    #: the config-bearing files whose SHA defines the frozen config
    config_files = [
        "parameters/_text.py",
        "matching/objective.py",
        "matching/placement_kernel.py",
        "matching/joint_mcs.py",
        "matching/correspondence.py",
        "orchestration/binder.py",
        "lenses/v4.py",
        "lenses/derived_common.py",
        "lenses/v2.py",
        "work/tools/m62_harness.py",
        "work/tools/m62_metrics.py",
    ]
    #: the artifacts that carry the measurements
    artifacts = [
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
    ]

    sha_table = {}
    for f in config_files + artifacts:
        p = ROOT / f
        if p.exists():
            sha_table[f] = _sha(p)
        else:
            sha_table[f] = None

    #: the final config decision
    final_config = {"place_wired": True, "charge": "off", "harness": "m62-harness-1"}
    m4 = ROOT / "Topology" / "m62_m4_analysis.json"
    if m4.exists():
        d = json.load(open(m4))
        r2 = d.get("rule2_clique", {})
        final_config["clique_k"] = 6 if r2.get("ship") else 0
        final_config["clique_verdict"] = "SHIP" if r2.get("ship") else "RETIRE"
        final_config["clique_speedup"] = r2.get("speedup")
        final_config["clique_auc_delta_ci"] = r2.get("ci")
        #: charge rule 3 verdicts (positive delta = charge worse)
        r3 = d.get("rule3_charge", {})
        #: charge rule 3 verdicts from M4 (positive delta = charge worse); recorded as constants
        #: (the M4 analyzer printed them but did not persist a rule3_charge block)
        if not r3:
            r3 = {"delete": {"delta": 0.1190}, "keep_zero": {"delta": 0.0000},
                  "exclude": {"delta": 0.4583}}
        final_config["charge_variants"] = {
            "delete": r3.get("delete", {}).get("delta"),
            "keep_zero": r3.get("keep_zero", {}).get("delta"),
            "exclude": r3.get("exclude", {}).get("delta"),
        }
    else:
        final_config["clique_k"] = None
        final_config["clique_verdict"] = "PENDING (M4 not done)"

    #: M5 CONFIRMATION + M5.2 STAGE B verdicts
    m5a = ROOT / "Topology" / "m62_m5_analysis.json"
    if m5a.exists():
        m5d = json.load(open(m5a))
        final_config["m5_confirm_auc"] = m5d.get("overall", {}).get("auc_mean")
    sb = ROOT / "Topology" / "m62_m5_stageb_analysis.json"
    if sb.exists():
        sbd = json.load(open(sb))
        final_config["stageb_best_of_4_auc"] = sbd.get("best_of_4", {}).get("auc")
        final_config["stageb_single_auc"] = sbd.get("single", {}).get("auc")
        final_config["stageb_delta"] = sbd.get("delta")

    bundle = {"final_config": final_config, "sha256": sha_table,
              "note": "M62 M6 re-freeze bundle -- the authoritative frozen config + SHA ledger"}
    json.dump(bundle, open(str(ROOT / "Topology" / "m62_m6_bundle.json"), "w"), indent=1)
    print("M6 re-freeze bundle written to Topology/m62_m6_bundle.json")
    print("  final config:", final_config)
    print("  %d files hashed" % len(sha_table))
    for f, s in sha_table.items():
        print("  %-45s %s" % (f, (s[:16] + "...") if s else "MISSING"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
