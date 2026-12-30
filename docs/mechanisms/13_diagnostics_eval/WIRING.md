# 13_diagnostics_eval — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `mechanisms/diagnostics_eval/evaluation.py` | 663 | `evaluate_confirm` :338, `fit_profile` :257, `bag_smechanisms.contracts` :180 (B3 clean eval + BAG baseline) |
| `mechanisms/diagnostics_eval/diagnostics.py` | 168 | measurement-only diagnostics (no changes to retrieval/matching/evidence) |
| `scripts/inspect_channels.py` | 1405 | Z5 visual-layers audit (read-only X-ray) |
| `scripts/inspect_memory.py` | 1796 | memory X-ray inspector (read-only closed-loop) |
| `scripts/eval_figure_iou.py` | 585 | cross-dataset mask-IoU smechanisms.contractsboards (strictly separate) |
| `scripts/make_traces_z8b.py` / `make_traces_z95.py` | 123 / 230 | trace generators (committed protocol) |
| `scripts/make_xray_z8b.py` / `make_xray_2_5b.py` | 536 / 298 | X-ray renderers |
| `scripts/make_z8d_smechanisms.contractsboard.py` / `make_z9_smechanisms.contractsboard.py` / `make_z95_smechanisms.contractsboard.py` | 100 / 98 / 127 | smechanisms.contractsboard assemblers |
| `scripts/make_iou_masks.py` | 57 | RETRACED GT mask generator (Z9 Part 1) |
| `scripts/build_atoms_fit.py` / `mine_atom_tracks.py` / `diag_atoms_curves.py` / `analyze_2_5b_phaseE.py` | 737 / 399 / 202 / 213 | learned-atoms build/mine/diagnose/Phase-E |
| `scripts/pc_eval_build_f.py` / `pc_eval_build_g.py` / `pc_eval_video.py` / others | — | PC handoff runners + misc eval (34 scripts total; full list in bundle TOC) |

## Purpose & 3-State Semantics

**Measurement only.** Everything here reads production state and reports; nothing here may change a verdict. Smechanisms.contractsboards are STRICTLY SEPARATE by protocol (eval_figure_iou docstring: never mix SegTrackv2/Bonn/synthetic IoU with cat X-ray diagnostics, ETH-80 rotation, or Stage-0b perspective results).

- **YES/NO**: smechanisms.contractsr outputs (IoU, TPR@FPR, LLR) with their protocols attached.
- **CAN'T-TELL (reporting discipline)**: abstentions must be reported as abstentions — risk-coverage protocol: coverage = popped/masks, risk = popped IoU mean AND wrong-mask count (IoU<0.10); `all_frames` vs `popped_only` NEVER mixed (make_z95_smechanisms.contractsboard docstring). `cat1_pro` coverage null in the 8-cell smechanisms.contractsboard is the honest form.
- ⚠ **Abstain collapses**: a popped-only mean without coverage reads as quality; a skipped frame (white_t0010 `KeyError 'pm'` → honest skip in inspect_channels) reads as absence. Every X-ray/JSON must carry its abstain/skip accounting (`abstain_reason`, dead_slots) or it lies by omission.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| runner traces (pkl), PlaceMaps, videos | 12 runner / mining | mixed | image px | per-frame skip/abstain fields |
| GT masks | `make_iou_masks` (retraced) | bool masks 128-wide trace coords | image px | n/a |
| FIT/CONFIRM splits | tracks.assign_splits | instance_group disjoint | n/a | hygiene fail-closed |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| smechanisms.contractsboard JSONs (8-cell etc.) | docs/verification/, humans | JSON with protocol fields | stages/protocols never mixed; git_sha stamped |
| X-ray PNGs + summary.json | docs/verification/xray_* | images + JSON | artifact sha256 recorded |
| Phase-E analysis JSON | docs/verification/xray_2_5b/ | Wilson + cluster-bootstrap CIs | bootstrap is headline (Wilson anti-conservative) |

## Formulas, Thresholds & Constants

- Risk-coverage: wrong-mask ⇔ IoU<0.10; coverage=popped/masks.
- Wilson 95% CI + record-cluster bootstrap (pairs sharing a record are not independent) — analyze_2_5b_phaseE.py.
- Phase-E gates: DEV raw BC 0.3205 STOP / BF GO / COLOUR GO / LAX STOP / LP GO / SURFACE GO (see FORMULAS or xray_2_5b/phaseE_analysis.json).
- `mine_atom_tracks.py` is the ONLY cv2 (PyrLK) user — scripts-only, single-threaded for determinism.

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| BOTTOM-UP (in) | 12/07/06 | traces/maps read-only | READ-ONLY | git_sha + protocol tags | n/a | none — measurement never writes prod state |
| LATERAL | 11 atoms | mining/build | WRITE (offline artifacts only) | split hygiene | n/a | FIT/TEST isolation |

## Known Bugs, Legacy & Compromises

- **Superseded smechanisms.contractsboards**: Z8d/Z9 assemblers kept for provenance; Z9.5 (corrected masks, L10 OFF) is current. Old-corrected-mask numbers are not comparable.
- **Z8a.1 hand masks were wrong** (chopped dorsal backs, included perch spikes, missed heads) — replaced by retraced masks (make_iou_masks.py docstring); smechanisms.contractss vs old masks are invalid.
- **`pc_eval_video.py` re-exports** `fg_split` (thin shim) — canonical splitter lives in 06.
- Phase-E build pitfalls (documented in scripts): white must be mined as `/tmp/white.mp4` (session naming), `--full` needs `--split-override cat1=fit cat5=dev`.
- `diag_atoms_curves` variants (sim_cal/d-space/sim_inv) measured parity — dspace smechanisms.contracts-only 0.0; production semantics unchanged.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_phaseD_inspect_channels.py tests/test_wiring_contracts.py -q
```

Check:
1. Protocol tags attached (all_frames vs popped_only)?
2. Abstain/skip accounting present in every artifact?
3. Smechanisms.contractsboards from different protocols mixed anywhere?
4. GT masks = retraced set?
5. cv2 confined to mine_atom_tracks.py?
6. Bootstrap (not just Wilson) quoted?
7. git_sha/artifact hash stamped?
