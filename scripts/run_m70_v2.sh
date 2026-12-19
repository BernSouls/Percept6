#!/usr/bin/env bash
# Post-readout ETH-80 run. Resume by rerunning on the same Arena branch.
set -euo pipefail
cd "$(dirname "$0")/.."
branch=arena/1b55b7c7-percept6
[[ $(git branch --show-current) == "$branch" ]]
py=${PYTHON:-.venv/bin/python}
[[ -x $py && -d data/ETH-80-master/1/3 ]]
[[ -z $(git diff --cached --name-only) ]] || { echo 'Index must be empty'; exit 1; }
cache=work/cache/m70
mkdir -p "$cache"
exec 9>"$cache/v2-run.lock"
flock -n 9
# Retry any previously committed but not yet pushed batch before computing.
git push origin "$branch"
run() { local tool=$1; shift; "$py" -u "work/tools/$tool" "$@"; }
checkpoint() {
    local id=$1 artifact=$2
    shift 2
    if git log --format=%s --fixed-strings --grep="M70 v2 corpus: $id" -1 | grep -Fxq "M70 v2 corpus: $id"; then
        echo "Already committed: $id"
        return
    fi
    echo "=== $id ==="
    "$@"
    git add -- "$artifact"
    git commit --allow-empty -m "M70 v2 corpus: $id"
    git push origin "$branch"
}
llr() { local out=$1; shift; run m70_llr_fit.py --refit --out "$out" "$@"; run m70_llr_fit.py --verify --out "$out"; }
base=Topology/m70_llr_profile.json
baseline() {
    if [[ -n ${M70_BASELINE_PID:-} ]]; then
        # Adopt the already-running cold fit once. Require a fresh output.
        "$py" - "$M70_BASELINE_PID" "$base" <<'PY'
import os, select, sys
p = select.poll()
p.register(os.pidfd_open(int(sys.argv[1])), select.POLLIN)
before = os.stat(sys.argv[2]).st_mtime_ns
p.poll()
if os.stat(sys.argv[2]).st_mtime_ns <= before:
    sys.exit('Existing baseline process exited without writing a new profile')
PY
        run m70_llr_fit.py --verify --out "$base"
    else
        llr "$base"
    fi
}
vsim() { run m70_fit_vsim.py; run m70_fit_vsim.py --verify; }
diag() { rm -rf -- "$cache/diag"; run m70_dev_diag.py; }
eval_arm() {
    local out=$1; shift
    run m70_dev_eval.py --out "$out" "$@"
    "$py" - "$out" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    doc = json.load(f)
assert doc['alloff']['off_refuses'] is True
assert set(doc['suites']) == {'m65_protocol_query', 'm61_multiview_query'}
for name, suite in doc['suites'].items():
    assert not suite['errors'], (name, suite['errors'])
    assert suite['scorers_table']['gate']['n'] > 0, name
PY
}
checkpoint baseline-llr "$base" baseline
vp=Topology/m70_vsim_profile.json
checkpoint fit-vsim "$vp" vsim
static=Topology/m70_llr_profile_vsim_static.json
mod=Topology/m70_llr_profile_vsim_mod.json
static_flags=(--vsim-profile "$vp" --vsim-mode learned_static)
mod_flags=(--vsim-profile "$vp" --vsim-mode structure_modulated)
checkpoint static-llr "$static" llr "$static" "${static_flags[@]}"
checkpoint mod-llr "$mod" llr "$mod" "${mod_flags[@]}"
checkpoint ablation Topology/m70_ablation_fit32.json run m70_ablation_fit32.py
checkpoint diagnostic Topology/m70_dev_diag.json diag
d=Topology/m70_dev_eval
arms=("$d.json" "${d}_ls.json" "${d}_vsim_static.json" "${d}_vsim_mod.json" "${d}_perch.json" "${d}_geom.json" "${d}_soft.json")
checkpoint eval-baseline "${arms[0]}" eval_arm "${arms[0]}"
checkpoint eval-ls "${arms[1]}" eval_arm "${arms[1]}" --refine-mode ls
checkpoint eval-static "${arms[2]}" eval_arm "${arms[2]}" "${static_flags[@]}" --llr-profile "$static"
checkpoint eval-mod "${arms[3]}" eval_arm "${arms[3]}" "${mod_flags[@]}" --llr-profile "$mod"
checkpoint eval-perch "${arms[4]}" eval_arm "${arms[4]}" --vote-mode per_channel
checkpoint eval-geom "${arms[5]}" eval_arm "${arms[5]}" --edge-weight-mode geometry_only
checkpoint eval-soft "${arms[6]}" eval_arm "${arms[6]}" --kind-mode soft
report=Topology/m70_arms.md
checkpoint comparison "$report" run m70_compare_arms.py "${arms[@]}" --baseline "${arms[0]}" --out "$report"
tests() {
    "$py" -m pytest tests/test_m70_*.py -q | tee "$cache/v2-pytest.log"
    cp "$cache/v2-pytest.log" Topology/m70_v2_pytest.txt
}
checkpoint tests Topology/m70_v2_pytest.txt tests
