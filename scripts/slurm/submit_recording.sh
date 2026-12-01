#!/usr/bin/env bash
#
# Submit one recording: sort job (GPU), then downstream job (CPU) that archives. Run on a login node.
# Normally called by submit_samples.sh; directly:
#
#   MEA_SESSION=<session-dir> MEA_STEM=<prefix> bash submit_recording.sh
#
# Chips with several organoids:
#   MEA_SORT_ONLY=1   sort job only; it archives the sort
#   MEA_ORGANOIDS=1   no sort: one CPU job splits the archived sort by organoids.json, then
#                     runs the downstream on each organoid (04_organoids.sh)
set -euo pipefail

# Find the script dir; not dirname "$0": sbatch runs a spooled copy
# (no bash array: bash 4.2 on login nodes treats an empty one as unbound under set -u)
_self_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd || true)"
HERE=""
for _c in "${MEA_SCRIPTS:-}" "${SLURM_SUBMIT_DIR:-}" "$_self_dir"; do
    if [[ -n "$_c" && -f "$_c/_common.sh" ]]; then HERE="$_c"; break; fi
done
[[ -n "$HERE" ]] || {
    echo "cannot find _common.sh. Tried MEA_SCRIPTS='${MEA_SCRIPTS:-}'," >&2
    echo "  SLURM_SUBMIT_DIR='${SLURM_SUBMIT_DIR:-}', '$_self_dir'." >&2
    echo "Set MEA_SCRIPTS to the directory holding these scripts." >&2
    exit 1; }
source "$HERE/_common.sh"
# Resolve the repo now; exported for the jobs
export MEA_REPO="${MEA_REPO:-$(find_repo "$HERE")}"
# Jobs can't locate these scripts themselves (spooled copy)
export MEA_SCRIPTS="$HERE"

SESSION="${MEA_SESSION:?set MEA_SESSION to the folder holding the .brw files}"
STEM="${MEA_STEM:?set MEA_STEM to the recording prefix}"
# GPU feature; empty for none (an unknown feature pends forever)
MEA_CONSTRAINT="${MEA_CONSTRAINT-a100}"
# MEA_MAIL: sort mails on failure, downstream on end
MAIL_FAIL="${MEA_MAIL:+--mail-user=$MEA_MAIL --mail-type=FAIL,TIME_LIMIT}"
MAIL_END="${MEA_MAIL:+--mail-user=$MEA_MAIL --mail-type=END,FAIL}"

mea_paths

mkdir -p logs "$MEA_OUT" "$MEA_RESULTS"

echo "directory $SESSION"
echo "prefix    $STEM"
echo "sorted    $MEA_OUT/$STEM"
echo "results   $MEA_RESULTS/$STEM"
echo "final     $MEA_FINAL/$STEM"
[[ -n "${MEA_REUSE_SORT:-}" ]] && echo "mode      reuse sort: relabel the existing sort, no GPU"
[[ -n "${MEA_SORT_ONLY:-}" ]] && echo "mode      sort only: archive the sort, no downstream"
echo "env       $(env_target)"

# --- organoids: split the archived sort, downstream per organoid ---
if [[ -n "${MEA_ORGANOIDS:-}" ]]; then
    env_exists || { echo "ERROR: no conda environment '$(env_target)' -- run 01_setup_env.sh first." >&2; exit 1; }
    MAP="$MEA_FINAL/$STEM/pipeline/sort/$STEM/organoids.json"
    [[ -f "$MAP" ]] || { echo "ERROR: no organoid map at $MAP (draw it with scripts/organoid_gui.py)" >&2; exit 1; }
    N=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["organoids"]))' "$MAP")
    [[ "$N" -ge 1 ]] || { echo "ERROR: $MAP defines no organoids" >&2; exit 1; }
    TIME="${MEA_ORG_TIME:-$(( N * 60 + 30 ))}"     # minutes
    OID=$(sbatch --parsable --job-name="organoids_$STEM" --time="$TIME" $MAIL_END \
                 "$HERE/04_organoids.sh" "$SESSION" "$STEM")
    echo "map       $MAP ($N organoids)"
    echo "job       organoids $OID"
    exit 0
fi

# Check inputs before queueing
[[ -d "$SESSION" ]] || { echo "no such directory: $SESSION" >&2; exit 1; }
N=$(find "$SESSION" -maxdepth 1 -name "$STEM*.brw" | wc -l | tr -d ' ')
MIN_BRW="${MEA_MIN_BRW:-2}"     # 1 for single-condition runs
[[ "$N" -ge "$MIN_BRW" ]] || { echo "expected at least $MIN_BRW .brw files for $STEM, found $N (MEA_MIN_BRW)" >&2; exit 1; }
env_exists || {
    echo "no conda environment '$(env_target)' -- run 01_setup_env.sh first." >&2
    echo "It installs conda if the cluster has none, then builds the env." >&2
    exit 1; }

# A reused sort needs no GPU; use a large-memory CPU partition (shared's 188 GB nodes are too small).
# MEA_SORT_MEM overrides the 250G default.
if [[ -n "${MEA_REUSE_SORT:-}" ]]; then
    SORT_RESOURCES="--partition=${MEA_CPU_PARTITION:-sapphire} --gpus=0"
    SORT_RESOURCES="$SORT_RESOURCES --cpus-per-task=${MEA_CPUS:-16}"
    SORT_RESOURCES="$SORT_RESOURCES --mem=${MEA_SORT_MEM:-250G}"
else
    SORT_RESOURCES="${MEA_CONSTRAINT:+--constraint=$MEA_CONSTRAINT}"
    SORT_RESOURCES="$SORT_RESOURCES ${MEA_SORT_MEM:+--mem=$MEA_SORT_MEM}"
fi

# Job names carry the prefix; a failed sort cancels the downstream job
[[ -n "${MEA_SORT_ONLY:-}" ]] && MAIL_FAIL="$MAIL_END"     # the sort job is the last job
SID=$(sbatch --parsable --job-name="sort_$STEM" $SORT_RESOURCES $MAIL_FAIL \
             "$HERE/02_sort.sh" "$SESSION" "$STEM")
if [[ -n "${MEA_SORT_ONLY:-}" ]]; then
    echo "jobs      sort $SID (archives the sort; next: scripts/organoid_gui.py)"
    exit 0
fi
RID=$(sbatch --parsable --job-name="downstream_$STEM" --dependency="afterok:$SID" \
             --kill-on-invalid-dep=yes $MAIL_END \
             "$HERE/03_downstream.sh" "$SESSION" "$STEM")
echo "jobs      sort $SID, downstream $RID"
