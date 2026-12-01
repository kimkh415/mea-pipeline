#!/usr/bin/env bash
#SBATCH --job-name=organoids
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-04:00
#SBATCH --output=logs/ks4-organoids-%j.out
#SBATCH --error=logs/ks4-organoids-%j.err
#
# Split one chip's sort by organoids.json, then run the downstream on each organoid.
# Submitted by submit_recording.sh with MEA_ORGANOIDS=1 (time limit set from the organoid count):
#
#   sbatch 04_organoids.sh <data-dir> <prefix>
#
# Map:     $MEA_FINAL/<prefix>/pipeline/sort/<prefix>/organoids.json (scripts/organoid_gui.py)
# Sort:    $MEA_OUT/<prefix>, else the archived copy beside the map (scratch is purged)
# Output:  $MEA_OUT/<prefix>_<id>/ per organoid, archived to $MEA_FINAL/<prefix>_<id>/
#
# One organoid failing doesn't stop the others; the job then exits nonzero.
set -euo pipefail

DATA_DIR="${1:?usage: sbatch 04_organoids.sh <data-dir> <prefix>}"
STEM="${2:?usage: sbatch 04_organoids.sh <data-dir> <prefix>}"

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
mea_paths
export MEA_SCRIPTS="$HERE"

activate_env
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
LOGS="${SLURM_SUBMIT_DIR:-$PWD}/logs"

echo "=== $STEM, organoids job ${SLURM_JOB_ID:-interactive} on $(hostname) ==="

ARCHIVED="$MEA_FINAL/$STEM/pipeline/sort/$STEM"
MAP="$ARCHIVED/organoids.json"
[[ -f "$MAP" ]] || { echo "ERROR: no organoid map at $MAP" >&2; exit 1; }
SRC="$MEA_OUT/$STEM"
[[ -f "$SRC/metadata.csv" ]] || SRC="$ARCHIVED"
echo "map   $MAP"
echo "sort  $SRC"

echo; echo "=== 1. split ==="
mea split --input "$SRC" --regions "$MAP" --out "$MEA_OUT"
IDS=$(python -c 'import json,sys; print(" ".join(o["id"] for o in json.load(open(sys.argv[1]))["organoids"]))' "$MAP")

# 03_downstream.sh runs mea plan, mea run and the archive for one recording
rc=0; failed=""
for id in $IDS; do
    echo; echo "=== 2. downstream: ${STEM}_$id ==="
    if ! bash "$HERE/03_downstream.sh" "$DATA_DIR" "${STEM}_$id"; then
        rc=1; failed="$failed ${STEM}_$id"
    fi
    # 05_archive.sh keeps only logs that name the recording; copy this job's log too
    if [[ -n "${SLURM_JOB_ID:-}" && -d "$MEA_FINAL/${STEM}_$id/pipeline" ]]; then
        mkdir -p "$MEA_FINAL/${STEM}_$id/pipeline/logs"
        cp -p "$LOGS"/ks4-organoids-"$SLURM_JOB_ID".* "$MEA_FINAL/${STEM}_$id/pipeline/logs/" 2>/dev/null || true
    fi
done

echo
if [[ $rc -eq 0 ]]; then
    echo "=== done: $(echo $IDS | wc -w | tr -d ' ') organoids, results in $MEA_FINAL/${STEM}_<id>/ ==="
else
    echo "ERROR: downstream failed for:$failed" >&2
fi
exit "$rc"
