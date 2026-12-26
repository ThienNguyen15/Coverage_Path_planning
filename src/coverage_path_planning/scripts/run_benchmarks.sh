#!/usr/bin/env bash
# =========================================================================
#   run_benchmarks.sh, every experiment of the report, one benchmark at a time
#
#   - Writes results/<model>/<tag>_*.csv in the package for christ, mbs and
#     pipe, and for the simulation buildings of the camera group, a group
#     with one setting writes the tag of its own name, a group with several
#     settings writes one tag <group>_<setting> per setting
#   - Runs the benchmarks one after another so their timings never share
#     cores, the groups in the order of the sections of the report
#   - Seed counts, models and the group list come from the environment,
#     a failed benchmark is reported and the script moves on, the last line
#     counts the failures
#   - Appends the machine and the request of every invocation to machine.txt
#     next to the results, OUT moves both to another folder
#
#   Usage:
#      bash src/coverage_path_planning/scripts/run_benchmarks.sh
#      ONLY="main exact_gap" RUNS_MAIN=5 OUT=/tmp/check \
#          bash src/coverage_path_planning/scripts/run_benchmarks.sh
# =========================================================================
set -uo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_DIR="$(cd "${PKG_DIR}/../.." && pwd)"
BENCH="${WS_DIR}/build/coverage_path_planning/coverage_bench"

# List the groups in the order of the sections of the report, bash reserves GROUPS
ALL_GROUPS="calib main exact_gap two_phase patch_scaling tour_scaling ablation"
ALL_GROUPS="${ALL_GROUPS} coverage_map sim_camera"
ALL_GROUPS="${ALL_GROUPS} enhance enhance_gap enhance_photo_speed enhance_search_moves"

MODELS="${MODELS:-christ mbs pipe}"
SIM_MODELS="${SIM_MODELS:-mesh1 mesh2 mesh3}"
ONLY="${ONLY:-${ALL_GROUPS}}"
RUNS_CALIB="${RUNS_CALIB:-3}"
RUNS_MAIN="${RUNS_MAIN:-30}"
RUNS_EXACT_GAP="${RUNS_EXACT_GAP:-30}"
RUNS_TWO_PHASE="${RUNS_TWO_PHASE:-100}"
RUNS_PATCH_SCALING="${RUNS_PATCH_SCALING:-3}"
RUNS_TOUR_SCALING="${RUNS_TOUR_SCALING:-5}"
RUNS_ABLATION="${RUNS_ABLATION:-30}"
RUNS_SIM_CAMERA="${RUNS_SIM_CAMERA:-3}"
RUNS_ENHANCE="${RUNS_ENHANCE:-30}"
RUNS_ENHANCE_GAP="${RUNS_ENHANCE_GAP:-100}"
RUNS_ENHANCE_PHOTO_SPEED="${RUNS_ENHANCE_PHOTO_SPEED:-10}"
RUNS_ENHANCE_SEARCH_MOVES="${RUNS_ENHANCE_SEARCH_MOVES:-5}"
OUT="${OUT:-}"

# Use the patch edge where the exact solvers prove optimality in exact_gap, two_phase
# and enhance_gap
declare -A SMALL_R=([christ]=3 [mbs]=8 [pipe]=8)

# Sweep the patch edge in patch_scaling, the smallest edge gives the large instance
declare -A PATCH_EDGES=([christ]="4 3 2 1.5 1 0.7 0.5" [mbs]="8 6 4 3 2 1.5 1"
                        [pipe]="8 6 4 3 2 1.5 1")

# Halve and double the main patch edge in the ablation, the main group runs the edge itself
declare -A ABLATION_EDGES=([christ]="0.5 2" [mbs]="1 4" [pipe]="1 4")

TOUR_SIZES="25,50,100,200,400,800,1600"
TWO_PHASE_CANDIDATES=20
SMALL_REGION=16

# Give the exact joint tour as many viewpoints as its table over all subsets can hold
ENHANCE_GAP_CANDIDATES=16

# Vary one setting of the enhanced plan, the enhance group runs the setting of the config
PHOTO_SPEEDS="0.5 1 1.5"
SEARCH_MOVES="250000 500000 1000000 4000000 8000000"

# Start the calibration seeds outside the seeds of every reported experiment
CALIB_SEED0=1001

FAILURES=0

if [ ! -x "${BENCH}" ]; then
    echo "[run] ${BENCH} not found, build the package first" >&2
    exit 1
fi


# === Helpers ===
# Run one benchmark on one model, report a failure and carry on
bench() {
    local model="$1"
    shift
    local out=()
    if [ -n "${OUT}" ]; then
        out=(--out "${OUT}/${model}")
    fi
    echo "[run] $(date '+%F %T') ${model} $*"
    if ! "${BENCH}" --config "config/${model}.yaml" "${out[@]}" "$@"; then
        echo "[run] FAILED ${model} $*"
        FAILURES=$((FAILURES + 1))
    fi
}


# Append the machine, the groups and the seed counts of this invocation
record_machine() {
    local dir="${OUT:-${PKG_DIR}/results}"
    local keys="^Model name|^CPU\(s\)|^Core\(s\) per socket|max MHz"
    mkdir -p "${dir}"
    {
        echo "=== $(date '+%F %T') ONLY=\"${ONLY}\"" \
             "MODELS=\"${MODELS}\" SIM_MODELS=\"${SIM_MODELS}\""
        echo "RUNS calib ${RUNS_CALIB} main ${RUNS_MAIN} exact_gap ${RUNS_EXACT_GAP}" \
             "two_phase ${RUNS_TWO_PHASE} patch_scaling ${RUNS_PATCH_SCALING}" \
             "tour_scaling ${RUNS_TOUR_SCALING} ablation ${RUNS_ABLATION} coverage_map 1" \
             "sim_camera ${RUNS_SIM_CAMERA} enhance ${RUNS_ENHANCE}" \
             "enhance_gap ${RUNS_ENHANCE_GAP}" \
             "enhance_photo_speed ${RUNS_ENHANCE_PHOTO_SPEED}" \
             "enhance_search_moves ${RUNS_ENHANCE_SEARCH_MOVES}"
        LC_ALL=C lscpu | grep -E "${keys}"
        grep MemTotal /proc/meminfo
        echo "Kernel: $(uname -r)"
    } >> "${dir}/machine.txt"
}


# Run one group of the report on one model
run_group() {
    local name="$1"
    local model="$2"
    local abl="--runs ${RUNS_ABLATION} --no-ilp --no-lp --no-lkh"
    local dir="${OUT:-${PKG_DIR}/results}/${model}"
    case "${name}" in
        calib)
            for angle in 10 30 45; do
                bench "${model}" --seed0 "${CALIB_SEED0}" --runs "${RUNS_CALIB}" \
                    --tag "calib_cone_angle_${angle}" --cone-angle "${angle}" \
                    --no-ilp --no-lp --no-lkh
            done
            ;;
        main)
            bench "${model}" --runs "${RUNS_MAIN}" --tag main --greedy-variants --overlap
            ;;
        exact_gap)
            bench "${model}" --runs "${RUNS_EXACT_GAP}" --tag exact_gap \
                --patch-size "${SMALL_R[${model}]}" --exact-tsp --exact-time 60
            ;;
        two_phase)
            bench "${model}" --runs "${RUNS_TWO_PHASE}" --tag two_phase \
                --patch-size "${SMALL_R[${model}]}" --two-phase "${TWO_PHASE_CANDIDATES}" \
                --region "${SMALL_REGION}"
            ;;
        patch_scaling)
            for r in ${PATCH_EDGES[${model}]}; do
                bench "${model}" --runs "${RUNS_PATCH_SCALING}" --tag "patch_scaling_${r}m" \
                    --patch-size "${r}" --no-ilp --no-lp --greedy-variants
            done
            ;;
        tour_scaling)
            bench "${model}" --runs "${RUNS_TOUR_SCALING}" --tag tour_scaling \
                --tour-scaling "${TOUR_SIZES}" --exact-tsp --exact-time 60
            ;;
        ablation)
            # Vary the sampling strategy, ablation A1
            bench "${model}" ${abl} --tag ablation_uniform_shell --sampling uniform_shell
            bench "${model}" ${abl} --tag ablation_no_seeding --no-seeding
            for angle in 10 45; do
                bench "${model}" ${abl} --tag "ablation_cone_angle_${angle}" --cone-angle "${angle}"
            done
            # Vary the sampled viewpoints per patch, ablation A2
            for ratio in 0.5 1 5; do
                bench "${model}" ${abl} --tag "ablation_candidate_ratio_${ratio}" \
                    --candidate-ratio "${ratio}"
            done
            # Vary the patch edge, ablation A4, A3 comes from the greedy variants of main
            for r in ${ABLATION_EDGES[${model}]}; do
                bench "${model}" ${abl} --tag "ablation_patch_size_${r}m" --patch-size "${r}"
            done
            ;;
        coverage_map)
            # Save the plan and the cell flags of the first seed for the coverage figure
            bench "${model}" --runs 1 --tag coverage_map --no-ilp --no-lp \
                --save-plan "${dir}/coverage_map_plan.csv" \
                --save-coverage "${dir}/coverage_map_cells.csv"
            ;;
        sim_camera)
            bench "${model}" --seed0 "${CALIB_SEED0}" --runs "${RUNS_SIM_CAMERA}" \
                --tag sim_camera --cone-angle 30 --no-ilp --no-lp --no-lkh
            ;;
        enhance)
            # Save both flights of the first seed for the speed and path figures
            bench "${model}" --runs "${RUNS_ENHANCE}" --tag enhance --no-ilp --no-lp \
                --enhance --enhance-variants --save-flight "${dir}/enhance_flight.csv"
            ;;
        enhance_gap)
            bench "${model}" --runs "${RUNS_ENHANCE_GAP}" --tag enhance_gap \
                --patch-size "${SMALL_R[${model}]}" --region "${SMALL_REGION}" \
                --enhance-gap "${ENHANCE_GAP_CANDIDATES}"
            ;;
        enhance_photo_speed)
            for speed in ${PHOTO_SPEEDS}; do
                bench "${model}" --runs "${RUNS_ENHANCE_PHOTO_SPEED}" --no-ilp --no-lp \
                    --tag "enhance_photo_speed_${speed}" --enhance --photo-speed "${speed}"
            done
            ;;
        enhance_search_moves)
            for moves in ${SEARCH_MOVES}; do
                bench "${model}" --runs "${RUNS_ENHANCE_SEARCH_MOVES}" --no-ilp --no-lp \
                    --tag "enhance_search_moves_${moves}" --enhance --search-moves "${moves}"
            done
            ;;
        *)
            echo "[run] unknown group ${name}" >&2
            ;;
    esac
}


# === Main ===
record_machine
for name in ${ONLY}; do
    # Run the simulation buildings only in the camera group
    models="${MODELS}"
    if [ "${name}" = "sim_camera" ]; then
        models="${SIM_MODELS}"
    fi
    for model in ${models}; do
        run_group "${name}" "${model}"
    done
done
echo "[run] $(date '+%F %T') done, ${FAILURES} failed"
