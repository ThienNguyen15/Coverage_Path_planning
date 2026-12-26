#!/usr/bin/env bash
# =========================================================================
#   install_deps.sh, build or fetch the third-party code of the planner
#
#   - HiGHS, MIP and LP solver for the exact set cover and its LP bound,
#     cloned at a fixed tag and installed under third_party/highs
#   - LKH, Helsgaun's TSP heuristic, built from the copy that ships with
#     FC-Planner, the solver that planner calls, into third_party/LKH/LKH
#   - GCOPTER, headers of the minimum jerk trajectory class MINCO and of its
#     L-BFGS solver, taken at a fixed commit into third_party/gcopter
#   - third_party/ holds a COLCON_IGNORE so colcon never builds HiGHS
#
#   Usage:
#      bash src/coverage_path_planning/scripts/install_deps.sh
# =========================================================================
set -euo pipefail

HIGHS_TAG="v1.16.1"
GCOPTER_COMMIT="e0444f6d47b84f972ced91746b05feb36ce1fd4f"
JOBS="${JOBS:-3}"

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$(cd "${PKG_DIR}/.." && pwd)"
TP_DIR="${PKG_DIR}/third_party"
LKH_SRC="${SRC_DIR}/_fc-planner_/FC-Planner/src/hierarchical_coverage_planner/solution/LKH"

mkdir -p "${TP_DIR}"
touch "${TP_DIR}/COLCON_IGNORE"

# === HiGHS ===
if [ ! -f "${TP_DIR}/highs/lib/cmake/highs/highs-config.cmake" ]; then
    rm -rf "${TP_DIR}/highs-src" "${TP_DIR}/highs-build"
    git clone --depth 1 --branch "${HIGHS_TAG}" https://github.com/ERGO-Code/HiGHS.git \
        "${TP_DIR}/highs-src"
    cmake -S "${TP_DIR}/highs-src" -B "${TP_DIR}/highs-build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DBUILD_TESTING=OFF \
        -DBUILD_EXAMPLES=OFF \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DCMAKE_INSTALL_PREFIX="${TP_DIR}/highs"
    cmake --build "${TP_DIR}/highs-build" -j "${JOBS}"
    cmake --install "${TP_DIR}/highs-build"
    rm -rf "${TP_DIR}/highs-src" "${TP_DIR}/highs-build"
fi
echo "HiGHS ${HIGHS_TAG} in ${TP_DIR}/highs"

# === LKH ===
if [ ! -x "${TP_DIR}/LKH/LKH" ]; then
    if [ ! -d "${LKH_SRC}/SRC" ]; then
        echo "LKH source not found in ${LKH_SRC}, clone FC-Planner into src/_fc-planner_ first" >&2
        exit 1
    fi
    rm -rf "${TP_DIR}/LKH"
    mkdir -p "${TP_DIR}/LKH"
    cp -r "${LKH_SRC}/SRC" "${LKH_SRC}/Makefile" "${TP_DIR}/LKH/"
    make -C "${TP_DIR}/LKH/SRC" clean >/dev/null 2>&1 || true
    # Link with -fcommon, the LKH headers define globals without extern and
    # GCC 10 and later reject the duplicates by default
    make -C "${TP_DIR}/LKH" -j "${JOBS}" CC="cc -fcommon"
fi
echo "LKH binary ${TP_DIR}/LKH/LKH"

# === GCOPTER ===
if [ ! -f "${TP_DIR}/gcopter/include/gcopter/minco.hpp" ]; then
    rm -rf "${TP_DIR}/gcopter" "${TP_DIR}/gcopter-src"
    git clone --filter=blob:none --no-checkout https://github.com/ZJU-FAST-Lab/GCOPTER.git \
        "${TP_DIR}/gcopter-src"
    git -C "${TP_DIR}/gcopter-src" checkout "${GCOPTER_COMMIT}" -- LICENSE \
        gcopter/include/gcopter/{minco,trajectory,root_finder,lbfgs}.hpp
    mkdir -p "${TP_DIR}/gcopter"
    cp -r "${TP_DIR}/gcopter-src/LICENSE" "${TP_DIR}/gcopter-src/gcopter/include" \
        "${TP_DIR}/gcopter/"
    rm -rf "${TP_DIR}/gcopter-src"
fi
echo "GCOPTER ${GCOPTER_COMMIT:0:7} in ${TP_DIR}/gcopter"
