#!/usr/bin/env bash
# =========================================================================
#   quick_start.sh, from a fresh clone to a flight in RViz with one command
#
#   - Installs the missing Ubuntu and ROS 2 packages, the only step that
#     needs sudo, skipped when all of them are there
#   - Fetches FC-Planner, builds the solvers, creates the Python environment
#     and builds the planner
#   - Runs the unit tests, then plans one model and prints the result next
#     to the numbers of the report
#   - Flies that plan in RViz when the machine has a screen
#   - Leaves finished steps as they are, so it can be started again
#
#   Usage:
#      bash quick_start.sh
#      RVIZ=false JOBS=2 bash quick_start.sh
# =========================================================================
set -euo pipefail

WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="${WS_DIR}/src/coverage_path_planning"
BENCH="${WS_DIR}/build/coverage_path_planning/coverage_bench"
CHECK_DIR="${WS_DIR}/build/quick_start"
VENV_DIR="${HOME}/.venvs/coverage"
RVIZ="${RVIZ:-true}"

PACKAGES=(build-essential cmake curl git python3-venv python3-colcon-common-extensions
          libpcl-dev libeigen3-dev libyaml-cpp-dev libopenmpi-dev ros-jazzy-desktop)
ROS_SOURCE_URL="https://github.com/ros-infrastructure/ros-apt-source/releases"

# Fetch only the package that holds LKH, the meshes and the scoring clouds
FC_DIR="${WS_DIR}/src/_fc-planner_"
FC_URL="https://github.com/HKUST-Aerial-Robotics/FC-Planner.git"
FC_COMMIT="880c202ab3e4d472964bdc68405c45754b7ee5be"
FC_PACKAGE="FC-Planner/src/hierarchical_coverage_planner"

# Keep conda and other Python environments away from ROS, and the decimal point
# in every number
unset VIRTUAL_ENV CONDA_PREFIX PYTHONHOME
export PATH="/usr/bin:/bin:${PATH}"
export LC_ALL=C.UTF-8


# === Helpers ===
say() {
    echo "[quick_start] $*"
}


fail() {
    echo "[quick_start] $*" >&2
    exit 1
}


# Install packages, the ROS repository is added the way the ROS 2 guide does it
install_packages() {
    local codename version
    # shellcheck source=/dev/null
    codename="$(. /etc/os-release && echo "${UBUNTU_CODENAME:-${VERSION_CODENAME:-}}")"
    if [ "${codename}" != "noble" ]; then
        fail "ROS 2 Jazzy needs Ubuntu 24.04, missing here: $*"
    fi

    local sudo=(sudo)
    if [ "$(id -u)" -eq 0 ]; then
        sudo=()
    fi
    local apt=("${sudo[@]}" env DEBIAN_FRONTEND=noninteractive
               apt-get -y -o DPkg::Lock::Timeout=600)
    "${apt[@]}" update || say "apt-get update reported a problem, going on"
    if ! apt-cache show libpcl-dev > /dev/null 2>&1; then
        "${apt[@]}" install software-properties-common
        "${sudo[@]}" add-apt-repository -y universe
    fi
    if ! apt-cache show ros-jazzy-desktop > /dev/null 2>&1; then
        say "adding the ROS 2 package repository"
        "${apt[@]}" install curl
        version="$(curl -fsSL -o /dev/null -w '%{url_effective}' "${ROS_SOURCE_URL}/latest")"
        version="${version##*/}"
        mkdir -p "${CHECK_DIR}"
        curl -fsSL -o "${CHECK_DIR}/ros2-apt-source.deb" \
            "${ROS_SOURCE_URL}/download/${version}/ros2-apt-source_${version}.noble_all.deb"
        "${sudo[@]}" dpkg -i "${CHECK_DIR}/ros2-apt-source.deb"
        "${apt[@]}" update
    fi
    "${apt[@]}" install "$@"
}


# Source a ROS setup file, these files read variables that are not set
source_ros() {
    set +u
    # shellcheck source=/dev/null
    source "$1"
    set -u
}


# Print one plan of the check run next to the numbers of the report
print_plan() {
    local name="$1" variant="$2" expected="$3"
    local measured
    measured="$(awk -F, -v variant="${variant}" '
        NR == 1 { for (i = 1; i <= NF; ++i) col[$i] = i }
        $col["variant"] == variant {
            printf "%d %.1f %.1f %.1f", $col["cover_size"], $col["length"],
                   $col["flight_time"], 100 * $col["coverage"]
        }' "${CHECK_DIR}/quick_start_runs.csv")"
    # shellcheck disable=SC2086
    printf "%-29s %10s %9s %10s %11s\n" "${name}" ${measured}
    # shellcheck disable=SC2086
    printf "%-29s %10s %9s %10s %11s\n" "  expected" ${expected}
    if [ "${measured}" != "${expected}" ]; then
        SAME_PLAN=false
    fi
}


# === Ubuntu and ROS 2 packages ===
missing=()
for package in "${PACKAGES[@]}"; do
    status="$(dpkg-query -W -f='${Status}' "${package}" 2> /dev/null || true)"
    if [[ "${status}" != *"ok installed" ]]; then
        missing+=("${package}")
    fi
done
if [ "${#missing[@]}" -gt 0 ]; then
    say "installing ${missing[*]}"
    install_packages "${missing[@]}"
fi

# Leave memory for every compiler, a laptop swaps when all cores compile at once
if [ -z "${JOBS:-}" ]; then
    cores="$(nproc)"
    JOBS="$(awk '/MemAvailable/ { print int($2 / 2097152) }' /proc/meminfo)"
    JOBS=$((JOBS < 1 ? 1 : JOBS > cores ? cores : JOBS))
fi
export JOBS

# === FC-Planner ===
if [ ! -d "${FC_DIR}" ]; then
    say "fetching FC-Planner"
    rm -rf "${FC_DIR}.part"
    git clone --filter=blob:none --no-checkout "${FC_URL}" "${FC_DIR}.part"
    git -C "${FC_DIR}.part" sparse-checkout set "${FC_PACKAGE}"
    git -C "${FC_DIR}.part" -c advice.detachedHead=false checkout "${FC_COMMIT}"
    mv "${FC_DIR}.part" "${FC_DIR}"
fi

# === Solvers and Python environment ===
say "building HiGHS and LKH, fetching the headers of GCOPTER"
bash "${PKG_DIR}/scripts/install_deps.sh"

say "preparing the Python environment ${VENV_DIR}"
if [ ! -x "${VENV_DIR}/bin/pip" ]; then
    python3 -m venv "${VENV_DIR}"
fi
"${VENV_DIR}/bin/pip" install --quiet --disable-pip-version-check -r "${WS_DIR}/requirements.txt"

# === Build and unit tests ===
say "building the planner with ${JOBS} jobs"
source_ros /opt/ros/jazzy/setup.bash
cd "${WS_DIR}"
MAKEFLAGS="-j${JOBS}" colcon build --packages-select coverage_path_planning \
    --cmake-args -Wno-dev

say "running the unit tests"
colcon test --packages-select coverage_path_planning
colcon test-result --test-result-base build/coverage_path_planning --verbose

# === One plan of the benchmark ===
say "planning Christ with seed 1"
"${BENCH}" --config config/christ.yaml --runs 1 --tag quick_start --no-ilp --no-lp --enhance \
    --out "${CHECK_DIR}"
SAME_PLAN=true
echo
printf "%-29s %10s %9s %10s %11s\n" "Christ, seed 1" "viewpoints" "path (m)" "flight (s)" \
    "coverage (%)"
print_plan "Basic" stop "89 441.1 396.8 97.7"
print_plan "Joint, with MINCO (Enhance)" joint "104 384.4 213.1 99.1"
echo
if [ "${SAME_PLAN}" = true ]; then
    say "everything works, both plans equal the plans of the report"
else
    say "everything works, but another processor or compiler gave slightly different plans"
fi

# === Flight in RViz ===
FLIGHT=(ros2 launch coverage_path_planning coverage_viz.launch.py model:=christ enhance:=true)
if [ "${RVIZ}" = true ] && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
    say "opening RViz, press Ctrl+C here to stop"
    source_ros install/setup.bash
    exec "${FLIGHT[@]}"
fi
say "to see the flight on a machine with a screen:"
echo "source ${WS_DIR}/install/setup.bash"
echo "${FLIGHT[*]}"
