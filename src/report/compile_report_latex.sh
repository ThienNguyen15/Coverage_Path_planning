#!/usr/bin/env bash
# =============================================================================
#   compile_report_latex.sh, builds the report with LuaLaTeX,
#   CO5115_Advanced_Algorithms_CH01_Topic-7_NOOB.pdf
#
#   - Builds in a temporary folder and copies only the PDF next to the main
#     .tex, so the report folder keeps the files of an Overleaf project
#   - Removes the LaTeX side files of earlier builds (aux, bbl, blg,
#     fdb_latexmk, fls, lof, log, lot, out, synctex.gz, toc) and the old
#     build/ and generated/ folders, never a source file
#   - Keeps the previous PDF when the build fails and prints the errors
#   - Prints the page count, undefined references and overfull lines
#   - Runs under a 3 GB memory limit when systemd-run is available
#
#   Usage, from any folder:
#      bash src/report/compile_report_latex.sh
# =============================================================================
set -euo pipefail

REPORT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN="CO5115_Advanced_Algorithms_CH01_Topic-7_NOOB"
SIDE_FILES=(aux bbl blg fdb_latexmk fls lof log lot out synctex.gz toc)
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# =========================================================================
#   Side files of earlier builds, the PDF and every source stay
# =========================================================================
clean() {
    local removed=() ext
    for ext in "${SIDE_FILES[@]}"; do
        if [[ -e "${REPORT_DIR}/${MAIN}.${ext}" ]]; then
            rm -f "${REPORT_DIR}/${MAIN}.${ext}"
            removed+=("${MAIN}.${ext}")
        fi
    done
    for dir in build generated; do
        if [[ -d "${REPORT_DIR}/${dir}" ]]; then
            rm -rf "${REPORT_DIR:?}/${dir}"
            removed+=("${dir}/")
        fi
    done
    if (( ${#removed[@]} > 0 )); then
        echo "[report] removed ${removed[*]}"
    fi
}

# =========================================================================
#   Build in the temporary folder, under a memory limit when possible
# =========================================================================
build() {
    local scope=()
    if command -v systemd-run > /dev/null \
        && systemd-run --user --scope -q true > /dev/null 2>&1; then
        scope=(systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0)
    fi
    # max_print_line keeps every message of the log on one line
    (cd "${REPORT_DIR}" && "${scope[@]}" env max_print_line=10000 nice -n 10 \
        latexmk -lualatex -interaction=nonstopmode -file-line-error \
        -outdir="${TMP}" "${MAIN}.tex") > "${TMP}/latexmk.out" 2>&1
}

# =========================================================================
#   Summary of the log: pages, errors, undefined references, overfull lines
# =========================================================================
summary() {
    local log="${TMP}/${MAIN}.log"
    [[ -f "${log}" ]] || return 0
    local pages undefined overfull
    pages="$(grep -o 'Output written on .* (\([0-9]*\) pages\?' "${log}" \
        | grep -o '([0-9]*' | tr -d '(' || true)"
    if [[ -n "${pages}" ]]; then
        echo "[report] ${pages} pages"
    fi
    undefined="$(grep -o "\(Reference\|Citation\) \`[^']*' on page [0-9]* undefined" "${log}" \
        | sed 's/ on page.*//' | sort -u || true)"
    if [[ -n "${undefined}" ]]; then
        echo "[report] undefined references and citations:"
        echo "${undefined}" | sed 's/^/    /'
    fi
    overfull="$(grep -c '^Overfull \\hbox' "${log}" || true)"
    if (( overfull > 0 )); then
        echo "[report] ${overfull} overfull lines:"
        grep '^Overfull \\hbox' "${log}" | sed 's/^/    /'
    fi
}

clean
echo "[report] building ${MAIN}.pdf"
if build && [[ -f "${TMP}/${MAIN}.pdf" ]]; then
    cp "${TMP}/${MAIN}.pdf" "${REPORT_DIR}/${MAIN}.pdf"
    echo "[report] wrote ${REPORT_DIR}/${MAIN}.pdf"
    summary
else
    echo "[report] build failed, the previous PDF is kept"
    if [[ -f "${TMP}/${MAIN}.log" ]]; then
        grep -A 3 '^[^ ]*:[0-9]*: \|^! ' "${TMP}/${MAIN}.log" | head -40
    else
        tail -20 "${TMP}/latexmk.out"
    fi
    exit 1
fi
