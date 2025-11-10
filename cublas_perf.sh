#!/bin/bash
#
# Simple helper to rebuild the cuBLAS-enabled binary and sweep several
# problem sizes, mirroring the structure of grade.sh.
sudo nvidia-smi -pm 1
sudo nvidia-smi -ac 5001,1590
sudo nvidia-smi -i 0 -pl 70
set -euo pipefail

read -ra BUILD_ARGS <<< "$(cat src_todo_T4/OPTIONS.txt)"
read -ra RUNTIME_ARGS <<< "$(cat src_todo_T4/OPTIONS_RUNTIME.txt)"

if [[ $# -gt 0 ]]; then
    N_VALUES=("$@")
else
    N_VALUES=(256 512 1024 1025 2047 2048)
fi

if [[ "${SKIP_GPU_CLOCK:-0}" != "1" ]]; then
    if command -v sudo >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1; then
        sudo nvidia-smi -pm 1
        sudo nvidia-smi -ac 5001,1590
        sudo nvidia-smi -i 0 -pl 70
    else
        echo "Skipping GPU clock pinning (sudo or nvidia-smi unavailable)." >&2
    fi
fi

echo "[cuBLAS] Rebuilding executable..."
make clean >/dev/null
make cublastest=1 "${BUILD_ARGS[@]}" >/dev/null

printf "Size\tStatus\tGFLOPS\n"
for N in "${N_VALUES[@]}"; do
    cmd=(./mmpy "${RUNTIME_ARGS[@]}" -n "$N")
    output=$("${cmd[@]}")
    status="FAIL"
    if grep -q "answers matched to within" <<< "$output"; then
        status="PASS"
    fi
    gflops=$(awk -F'[][]' '/Device computation time/ {print $2}' <<< "$output")
    printf "%d\t%s\t%s\n" "$N" "$status" "${gflops:-N/A}"
done
