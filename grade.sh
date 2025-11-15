#!/bin/bash

sudo nvidia-smi -pm 1
sudo nvidia-smi -ac 5001,1590
sudo nvidia-smi -i 0 -pl 70

N_values=(256 512 1024 1025 2047 2048)
# N_values=(255 256 512 768 1023 1024 1025 2047 2048 2049 4095 4096)

get_define() {
    local macro=$1
    awk -v name="$macro" '$1 == "#define" && $2 == name {print $3; exit}' src_todo_T4/mytypes.h
}

read -ra BUILD_ARGS <<< "$(cat src_todo_T4/OPTIONS.txt)"

tile_scale_m=$(get_define TILESCALE_M)
tile_scale_n=$(get_define TILESCALE_N)
tile_scale_k=$(get_define TILESCALE_K)

for arg in "${BUILD_ARGS[@]}"; do
    case $arg in
        tm=*) tile_scale_m=${arg#tm=} ;;
        tn=*) tile_scale_n=${arg#tn=} ;;
        tk=*) tile_scale_k=${arg#tk=} ;;
    esac
done

tile_dim_m=$(get_define TILEDIM_M)
tile_dim_n=$(get_define TILEDIM_N)
tile_dim_k=$(get_define TILEDIM_K)

echo "TILESCALE -> M: ${tile_scale_m}, N: ${tile_scale_n}, K: ${tile_scale_k}"
echo "TILEDIM   -> M: ${tile_dim_m}, N: ${tile_dim_n}, K: ${tile_dim_k}"

for N in "${N_values[@]}"; do
    output=$(./mmpy $(cat src_todo_T4/OPTIONS_RUNTIME.txt) -n $N)

    passed=$(echo "$output" | grep -q "answers matched to within" && echo "yes" || echo "no")
    if [ "$passed" != "yes" ]; then
        echo "Test failed for N=$N"
        continue
    fi

    gflops=$(echo "$output" | grep "Device computation time" | sed 's/.*\[//; s/ gflops\]//')

    echo "N: $N, GFLOPS: $gflops"
done
