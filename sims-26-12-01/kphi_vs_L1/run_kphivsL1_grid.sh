#!/usr/bin/env bash
# Repeat the archived 64 by 64 sweep.
cd "$(dirname "$0")"
ulimit -s unlimited
out=${1:-rerun}
mkdir -p "$out"
gcc -O2 -std=gnu99 results_64_3m_refined/Qrho_kphivsL1.c -o "$out/simulation" -lm
index=0
for l1 in 0.001 0.002 0.004 0.01; do
    for kphi in 0.001 0.002 0.004 0.007 0.01; do
        index=$((index + 1))
        name=$(printf 'run_%04d_L1_%s_kphi_%s' "$index" "$l1" "$kphi")
        mkdir -p "$out/$name"
        (cd "$out/$name"; ../simulation "$l1" "$kphi" 24 3000000 62500 > run.log 2>&1)
    done
done
