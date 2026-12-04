#!/usr/bin/env bash
# Repeat the archived height runs. The rerun keeps every saved frame.
cd "$(dirname "$0")"
ulimit -s unlimited
out=${1:-rerun}
mkdir -p "$out"
for h in 1 4 16 32 64; do
    gcc -O2 -std=gnu99 -DLz="$h" results_retry1/Qrho_3D.c -o "$out/simulation_$h" -lm
done
index=0
for phase in isotropic nematic coexistence lamellar; do
    heights="1 4 16 32 64"
    W=0
    case "$phase" in
        isotropic) phi0=0.7; gamma0=1.7 ;;
        nematic) phi0=1.4; gamma0=2.4 ;;
        coexistence) phi0=0.9; gamma0=1.9 ;;
        lamellar) phi0=1; gamma0=2; W=0.06; heights=1 ;;
    esac
    for h in $heights; do
        index=$((index + 1))
        name=$(printf 'run_%02d_%s_H_%s' "$index" "$phase" "$h")
        mkdir -p "$out/$name"
        (cd "$out/$name"; "../simulation_$h" "$phi0" "$gamma0" 0.01 0.01 "$W" 24 10000 500 > run.log 2>&1)
    done
done
