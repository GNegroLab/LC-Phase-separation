#!/usr/bin/env bash
# Repeat the seven transfers from the archived starting profiles.
cd "$(dirname "$0")"
ulimit -s unlimited
out=${1:-rerun}
archive=results_transfer_retry
mkdir -p "$out"
gcc -O2 -std=gnu99 "$archive/Qrho_transfer.c" -o "$out/simulation" -lm
cp "$archive"/reference_*.txt "$out/"
for route in A_to_A B_to_B C_to_C A_to_B B_to_A C_to_A C_to_B; do
    source=${route%%_to_*}
    case ${route##*_to_} in
        A) l1=0.01; kphi=0.01 ;;
        B) l1=0.001; kphi=0.001 ;;
        C) l1=0.001; kphi=0.02 ;;
    esac
    mkdir -p "$out/$route"
    cp "$archive/profile_$source.dat" "$out/$route/startingprofile.dat"
    (cd "$out/$route"; ../simulation "$l1" "$kphi" 24 3000000 62500 > run.log 2>&1)
done
