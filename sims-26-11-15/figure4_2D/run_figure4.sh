#!/usr/bin/env bash
# Run the anchoring sweep at the archived settings.
cd "$(dirname "$0")"
ulimit -s unlimited
out=${1:-rerun}
mkdir -p "$out"
gcc -O2 -std=gnu99 Qrho.c -o "$out/simulation" -lm
index=0
for w in -0.03 -0.005 0 0.005 0.06; do
    index=$((index + 1))
    name=$(printf 'run_%02d_W_%s_seed_24' "$index" "$w")
    mkdir -p "$out/$name"
    (cd "$out/$name"; ../simulation 1.0 2.0 0.01 0.01 "$w" 24 2000 200 > run.log 2>&1)
done
