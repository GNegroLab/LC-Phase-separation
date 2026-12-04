#!/usr/bin/env bash
# Run the four planar-interface cases from their saved C sources.
cd "$(dirname "$0")"
out=${1:-rerun}
for case in k0.0125 k0.025 k0.05 k0.1; do
    mkdir -p "$out/$case"
    gcc -O2 -std=gnu99 "$case/binary_fluid.c" -o "$out/$case/lb" -lm
    (cd "$out/$case"; ./lb > run.log 2>&1)
done
