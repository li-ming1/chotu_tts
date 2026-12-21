#!/bin/sh
set -eu
cd "$(dirname "$0")"

target=chotu_tts
if [ "${1:-}" = "engine_test" ]; then
    target=engine_test
elif [ -n "${1:-}" ]; then
    echo "usage: ./build.sh [engine_test]" >&2
    exit 2
fi

cc=${CC:-cc}
cflags=${CFLAGS:-}
out=${OUT:-$target}
sources="src/$target.c src/engine.c src/model_plan.c"
# Scalar code keeps separate rounding to match the explicit SIMD kernels; clang
# otherwise contracts products and sums into FMAs.
case "$(uname -s)" in
Darwin)
    "$cc" -O3 -std=c11 -Wall -Wextra -Iinclude $cflags -ffp-contract=off -o "$out" $sources \
        -lm -lpthread -framework AudioToolbox
    ;;
*)
    "$cc" -O3 -std=c11 -Wall -Wextra -Iinclude $cflags -ffp-contract=off -o "$out" $sources \
        -lm -lpthread -ldl
    ;;
esac
echo "built: $out"
