#!/bin/sh
# Builds strata-vision-ik (strata_vision_ik.cpp) against an ik_llama.cpp tree built with -DGGML_CUDA=ON.
#   IK_DIR=/path/to/ik_llama.cpp [OUT=/path/to/strata-vision-ik] ./build_ik.sh
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
IK_DIR="${IK_DIR:?set IK_DIR to the ik_llama.cpp tree}"
B="$IK_DIR/build"
OUT="${OUT:-$HERE/../../engine-poly/strata-vision-ik}"
for lib in "$B/examples/mtmd/libmtmd.so" "$B/src/libllama.so" "$B/ggml/src/libggml.so"; do
  [ -f "$lib" ] || { echo "missing $lib: build ik_llama.cpp first" >&2; exit 1; }
done
g++ -std=c++17 -O2 -Wall -Wextra -o "$OUT" "$HERE/strata_vision_ik.cpp" \
  -I"$IK_DIR/examples/mtmd" -I"$IK_DIR/include" -I"$IK_DIR/ggml/include" -I"$IK_DIR/common" -I"$IK_DIR/vendor" \
  -L"$B/examples/mtmd" -L"$B/src" -L"$B/ggml/src" -lmtmd -lllama -lggml \
  -Wl,-rpath,"$B/examples/mtmd:$B/src:$B/ggml/src"
echo "built $OUT"
