#!/usr/bin/env bash
# Build the vocabulary-only batch tokenizer against the pinned llama.cpp runtime
# (the same checkout and libraries Vivisection pins in runtime/provenance.json).
# CPU-only: the binary never creates a context, loads no weights and runs no inference.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
backend=${LLAMA_CPP_DIR:-/data/qwen4-shootout-fable/.build/llama.cpp}
lib=${LLAMA_CPP_BUILD:-$backend/build}/bin
commit=$(git -C "$backend" rev-parse HEAD)
expected=f7c9e791ea1695e3c3ae5912e387d707d37284d3
if [ "$commit" != "$expected" ] && [ "${ALLOW_OTHER_COMMIT:-0}" != 1 ]; then
    echo "llama.cpp checkout is $commit, expected pinned $expected (set ALLOW_OTHER_COMMIT=1 to override)" >&2
    exit 1
fi
c++ -std=c++17 -O2 -Wall -Wextra -I"$backend/include" -I"$backend/ggml/include" \
    "$here/batch_tokenize.cpp" -o "$here/batch_tokenize" -L"$lib" -lllama -lggml -lggml-base \
    -Wl,-rpath,"$lib"
python3 - "$here" "$backend" "$lib" "$commit" <<'EOF'
import hashlib, json, sys, datetime, subprocess
here, backend, lib, commit = sys.argv[1:]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
files = [f"{here}/batch_tokenize.cpp", f"{here}/batch_tokenize", f"{backend}/include/llama.h",
         f"{lib}/libllama.so", f"{lib}/libggml.so", f"{lib}/libggml-base.so"]
cxx = subprocess.run(["c++", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
json.dump({"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "llama_cpp_commit": commit,
           "compiler": cxx, "sha256": {f: sha(f) for f in files}},
          open(f"{here}/provenance.json", "w"), indent=2)
print(f"built {here}/batch_tokenize against {commit}")
EOF
