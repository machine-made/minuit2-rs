#!/usr/bin/env bash
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
cd "$root"
: "${WASM_BINDGEN:=wasm-bindgen}"
cargo build -p minuit2-wasm --target wasm32-unknown-unknown --release
mkdir -p target/wasm-pkg
"$WASM_BINDGEN" --target web --out-dir target/wasm-pkg --out-name minuit2_wasm target/wasm32-unknown-unknown/release/minuit2_wasm.wasm
if [[ -n "${WASM_OPT:-}" ]]; then
  "$WASM_OPT" -Oz target/wasm-pkg/minuit2_wasm_bg.wasm -o target/wasm-pkg/minuit2_wasm_bg.opt.wasm
  mv target/wasm-pkg/minuit2_wasm_bg.opt.wasm target/wasm-pkg/minuit2_wasm_bg.wasm
fi
cp minuit2-wasm/package.json target/wasm-pkg/package.json
