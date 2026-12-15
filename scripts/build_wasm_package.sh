#!/usr/bin/env bash
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
cd "$root"
: "${WASM_BINDGEN:=wasm-bindgen}"
target_dir="${CARGO_TARGET_DIR:-target}"
cargo build -p minuit2-wasm --target wasm32-unknown-unknown --release
mkdir -p "$target_dir/wasm-pkg"
"$WASM_BINDGEN" --target web --out-dir "$target_dir/wasm-pkg" --out-name minuit2_wasm "$target_dir/wasm32-unknown-unknown/release/minuit2_wasm.wasm"
if [[ -n "${WASM_OPT:-}" ]]; then
  "$WASM_OPT" -Oz "$target_dir/wasm-pkg/minuit2_wasm_bg.wasm" -o "$target_dir/wasm-pkg/minuit2_wasm_bg.opt.wasm"
  mv "$target_dir/wasm-pkg/minuit2_wasm_bg.opt.wasm" "$target_dir/wasm-pkg/minuit2_wasm_bg.wasm"
fi
cp minuit2-wasm/package.json "$target_dir/wasm-pkg/package.json"
