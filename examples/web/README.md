# Browser example

Install the build tools first (see [the package README](../../minuit2-wasm/README.md#build)), and add the WebAssembly target once with `rustup target add wasm32-unknown-unknown`. Then build the local package with `WASM_BINDGEN=target/tools/bin/wasm-bindgen scripts/build_wasm_package.sh`, serve the repository root with `python3 -m http.server 8000` and open `http://localhost:8000/examples/web/`.

The generated ES module and WebAssembly file live in `target/wasm-pkg/`. The page imports them from that path, so it works only when `CARGO_TARGET_DIR` is unset and the package is built in the default `target` folder. Nothing is published to npm.
