# Browser example

Build the local package with `WASM_BINDGEN=target/tools/bin/wasm-bindgen scripts/build_wasm_package.sh`, then serve the repository root with `python3 -m http.server 8000` and open `http://localhost:8000/examples/web/`.

The generated ES module and WebAssembly file live in `target/wasm-pkg/`. Nothing is published to npm.
