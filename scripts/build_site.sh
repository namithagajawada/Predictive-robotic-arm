#!/bin/sh
# Copy only the public files into build/site (never landmark data, certificates or the 3D viewer). Runs automatically on `firebase deploy`.
set -e
cd "$(dirname "$0")/.."; D=build/site; mkdir -p "$D/vendor/wasm"
cp web/collect.html "$D/index.html"; cp web/index.html "$D/play.html"
cp web/collect.js web/app.js web/core.js web/model.json web/hand_landmarker.task "$D/"
cp web/vendor/vision_bundle.mjs "$D/vendor/"; cp web/vendor/wasm/vision_wasm_* "$D/vendor/wasm/"
