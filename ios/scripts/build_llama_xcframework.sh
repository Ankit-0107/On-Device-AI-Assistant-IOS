#!/usr/bin/env bash
set -euo pipefail

# Builds llama.cpp (with Metal GPU + embedded shaders + Accelerate BLAS) into ios/Vendor/llama.xcframework.
# Run on macOS with Xcode + CMake installed.
# Optional args: pass "ios-sim" or "ios-device" to build a single slice faster.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IOS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${IOS_DIR}/.." && pwd)"
LLAMA_DIR="${REPO_ROOT}/llama_cpp"
VENDOR_DIR="${IOS_DIR}/Vendor"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: build_llama_xcframework.sh must be run on macOS (Xcode required)." >&2
  exit 1
fi

if [[ ! -f "${LLAMA_DIR}/build-xcframework.sh" ]]; then
  echo "Error: Could not find ${LLAMA_DIR}/build-xcframework.sh." >&2
  echo "Ensure the vendored llama_cpp/ directory is present at the repo root." >&2
  exit 1
fi

if [[ $# -eq 0 ]]; then
  SLICES=(ios-sim ios-device)
else
  SLICES=("$@")
fi

echo "==> Building llama.xcframework for: ${SLICES[*]}"
echo "    (Metal GPU + embedded shaders + Accelerate BLAS enabled)"
cd "${LLAMA_DIR}"
chmod +x ./build-xcframework.sh
./build-xcframework.sh "${SLICES[@]}"

mkdir -p "${VENDOR_DIR}"
rm -rf "${VENDOR_DIR}/llama.xcframework"
cp -R "${LLAMA_DIR}/build-apple/llama.xcframework" "${VENDOR_DIR}/llama.xcframework"

echo "==> Done! Placed XCFramework at: ${VENDOR_DIR}/llama.xcframework"
ls -la "${VENDOR_DIR}/llama.xcframework"
