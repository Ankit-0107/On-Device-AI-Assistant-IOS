# On-Device AI Assistant (iOS)

Standalone **iOS (SwiftUI + Obj-C++ + Metal / `llama.cpp`)** companion package for **OfflineAssistant v2** — a 100% offline, privacy-first on-device LLM agent featuring GBNF grammar-constrained tool calling, Qwen3 `/no_think` mode, right-sized `n_ctx = 2048` + optional `Q8_0` KV cache, KV-cache prefix snapshots, `EmbeddingGemma-300M` MRL-256 embeddings, and on-device speech dictation.

> **Start here:** Follow **[`ios/README.md`](ios/README.md)** for the full step-by-step **\$0 free Mac + iPhone setup**, **wireless pairing & 7-day wireless renewal**, GGUF downloads, and troubleshooting.

## Quick Clone (Includes `llama_cpp` Submodule)

```bash
git clone --recurse-submodules https://github.com/Ankit-0107/On-Device-AI-Assistant-IOS.git
cd On-Device-AI-Assistant-IOS
```

*(Pinned to `ggml-org/llama.cpp` tag `b11063` / commit `3d82ef62d47fd74e18f36c5eccbdcf965b617b17`.)*

## Repository Layout

- [`ios/`](ios/) — SwiftUI app, Obj-C++ `llama.h` & embedding bridges, XcodeGen spec (`project.yml`), `Info.plist`, XCFramework build script, and complete guide ([`ios/README.md`](ios/README.md)).
- [`contracts/`](contracts/) — Canonical 20-tool JSON Schema (`tool_schemas.json`), 41-rule GBNF grammar (`tool_call.gbnf`), example suites, and validator (`validate_contract.py`).
- [`models/SHA256SUMS.txt`](models/SHA256SUMS.txt) — Expected SHA-256 checksums for the quantized GGUF models (weights are downloaded separately, not stored in Git).
- [`.github/workflows/ios-build-check.yml`](.github/workflows/ios-build-check.yml) — Manual `workflow_dispatch` unsigned iOS Simulator build check on `macos-latest`.
- `llama_cpp/` — Git submodule pointing to `ggml-org/llama.cpp` (`b11063`).

## Related Repository

- **Android app:** [`On-Device-AI-Assistant2`](https://github.com/Ankit-0107/On-Device-AI-Assistant2) (kept separate from this iOS repository).

## Honest Verification Status

This iOS package was authored on Windows without macOS/Xcode hardware. Run **Actions → `iOS Build Check (Unsigned Simulator)`** or follow [`ios/README.md`](ios/README.md) on a Mac to verify compilation and device behavior before claiming iOS runtime verification.
