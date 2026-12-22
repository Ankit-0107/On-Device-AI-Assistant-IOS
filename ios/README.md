# OfflineAssistant v2 — iOS Portable Package & Mac/iPhone Setup Guide

> **Honest verification status:** This `ios/` package mirrors everything built and verified on Android through **Week 2** (GBNF grammar-constrained decoding with per-turn sampler rebuild fix, Qwen3 `/no_think` mode, right-sized `n_ctx = 2048` + optional `Q8_0` KV cache, KV-cache prefix snapshot save/load, `EmbeddingGemma-300M` MRL-256 embeddings, fast deterministic action parser, native `textSelection` + one-tap Copy, interrupt-and-send, on-device speech dictation, and `W2ProbeRunner`). Because it was authored on Windows without a Mac, **compile-verify it on macOS/Xcode (or via `.github/workflows/ios-build-check.yml`) before claiming iOS runtime verification.**

---

## 1. What Is Included in This Package

```text
ios/
├── README.md                                  ← This step-by-step guide
├── project.yml                                ← XcodeGen project spec (no fragile .xcodeproj UUIDs)
├── Info.plist                                 ← Privacy descriptions + Finder/Files sharing enabled
├── scripts/
│   └── build_llama_xcframework.sh             ← Builds llama_cpp/ into ios/Vendor/llama.xcframework (Metal)
└── OfflineAssistant/
    ├── OfflineAssistant-Bridging-Header.h
    ├── Resources/
    │   ├── tool_call.gbnf                     ← Frozen 41-rule GBNF grammar (from contracts/)
    │   └── tool_schemas.json                  ← Frozen 20-tool JSON Schema (from contracts/)
    ├── Core/
    │   ├── LlamaBridge.h / .mm                ← Core llama.h + Metal GPU/CPU fallback + GBNF + /no_think + KV snapshots
    │   └── EmbeddingBridge.h / .mm            ← Isolated MEAN pooling + MRL-256 truncation + L2 normalization
    ├── Agent/
    │   ├── AssistantAction.swift              ← All 20 typed tools
    │   ├── NoteStorage.swift                  ← Atomic JSON notes in Documents/ (no delimiter bugs)
    │   ├── AssistantCommandParser.swift       ← Fast deterministic router (openSettings before openApp)
    │   └── AssistantToolExecutor.swift        ← EventKit, UserNotifications, Torch, Brightness, Dial/SMS, URL schemes
    ├── Voice/
    │   ├── SpeechRecognizerManager.swift      ← SFSpeechRecognizer with requiresOnDeviceRecognition = true
    │   └── TextToSpeechManager.swift          ← AVSpeechSynthesizer offline TTS
    └── App/
        ├── OfflineAssistantApp.swift          ← @main SwiftUI entry
        ├── W2ProbeRunner.swift                ← KV cold-vs-warm + GBNF x10 + EmbeddingGemma MRL-256 probe
        ├── AssistantViewModel.swift           ← Interrupt-and-send, Metal toggle, model loader (no duplicate copy)
        └── ContentView.swift                  ← SwiftUI chat, native text selection, Copy button, file picker, Menu
```

### Key Platform Difference: iOS vs. Android
iOS sandboxing is stricter than Android's. The **AI core, models, GBNF grammar, KV caching, embeddings, notes, EventKit reminders, alarms/timer notifications, flashlight torch, brightness, dialer/SMS handoff, and on-device speech** work directly on iPhone — while arbitrary installed-app scanning (`PackageManager`) and direct Wi-Fi/Bluetooth toggles are restricted by Apple (known URL schemes are listed in `Info.plist`, and Wi-Fi/BT open Settings).

---

## 2. Requirements

### Mac (Build Machine)
- **macOS** 14 Sonoma or newer (Apple Silicon `M1`/`M2`/`M3`/`M4` strongly recommended — much faster Metal/XCFramework builds)
- **Xcode** 15.0 or newer (from the Mac App Store)
- **Homebrew** (`https://brew.sh`)
- **~15 GB free disk space** (for `llama.cpp` build artifacts + GGUF models)

### iPhone (Physical Device)
- **iOS 17.0 or newer**
- **8 GB RAM recommended** (e.g., iPhone 15 Pro / 16 / 16 Pro / newer) — older 4–6 GB devices can hit iOS `jetsam` memory kills faster; keep `n_ctx = 2048` (already the default)
- **USB-C / Lightning cable** *(needed **once** for initial pairing & trust — after that, installing, debugging, 7-day renewals, and model transfers work wirelessly over Wi-Fi)*
- **Free Apple ID (\$0 total cost)** — works via Xcode **Personal Team** signing with **no \$99/yr Apple Developer Program** needed (limits listed in Step 5). Everything else in this guide (Xcode, Homebrew, CMake, XcodeGen, Hugging Face models) is also **100% free**.

---

## 3. Step-by-Step Setup on Mac

### Step 1 — Clone the Repository
Make sure you have the repository including the root **`llama_cpp/`** directory (note: `ios/scripts/build_llama_xcframework.sh` expects `llama_cpp/` next to `ios/`).

```bash
git clone --recurse-submodules https://github.com/Ankit-0107/On-Device-AI-Assistant-IOS.git
cd On-Device-AI-Assistant-IOS
```

*(If you already cloned without `--recurse-submodules`, run `git submodule update --init --recursive` to fetch `llama_cpp/`.)*

Verify the required folders exist:
```bash
ls -d ios llama_cpp contracts
```

---

### Step 2 — Install Mac Build Tools
Open **Terminal** and run:

```bash
xcode-select --install
sudo xcodebuild -license accept
brew install cmake xcodegen
```

Confirm versions:
```bash
xcodebuild -version
cmake --version
xcodegen --version
```

---

### Step 3 — Build `llama.xcframework` (Metal GPU + Accelerate BLAS)
Run the helper script from the repo root. This calls `llama_cpp/build-xcframework.sh` with **`GGML_METAL=ON`**, **`GGML_METAL_EMBED_LIBRARY=ON`**, and **`GGML_BLAS_DEFAULT=ON`**, outputting a signed-ready dynamic **`ios/Vendor/llama.xcframework`**:

```bash
chmod +x ios/scripts/build_llama_xcframework.sh
./ios/scripts/build_llama_xcframework.sh ios-sim ios-device
```

- **Tip (faster physical-iPhone-only build):** Run `./ios/scripts/build_llama_xcframework.sh ios-device` (cuts build time roughly in half if you don't need the Simulator).
- **Expected output:** `ios/Vendor/llama.xcframework` containing `ios-arm64` (and `ios-arm64_x86_64-simulator` when `ios-sim` is included).
- **First-build duration:** ~5–12 minutes depending on Mac CPU cores.

---

### Step 4 — Generate the Xcode Project with XcodeGen
```bash
cd ios
xcodegen generate
open OfflineAssistant.xcodeproj
```

You should see **`OfflineAssistant`** open in Xcode with:
- `Vendor/llama.xcframework` listed under **Frameworks, Libraries, and Embedded Content** as **Embed & Sign**.
- `tool_call.gbnf` and `tool_schemas.json` listed under **Copy Bundle Resources**.
- Minimum Deployment set to **iOS 17.0**.

---

### Step 5 — Configure Free Signing in Xcode (\$0 Personal Team)
No paid **\$99/yr** Apple Developer Program is required for running `OfflineAssistant` on your own iPhone.

1. Open **Xcode → Settings…** (`⌘,`) → **Accounts** tab.
2. Click **`+`** (bottom-left) → choose **Apple ID** → sign in with any free Apple ID.
   - Xcode automatically creates a free **`<Your Name> (Personal Team)`** entry.
3. Click the blue **`OfflineAssistant`** project icon at the top of the left sidebar.
4. Select the **`OfflineAssistant`** target → **Signing & Capabilities** tab.
5. Check **Automatically manage signing**.
6. Under **Team**, select **`<Your Name> (Personal Team)`**.
7. **Change the Bundle Identifier** to something globally unique (e.g., `com.<yourname>.offlineassistant`) so Apple's provisioning server accepts it.

#### Free Apple ID ("Personal Team") Limits — Good to Know
| Limit | Value | Impact on `OfflineAssistant` |
|---|---|---|
| Cost | **\$0** | No credit card or paid membership required. |
| Provisioning expiry | **7 days** | Press **⌘R** once a week (wirelessly!) to renew — your `.gguf` models and notes in `Documents/` stay intact. |
| Active sideloaded apps | **3 apps per iPhone** | Plenty for `OfflineAssistant` + 2 other personal builds. |
| App IDs created | **10 per 7 days** | Reuse the same Bundle ID so you only consume 1. |
| Paid entitlements (Push, iCloud, TestFlight, App Store) | Unavailable | **Not needed** — `OfflineAssistant` is 100% offline with zero cloud features. |

---

### Step 6 — Prepare Your iPhone & Set Up Wireless Pairing
> **Honest Apple constraint:** Unlike Android's wireless ADB QR/pairing code, Xcode requires **one brief cable connection** the very first time to trust your Mac and establish pairing. After that, you can unplug the cable and run builds, debug logs, and 7-day renewals **wirelessly**.

#### A. One-Time Cable Pairing & Developer Mode
1. Connect your iPhone to your Mac with a USB-C / Lightning cable and unlock it.
2. Tap **Trust** on the iPhone (*"Trust This Computer?"*) and enter your passcode.
3. Turn on **Developer Mode** on iPhone:
   - **Settings → Privacy & Security → Developer Mode → ON** → reboot iPhone when prompted → tap **Turn On** after reboot and enter your passcode.
4. In Xcode's top toolbar, select your **physical iPhone** as the run destination (not a Simulator) and press **⌘R**.
5. If launch is blocked by *"Untrusted Developer"*, go to:
   - **Settings → General → VPN & Device Management → Developer App → `<your Apple ID>` → Trust**.
6. Press **⌘R** again — the app launches on your iPhone.

#### B. Switch to Wireless Pairing (Unplug the Cable)
1. Put both your **Mac** and **iPhone** on the **same Wi-Fi network** (avoid guest networks or router client/AP isolation, and turn off VPNs during pairing).
2. In Xcode, open **Window → Devices and Simulators** (`⇧⌘2`).
3. Select your paired **iPhone** in the left sidebar:
   - If a **`Connect via network`** checkbox is displayed, **check it**.
   - On **Xcode 15/16+ with iOS 17+**, Apple's **CoreDevice** layer enables local Wi-Fi pairing automatically once trusted over USB — a **network/globe icon** next to your iPhone confirms wireless availability.
4. **Unplug the USB cable.** Wait a few seconds until your iPhone stays visible under **Devices** (or run in Terminal: `xcrun devicectl list devices` — confirm your iPhone shows as available/connected over the network).
5. *(Optional — Wireless Finder file transfers for `.gguf` models):* Open **Finder → your iPhone (left sidebar) → General**, check **Show this iPhone when on Wi-Fi**, and click **Apply**.
6. In Xcode's top toolbar, select your **iPhone** (now wireless) and press **⌘R** to confirm cable-free build, install, and live console output.

#### C. Free Wireless 7-Day Renewal (No Cable Needed)
When a free Personal Team certificate expires after 7 days (the app refuses to launch):
1. Keep your Mac and iPhone unlocked on the **same Wi-Fi network**.
2. Open `ios/OfflineAssistant.xcodeproj` in Xcode.
3. Select your wireless **iPhone** and press **⌘R**.
   - Your app re-signs for another 7 days **without touching a cable**, and all models/notes inside `Documents/` are preserved.

*(Tip: If you don't own a Mac right now and only want to compile-check for free, jump to Section 4.)*

---

### Step 7 — Download & Verify the GGUF Models
Download the exact project models (on your Mac, then verify SHA-256 against `models/SHA256SUMS.txt`):

```bash
cd ..   # back to repo root
mkdir -p models

curl -fL -o models/Qwen3-1.7B-Q4_K_M.gguf \
  "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf"

curl -fL -o models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"

curl -fL -o models/embeddinggemma-300M-Q8_0.gguf \
  "https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/main/embeddinggemma-300M-Q8_0.gguf"

shasum -a 256 models/*.gguf
```

Expected SHA-256 checksums (must match `models/SHA256SUMS.txt`):
- `Qwen3-1.7B-Q4_K_M.gguf` (`1.03 GiB`): `b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897`
- `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`1.04 GiB`): `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`
- `embeddinggemma-300M-Q8_0.gguf` (`318 MiB`): `b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63`

---

### Step 8 — Copy Models onto the iPhone (Zero-Duplicate Transfer)
Because `UIFileSharingEnabled` is `true` in `ios/Info.plist`, you can drop models directly into the app's `Documents/` folder:

**Method A — Finder over Cable or Wi-Fi (Recommended for 1 GB+ files):**
1. Open **Finder** → click your **iPhone** in the left sidebar *(works wirelessly once you enabled **Show this iPhone when on Wi-Fi** in Step 6B, though USB is faster for 1 GB files)*.
2. Open the **Files** tab → expand **OfflineAssistant**.
3. Drag **`Qwen3-1.7B-Q4_K_M.gguf`** and **`embeddinggemma-300M-Q8_0.gguf`** (and optionally `qwen2.5-1.5b-instruct-q4_k_m.gguf`) right into **OfflineAssistant**.

**Method B — AirDrop / Files App (100% Wireless):**
1. AirDrop each `.gguf` to your iPhone and save to **On My iPhone → OfflineAssistant**.
2. Keep `embeddinggemma-300M-Q8_0.gguf` with that exact filename inside **On My iPhone → OfflineAssistant** so `W2ProbeRunner` finds it automatically.

---

### Step 9 — Load, Run & Verify on iPhone
1. Open **OfflineAssistant** on iPhone.
2. Turn on **Airplane Mode** to verify 100% offline execution.
3. Tap the **folder icon** → choose **On My iPhone → OfflineAssistant → `Qwen3-1.7B-Q4_K_M.gguf`**.
   - Wait until the header shows **`Model Ready (ctx=2048, Metal)`** *(or `CPU` if Metal fell back automatically)*.
4. Test core features:
   - Type `"save a note to buy cables"` → `"show my notes"` → `"turn on the flashlight"` → `"device info"`.
   - Long-press any bubble to test native **Select / Copy**, or tap **Copy** beneath an assistant reply.
   - Send a second prompt while the first is generating to verify clean interrupt-and-send.
   - Tap the **mic icon** to test on-device `SFSpeechRecognizer` *(requires Apple's offline dictation language pack downloaded in **Settings → General → Keyboard → Dictation Languages**)*.
5. Run the **Week-2 Hardware Probe**:
   - Tap **`⋯` Menu → Run W2 Probe (GBNF/KV/Embed)**.
   - Compare Metal vs. CPU by toggling **`⋯` Menu → Metal GPU Offload: ON/OFF**, then re-selecting the GGUF.
6. Run **Throughput & Latency Benchmarks**:
   - Tap **`⋯` Menu → Run Benchmark** to capture `pp`/`tg` throughput and TTFT latency on your iPhone (compare against your Android `On-Device-AI-Assistant2` baselines if benchmarking cross-platform).

---

## 4. Optional: Compile-Check on GitHub Actions Without a Mac
If you do not have a Mac right now, push this repo to GitHub and manually run:
- **Actions → `iOS Build Check (Unsigned Simulator)` → Run workflow**

This uses `.github/workflows/ios-build-check.yml` (`macos-latest`) to build `llama.xcframework` (`ios-sim`), run `xcodegen generate`, and verify an unsigned `xcodebuild` Simulator build — confirming compilation on macOS at **\$0 cost** on public repositories (no Apple Developer Account needed; on private repositories GitHub deducts free-tier macOS runner minutes at a higher multiplier).

---

## 5. Troubleshooting

| Issue | Fix |
|---|---|
| `dyld: Library not loaded: @rpath/llama.framework/llama` | In Xcode → Target → **General → Frameworks, Libraries, and Embedded Content**, confirm `llama.xcframework` is set to **Embed & Sign** (not *Do Not Embed*). |
| App suddenly closes when loading model (`jetsam` OOM) | Close background apps; ensure `contextSize` stays `2048` (not `8192`). On 4–6 GB iPhones, try `qwen2.5-1.5b-instruct-q4_k_m.gguf` or enable `useQuantizedKv: true` (`Q8_0` KV cache). |
| `llama_model_load_from_file` fails with Metal | `LlamaBridge` automatically retries with `n_gpu_layers = 0` (CPU). Check the Xcode console log (`[AssistantVM] Loaded: ...`) to see `gpu_layers_active`. |
| `W2.4 SKIP: Place embeddinggemma-300M-Q8_0.gguf...` | Confirm the exact filename `embeddinggemma-300M-Q8_0.gguf` is placed directly inside **On My iPhone → OfflineAssistant** (not inside a subfolder). |
| Free Apple ID app stops opening after 7 days | Keep Mac & iPhone unlocked on the same Wi-Fi (already wirelessly paired), open Xcode, and press **⌘R** to renew the 7-day profile wirelessly (no cable needed; data in `Documents/` stays intact). |
| Signing error: *"Maximum number of apps for free development profiles"* | Free Personal Team allows **3 sideloaded apps** per iPhone. Delete an older Xcode-installed app from the iPhone, then press **⌘R** again. |
| Signing error: *"Your development team has reached the maximum number of registered App IDs"* | Free Personal Team allows **10 App IDs per 7 days**. Stop changing the Bundle ID and reuse your existing `com.<yourname>.offlineassistant`. |
| iPhone doesn't appear wirelessly in Xcode | Confirm both devices are on the **same Wi-Fi band** (no guest network / AP client isolation), disable **VPNs** on Mac & iPhone, allow **System Settings → Privacy & Security → Local Network → Xcode** on Mac, and keep the iPhone unlocked. Check status with `xcrun devicectl list devices`. |
| Wireless pairing stuck *"Offline"* or *"Waiting to attach"* | In **Window → Devices and Simulators** (`⇧⌘2`), right-click the iPhone → **Unpair**, reboot both Mac and iPhone, reconnect **once** via cable, tap **Trust**, and unplug after pairing completes. |
| Wireless install is slow when sending a big debug build | Normal over congested Wi-Fi; switch both devices to 5 GHz Wi-Fi or temporarily plug in USB for the first install. |
| Dictation fails in Airplane Mode | Download the language pack under **Settings → General → Keyboard → Dictation**, then try the mic button again (`requiresOnDeviceRecognition = true`). |
| `build_llama_xcframework.sh` fails on `cmake` or `xcrun` | Run `brew install cmake` and verify `xcode-select -p` points to `/Applications/Xcode.app/Contents/Developer` (run `sudo xcode-select -s /Applications/Xcode.app/Contents/Developer` if needed). |

---

## 6. Next Porting Steps (Weeks 3–9)
When the Android app finishes Phases 2–4, reuse the same cross-platform artifacts here:
1. Drop your merged **QLoRA `Q4_K_M` `.gguf`** from `ml/` directly into **On My iPhone → OfflineAssistant** — zero Swift/C++ changes required.
2. Add **SQLite FTS5 + quantized vector RAG** (using `EmbeddingBridge` MRL-256 + `PDFKit` page extraction).
3. Add **App Intents / Shortcuts** bindings so Siri/Shortcuts can trigger your offline agent cleanly on iOS.
