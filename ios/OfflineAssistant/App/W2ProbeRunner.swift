import CryptoKit
import Foundation

/// 1:1 iOS port of Android `W2ProbeRunner.kt` verifying:
/// - W2.1: GBNF grammar-constrained JSON validity + Qwen3 `/no_think`
/// - W2.2: KV-cache prefix snapshot cold prefill vs. warm restore latency
/// - W2.4: EmbeddingGemma-300M MRL-256 cosine similarity, L2 norm & throughput
enum W2ProbeRunner {

    static let agentSystemPrompt =
        "You are OfflineAssistant, a fast zero-internet iOS agent. Always reply with one strict JSON object matching the grammar: " +
        "{\"type\":\"tool_calls\",\"calls\":[{\"name\":\"...\",\"args\":{...}}]}, " +
        "{\"type\":\"final_answer\",\"answer\":\"...\",\"citations\":[{\"doc\":\"...\",\"page\":1,\"chunk_id\":\"...\"}]}, or " +
        "{\"type\":\"refusal\",\"reason\":\"not_in_documents|missing_info|unsupported_offline|ambiguous_request\",\"message\":\"...\"}. " +
        "Tools: open_app(app), create_note(text), get_notes(), delete_note(index), set_alarm(hour,minute,label?), " +
        "set_timer(seconds,label?), create_reminder(text,due_iso?), make_call(phone_number), send_message(phone_number,message), " +
        "play_music(), get_device_info(), search_web(query), toggle_flashlight(turn_on), take_photo(), " +
        "open_settings(section?), set_brightness(level), toggle_wifi(enable), toggle_bluetooth(enable), " +
        "search_documents(query,top_k?), search_notes(query,top_k?)."

    private static let testPrompts: [String] = [
        "open calculator",
        "save a note to buy USB cable",
        "set alarm for 6:30 am labeled gym",
        "set a 5 minute timer",
        "turn on the flashlight",
        "delete note 2",
        "set brightness to 45 percent",
        "check my project guidelines PDF for submission date",
        "show my notes",
        "check live flight status for AI-101"
    ]

    static func runAll(llama: LlamaBridge) -> String {
        var lines: [String] = []
        func emit(_ line: String) {
            print("[W2Probe] \(line)")
            lines.append(line)
        }

        emit("=== W2 Native Probe (iOS) ===")
        emit("Backend: \(llama.backendInfo())")

        // ── W2.2: KV-cache prefix snapshot benchmark ───────────────────────
        let promptHash = sha256Hex(agentSystemPrompt)
        let cachesDir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first!
        let snapPath = cachesDir.appendingPathComponent("w2_sys_prefix.kv").path

        let tCold0 = CFAbsoluteTimeGetCurrent()
        var coldErr: NSError?
        let coldOk = llama.setSystemPrompt(agentSystemPrompt, error: &coldErr)
        let coldMs = (CFAbsoluteTimeGetCurrent() - tCold0) * 1000.0

        if coldOk {
            let saved = llama.saveSystemPromptSnapshot(toPath: snapPath, systemPromptHash: promptHash)
            let snapBytes = (try? FileManager.default.attributesOfItem(atPath: snapPath)[.size] as? NSNumber)?.int64Value ?? 0
            emit(String(format: "W2.2 Cold prefill: %.1f ms | saved=%@ | size=%lld KB", coldMs, saved ? "true" : "false", snapBytes / 1024))

            var warmRuns: [Double] = []
            for _ in 0..<3 {
                let t0 = CFAbsoluteTimeGetCurrent()
                if llama.loadSystemPromptSnapshot(fromPath: snapPath, systemPrompt: agentSystemPrompt, systemPromptHash: promptHash) {
                    warmRuns.append((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
                }
            }
            if !warmRuns.isEmpty {
                let warmAvg = warmRuns.reduce(0, +) / Double(warmRuns.count)
                let speedup = warmAvg > 0 ? coldMs / warmAvg : 0
                emit(String(format: "W2.2 Warm restore avg (%d runs): %.1f ms (%.2fx faster)", warmRuns.count, warmAvg, speedup))
            } else {
                emit("W2.2 Warm restore FAILED")
            }
        } else {
            emit("W2.2 ERROR: \(coldErr?.localizedDescription ?? "setSystemPrompt failed")")
        }

        // ── W2.1: GBNF grammar validity + Qwen3 /no_think ──────────────────
        guard let gbnfURL = Bundle.main.url(forResource: "tool_call", withExtension: "gbnf"),
              let gbnf = try? String(contentsOf: gbnfURL, encoding: .utf8) else {
            emit("W2.1 ERROR: tool_call.gbnf missing from app bundle.")
            return lines.joined(separator: "\n")
        }

        let validTypes: Set<String> = ["tool_calls", "final_answer", "refusal"]
        var validJson = 0
        var validEnvelope = 0
        var measuredTurns = 0
        var totalTtftMs = 0.0
        var totalDecodeMs = 0.0
        var totalChunks = 0

        for (idx, prompt) in testPrompts.enumerated() {
            _ = llama.resetToSystemPrompt()
            var output = ""
            let tStart = CFAbsoluteTimeGetCurrent()
            var tFirst: CFAbsoluteTime = 0
            var chunks = 0

            let sem = DispatchSemaphore(value: 0)
            var genErr: NSError?
            llama.generateResponse(
                forPrompt: prompt,
                predictLength: 128,
                grammar: gbnf,
                disableThinking: true,
                onToken: { tok in
                    if tFirst == 0 { tFirst = CFAbsoluteTimeGetCurrent() }
                    chunks += 1
                    output += tok
                },
                shouldCancel: { false },
                completion: { err in
                    genErr = err
                    sem.signal()
                }
            )
            sem.wait()
            let tEnd = CFAbsoluteTimeGetCurrent()

            if let genErr {
                emit("W2.1[\(idx + 1)] ERROR: \(genErr.localizedDescription)")
            }
            if tFirst > 0 {
                measuredTurns += 1
                totalTtftMs += (tFirst - tStart) * 1000.0
                totalDecodeMs += (tEnd - tFirst) * 1000.0
                totalChunks += chunks
            }

            let trimmed = output.trimmingCharacters(in: .whitespacesAndNewlines)
            var ok = false
            if let data = trimmed.data(using: .utf8),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                validJson += 1
                if let type = json["type"] as? String, validTypes.contains(type) {
                    validEnvelope += 1
                    ok = true
                }
            }
            let snippet = String(trimmed.replacingOccurrences(of: "\n", with: " ").prefix(120))
            emit("W2.1[\(idx + 1)/\(testPrompts.count)] ok=\(ok) | \(snippet)")
        }

        let avgTtft = measuredTurns > 0 ? totalTtftMs / Double(measuredTurns) : 0
        let decodeTps = totalDecodeMs > 0 ? Double(totalChunks) / (totalDecodeMs / 1000.0) : 0
        emit(String(format: "W2.1 SUMMARY: json=%d/%d, envelope=%d/%d, avg_ttft=%.0f ms (n=%d), decode_approx=%.1f tok/s",
                    validJson, testPrompts.count, validEnvelope, testPrompts.count, avgTtft, measuredTurns, decodeTps))

        // ── W2.4: EmbeddingGemma-300M MRL-256 check ────────────────────────
        let docsURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let embedURL = docsURL.appendingPathComponent("embeddinggemma-300M-Q8_0.gguf")
        if FileManager.default.fileExists(atPath: embedURL.path) {
            let embedder = EmbeddingBridge()
            var eErr: NSError?
            let tLoad0 = CFAbsoluteTimeGetCurrent()
            if embedder.loadModel(atPath: embedURL.path, contextSize: 512, threads: 4, error: &eErr) {
                let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0
                let samples = [
                    "Set an alarm for 6:30 AM tomorrow morning.",
                    "Wake me up at half past six in the morning.",
                    "What is the best recipe for tomato soup?",
                    "Submission deadline for the major project report is March 18."
                ]
                let tEmb0 = CFAbsoluteTimeGetCurrent()
                var vecs: [[Double]] = []
                for s in samples {
                    if let arr = embedder.embedText(s, targetDim: 256, error: &eErr) {
                        vecs.append(arr.map { $0.doubleValue })
                    }
                }
                let embMs = (CFAbsoluteTimeGetCurrent() - tEmb0) * 1000.0
                if vecs.count == samples.count {
                    let simRel = cosine(vecs[0], vecs[1])
                    let simUnrel = cosine(vecs[0], vecs[2])
                    let norm0 = sqrt(vecs[0].reduce(0) { $0 + $1 * $1 })
                    let tps = embMs > 0 ? Double(samples.count) / (embMs / 1000.0) : 0
                    emit(String(format: "W2.4 Embed loaded (%.0f ms): fullDim=%d, mrlDim=%d, norm0=%.4f",
                                loadMs, embedder.fullDimension, vecs[0].count, norm0))
                    emit(String(format: "W2.4 Cosine: related=%.4f vs unrelated=%.4f | speed=%.2f texts/s (%.0f ms / 4)",
                                simRel, simUnrel, tps, embMs))
                } else {
                    emit("W2.4 ERROR: \(eErr?.localizedDescription ?? "embedding failed")")
                }
                embedder.unload()
            } else {
                emit("W2.4 ERROR: \(eErr?.localizedDescription ?? "load failed")")
            }
        } else {
            emit("W2.4 SKIP: Place embeddinggemma-300M-Q8_0.gguf in Files -> On My iPhone -> OfflineAssistant.")
        }

        emit("=== W2 Probe Complete ===")
        return lines.joined(separator: "\n")
    }

    private static func cosine(_ a: [Double], _ b: [Double]) -> Double {
        zip(a, b).reduce(0.0) { $0 + $1.0 * $1.1 }
    }

    private static func sha256Hex(_ text: String) -> String {
        let digest = SHA256.hash(data: Data(text.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }
}
