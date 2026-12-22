import Foundation
import SwiftUI

struct ChatMessage: Identifiable, Equatable {
    let id = UUID()
    var text: String
    let isUser: Bool
}

@MainActor
final class AssistantViewModel: ObservableObject {
    @Published var messages: [ChatMessage] = [
        ChatMessage(
            text: "Hello! Tap the folder icon to load a GGUF model (or copy models into Files → On My iPhone → OfflineAssistant). Everything runs offline.",
            isUser: false
        )
    ]
    @Published var userInput: String = ""
    @Published var modelStatus: String = "No model selected"
    @Published var modelLoaded: Bool = false
    @Published var isGenerating: Bool = false
    @Published var ttsEnabled: Bool = false
    @Published var metalGpuEnabled: Bool = true
    @Published var disableThinking: Bool = true
    @Published var isListening: Bool = false

    private let llama = LlamaBridge()
    private let parser = AssistantCommandParser()
    private let executor = AssistantToolExecutor()
    private let tts = TextToSpeechManager()
    private let speech = SpeechRecognizerManager()

    private let workerQueue = DispatchQueue(label: "com.offlineassistant.llama", qos: .userInitiated)
    private var activeGenerationId: Int = 0
    private let cancelLock = NSLock()
    private var cancelRequestedId: Int = 0

    init() {
        speech.onPartialResult = { [weak self] text in
            self?.userInput = text
        }
        speech.onFinalResult = { [weak self] text in
            guard let self else { return }
            self.isListening = false
            self.userInput = text
            guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
            if self.parser.parse(text) != nil || self.modelLoaded {
                self.sendCurrentMessage()
            } else {
                self.messages.append(ChatMessage(text: "Load a GGUF model first (tap the folder icon) before sending AI prompts.", isUser: false))
            }
        }
        speech.onError = { [weak self] err in
            self?.isListening = false
            self?.messages.append(ChatMessage(text: "Voice error: \(err)", isUser: false))
        }
    }

    func toggleTTS() {
        ttsEnabled.toggle()
        tts.isEnabled = ttsEnabled
        if !ttsEnabled { tts.stop() }
    }

    func toggleListening() {
        if speech.isListening {
            speech.stopListening()
            isListening = false
        } else {
            speech.startListening()
            isListening = true
        }
    }

    func toggleMetalGpu() {
        metalGpuEnabled.toggle()
        let label = metalGpuEnabled ? "ON (Metal GPU, 99 layers)" : "OFF (CPU)"
        messages.append(ChatMessage(text: "Metal GPU offload set to \(label). Re-select a GGUF model to apply.", isUser: false))
    }

    func loadModel(from pickedURL: URL) {
        modelStatus = "Loading model..."
        modelLoaded = false

        let needsScope = pickedURL.startAccessingSecurityScopedResource()
        let docsURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let requestedGpuLayers: Int32 = metalGpuEnabled ? 99 : 0

        workerQueue.async { [weak self] in
            defer {
                if needsScope { pickedURL.stopAccessingSecurityScopedResource() }
            }
            guard let self else { return }

            // Avoid redundant 1+ GB duplication when model already lives inside Documents/
            var targetURL = pickedURL
            let inDocs = pickedURL.standardizedFileURL.path.hasPrefix(docsURL.standardizedFileURL.path)
            if !inDocs {
                let dest = docsURL.appendingPathComponent(pickedURL.lastPathComponent)
                if !FileManager.default.fileExists(atPath: dest.path) {
                    try? FileManager.default.copyItem(at: pickedURL, to: dest)
                }
                if FileManager.default.fileExists(atPath: dest.path) {
                    targetURL = dest
                }
            }

            var err: NSError?
            let ok = self.llama.loadModel(
                atPath: targetURL.path,
                contextSize: 2048,
                nGpuLayers: requestedGpuLayers,
                useQuantizedKv: false,
                error: &err
            )
            let info = self.llama.backendInfo()
            let backendLabel = self.llama.activeGpuLayers > 0 ? "Metal" : "CPU"

            DispatchQueue.main.async {
                if ok {
                    self.modelLoaded = true
                    self.modelStatus = "Model Ready (ctx=\(self.llama.activeContextSize), \(backendLabel))"
                    print("[AssistantVM] Loaded: \(info)")
                } else {
                    self.modelLoaded = false
                    self.modelStatus = "Error: \(err?.localizedDescription ?? "failed")"
                }
            }
        }
    }

    func sendCurrentMessage() {
        let prompt = userInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }
        userInput = ""
        messages.append(ChatMessage(text: prompt, isUser: true))

        // Fast deterministic path runs even before loading a GGUF
        if let action = parser.parse(prompt) {
            executor.execute(action) { [weak self] result in
                DispatchQueue.main.async {
                    self?.messages.append(ChatMessage(text: result, isUser: false))
                }
            }
            return
        }

        guard modelLoaded else {
            messages.append(ChatMessage(text: "Load a GGUF model first (tap the folder icon) before sending AI prompts.", isUser: false))
            return
        }

        // Interrupt any active generation cleanly via monotonic ID
        activeGenerationId += 1
        let myId = activeGenerationId
        cancelLock.lock()
        cancelRequestedId = myId - 1
        cancelLock.unlock()

        isGenerating = true
        let placeholder = ChatMessage(text: "", isUser: false)
        let msgId = placeholder.id
        messages.append(placeholder)

        let noThink = disableThinking

        workerQueue.async { [weak self] in
            guard let self else { return }
            var accumulated = ""
            self.llama.generateResponse(
                forPrompt: prompt,
                predictLength: 512,
                grammar: nil,
                disableThinking: noThink,
                onToken: { token in
                    accumulated += token
                    let snapshot = accumulated
                    DispatchQueue.main.async {
                        if myId == self.activeGenerationId,
                           let idx = self.messages.firstIndex(where: { $0.id == msgId }) {
                            self.messages[idx].text = snapshot
                        }
                    }
                },
                shouldCancel: {
                    self.cancelLock.lock()
                    let cancelled = self.cancelRequestedId >= myId
                    self.cancelLock.unlock()
                    return cancelled
                },
                completion: { err in
                    DispatchQueue.main.async {
                        if myId == self.activeGenerationId {
                            if let err, let idx = self.messages.firstIndex(where: { $0.id == msgId }) {
                                self.messages[idx].text += "\nError: \(err.localizedDescription)"
                            }
                            self.isGenerating = false
                            if err == nil && self.ttsEnabled && !accumulated.isEmpty {
                                self.tts.speak(accumulated)
                            }
                        }
                    }
                }
            )
        }
    }

    func runBenchmark() {
        guard modelLoaded && !isGenerating else { return }
        isGenerating = true
        let msg = ChatMessage(text: "Running benchmark...", isUser: false)
        let msgId = msg.id
        messages.append(msg)

        workerQueue.async { [weak self] in
            guard let self else { return }
            var out = "=== Task 2: Throughput ===\n"
            out += self.llama.benchmarkWithPromptTokens(64, genTokens: 5, parallel: 1, runs: 1)
            out += "\n\n=== Task 3: Latency (TTFT) ===\n"
            out += "[10 tokens]\n" + self.llama.benchmarkWithPromptTokens(10, genTokens: 1, parallel: 1, runs: 1) + "\n"
            out += "[50 tokens]\n" + self.llama.benchmarkWithPromptTokens(50, genTokens: 1, parallel: 1, runs: 1) + "\n"
            out += "[100 tokens]\n" + self.llama.benchmarkWithPromptTokens(100, genTokens: 1, parallel: 1, runs: 1)
            let finalOut = out
            DispatchQueue.main.async {
                if let idx = self.messages.firstIndex(where: { $0.id == msgId }) {
                    self.messages[idx].text = finalOut
                }
                self.isGenerating = false
            }
        }
    }

    func runW2Probe() {
        guard modelLoaded && !isGenerating else { return }
        isGenerating = true
        let msg = ChatMessage(text: "Running W2 Probe (KV, GBNF x10, EmbeddingGemma)...", isUser: false)
        let msgId = msg.id
        messages.append(msg)

        workerQueue.async { [weak self] in
            guard let self else { return }
            let report = W2ProbeRunner.runAll(llama: self.llama)
            DispatchQueue.main.async {
                if let idx = self.messages.firstIndex(where: { $0.id == msgId }) {
                    self.messages[idx].text = report
                }
                self.isGenerating = false
            }
        }
    }
}
