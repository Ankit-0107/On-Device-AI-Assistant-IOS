import SwiftUI
import UIKit
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var vm = AssistantViewModel()
    @State private var showModelPicker = false
    @State private var copiedMessageId: UUID?

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(spacing: 14) {
                            ForEach(vm.messages) { msg in
                                chatBubble(for: msg)
                                    .id(msg.id)
                            }
                            if vm.isGenerating {
                                HStack {
                                    HStack(spacing: 8) {
                                        ProgressView()
                                        Text("Thinking...")
                                            .font(.subheadline)
                                            .foregroundStyle(.secondary)
                                    }
                                    .padding(.horizontal, 14)
                                    .padding(.vertical, 10)
                                    .background(Color(.secondarySystemBackground))
                                    .clipShape(RoundedRectangle(cornerRadius: 16))
                                    Spacer()
                                }
                            }
                        }
                        .padding(.horizontal, 16)
                        .padding(.vertical, 12)
                    }
                    .onChange(of: vm.messages.count) { _, _ in
                        if let lastId = vm.messages.last?.id {
                            withAnimation { proxy.scrollTo(lastId, anchor: .bottom) }
                        }
                    }
                }

                Divider()

                inputBar
                    .padding(.horizontal, 12)
                    .padding(.vertical, 10)
                    .background(.bar)
            }
            .navigationTitle("Assistant")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .principal) {
                    VStack(spacing: 1) {
                        Text("Assistant")
                            .font(.headline)
                        Text(vm.modelStatus)
                            .font(.caption2)
                            .foregroundStyle(vm.modelLoaded ? Color.accentColor : .secondary)
                    }
                }
                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button { vm.toggleTTS() } label: {
                        Image(systemName: vm.ttsEnabled ? "waveform.circle.fill" : "waveform.circle")
                    }
                    Button { showModelPicker = true } label: {
                        Image(systemName: "folder")
                    }
                    .disabled(vm.isGenerating)
                    Menu {
                        Button("Run Benchmark") { vm.runBenchmark() }
                            .disabled(!vm.modelLoaded || vm.isGenerating)
                        Button("Run W2 Probe (GBNF/KV/Embed)") { vm.runW2Probe() }
                            .disabled(!vm.modelLoaded || vm.isGenerating)
                        Divider()
                        Button(vm.metalGpuEnabled ? "Metal GPU Offload: ON (reload)" : "Metal GPU Offload: OFF (CPU)") {
                            vm.toggleMetalGpu()
                        }
                        Button(vm.disableThinking ? "Qwen3 /no_think: ON" : "Qwen3 /no_think: OFF") {
                            vm.disableThinking.toggle()
                        }
                    } label: {
                        Image(systemName: "ellipsis.circle")
                    }
                }
            }
            .fileImporter(
                isPresented: $showModelPicker,
                allowedContentTypes: [UTType.data, UTType(filenameExtension: "gguf") ?? .data],
                allowsMultipleSelection: false
            ) { result in
                if case .success(let urls) = result, let url = urls.first {
                    vm.loadModel(from: url)
                }
            }
        }
    }

    @ViewBuilder
    private func chatBubble(for msg: ChatMessage) -> some View {
        VStack(alignment: msg.isUser ? .trailing : .leading, spacing: 4) {
            HStack {
                if msg.isUser { Spacer(minLength: 48) }
                Text(msg.text)
                    .font(.body)
                    .textSelection(.enabled) // Native select/copy handles
                    .foregroundStyle(msg.isUser ? .white : .primary)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(msg.isUser ? Color.accentColor : Color(.secondarySystemBackground))
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                if !msg.isUser { Spacer(minLength: 48) }
            }
            if !msg.isUser && !msg.text.isEmpty {
                Button {
                    UIPasteboard.general.string = msg.text
                    copiedMessageId = msg.id
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                        if copiedMessageId == msg.id { copiedMessageId = nil }
                    }
                } label: {
                    Label(
                        copiedMessageId == msg.id ? "Copied" : "Copy",
                        systemImage: copiedMessageId == msg.id ? "checkmark" : "doc.on.doc"
                    )
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                }
                .padding(.leading, 6)
            }
        }
    }

    private var inputBar: some View {
        HStack(alignment: .bottom, spacing: 8) {
            TextField("Ask or command...", text: $vm.userInput, axis: .vertical)
                .lineLimit(1...4)
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(Color(.secondarySystemBackground))
                .clipShape(RoundedRectangle(cornerRadius: 20))

            if vm.userInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Button { vm.toggleListening() } label: {
                    Image(systemName: vm.isListening ? "stop.circle.fill" : "mic.circle.fill")
                        .font(.system(size: 32))
                        .foregroundStyle(vm.isListening ? .red : Color.accentColor)
                }
            } else {
                Button { vm.sendCurrentMessage() } label: {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.system(size: 32))
                }
            }
        }
    }
}
